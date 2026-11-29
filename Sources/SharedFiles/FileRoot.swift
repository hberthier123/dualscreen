import Darwin
import Foundation
import Wire

public enum FileFailure: Error { case invalidPath, denied, invalidRequest, unavailable, duplicate, network }
public struct SharedItem: Codable, Sendable {
    public let path: String, name: String
    public let stableID: String?, parentID: String?
    public let directory: Bool
    public let size: Int64, modified: Double
    public init(
        path: String, name: String, directory: Bool, size: Int64, modified: Double, stableID: String? = nil,
        parentID: String? = nil
    ) {
        self.stableID = stableID
        self.parentID = parentID
        self.path = path
        self.name = name
        self.directory = directory
        self.size = size
        self.modified = modified
    }
    func validate(expectedPath: String) throws {
        guard !expectedPath.isEmpty, path == expectedPath, let leaf = try FileRoot.components(path).last, leaf == name,
            size >= 0, modified.isFinite, stableID.map({ $0.utf8.count <= 256 }) ?? true
        else { throw FileFailure.invalidRequest }
    }

}
public enum FileOperation: UInt64 { case list, info, read, create, write, mkdir, rename, remove, replace }

/// All traversal is relative to a held directory descriptor. Parent directories and
/// leaf data files are opened with O_NOFOLLOW on each operation.
public final class FileRoot {
    public static let maxChunk = 1024 * 1024
    private let root: Int32
    public let writable: Bool
    private let lock = NSLock()
    private var activeStages = [String: Int32]()
    private static let stageMarker = "net.dualscreen.upload-owner"
    public init(url: URL, writable: Bool) throws {
        root = open(url.path, O_RDONLY | O_NOFOLLOW | O_DIRECTORY | O_CLOEXEC)
        guard root >= 0 else { throw FileFailure.denied }
        self.writable = writable
    }
    deinit {
        for fd in activeStages.values { close(fd) }
        close(root)
    }
    public static func components(_ path: String) throws -> [String] {
        if path.isEmpty { return [] }
        let parts = path.components(separatedBy: "/")
        guard path.utf8.count <= 4096, parts.count <= 128,
            parts.allSatisfy({ !$0.isEmpty && $0 != "." && $0 != ".." && !$0.contains("\0") && $0.utf8.count <= 255 })
        else { throw FileFailure.invalidPath }
        return parts
    }
    private func directory(_ parts: ArraySlice<String>) throws -> Int32 {
        // A separate open description keeps each readdir cursor independent.
        var fd = openat(root, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC)
        guard fd >= 0 else { throw FileFailure.unavailable }
        for name in parts {
            let next = openat(fd, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
            close(fd)
            guard next >= 0 else { throw FileFailure.denied }
            fd = next
        }
        return fd
    }
    private func sameRevision(_ a: Darwin.stat, _ b: Darwin.stat) -> Bool {
        a.st_dev == b.st_dev && a.st_ino == b.st_ino && a.st_size == b.st_size
            && a.st_mtimespec.tv_sec == b.st_mtimespec.tv_sec && a.st_mtimespec.tv_nsec == b.st_mtimespec.tv_nsec
    }
    private func identifier(_ stat: Darwin.stat) -> String {
        "\(stat.st_dev)-\(stat.st_ino)-\(stat.st_birthtimespec.tv_sec)-\(stat.st_birthtimespec.tv_nsec)"
    }
    private static let idAttribute = "net.dualscreen.item-id"
    private func itemID(_ stat: Darwin.stat, path: String, parent: Int32) -> String {
        let fallback = identifier(stat)
        guard stat.st_mode & S_IFMT == S_IFREG, let leaf = path.split(separator: "/").last else { return fallback }
        let fd = openat(parent, String(leaf), O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK)
        guard fd >= 0 else { return fallback }
        defer { close(fd) }
        var verified = Darwin.stat()
        guard fstat(fd, &verified) == 0, verified.st_ino == stat.st_ino, verified.st_dev == stat.st_dev else {
            return fallback
        }
        var bytes = [UInt8](repeating: 0, count: 196)
        let size = bytes.withUnsafeMutableBytes { fgetxattr(fd, Self.idAttribute, $0.baseAddress, $0.count, 0, 0) }
        guard size > 0, let text = String(bytes: bytes.prefix(size), encoding: .ascii),
            let split = text.firstIndex(of: "|"), String(text[..<split]) == fallback
        else { return fallback }
        let value = String(text[text.index(after: split)...])
        guard
            value.range(of: "^-?[0-9]+-[0-9]+-[0-9]+-[0-9]+$", options: .regularExpression) != nil
        else { return fallback }
        return value
    }
    private func metadata(_ stat: Darwin.stat, path: String, parent: Int32) throws -> SharedItem {
        let type = stat.st_mode & S_IFMT
        guard type == S_IFREG || type == S_IFDIR else { throw FileFailure.denied }
        var parentStat = Darwin.stat()
        guard fstat(parent, &parentStat) == 0 else { throw FileFailure.unavailable }
        return SharedItem(
            path: path, name: path.components(separatedBy: "/").last ?? "", directory: type == S_IFDIR,
            size: stat.st_size, modified: Double(stat.st_mtimespec.tv_sec) + Double(stat.st_mtimespec.tv_nsec) / 1e9,
            stableID: itemID(stat, path: path, parent: parent),
            parentID: path.contains("/") ? identifier(parentStat) : nil)
    }
    private func reclaimStage(_ name: String, in parent: Int32) {
        guard writable else { return }
        let fd = openat(parent, name, O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW)
        guard fd >= 0 else { return }
        defer { close(fd) }
        var item = Darwin.stat()
        guard fstat(fd, &item) == 0, item.st_mode & S_IFMT == S_IFREG, item.st_nlink == 1,
            flock(fd, LOCK_EX | LOCK_NB) == 0
        else { return }
        let marker = Array(identifier(item).utf8)
        var stored = [UInt8](repeating: 0, count: marker.count)
        let n = stored.withUnsafeMutableBytes { fgetxattr(fd, Self.stageMarker, $0.baseAddress, $0.count, 0, 0) }
        var current = Darwin.stat()
        guard n == marker.count, stored == marker, fstatat(parent, name, &current, AT_SYMLINK_NOFOLLOW) == 0,
            identifier(current) == identifier(item)
        else { return }
        _ = unlinkat(parent, name, 0)
    }
    public func perform(_ message: Message) throws -> Data {
        guard case .filesRequest(_, let op, let path, let destination, let offset, let length, let content) = message,
            let op = FileOperation(rawValue: op),
            offset <= UInt64(Int64.max) - UInt64(Self.maxChunk), length <= Self.maxChunk, content.count <= Self.maxChunk
        else { throw FileFailure.invalidRequest }
        lock.lock()
        defer { lock.unlock() }
        let parts = try Self.components(path)
        if op == .list {
            let fd = try directory(parts[...])
            guard let dir = fdopendir(fd) else {
                close(fd)
                throw FileFailure.denied
            }
            defer { closedir(dir) }
            var items = [SharedItem]()
            while let entry = readdir(dir) {
                let name = withUnsafePointer(to: &entry.pointee.d_name) {
                    $0.withMemoryRebound(to: CChar.self, capacity: 256) { String(cString: $0) }
                }
                if name == "." || name == ".." { continue }
                if name.hasPrefix(".dualscreen-incoming-") {
                    reclaimStage(name, in: fd)
                    continue
                }
                var st = Darwin.stat()
                if fstatat(fd, name, &st, AT_SYMLINK_NOFOLLOW) == 0,
                    let item = try? metadata(st, path: path.isEmpty ? name : path + "/" + name, parent: fd)
                {
                    items.append(item)
                }
                if items.count > 8192 { throw FileFailure.invalidRequest }
            }
            let data = try JSONEncoder().encode(items.sorted { $0.name < $1.name })
            guard data.count <= maxFileListingBytes else { throw FileFailure.invalidRequest }
            return data
        }
        guard let name = parts.last else { throw FileFailure.invalidPath }
        let parent = try directory(parts.dropLast())
        defer { close(parent) }
        if op == .info {
            var st = Darwin.stat()
            guard fstatat(parent, name, &st, AT_SYMLINK_NOFOLLOW) == 0 else { throw FileFailure.unavailable }
            return try JSONEncoder().encode(metadata(st, path: path, parent: parent))
        }
        if op == .read || op == .write {
            guard op == .read || writable else { throw FileFailure.denied }
            let fd = openat(parent, name, (op == .read ? O_RDONLY : O_WRONLY) | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK)
            guard fd >= 0 else { throw FileFailure.denied }
            defer { close(fd) }
            var st = Darwin.stat()
            guard fstat(fd, &st) == 0, st.st_mode & S_IFMT == S_IFREG, st.st_nlink == 1 else {
                throw FileFailure.denied
            }
            if op == .read {
                var data = Data(count: Int(length))
                let actual = data.withUnsafeMutableBytes { pread(fd, $0.baseAddress, Int(length), off_t(offset)) }
                guard actual >= 0 else { throw FileFailure.unavailable }
                data.count = actual
                return data
            }
            let written = content.withUnsafeBytes { pwrite(fd, $0.baseAddress, content.count, off_t(offset)) }
            guard written == content.count else { throw FileFailure.unavailable }
            return Data()
        }
        guard writable else { throw FileFailure.denied }
        let result: Int32
        switch op {
        case .create:
            let fd = openat(parent, name, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0o600)
            guard fd >= 0 else { throw FileFailure.duplicate }
            if name.hasPrefix(".dualscreen-incoming-") {
                var st = Darwin.stat()
                guard fstat(fd, &st) == 0, flock(fd, LOCK_EX | LOCK_NB) == 0 else {
                    close(fd)
                    unlinkat(parent, name, 0)
                    throw FileFailure.unavailable
                }
                let marker = Array(identifier(st).utf8)
                guard marker.withUnsafeBytes({ fsetxattr(fd, Self.stageMarker, $0.baseAddress, $0.count, 0, 0) }) == 0
                else {
                    close(fd)
                    unlinkat(parent, name, 0)
                    throw FileFailure.unavailable
                }
                activeStages[path] = fd
            } else {
                close(fd)
            }
            return Data()
        case .mkdir: result = mkdirat(parent, name, 0o700)
        case .rename, .replace:
            let to = try Self.components(destination)
            guard let leaf = to.last else { throw FileFailure.invalidPath }
            let dest = try directory(to.dropLast())
            defer { close(dest) }
            if op == .replace {
                let expected = try JSONDecoder().decode(SharedItem.self, from: content)
                var current = Darwin.stat()
                guard name.hasPrefix(".dualscreen-incoming-"), fstatat(dest, leaf, &current, AT_SYMLINK_NOFOLLOW) == 0
                else { throw FileFailure.denied }
                let old = try metadata(current, path: destination, parent: dest)
                guard !old.directory, old.stableID == expected.stableID, old.size == expected.size,
                    old.modified == expected.modified
                else { throw FileFailure.duplicate }
                let stage = openat(parent, name, O_RDWR | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK)
                guard stage >= 0 else { throw FileFailure.denied }
                defer { close(stage) }
                var staged = Darwin.stat()
                guard fstat(stage, &staged) == 0, staged.st_mode & S_IFMT == S_IFREG, staged.st_nlink == 1,
                    let id = old.stableID
                else { throw FileFailure.denied }
                let bytes = Array((identifier(staged) + "|" + id).utf8)
                guard bytes.withUnsafeBytes({ fsetxattr(stage, Self.idAttribute, $0.baseAddress, $0.count, 0, 0) }) == 0
                else { throw FileFailure.unavailable }
                // Other processes can save locally outside this server's lock. Keep the file displaced
                // by the atomic swap under a unique sibling name until we have checked its actual version.
                let recovery = "DualScreen conflict " + UUID().uuidString
                let held = openat(dest, leaf, O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW)
                guard held >= 0 else { throw FileFailure.duplicate }
                defer { close(held) }
                var locked = Darwin.stat()
                guard flock(held, LOCK_EX | LOCK_NB) == 0, fstat(held, &locked) == 0,
                      sameRevision(current, locked) else { throw FileFailure.duplicate }
                guard renameatx_np(parent, name, dest, recovery, UInt32(RENAME_EXCL)) == 0 else {
                    throw FileFailure.unavailable
                }
                defer {
                    if let fd = activeStages.removeValue(forKey: path) {
                        _ = fremovexattr(fd, Self.stageMarker, 0)
                        close(fd)
                    }
                }
                guard renameatx_np(dest, recovery, dest, leaf, UInt32(RENAME_SWAP)) == 0 else {
                    // If the destination disappeared, the uploaded copy remains recoverable as a sibling.
                    throw FileFailure.duplicate
                }
                var displaced = Darwin.stat()
                guard fstatat(dest, recovery, &displaced, AT_SYMLINK_NOFOLLOW) == 0,
                      sameRevision(locked, displaced) else { throw FileFailure.duplicate }
                result = unlinkat(dest, recovery, 0)
            } else {
                result = renameatx_np(parent, name, dest, leaf, UInt32(RENAME_EXCL))
            }
        case .remove:
            var st = Darwin.stat()
            guard fstatat(parent, name, &st, AT_SYMLINK_NOFOLLOW) == 0 else { throw FileFailure.unavailable }
            result = unlinkat(parent, name, (st.st_mode & S_IFMT) == S_IFDIR ? AT_REMOVEDIR : 0)
        default: throw FileFailure.invalidRequest
        }
        guard result == 0 else { throw FileFailure.denied }
        if let fd = activeStages.removeValue(forKey: path) {
            _ = fremovexattr(fd, Self.stageMarker, 0)
            close(fd)
        }
        return Data()
    }
}
