import CryptoKit
import FileProvider
import Foundation
import SharedFiles
import UniformTypeIdentifiers

extension NSFileProviderItemVersion {
    fileprivate func matches(_ other: NSFileProviderItemVersion?) -> Bool {
        contentVersion == other?.contentVersion && metadataVersion == other?.metadataVersion
    }
}
private final class Item: NSObject, NSFileProviderItem {
    let value: SharedItem, writable: Bool
    init(_ value: SharedItem, _ writable: Bool) {
        self.value = value
        self.writable = writable
    }
    var itemIdentifier: NSFileProviderItemIdentifier {
        value.path.isEmpty ? .rootContainer : .init(value.stableID ?? value.path)
    }
    var parentItemIdentifier: NSFileProviderItemIdentifier {
        value.parentID.map(NSFileProviderItemIdentifier.init(rawValue:)) ?? .rootContainer
    }
    var filename: String { value.path.isEmpty ? "DualScreen" : value.name }
    var contentType: UTType {
        value.directory ? .folder : UTType(filenameExtension: (value.name as NSString).pathExtension) ?? .data
    }
    var documentSize: NSNumber? { NSNumber(value: value.size) }
    var contentModificationDate: Date? { Date(timeIntervalSince1970: value.modified) }
    var capabilities: NSFileProviderItemCapabilities {
        var c: NSFileProviderItemCapabilities = [.allowsReading]
        if value.directory {
            c.insert(.allowsContentEnumerating)
            if writable { c.insert(.allowsAddingSubItems) }
        }
        if writable && !value.path.isEmpty {
            c.formUnion([.allowsWriting, .allowsRenaming, .allowsReparenting, .allowsDeleting])
        }
        return c
    }
    var itemVersion: NSFileProviderItemVersion {
        let content = Data("\(value.modified)/\(value.size)".utf8)
        return .init(contentVersion: content, metadataVersion: Data((value.path + "|").utf8) + content)
    }
}

private final class Enumerator: NSObject, NSFileProviderEnumerator {
    let peer: String, folder: String, index: FileIndex
    private let working: Bool
    private var task: Task<Void, Never>?
    init(peer: String, folder: String, index: FileIndex, working: Bool) {
        self.peer = peer
        self.folder = folder
        self.index = index
        self.working = working
    }
    func invalidate() { task?.cancel() }
    private func cached() -> [SharedItem] {
        let snapshots = index.snapshots()
        if !working { return snapshots[folder] ?? [] }
        var records = [String: SharedItem]()
        for values in snapshots.values { for v in values { records[v.stableID ?? v.path] = v } }
        return records.values.sorted { $0.path < $1.path }
    }
    private func anchor(_ values: [SharedItem]) -> NSFileProviderSyncAnchor {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        return .init(Data(SHA256.hash(data: (try? encoder.encode(values.sorted { $0.path < $1.path })) ?? Data())))
    }
    private func refresh() async throws -> ([SharedItem], Bool) {
        let client = try FileClient(ProviderBridge.ticket(peer))
        if !working {
            try await index.saveSnapshot(client.list(folder), folder: folder)
        } else {
            let known = index.snapshots()
            let watched = Set(
                known.values.flatMap { $0 }.filter { $0.directory && known[$0.path] != nil }.compactMap(\.stableID))
            var pending = [""]
            var visited = Set<String>()
            while let path = pending.popLast() {
                try Task.checkCancellation()
                guard visited.insert(path).inserted else { continue }
                let children = try await client.list(path)
                try index.saveSnapshot(children, folder: path)
                for child in children
                where child.directory && (known[child.path] != nil || child.stableID.map(watched.contains) == true) {
                    pending.append(child.path)
                }
            }
            for obsolete in Set(known.keys).subtracting(visited) { try index.removeSnapshot(obsolete) }
        }
        return (cached(), client.ticket.writable)
    }
    func enumerateItems(for observer: NSFileProviderEnumerationObserver, startingAt page: NSFileProviderPage) {
        task = Task {
            do {
                let (values, w) = try await refresh()
                observer.didEnumerate(values.map { Item($0, w) })
                observer.finishEnumerating(upTo: nil)
            } catch { observer.finishEnumeratingWithError(NSFileProviderError(.serverUnreachable)) }
        }
    }
    func enumerateChanges(for observer: NSFileProviderChangeObserver, from syncAnchor: NSFileProviderSyncAnchor) {
        task = Task {
            let old = cached()
            guard anchor(old) == syncAnchor else {
                observer.finishEnumeratingWithError(NSFileProviderError(.syncAnchorExpired))
                return
            }
            do {
                let (fresh, w) = try await refresh()
                let newItems = fresh.map { Item($0, w) }
                let seen = Set(newItems.map(\.itemIdentifier))
                let prior = Dictionary(
                    old.map {
                        let i = Item($0, w)
                        return (i.itemIdentifier, i.itemVersion)
                    }, uniquingKeysWith: { a, _ in a })
                observer.didDeleteItems(withIdentifiers: prior.keys.filter { !seen.contains($0) })
                observer.didUpdate(newItems.filter { !$0.itemVersion.matches(prior[$0.itemIdentifier]) })
                observer.finishEnumeratingChanges(upTo: anchor(fresh), moreComing: false)
            } catch { observer.finishEnumeratingWithError(NSFileProviderError(.serverUnreachable)) }
        }
    }
    func currentSyncAnchor(completionHandler: @escaping (NSFileProviderSyncAnchor?) -> Void) {
        completionHandler(anchor(cached()))
    }
}

final class DualScreenFiles: NSObject, NSFileProviderReplicatedExtension {
    let peer: String
    required init(domain: NSFileProviderDomain) {
        peer = domain.identifier.rawValue
        super.init()
    }
    func invalidate() {}
    private func client() throws -> FileClient { FileClient(try ProviderBridge.ticket(peer)) }
    private func index() throws -> FileIndex {
        guard let dir = ProviderBridge.directory(peer) else { throw NSFileProviderError(.serverUnreachable) }
        return try FileIndex(dir.appendingPathComponent("index.sqlite"))
    }
    private func path(_ id: NSFileProviderItemIdentifier) throws -> String {
        if id == .rootContainer { return "" }
        let database = try index()
        var cursor: String? = id.rawValue
        var parts = [String]()
        var seen = Set<String>()
        while let key = cursor {
            guard parts.count < 128, seen.insert(key).inserted, let item = database.get(key),
                try FileRoot.components(item.name).count == 1
            else { throw NSFileProviderError(.noSuchItem) }
            parts.append(item.name)
            cursor = item.parentID
        }
        return parts.reversed().joined(separator: "/")
    }
    private func child(_ name: String, parent: NSFileProviderItemIdentifier) throws -> String {
        guard try FileRoot.components(name).count == 1 else { throw FileFailure.invalidPath }
        let base = try path(parent)
        return base.isEmpty ? name : base + "/" + name
    }
    private func info(_ path: String, client: FileClient, matching id: NSFileProviderItemIdentifier? = nil) async throws
        -> Item
    {
        if path.isEmpty {
            return Item(
                .init(path: "", name: "DualScreen", directory: true, size: 0, modified: 0), client.ticket.writable)
        }
        let value = try await client.info(path)
        let item = Item(value, client.ticket.writable)
        if let id, item.itemIdentifier != id { throw NSFileProviderError(.noSuchItem) }
        try index().store(value)
        return item
    }
    private func run<T>(_ work: @escaping () async throws -> T, _ done: @escaping (Result<T, Error>) -> Void)
        -> Progress
    {
        let p = Progress(totalUnitCount: 1)
        let t = Task {
            do {
                let value = try await work()
                p.completedUnitCount = 1
                done(.success(value))
            } catch { done(.failure(error)) }
        }
        p.cancellationHandler = { t.cancel() }
        return p
    }
    func enumerator(for containerItemIdentifier: NSFileProviderItemIdentifier, request: NSFileProviderRequest) throws
        -> NSFileProviderEnumerator
    {
        let working = containerItemIdentifier == .workingSet
        return try Enumerator(
            peer: peer, folder: working ? "" : path(containerItemIdentifier), index: index(), working: working)
    }
    func item(
        for id: NSFileProviderItemIdentifier, request: NSFileProviderRequest,
        completionHandler: @escaping (NSFileProviderItem?, Error?) -> Void
    ) -> Progress {
        run({ try await self.info(self.path(id), client: self.client(), matching: id) }) {
            switch $0 {
            case .success(let i): completionHandler(i, nil)
            case .failure(let e): completionHandler(nil, e)
            }
        }
    }
    func fetchContents(
        for id: NSFileProviderItemIdentifier, version: NSFileProviderItemVersion?, request: NSFileProviderRequest,
        completionHandler: @escaping (URL?, NSFileProviderItem?, Error?) -> Void
    ) -> Progress {
        run({
            let client = try self.client()
            let path = try self.path(id)
            let item = try await self.info(path, client: client, matching: id)
            if let version, !version.matches(item.itemVersion) { throw NSFileProviderError(.versionNoLongerAvailable) }
            let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            do {
                try await client.fetch(path, to: url)
                guard try await self.info(path, client: client, matching: id).itemVersion.matches(item.itemVersion)
                else {
                    throw NSFileProviderError(.versionNoLongerAvailable)
                }
                return (url, item)
            } catch {
                try? FileManager.default.removeItem(at: url)
                throw error
            }
        }) {
            switch $0 {
            case .success(let pair): completionHandler(pair.0, pair.1, nil)
            case .failure(let e): completionHandler(nil, nil, e)
            }
        }
    }
    func createItem(
        basedOn template: NSFileProviderItem, fields: NSFileProviderItemFields, contents url: URL?,
        options: NSFileProviderCreateItemOptions, request: NSFileProviderRequest,
        completionHandler: @escaping (NSFileProviderItem?, NSFileProviderItemFields, Bool, Error?) -> Void
    ) -> Progress {
        run({
            let c = try self.client()
            let path = try self.child(template.filename, parent: template.parentItemIdentifier)
            if template.contentType?.conforms(to: .directory) == true {
                _ = try await c.request(.mkdir, path: path)
            } else {
                _ = try await c.upload(url, to: path)
            }
            return try await self.info(path, client: c)
        }) {
            switch $0 {
            case .success(let item): completionHandler(item, [], false, nil)
            case .failure(let e): completionHandler(nil, fields, false, e)
            }
        }
    }
    func modifyItem(
        _ item: NSFileProviderItem, baseVersion version: NSFileProviderItemVersion,
        changedFields: NSFileProviderItemFields, contents url: URL?, options: NSFileProviderModifyItemOptions,
        request: NSFileProviderRequest,
        completionHandler: @escaping (NSFileProviderItem?, NSFileProviderItemFields, Bool, Error?) -> Void
    ) -> Progress {
        run({
            let c = try self.client()
            let old = try self.path(item.itemIdentifier)
            let new = try self.child(item.filename, parent: item.parentItemIdentifier)
            var remote: Item
            if let previous = try? await self.info(old, client: c, matching: item.itemIdentifier) {
                remote = previous
            } else {
                guard old != new else { throw NSFileProviderError(.noSuchItem) }
                remote = try await self.info(new, client: c, matching: item.itemIdentifier)
            }
            guard remote.itemVersion.contentVersion == version.contentVersion else {
                throw NSFileProviderError(.versionNoLongerAvailable)
            }
            if remote.value.path != new {
                _ = try await c.request(.rename, path: old, destination: new)
                remote = try await self.info(new, client: c, matching: item.itemIdentifier)
            }
            if changedFields.contains(.contents) {
                guard let url else { return (remote, NSFileProviderItemFields.contents) }
                do { _ = try await c.upload(url, to: new, replacing: remote.value) } catch {
                    if case FileFailure.duplicate = error { throw NSFileProviderError(.versionNoLongerAvailable) }
                    if old != new { return (remote, NSFileProviderItemFields.contents) }
                    throw error
                }
            }
            return (try await self.info(new, client: c, matching: item.itemIdentifier), NSFileProviderItemFields())
        }) {
            switch $0 {
            case .success(let result): completionHandler(result.0, result.1, false, nil)
            case .failure(let e): completionHandler(nil, changedFields, false, e)
            }
        }
    }
    func deleteItem(
        identifier id: NSFileProviderItemIdentifier, baseVersion: NSFileProviderItemVersion,
        options: NSFileProviderDeleteItemOptions, request: NSFileProviderRequest,
        completionHandler: @escaping (Error?) -> Void
    ) -> Progress {
        run({
            let c = try self.client()
            let path = try self.path(id)
            guard try await self.info(path, client: c, matching: id).itemVersion.matches(baseVersion) else {
                throw NSFileProviderError(.versionNoLongerAvailable)
            }
            _ = try await c.request(.remove, path: path)
        }) {
            switch $0 {
            case .success: completionHandler(nil)
            case .failure(let e): completionHandler(e)
            }
        }
    }
}
