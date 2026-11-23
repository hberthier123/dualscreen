import Foundation
import SQLite3

/// The replicated provider keeps its metadata cache in a database per paired device.
public final class FileIndex {
    private var db: OpaquePointer?
    private let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
    public init(_ url: URL) throws {
        guard
            sqlite3_open_v2(url.path, &db, SQLITE_OPEN_CREATE | SQLITE_OPEN_READWRITE | SQLITE_OPEN_FULLMUTEX, nil)
                == SQLITE_OK,
            sqlite3_exec(
                db,
                "CREATE TABLE IF NOT EXISTS items(path TEXT PRIMARY KEY, value BLOB NOT NULL); CREATE TABLE IF NOT EXISTS snapshots(folder TEXT PRIMARY KEY, value BLOB NOT NULL)",
                nil, nil, nil) == SQLITE_OK
        else {
            if let db { sqlite3_close(db) }
            throw FileFailure.unavailable
        }
    }
    deinit { sqlite3_close(db) }
    public func store(_ item: SharedItem) throws {
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, "INSERT OR REPLACE INTO items VALUES(?,?)", -1, &stmt, nil) == SQLITE_OK else {
            throw FileFailure.unavailable
        }
        defer { sqlite3_finalize(stmt) }
        let data = try JSONEncoder().encode(item)
        sqlite3_bind_text(stmt, 1, item.stableID ?? item.path, -1, transient)
        _ = data.withUnsafeBytes { sqlite3_bind_blob(stmt, 2, $0.baseAddress, Int32(data.count), transient) }
        guard sqlite3_step(stmt) == SQLITE_DONE else { throw FileFailure.unavailable }
    }
    public func get(_ path: String) -> SharedItem? {
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, "SELECT value FROM items WHERE path=?", -1, &stmt, nil) == SQLITE_OK else {
            return nil
        }
        defer { sqlite3_finalize(stmt) }
        sqlite3_bind_text(stmt, 1, path, -1, transient)
        guard sqlite3_step(stmt) == SQLITE_ROW, let ptr = sqlite3_column_blob(stmt, 0) else { return nil }
        return try? JSONDecoder().decode(
            SharedItem.self, from: Data(bytes: ptr, count: Int(sqlite3_column_bytes(stmt, 0))))
    }
    public func saveSnapshot(_ values: [SharedItem], folder: String) throws {
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, "INSERT OR REPLACE INTO snapshots VALUES(?,?)", -1, &stmt, nil) == SQLITE_OK else {
            throw FileFailure.unavailable
        }
        defer { sqlite3_finalize(stmt) }
        let data = try JSONEncoder().encode(values)
        sqlite3_bind_text(stmt, 1, folder, -1, transient)
        _ = data.withUnsafeBytes { sqlite3_bind_blob(stmt, 2, $0.baseAddress, Int32(data.count), transient) }
        guard sqlite3_step(stmt) == SQLITE_DONE else { throw FileFailure.unavailable }
        for value in values { try store(value) }
    }
    public func removeSnapshot(_ folder: String) throws {
        var statement: OpaquePointer?
        guard sqlite3_prepare_v2(db, "DELETE FROM snapshots WHERE folder=?", -1, &statement, nil) == SQLITE_OK else {
            throw FileFailure.unavailable
        }
        defer { sqlite3_finalize(statement) }
        sqlite3_bind_text(statement, 1, folder, -1, transient)
        guard sqlite3_step(statement) == SQLITE_DONE else { throw FileFailure.unavailable }
    }
    public func snapshots() -> [String: [SharedItem]] {
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, "SELECT folder,value FROM snapshots", -1, &stmt, nil) == SQLITE_OK else {
            return [:]
        }
        defer { sqlite3_finalize(stmt) }
        var result = [String: [SharedItem]]()
        while sqlite3_step(stmt) == SQLITE_ROW, let folder = sqlite3_column_text(stmt, 0),
            let ptr = sqlite3_column_blob(stmt, 1)
        {
            let data = Data(bytes: ptr, count: Int(sqlite3_column_bytes(stmt, 1)))
            result[String(cString: folder)] = (try? JSONDecoder().decode([SharedItem].self, from: data)) ?? []
        }
        return result
    }

}

public enum ProviderBridge {
    public static var group: String? {
        guard let group = Bundle.main.object(forInfoDictionaryKey: "DualScreenAppGroup") as? String, !group.isEmpty
        else { return nil }
        return group
    }
    public static func directory(_ peer: String) -> URL? {
        guard peer.range(of: "^[a-f0-9]{64}$", options: .regularExpression) != nil, let group,
            let base = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: group)
        else { return nil }
        return base.appendingPathComponent("Files").appendingPathComponent(peer)
    }
    public static func publish(_ ticket: FileTicket?, peer: String) throws {
        guard let dir = directory(peer) else { throw FileFailure.unavailable }
        try FileManager.default.createDirectory(
            at: dir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        let url = dir.appendingPathComponent("session")
        if let ticket {
            try JSONEncoder().encode(ticket).write(to: url, options: .atomic)
            try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
        } else if FileManager.default.fileExists(atPath: url.path) {
            try FileManager.default.removeItem(at: url)
        }
    }
    public static func ticket(_ peer: String) throws -> FileTicket {
        guard let dir = directory(peer) else { throw FileFailure.unavailable }
        return try JSONDecoder().decode(FileTicket.self, from: Data(contentsOf: dir.appendingPathComponent("session")))
    }
}
