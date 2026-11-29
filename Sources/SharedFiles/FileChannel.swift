import CryptoKit
import Foundation
import Network
import Security
import Wire

public struct FileTicket: Codable, Sendable {
    public let service: String, secret: Data
    public let writable: Bool
    public init(writable: Bool) {
        service = "DS-" + UUID().uuidString
        secret = SymmetricKey(size: .bits256).withUnsafeBytes { Data($0) }
        self.writable = writable
    }
    public var valid: Bool { secret.count == 32 && service.hasPrefix("DS-") && service.utf8.count < 64 }
    public var offer: Message {
        .filesHandshake(version: 1, challenge: Data(service.utf8), proof: Data([writable ? 1 : 0]) + secret)
    }
    public init?(offer: Message) {
        guard case .filesHandshake(1, let challenge, let proof) = offer, proof.count == 33,
            proof.first == 0 || proof.first == 1,
            let name = String(data: challenge, encoding: .utf8)
        else { return nil }
        service = name
        secret = Data(proof.dropFirst())
        writable = proof.first == 1
        if !valid { return nil }
    }
    func parameters() -> NWParameters {
        SessionTLS.parameters(identity: service, secret: secret)
    }
}
private let maxRecord = 4 * 1024 * 1024
let maxFileListingBytes = maxRecord - 128
private func send(_ data: Data, on connection: NWConnection) async throws {
    guard data.count > 0, data.count <= maxRecord else { throw FileFailure.invalidRequest }
    let header = withUnsafeBytes(of: UInt32(data.count).bigEndian) { Data($0) }
    try await withCheckedThrowingContinuation { (c: CheckedContinuation<Void, Error>) in
        connection.send(
            content: header + data,
            completion: .contentProcessed { error in
                if let error { c.resume(throwing: error) } else { c.resume() }
            })
    }
}
private func exact(_ size: Int, on connection: NWConnection) async throws -> Data {
    try await withCheckedThrowingContinuation { c in
        connection.receive(minimumIncompleteLength: size, maximumLength: size) { data, _, _, error in
            if let error {
                c.resume(throwing: error)
            } else if let data, data.count == size {
                c.resume(returning: data)
            } else {
                c.resume(throwing: FileFailure.network)
            }
        }
    }
}
private func read(on connection: NWConnection) async throws -> MessageEnvelope {
    let head = try await exact(4, on: connection)
    let size = head.withUnsafeBytes { Int(UInt32(bigEndian: $0.loadUnaligned(as: UInt32.self))) }
    guard (1...maxRecord).contains(size) else { throw FileFailure.invalidRequest }
    return try await MessageEnvelope(decoding: exact(size, on: connection))
}
public final class FileServer: @unchecked Sendable {
    public let ticket: FileTicket
    private let listener: NWListener
    private let queue = DispatchQueue(label: "net.dualscreen.files")
    private var clients: [ObjectIdentifier: NWConnection] = [:]
    private var stopped = false
    public init(root: URL, writable: Bool, failure: @escaping (Error) -> Void = { NSLog("DualScreen file listener: %@", $0.localizedDescription) }, ready: @escaping (FileTicket) -> Void) throws {
        let access = try FileRoot(url: root, writable: writable)
        ticket = FileTicket(writable: writable)
        listener = try NWListener(using: ticket.parameters())
        listener.service = .init(name: ticket.service, type: "_dualscreen-f._tcp")
        listener.stateUpdateHandler = { [ticket] state in
            if case .ready = state { ready(ticket) }
            if case .failed(let error) = state { failure(error) }
        }
        listener.newConnectionHandler = { [weak self] conn in
            guard let self, !self.stopped, self.clients.count < 8 else {
                conn.cancel()
                return
            }
            let key = ObjectIdentifier(conn)
            self.clients[key] = conn
            conn.start(queue: self.queue)
            Task {
                var staging = Set<String>()
                defer {
                    conn.cancel()
                    for path in staging {
                        _ = try? access.perform(
                            .filesRequest(
                                request: 0, operation: FileOperation.remove.rawValue, path: path, destination: "",
                                offset: 0, length: 0, content: Data()))
                    }
                    self.queue.async { self.clients.removeValue(forKey: key) }
                }
                do {
                    while !Task.isCancelled {
                        let idle = DispatchWorkItem { conn.cancel() }
                        self.queue.asyncAfter(deadline: .now() + 20, execute: idle)
                        let req: MessageEnvelope
                        do { req = try await read(on: conn) } catch {
                            idle.cancel()
                            throw error
                        }
                        idle.cancel()
                        guard case .filesRequest(let id, let raw, let path, let destination, _, _, _) = req.message,
                            let op = FileOperation(rawValue: raw)
                        else { return }
                        let result: Message
                        do {
                            func reserved(_ path: String) -> Bool {
                                path.split(separator: "/").contains { $0.hasPrefix(".dualscreen-incoming-") }
                            }
                            guard !reserved(destination) else { throw FileFailure.denied }
                            let temp = reserved(path)
                            if temp {
                                guard path.split(separator: "/").last?.hasPrefix(".dualscreen-incoming-") == true,
                                    op == .create ? staging.count < 4 : staging.contains(path)
                                else { throw FileFailure.denied }
                            }
                            let value = try access.perform(req.message)
                            if temp && op == .create { staging.insert(path) }
                            if temp && [.remove, .replace, .rename].contains(op) { staging.remove(path) }
                            result = .filesReply(request: id, status: 0, content: value)
                        } catch FileFailure.duplicate {
                            result = .filesReply(request: id, status: 1, content: Data("conflict".utf8))
                        } catch { result = .filesReply(request: id, status: 1, content: Data()) }
                        let writeTimeout = DispatchWorkItem { conn.cancel() }
                        self.queue.asyncAfter(deadline: .now() + 20, execute: writeTimeout)
                        defer { writeTimeout.cancel() }
                        try await send(MessageEnvelope(sequence: id, timestamp: 0, message: result).encoded(), on: conn)
                    }
                } catch {}
            }
        }
        listener.start(queue: queue)
    }
    public func stop() {
        queue.sync {
            stopped = true
            listener.cancel()
            for client in clients.values { client.cancel() }
            clients.removeAll()
        }
    }
}

private final class FileConversation {
    let conn: NWConnection
    init(_ ticket: FileTicket) throws {
        guard ticket.valid else { throw FileFailure.invalidRequest }
        conn = NWConnection(
            to: .service(name: ticket.service, type: "_dualscreen-f._tcp", domain: "local.", interface: nil),
            using: ticket.parameters())
        conn.start(queue: .global(qos: .utility))
    }
    deinit { conn.cancel() }
    func request(
        _ op: FileOperation, path: String = "", destination: String = "", offset: UInt64 = 0, length: Int = 0,
        content: Data = Data()
    ) async throws -> Data {
        guard length >= 0, length <= FileRoot.maxChunk else { throw FileFailure.invalidRequest }
        let conn = conn
        let timeout = DispatchWorkItem { conn.cancel() }
        DispatchQueue.global().asyncAfter(deadline: .now() + 15, execute: timeout)
        defer { timeout.cancel() }
        return try await withTaskCancellationHandler {
            let id = UInt64.random(in: 0...UInt64.max)
            let body = Message.filesRequest(
                request: id, operation: op.rawValue, path: path, destination: destination, offset: offset,
                length: UInt64(length), content: content)
            try await send(MessageEnvelope(sequence: id, timestamp: 0, message: body).encoded(), on: conn)
            let reply: MessageEnvelope
            do { reply = try await read(on: conn) } catch {
                conn.cancel()
                throw error
            }
            guard case .filesReply(let request, let status, let data) = reply.message, request == id, status <= 1 else {
                conn.cancel()
                throw FileFailure.network
            }
            guard status == 0 else { throw data == Data("conflict".utf8) ? FileFailure.duplicate : FileFailure.denied }
            return data
        } onCancel: {
            conn.cancel()
        }
    }
}

public struct FileClient {
    public let ticket: FileTicket
    public init(_ ticket: FileTicket) { self.ticket = ticket }
    public func request(
        _ op: FileOperation, path: String = "", destination: String = "", offset: UInt64 = 0, length: Int = 0,
        content: Data = Data()
    ) async throws -> Data {
        let rpc = try FileConversation(ticket)
        return try await rpc.request(
            op, path: path, destination: destination, offset: offset, length: length, content: content)
    }
    public func upload(_ local: URL?, to path: String, replacing existing: SharedItem? = nil) async throws -> SharedItem
    {
        guard ticket.writable else { throw FileFailure.denied }
        let components = try FileRoot.components(path)
        guard !components.isEmpty else { throw FileFailure.invalidPath }
        let temp = (Array(components.dropLast()) + [".dualscreen-incoming-" + UUID().uuidString]).joined(separator: "/")
        let rpc = try FileConversation(ticket)
        _ = try await rpc.request(.create, path: temp)
        do {
            var offset: UInt64 = 0
            if let local {
                let file = try FileHandle(forReadingFrom: local)
                defer { try? file.close() }
                while let data = try file.read(upToCount: FileRoot.maxChunk), !data.isEmpty {
                    try Task.checkCancellation()
                    _ = try await rpc.request(.write, path: temp, offset: offset, content: data)
                    offset += UInt64(data.count)
                }
            }
            if let existing {
                _ = try await rpc.request(
                    .replace, path: temp, destination: path, content: JSONEncoder().encode(existing))
            } else {
                _ = try await rpc.request(.rename, path: temp, destination: path)
            }
            return try await JSONDecoder().decode(SharedItem.self, from: rpc.request(.info, path: path))
        } catch {
            _ = try? await rpc.request(.remove, path: temp)
            throw error
        }
    }
    public func list(_ path: String) async throws -> [SharedItem] {
        let values = try await JSONDecoder().decode([SharedItem].self, from: request(.list, path: path))
        guard values.count <= 8192 else { throw FileFailure.invalidRequest }
        for item in values {
            guard try FileRoot.components(item.name).count == 1 else { throw FileFailure.invalidPath }
            try item.validate(expectedPath: path.isEmpty ? item.name : path + "/" + item.name)
        }
        return values
    }
    public func info(_ path: String) async throws -> SharedItem {
        let item = try await JSONDecoder().decode(SharedItem.self, from: request(.info, path: path))
        try item.validate(expectedPath: path)
        return item
    }
    public func fetch(_ path: String, to url: URL) async throws {
        let rpc = try FileConversation(ticket)
        let info = try await JSONDecoder().decode(SharedItem.self, from: rpc.request(.info, path: path))
        try info.validate(expectedPath: path)
        guard !info.directory, info.size >= 0 else { throw FileFailure.invalidRequest }
        let temp = url.deletingLastPathComponent().appendingPathComponent(".dualscreen-" + UUID().uuidString)
        guard
            FileManager.default.createFile(atPath: temp.path, contents: Data(), attributes: [.posixPermissions: 0o600])
        else { throw FileFailure.unavailable }
        defer { try? FileManager.default.removeItem(at: temp) }
        let file = try FileHandle(forWritingTo: temp)
        defer { try? file.close() }
        var offset: UInt64 = 0
        while offset < UInt64(info.size) {
            try Task.checkCancellation()
            let count = Int(min(UInt64(info.size) - offset, UInt64(FileRoot.maxChunk)))
            let data = try await rpc.request(.read, path: path, offset: offset, length: count)
            guard data.count == count else { throw FileFailure.unavailable }
            try file.write(contentsOf: data)
            offset += UInt64(count)
        }
        let after = try await JSONDecoder().decode(SharedItem.self, from: rpc.request(.info, path: path))
        guard after.stableID == info.stableID, after.modified == info.modified, after.size == info.size else {
            throw FileFailure.unavailable
        }
        try file.synchronize()
        try FileManager.default.moveItem(at: temp, to: url)
    }
}
