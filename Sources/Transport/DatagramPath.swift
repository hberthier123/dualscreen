import Foundation
import Network

protocol DatagramPath: AnyObject {
    var wired: Bool { get }
    func start(
        on: DispatchQueue, ready: @escaping () -> Void, packet: @escaping (Data) -> Void,
        ended: @escaping (String) -> Void)
    func send(_ data: Data)
    func cancel()
}

final class UDPPath: DatagramPath {
    let connection: NWConnection
    init(_ connection: NWConnection) { self.connection = connection }
    var wired: Bool { connection.currentPath?.usesInterfaceType(.wiredEthernet) == true }
    func start(
        on queue: DispatchQueue, ready: @escaping () -> Void, packet: @escaping (Data) -> Void,
        ended: @escaping (String) -> Void
    ) {
        func read() {
            connection.receiveMessage { [weak self] data, _, _, error in
                queue.async {
                    guard let self else { return }
                    if let error {
                        ended(error.localizedDescription)
                        return
                    }
                    if let data, !data.isEmpty, data.count <= 1500 { packet(data) }
                    if self.connection.state == .ready { read() }
                }
            }
        }
        var receiving = false
        func begin() {
            guard !receiving else { return }
            receiving = true
            read()
            ready()
        }
        connection.stateUpdateHandler = { state in
            queue.async {
                switch state {
                case .ready: begin()
                case .failed(let e): ended(e.localizedDescription)
                case .cancelled: ended("closed")
                default: break
                }
            }
        }
        if connection.state == .setup {
            connection.start(queue: queue)
        } else if connection.state == .ready {
            begin()
        } else {
            ended("closed")
        }

    }
    func send(_ data: Data) { connection.send(content: data, completion: .idempotent) }
    func cancel() {
        connection.stateUpdateHandler = nil
        connection.cancel()
    }
}

public struct RelayAddress {
    public let url: URL
    public init(_ url: URL) throws {
        let local = ["localhost", "127.0.0.1", "::1", "[::1]"].contains(url.host ?? "")
        guard url.scheme == "wss" || (url.scheme == "ws" && local), url.host?.isEmpty == false,
            url.user == nil, url.password == nil, url.query == nil, url.fragment == nil,
            url.path.range(of: "^/room/[A-Fa-f0-9]{64}$", options: .regularExpression) != nil
        else { throw LinkError.invalidGreeting }
        guard var normalized = URLComponents(url: url, resolvingAgainstBaseURL: false) else {
            throw LinkError.invalidGreeting
        }
        normalized.path = url.path.lowercased()
        guard let address = normalized.url else { throw LinkError.invalidGreeting }
        self.url = address
    }
    public static func create(base: URL) throws -> RelayAddress {
        let room = (0..<32).map { _ in String(format: "%02x", UInt8.random(in: 0...255)) }.joined()
        return try .init(base.appendingPathComponent("room").appendingPathComponent(room))
    }
}

final class RelayPath: DatagramPath {
    let url: URL
    let wired = false
    private var socket: URLSessionWebSocketTask?, session: URLSession?
    private var pendingBytes = 0
    private var ownerQueue: DispatchQueue?
    init(_ address: RelayAddress) { url = address.url }
    func start(
        on queue: DispatchQueue, ready: @escaping () -> Void, packet: @escaping (Data) -> Void,
        ended: @escaping (String) -> Void
    ) {
        ownerQueue = queue
        let config = URLSessionConfiguration.ephemeral
        config.urlCache = nil
        config.httpCookieStorage = nil
        config.timeoutIntervalForResource = 24 * 3600
        let session = URLSession(configuration: config)
        self.session = session
        let socket = session.webSocketTask(with: url)
        self.socket = socket
        socket.maximumMessageSize = 1500
        var admitted = false
        func read() {
            socket.receive { result in
                queue.async { [weak self] in
                    guard self?.socket === socket else { return }
                    switch result {
                    case .failure(let e):
                        ended(e.localizedDescription)
                        return
                    case .success(.string("ready")) where !admitted:
                        admitted = true
                        ready()
                    case .success(.data(let data)) where admitted && !data.isEmpty && data.count <= 1500: packet(data)
                    default:
                        ended("relay protocol error")
                        return
                    }
                    read()
                }
            }
        }
        socket.resume()
        read()
    }
    func send(_ data: Data) {
        guard let socket, let ownerQueue, pendingBytes + data.count <= 256 * 1024 else { return }
        let size = data.count
        pendingBytes += size
        socket.send(.data(data)) { [weak self] _ in ownerQueue.async { [weak self] in self?.pendingBytes -= size } }
    }
    func cancel() {
        socket?.cancel(with: .goingAway, reason: nil)
        socket = nil
        session?.invalidateAndCancel()
        session = nil
    }
}
