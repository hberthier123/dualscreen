import CryptoKit
import Foundation
import Network
import Wire

public struct NearbyComputer: Hashable, Identifiable {
    public let endpoint: NWEndpoint
    public let name: String
    public let wiredInterface: NWInterface?
    /// The computer's public signing key from its Bonjour TXT record, when it publishes one.
    public var identity: Data? = nil
    public func parameters(preferWired: Bool) -> NWParameters {
        let params = NWParameters.udp
        if preferWired, let wiredInterface { params.requiredInterface = wiredInterface }
        return params
    }
    public var id: NWEndpoint { endpoint }
}

public final class Discovery {
    private let queue = DispatchQueue(label: "net.dualscreen.discovery")
    private var browser: NWBrowser?
    private var listener: NWListener?
    public init() {}

    public func browse(results: @escaping ([NearbyComputer]) -> Void, failure: @escaping (String) -> Void) {
        browser?.cancel()
        let browser = NWBrowser(for: .bonjourWithTXTRecord(type: PeerLink.service, domain: "local."), using: .udp)
        self.browser = browser
        browser.browseResultsChangedHandler = { values, _ in
            results(
                values.compactMap { result in
                    guard case .service(let name, _, _, _) = result.endpoint else { return nil }
                    // Thunderbolt Bridge first: a USB-C (USB 3) cable between two Macs also shows up as a wired
                    // interface (anpi/enX), at a fraction of the bandwidth.
                    let wired = result.interfaces.first { $0.name.hasPrefix("bridge") }
                        ?? result.interfaces.first { $0.type == .wiredEthernet }
                    var computer = NearbyComputer(endpoint: result.endpoint, name: name, wiredInterface: wired)
                    if case .bonjour(let txt) = result.metadata, let id = txt["id"] {
                        computer.identity = Data(base64Encoded: id)
                    }
                    return computer
                }.sorted { $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending })
        }
        browser.stateUpdateHandler = { state in
            if case .failed(let error) = state { failure(error.localizedDescription) }
        }
        browser.start(queue: queue)
    }

    public func advertise(
        name: String, identity: Data, port: UInt16 = 0, loopbackOnly: Bool = false, ready: @escaping (UInt16) -> Void,
        incoming: @escaping (NWConnection, @escaping () -> Void) -> Void, failure: @escaping (String) -> Void
    ) throws {
        listener?.cancel()
        let params = NWParameters.udp
        if loopbackOnly { params.requiredInterfaceType = .loopback }
        let listener = try NWListener(using: params, on: NWEndpoint.Port(rawValue: port) ?? .any)
        self.listener = listener
        let record = NWTXTRecord(["v": "1", "id": identity.base64EncodedString(), "role": "computer"])
        if !loopbackOnly {
            listener.service = NWListener.Service(name: name, type: PeerLink.service, txtRecord: record)
        }
        let gate = AdmissionGate()
        let queue = self.queue
        var pending = 0
        listener.newConnectionHandler = { [weak listener] connection in
            guard pending < 24 else {
                connection.cancel()
                return
            }
            pending += 1
            let token = SymmetricKey(size: .bits256).withUnsafeBytes { Data($0) }
            var finished = false
            var replies = 0
            func finish(_ accepted: Bool) {
                guard !finished else { return }
                finished = true
                pending -= 1
                connection.stateUpdateHandler = nil
                if accepted, listener?.state == .ready, let release = gate.acquire() {
                    incoming(connection, release)
                } else {
                    connection.cancel()
                }
            }
            func read() {
                connection.receiveMessage { data, _, _, error in
                    guard !finished else { return }
                    guard error == nil, let data, data.count <= 128 else {
                        finish(false)
                        return
                    }
                    if data == Data([6]) + token {
                        finish(true)
                        return
                    }
                    guard replies < 4, data.first == 4,
                        case .joinNonce(let challenge)? = (try? MessageEnvelope(decoding: Data(data.dropFirst())))?
                            .message, challenge.count == 32
                    else {
                        finish(false)
                        return
                    }
                    replies += 1
                    // A single reply is smaller than the initiating datagram.
                    connection.send(content: Data([5]) + token, completion: .idempotent)
                    read()
                }
            }
            connection.stateUpdateHandler = { state in
                switch state {
                case .ready: read()
                case .cancelled, .failed: finish(false)
                default: break
                }
            }
            connection.start(queue: queue)
            queue.asyncAfter(deadline: .now() + 2) { finish(false) }
        }
        listener.stateUpdateHandler = { [weak listener] state in
            if case .ready = state, let port = listener?.port { ready(port.rawValue) }
            if case .failed(let error) = state { failure(error.localizedDescription) }
        }
        listener.start(queue: queue)
    }

    public func stop() {
        browser?.cancel()
        listener?.cancel()
        browser = nil
        listener = nil
    }
    deinit { stop() }
}
