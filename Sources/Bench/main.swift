import Foundation
import Network
import Transport
import Wire

// Loopback-only two-process benchmark with ephemeral, out-of-band pinned identities.
let args = CommandLine.arguments
guard args.count == 4, ["server", "client"].contains(args[1]),
    let port = UInt16(args[2]).flatMap(NWEndpoint.Port.init(rawValue:))
else {
    fputs("usage: link-check server|client PORT DIRECTORY\n", stderr)
    exit(2)
}
let server = args[1] == "server"
let dir = URL(fileURLWithPath: args[3], isDirectory: true)
let role = server ? "server" : "client"
let other = server ? "client" : "server"
let identity = MachineIdentity()
try identity.publicKey.write(to: dir.appendingPathComponent(role + ".pub"), options: .atomic)
var peer: PeerLink?
var samples = [UInt64]()
var sentAt: UInt64 = 0
let payload = Data(repeating: 91, count: 1024)
func ping() {
    sentAt = DispatchTime.now().uptimeNanoseconds
    peer?.send(.fileContent(offset: UInt64(samples.count), content: payload))
}
func attach(_ connection: NWConnection?, relay: RelayAddress? = nil) {
    guard peer == nil else {
        connection?.cancel()
        return
    }
    let events: (LinkEvent) -> Void = { event in
        switch event {
        case .compare(_, let key):
            guard (try? Data(contentsOf: dir.appendingPathComponent(other + ".pub"))) == key else { exit(3) }
            peer?.confirm()
        case .connected:
            if !server { ping() }
        case .message(let env):
            guard case .fileContent(let offset, let content) = env.message, content == payload else { exit(4) }
            if server {
                peer?.send(env.message)
                return
            }
            guard offset == samples.count else { exit(5) }
            samples.append(DispatchTime.now().uptimeNanoseconds - sentAt)
            if samples.count < 1000 {
                ping()
                return
            }
            let sorted = samples.sorted()
            print(
                String(
                    format: "1000/1000 × 1 KiB authenticated KCP round trips. RTT ms p50 %.3f, p95 %.3f, worst %.3f",
                    Double(sorted[499]) / 1e6, Double(sorted[949]) / 1e6, Double(sorted[999]) / 1e6))
            exit(0)
        case .ended(let reason):
            fputs("link ended: \(reason)\n", stderr)
            exit(6)
        }
    }
    let role: Role = server ? .computer : .display
    if let relay {
        peer = PeerLink(relay: relay, role: role, identity: identity, event: events)
    } else if let connection {
        peer = PeerLink(connection: connection, role: role, identity: identity, event: events)
    }
    peer?.start()
}
let params = NWParameters.udp
params.requiredInterfaceType = .loopback
let discovery = Discovery()
var releaseSlot: (() -> Void)?
if let text = ProcessInfo.processInfo.environment["DUALSCREEN_CHECK_RELAY"], let url = URL(string: text),
    url.host == "127.0.0.1"
{
    attach(nil, relay: try RelayAddress(url))
    if server { FileManager.default.createFile(atPath: dir.appendingPathComponent("ready").path, contents: Data()) }
} else if server {
    try discovery.advertise(
        name: "DualScreen local check", identity: identity.publicKey, port: port.rawValue, loopbackOnly: true,
        ready: { _ in
            FileManager.default.createFile(atPath: dir.appendingPathComponent("ready").path, contents: Data())
        },
        incoming: { connection, release in
            releaseSlot = release
            attach(connection)
        }, failure: { _ in exit(7) })
} else {
    attach(NWConnection(host: "127.0.0.1", port: port, using: params))
}
DispatchQueue.main.asyncAfter(deadline: .now() + 30) { exit(8) }
dispatchMain()
