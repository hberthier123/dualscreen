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
// DUALSCREEN_CHECK_POINTER=1: instead of the round trips, the server's link reads a pointer on its own timer
// (PeerLink.trackPointer) that moves for 2 s, rests for 2 s and moves for 2 s; both ends print what they counted.
let pointerCheck = ProcessInfo.processInfo.environment["DUALSCREEN_CHECK_POINTER"] == "1"
final class FakePointer: @unchecked Sendable {
    var started = 0.0, lastSend = 0.0, x = 0.0
    func sample() -> PointerSample? {
        let now = ProcessInfo.processInfo.systemUptime
        if started == 0 { started = now }
        let phase = Int((now - started) / 2)
        if phase == 1 {
            guard now - lastSend >= 0.25 else { return nil }
            lastSend = now
            return (x, 0.5, true, false)
        }
        x = (x + 0.001).truncatingRemainder(dividingBy: 1)
        lastSend = now
        return (x, 0.5, true, true)
    }
}
let fakePointer = FakePointer()
var pointerTimes = [Double]()
func pointerReport(_ times: [Double]) -> String {
    guard let first = times.first else { return "no pointer received" }
    return (0..<3).map { phase -> String in
        let inPhase = times.filter { Int(($0 - first) / 2) == phase }
        let gaps = zip(inPhase.dropFirst(), inPhase).map { ($0 - $1) * 1000 }.sorted()
        func q(_ p: Double) -> Double { gaps.isEmpty ? .nan : gaps[min(gaps.count - 1, Int(Double(gaps.count - 1) * p))] }
        return String(format: "%@ %d in 2 s, gap ms p50 %.2f p99 %.2f max %.2f",
            (phase == 1 ? "rest" : "moving") as NSString, inPhase.count, q(0.5), q(0.99), gaps.last ?? .nan)
    }.joined(separator: " | ")
}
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
            if pointerCheck {
                guard server else { return }
                peer?.trackPointer { fakePointer.sample() }
                _ = peer?.takeCounts()
                var lines = [String]()
                func processSeconds() -> Double {
                    var info = rusage()
                    getrusage(RUSAGE_SELF, &info)
                    return Double(info.ru_utime.tv_sec + info.ru_stime.tv_sec) + Double(info.ru_utime.tv_usec + info.ru_stime.tv_usec) / 1e6
                }
                var cpu = processSeconds()
                for phase in 0..<3 {
                    DispatchQueue.main.asyncAfter(deadline: .now() + 2 * Double(phase + 1)) {
                        let c = peer?.takeCounts() ?? (ticks: 0, pointers: 0)
                        let used = processSeconds() - cpu
                        cpu += used
                        lines.append(String(format: "%@ %d ticks and %d datagrams in 2 s, process %.2f%% of a core (%.0f us a tick)",
                            (phase == 1 ? "rest" : "moving") as NSString, c.ticks, c.pointers, used / 2 * 100, used / Double(max(1, c.ticks)) * 1e6))
                        if phase == 2 {
                            print("server: " + lines.joined(separator: " | "))
                            fflush(stdout)
                            peer?.trackPointer(nil)
                            peer?.send(.controlMessage(action: "pointer.done"))
                        }
                    }
                }
                return
            }
            if !server { ping() }
        case .message(let env) where pointerCheck:
            if case .cursorPosition = env.message { pointerTimes.append(ProcessInfo.processInfo.systemUptime) }
            if case .controlMessage("pointer.done") = env.message {
                print("client: " + pointerReport(pointerTimes))
                guard let first = pointerTimes.first, let last = pointerTimes.last, last - first >= 4 else { exit(4) }
                exit(0)
            }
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
