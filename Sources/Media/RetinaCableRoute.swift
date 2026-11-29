#if os(macOS)
import Darwin
import Foundation
import IOKit
import Network

/// Endpoints of the already paired control connection. Clear video is only eligible on a
/// single active Thunderbolt IP port with link-local addresses, or an explicit local benchmark.
public struct RetinaCableRoute {
    let local: NWEndpoint.Host
    let peer: NWEndpoint.Host
    let index: UInt32

    public static let loopback = RetinaCableRoute(local: "127.0.0.1", peer: "127.0.0.1", index: if_nametoindex("lo0"))

    public static func verified(local: NWEndpoint.Host?, peer: NWEndpoint.Host?) -> Self? {
        guard let local, let peer, let localIP = literal(local), let peerIP = literal(peer),
              localIP.count == peerIP.count, localIP != peerIP,
              linkLocal(localIP), linkLocal(peerIP) else { return nil }
        var list: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&list) == 0, let first = list else { return nil }
        defer { freeifaddrs(first) }
        var interfaces = Set<String>()
        for entry in sequence(first: first, next: { $0.pointee.ifa_next }) {
            guard let address = entry.pointee.ifa_addr, bytes(address) == localIP else { continue }
            interfaces.insert(String(cString: entry.pointee.ifa_name))
        }
        guard interfaces.count == 1, let name = interfaces.first, directThunderbolt(name) else { return nil }
        let index = if_nametoindex(name)
        guard index != 0 else { return nil }
        for endpoint in [local, peer] {
            if case .ipv6(let ip) = endpoint, let scope = ip.interface, scope.index != Int(index) { return nil }
        }
        return Self(local: local, peer: peer, index: index)
    }

    static func literal(_ host: NWEndpoint.Host) -> Data? {
        switch host {
        case .ipv4(let ip): return ip.rawValue
        case .ipv6(let ip): return normalizedIPv6(ip.rawValue)
        case .name(let text, _): return IPv4Address(text)?.rawValue ?? IPv6Address(text).map { normalizedIPv6($0.rawValue) }
        @unknown default: return nil
        }
    }

    // Darwin may include the scope index in the second word of a link-local sockaddr.
    // The socket is pinned separately with IP_BOUND_IF / IPV6_BOUND_IF.
    private static func normalizedIPv6(_ raw: Data) -> Data {
        guard raw.count == 16, raw[0] == 0xfe, raw[1] == 0x80 else { return raw }
        var address = raw
        address[2] = 0
        address[3] = 0
        return address
    }

    private static func linkLocal(_ bytes: Data) -> Bool {
        bytes.count == 4 ? bytes.starts(with: [169, 254]) : bytes[0] == 0xfe && bytes[1] & 0xc0 == 0x80
    }

    static func bytes(_ address: UnsafePointer<sockaddr>) -> Data? {
        switch Int32(address.pointee.sa_family) {
        case AF_INET:
            return address.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { withUnsafeBytes(of: $0.pointee.sin_addr) { Data($0) } }
        case AF_INET6:
            return address.withMemoryRebound(to: sockaddr_in6.self, capacity: 1) { withUnsafeBytes(of: $0.pointee.sin6_addr) { normalizedIPv6(Data($0)) } }
        default: return nil
        }
    }

    private static func isThunderboltPort(_ name: String) -> Bool {
        let service = IOServiceGetMatchingService(kIOMasterPortDefault, IOBSDNameMatching(kIOMasterPortDefault, 0, name))
        guard service != 0 else { return false }
        defer { IOObjectRelease(service) }
        var parent: io_registry_entry_t = 0
        guard IORegistryEntryGetParentEntry(service, kIOServicePlane, &parent) == KERN_SUCCESS else { return false }
        defer { IOObjectRelease(parent) }
        return IOObjectConformsTo(parent, "AppleThunderboltIPPort") != 0
    }

    private static func interfaceInfo(_ name: String) -> String? {
        let task = Process(), pipe = Pipe()
        task.executableURL = URL(fileURLWithPath: "/sbin/ifconfig")
        task.arguments = [name]
        task.standardOutput = pipe
        task.standardError = FileHandle.nullDevice
        do { try task.run() } catch { return nil }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        task.waitUntilExit()
        return task.terminationStatus == 0 ? String(data: data, encoding: .utf8) : nil
    }

    private static func directThunderbolt(_ name: String) -> Bool {
        if isThunderboltPort(name) { return true }
        guard name.hasPrefix("bridge"), let info = interfaceInfo(name) else { return false }
        let members = info.split(separator: "\n").compactMap { line -> String? in
            let fields = line.split(whereSeparator: { $0.isWhitespace })
            return fields.count > 1 && fields[0] == "member:" ? String(fields[1]) : nil
        }
        guard !members.isEmpty, members.allSatisfy(isThunderboltPort) else { return false }
        var active = 0
        for member in members {
            guard let info = interfaceInfo(member) else { return false }
            if info.contains("status: active") { active += 1 }
            else if !info.contains("status: inactive") { return false }
        }
        return active == 1
    }

    func bindInterface(_ fd: Int32, family: Int32) -> Bool {
        var value = index
        return index != 0 && setsockopt(fd, family == AF_INET ? IPPROTO_IP : IPPROTO_IPV6,
            family == AF_INET ? IP_BOUND_IF : IPV6_BOUND_IF, &value, socklen_t(MemoryLayout.size(ofValue: value))) == 0
    }
}
#endif
