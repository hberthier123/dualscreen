import Darwin
import Foundation
import dnssd

/// DNS-SD delegates the mapping to the local gateway and reports the actual public port.
public final class PortMapping {
    private let queue = DispatchQueue(label: "net.dualscreen.portmapping")
    private var reference: DNSServiceRef?
    private var callback: ((String, UInt16) -> Void)?
    public init() {}
    public func start(port: UInt16, update: @escaping (String, UInt16) -> Void) throws {
        guard port > 0 else { throw LinkError.invalidPacket }
        stop()
        try queue.sync {
            callback = update
            let result = DNSServiceNATPortMappingCreate(
                &reference, 0, 0, UInt32(kDNSServiceProtocol_UDP), port.bigEndian, 0, 120,
                { _, _, _, error, external, _, _, mapped, ttl, context in
                    guard let context else { return }
                    let owner = Unmanaged<PortMapping>.fromOpaque(context).takeUnretainedValue()
                    guard error == kDNSServiceErr_NoError, external != 0, mapped != 0, ttl > 0 else {
                        owner.callback?("", 0)
                        return
                    }
                    var addr = in_addr(s_addr: external)
                    var buffer = [CChar](repeating: 0, count: Int(INET_ADDRSTRLEN))
                    guard inet_ntop(AF_INET, &addr, &buffer, socklen_t(buffer.count)) != nil else { return }
                    owner.callback?(String(cString: buffer), UInt16(bigEndian: mapped))
                }, Unmanaged.passUnretained(self).toOpaque())
            guard result == kDNSServiceErr_NoError, let ref = reference else { throw LinkError.closed }
            guard DNSServiceSetDispatchQueue(ref, queue) == kDNSServiceErr_NoError else {
                DNSServiceRefDeallocate(ref)
                reference = nil
                throw LinkError.closed
            }
        }
    }
    public func stop() {
        queue.sync {
            if let ref = reference { DNSServiceRefDeallocate(ref) }
            reference = nil
            callback = nil
        }
    }
    deinit { stop() }
}
