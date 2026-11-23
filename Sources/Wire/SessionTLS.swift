import Foundation
import Network
import Security

public enum SessionTLS {
    public static func parameters(identity: String, secret: Data, keepalive: Bool = false) -> NWParameters {
        let tls = NWProtocolTLS.Options()
        // Each random 256-bit PSK is delivered inside the already-paired control session.
        let key = secret.withUnsafeBytes { DispatchData(bytes: $0) }
        let id = Data(identity.utf8).withUnsafeBytes { DispatchData(bytes: $0) }
        sec_protocol_options_set_min_tls_protocol_version(tls.securityProtocolOptions, .TLSv12)
        sec_protocol_options_set_max_tls_protocol_version(tls.securityProtocolOptions, .TLSv12)
        sec_protocol_options_append_tls_ciphersuite(
            tls.securityProtocolOptions, tls_ciphersuite_t(rawValue: UInt16(TLS_PSK_WITH_AES_128_GCM_SHA256))!)
        sec_protocol_options_add_pre_shared_key(
            tls.securityProtocolOptions, key as __DispatchData, id as __DispatchData)
        let tcp = NWProtocolTCP.Options()
        if keepalive {
            tcp.noDelay = true
            tcp.enableKeepalive = true
            tcp.keepaliveIdle = 2
            tcp.keepaliveInterval = 1
            tcp.keepaliveCount = 3
        }
        return NWParameters(tls: tls, tcp: tcp)
    }

    /// The same TCP settings without TLS, for the 5K pixel stream when both ends agree (`retina.plain-tcp.v1`):
    /// on the Thunderbolt cable AES-GCM decryption capped the iMac's receive at 9.6 Gbit/s; plain TCP reaches the
    /// link's 14 Gbit/s (25 MB frames: 20.2 -> 14.0 ms).
    public static func plainParameters(keepalive: Bool = false) -> NWParameters {
        let tcp = NWProtocolTCP.Options()
        if keepalive {
            tcp.noDelay = true
            tcp.enableKeepalive = true
            tcp.keepaliveIdle = 2
            tcp.keepaliveInterval = 1
            tcp.keepaliveCount = 3
        }
        return NWParameters(tls: nil, tcp: tcp)
    }
}
