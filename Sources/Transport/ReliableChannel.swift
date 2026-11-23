import CKCP
import Foundation
import Wire

private final class Output {
    let send: (Data) -> Void
    init(_ send: @escaping (Data) -> Void) { self.send = send }
}

/// One KCP conversation owns an ordered record stream. Large records are split
/// into bounded KCP messages to keep fragmentation below the native segment limit.
final class ReliableChannel {
    private let kcp: UnsafeMutablePointer<ikcpcb>
    private let output: Output
    private var record = Data()
    private var expected = 0
    private let chunk = 24 * 1024
    var waiting: Int { Int(ikcp_waitsnd(kcp)) }
    init(send: @escaping (Data) -> Void) {
        output = Output(send)
        kcp = ikcp_create(0x445331, Unmanaged.passUnretained(output).toOpaque())
        ikcp_setoutput(kcp) { bytes, length, _, context in
            guard let bytes, let context, length >= 0 else { return -1 }
            Unmanaged<Output>.fromOpaque(context).takeUnretainedValue().send(Data(bytes: bytes, count: Int(length)))
            return 0
        }
        ikcp_setmtu(kcp, 1170)
        ikcp_wndsize(kcp, 256, 256)
        ikcp_nodelay(kcp, 1, 10, 2, 1)
    }
    deinit { ikcp_release(kcp) }

    func send(_ data: Data) throws {
        guard !data.isEmpty, data.count <= MessageEnvelope.maximumBytes, waiting < 4096 else {
            throw LinkError.capacity
        }
        var stream = withUnsafeBytes(of: UInt32(data.count).bigEndian) { Data($0) }
        stream.append(data)
        for offset in stride(from: 0, to: stream.count, by: chunk) {
            let size = min(chunk, stream.count - offset)
            let result = stream.withUnsafeBytes { buffer in
                ikcp_send(
                    kcp, buffer.baseAddress!.advanced(by: offset).assumingMemoryBound(to: CChar.self), Int32(size))
            }
            guard result >= 0 else { throw LinkError.capacity }
        }
    }

    func tick(_ millis: UInt32) { ikcp_update(kcp, millis) }
    func flush() { ikcp_flush(kcp) }
    func input(_ data: Data, receive: (Data) throws -> Void) throws {
        guard !data.isEmpty, data.count <= 1170 else { throw LinkError.invalidPacket }
        let result = data.withUnsafeBytes {
            ikcp_input(kcp, $0.baseAddress!.assumingMemoryBound(to: CChar.self), data.count)
        }
        guard result >= 0 else { throw LinkError.invalidPacket }
        while true {
            let length = Int(ikcp_peeksize(kcp))
            if length < 0 { return }
            guard length > 0, length <= chunk else { throw LinkError.invalidPacket }
            var part = Data(count: length)
            let count = part.withUnsafeMutableBytes {
                ikcp_recv(kcp, $0.baseAddress!.assumingMemoryBound(to: CChar.self), Int32(length))
            }
            guard count == length else { throw LinkError.invalidPacket }
            if expected == 0 {
                guard length >= 4 else { throw LinkError.invalidPacket }
                expected = part.withUnsafeBytes { Int(UInt32(bigEndian: $0.loadUnaligned(as: UInt32.self))) }
                guard expected > 0, expected <= MessageEnvelope.maximumBytes else { throw LinkError.invalidPacket }
                record = Data(part.dropFirst(4))
            } else {
                record.append(part)
            }
            guard record.count <= expected else { throw LinkError.invalidPacket }
            if record.count == expected {
                let complete = record
                record = Data()
                expected = 0
                try receive(complete)
            }
        }
    }
}
