import Compression
import Foundation

enum BandCompression {
    static let limit = 4096 * 2160 + 1024
    static func pack(_ raw: Data) throws -> Data {
        guard !raw.isEmpty, raw.count <= limit else { throw VideoError.invalidFrame }
        var packed = Data(count: raw.count)
        let n = packed.withUnsafeMutableBytes { out in
            raw.withUnsafeBytes { input in
                compression_encode_buffer(
                    out.bindMemory(to: UInt8.self).baseAddress!, out.count,
                    input.bindMemory(to: UInt8.self).baseAddress!, input.count, nil, COMPRESSION_LZFSE)
            }
        }
        var header = Data([n > 0 && n < raw.count ? 1 : 0])
        header += withUnsafeBytes(of: UInt32(raw.count).bigEndian) { Data($0) }
        if n > 0 && n < raw.count { header.append(packed.prefix(n)) } else { header.append(raw) }
        return header
    }
    static func unpack(_ blob: Data, maximum: Int) throws -> Data {
        guard blob.count > 5 else { throw VideoError.invalidFrame }
        let n = blob.withUnsafeBytes { Int(UInt32(bigEndian: $0.loadUnaligned(fromByteOffset: 1, as: UInt32.self))) }
        guard n > 0, n <= min(maximum, limit) else { throw VideoError.invalidFrame }
        if blob.first == 0 || blob.first == 2 {
            guard blob.count == 5 + n else { throw VideoError.invalidFrame }
            return Data(blob.dropFirst(5))
        }
        guard blob.first == 1 || blob.first == 3 else { throw VideoError.invalidFrame }
        // One extra byte distinguishes a truncated over-long decompression from an exact fit.
        var raw = Data(count: n + 1)
        let written = raw.withUnsafeMutableBytes { out in
            blob.withUnsafeBytes { input in
                compression_decode_buffer(
                    out.bindMemory(to: UInt8.self).baseAddress!, out.count,
                    input.bindMemory(to: UInt8.self).baseAddress!.advanced(by: 5), input.count - 5, nil,
                    COMPRESSION_LZFSE)
            }
        }
        guard written == n else { throw VideoError.invalidFrame }
        raw.count = n
        return raw
    }
}
