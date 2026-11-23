import CRetinaPhoto
import Compression
import CoreGraphics
import CoreVideo
import Foundation

/// SDR Display P3, packed little-endian RGB10. Each bit denotes 64 complete scanlines.
public struct RetinaFrame: Sendable {
    public static let width = 5120, height = 2880, rows = 64
    public static let pitch = width * 4, stripBytes = pitch * rows, count = height / rows
    public static let fullMask = (UInt64(1) << count) - 1
    public let number: UInt64, mask: UInt64
    public let strips: [Data]

    public init(number: UInt64, mask: UInt64, strips: [Data]) throws {
        guard mask != 0, mask & ~Self.fullMask == 0, mask.nonzeroBitCount == strips.count,
            number != 0 || mask == Self.fullMask
        else { throw VideoError.invalidFrame }
        self.number = number
        self.mask = mask
        self.strips = strips
    }

    /// Pixel format of the 5K path: packed 10-bit RGB, or 8-bit BGRA when the session runs at 8 bits per channel.
    /// Both are 32-bit words, so every codec stage (filters, motion, stash, chunks) is identical.
    public static func pixelFormat(depth8: Bool) -> OSType {
        depth8 ? kCVPixelFormatType_32BGRA : kCVPixelFormatType_ARGB2101010LEPacked
    }
    public static func isRetinaFormat(_ format: OSType) -> Bool {
        format == kCVPixelFormatType_ARGB2101010LEPacked || format == kCVPixelFormatType_32BGRA
    }

    public static func buffer(depth8: Bool = false) throws -> CVPixelBuffer {
        var pixel: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey: [:], kCVPixelBufferMetalCompatibilityKey: true,
        ]
        guard
            CVPixelBufferCreate(
                nil, width, height, pixelFormat(depth8: depth8), attrs as CFDictionary, &pixel) == 0,
            let pixel
        else { throw VideoError.invalidFrame }
        CVBufferSetAttachment(
            pixel, kCVImageBufferCGColorSpaceKey, CGColorSpace(name: CGColorSpace.displayP3)!, .shouldPropagate)
        return pixel
    }
}

/// Reversible packed-word differences keep gradients and small edits inexpensive.
private enum StripFilter: UInt8 {
    case plain = 1
    case horizontal, temporal

    static func choose(_ current: Data, old: Data?) -> Self {
        current.withUnsafeBytes { src in
            if let old { return old.withUnsafeBytes { choose(src.baseAddress!, old: $0.baseAddress) } }
            return choose(src.baseAddress!, old: nil)
        }
    }

    static func choose(_ base: UnsafeRawPointer, old previous: UnsafeRawPointer?) -> Self {
                var plain = 0
                var spatial = 0
                var temporal = 0
                for row in stride(from: 0, to: RetinaFrame.rows, by: 8) {
                    let start = row * RetinaFrame.pitch + (row * 71 + 8) * 4
                    var lastRaw: UInt32 = 0
                    var lastSpatial: UInt32 = 0
                    var lastTemporal: UInt32 = 0
                    for i in 0..<64 {
                        let at = start + i * 4
                        let raw = base.loadUnaligned(fromByteOffset: at, as: UInt32.self)
                        let left = base.loadUnaligned(fromByteOffset: at - 16, as: UInt32.self)
                        let delta = raw &- left
                        plain += raw == lastRaw ? 2 : 0
                        spatial += delta == lastSpatial ? 2 : 0
                        if let previous {
                            let d = raw &- previous.loadUnaligned(fromByteOffset: at, as: UInt32.self)
                            temporal += (d == 0 ? 1 : 0) + (d == lastTemporal ? 2 : 0)
                            lastTemporal = d
                        }
                        lastRaw = raw
                        lastSpatial = delta
                    }
                }
                if previous != nil, temporal > plain + 16, temporal >= spatial { return .temporal }
                return spatial > plain + 16 ? .horizontal : .plain
    }

    func apply(
        _ src: UnsafeRawPointer, dst: UnsafeMutableRawPointer, prior: UnsafeRawPointer?,
        priorPitch: Int, outputPitch: Int, decoding: Bool
    ) {
        var left = SIMD4<UInt32>.zero
        for y in 0..<RetinaFrame.rows {
            let source = src.advanced(by: y * RetinaFrame.pitch)
            let target = dst.advanced(by: y * outputPitch)
            let previous = prior?.advanced(by: y * priorPitch)
            for offset in stride(from: 0, to: RetinaFrame.pitch, by: 16) {
                let a = source.loadUnaligned(fromByteOffset: offset, as: SIMD4<UInt32>.self)
                let prediction =
                    self == .temporal ? previous!.loadUnaligned(fromByteOffset: offset, as: SIMD4<UInt32>.self) : left
                let out = decoding ? a &+ prediction : a &- prediction
                target.storeBytes(of: out, toByteOffset: offset, as: SIMD4<UInt32>.self)
                left = decoding ? out : a
            }
        }
    }
}

/// Photo strip (capability `retina.photo-filter.v3`): tag 8 `[8][layout][rows][n][n x u32 LE size][payloads]`.
/// The codec (`CRetinaPhoto`) takes each pixel minus the pixel above it, per colour field, zigzags it and
/// bit-transposes 2048-pixel blocks; the bit planes are then stored absent, sparse or raw. It is for camera
/// pictures and video, where the word-wise filters leave LZ4 nothing to match: real 1080p video scaled to 5K went
/// from 26 to 7 MB and from 45 to 21 MB per frame, and decodes with less CPU than the LZ4 records.
/// `layout` 0 = 10-bit fields (RGB10), 1 = BGRA8, 2 = RGB10 from an 8-bit source (each difference split into a
/// multiple of 4 and a remainder; what 10-bit sessions send). The strip is cut into n pieces of `rows` rows, each coded on its
/// own (a piece whose size equals `chunkBytes` is its uncoded transposed residual), so a piece stays in the
/// decoding core's cache from the wire bytes to the finished pixels.
/// Bits 4 and 5 of the layout byte (layouts 1 to 3): the blue / red difference is stored minus the green one. Video
/// carries its detail in luma and interface art is mostly grey, so the three differences are nearly equal: the
/// 45 MB video frame goes from 21 to 17 MB, a desktop picture from 6.5 to 4.0 MB, at the same decode cost.
/// `layout` 3 = rank words: a strip that uses at most 256 codes per field (anything drawn through an 8-bit path)
/// is sent as the index of each code among the codes used, with the table of codes (`tableBytes`, three 1024-bit
/// maps) between the sizes and the payloads. Another fifth smaller (17 to 13 MB, 7.2 to 5.8 MB), but the table
/// lookups cost the display Mac's CPU 4 ms a frame, so the host only sends it to a viewer that asks for it
/// (`retina.photo-rank.v1`).
public enum RetinaPhoto {
    public static let tag: UInt8 = 8
    public static let rows = 2
    public static let chunkBytes = RetinaFrame.pitch * rows, chunkWords = RetinaFrame.width * rows
    public static let count = RetinaFrame.rows / rows
    public static let headerBytes = 4 + 4 * count

    public static let tableBytes = Int(RETINA_PHOTO_TABLE)
    /// Words of a strip's table of codes as the decoders use it (256 per colour field).
    public static let lutWords = Int(RETINA_PHOTO_LUT)
    private static let direct = ProcessInfo.processInfo.environment["PHOTO_DIRECT"] != nil

    /// The form a GPU kernel finishes (`RetinaGPUDecoder`, kernel `retina_photo`), in 32-bit words: rows 0 and 1 of
    /// the strip finished (rank words for layout 3) at 0, two words per 2048-pixel block (word index of its first
    /// plane, mask of its planes present) at `regionTable`, the table of codes at `regionLUT`, and from
    /// `regionPlanes` the bit planes that are not absent of the blocks of rows 2 to 63. The CPU's share is then
    /// the plane coder alone, a third of the full decode.
    static let blocksPerPiece = chunkWords / Int(RETINA_PHOTO_BLOCK)
    public static let regionTable = chunkWords, regionLUT = regionTable + 2 * count * blocksPerPiece
    public static let regionPlanes = regionLUT + Int(RETINA_PHOTO_LUT)
    public static let regionBytes = (regionPlanes + (count - 1) * chunkWords) * 4

    /// A photo record into that form at `region` (`regionBytes` of room, 32-byte aligned, write-only memory is
    /// fine). Returns the bytes used, or nil for an invalid record.
    static func unpack(_ record: UnsafeRawBufferPointer, region: UnsafeMutableRawPointer) -> Int? {
        guard rows == 2, record.count >= headerBytes, record[0] == tag, Int(record[2]) == rows, Int(record[3]) == count
        else { return nil }
        let input = record.baseAddress!, layout = Int32(record[1]), base = layout & 15, green = layout & 0x30
        guard layout < 64, base <= 3, base != 0 || green == 0 else { return nil }
        let codec = base == 3 ? 1 | green : layout
        let words = region.assumingMemoryBound(to: UInt32.self)
        var at = headerBytes
        if base == 3 {
            guard record.count >= at + tableBytes,
                  retina_photo_palette(input.assumingMemoryBound(to: UInt8.self) + at, words + regionLUT) == 0
            else { return nil }
            at += tableBytes
        }
        var used = regionPlanes
        for c in 0..<count {
            let n = Int(UInt32(littleEndian: record.loadUnaligned(fromByteOffset: 4 + 4 * c, as: UInt32.self)))
            guard (1...chunkBytes).contains(n), at + n <= record.count else { return nil }
            if c == 0 {
                // Rows 0 and 1 on the CPU: row 0 predicts from the left, a chain the kernel's threads cannot share.
                let status = n == chunkBytes
                    ? retina_photo_inverse(input + at, region, RetinaFrame.width, 0, chunkWords, codec, nil)
                    : retina_photo_decode(input + at, n, region, RetinaFrame.width, 0, chunkWords, codec, nil)
                guard status == 0 else { return nil }
                for i in 0..<(2 * blocksPerPiece) { words[regionTable + i] = 0 }
            } else {
                let written = retina_photo_planes(input + at, n, chunkWords, n == chunkBytes ? 0 : 1, words + used,
                                                  UInt32(used), words + regionTable + 2 * blocksPerPiece * c)
                guard written >= 0 else { return nil }
                used += written
            }
            at += n
        }
        return at == record.count ? used * 4 : nil
    }

    /// Host side: the record into `output`; returns its size, or nil when it would not be smaller than a raw strip.
    /// `layout` includes the green bits. With `table`, `strip` holds rank words (`retina_photo_rank`) and `layout`
    /// is 1 plus the green bits: the record is written as layout 3.
    static func encode(_ strip: UnsafeRawPointer, layout: Int32, table: UnsafePointer<UInt8>? = nil,
                       output: UnsafeMutableRawPointer, capacity: Int) -> Int? {
        let out = output.assumingMemoryBound(to: UInt8.self)
        out[0] = tag
        out[1] = table != nil ? UInt8(3 | (layout & 0x30)) : UInt8(layout)
        out[2] = UInt8(rows)
        out[3] = UInt8(count)
        var at = headerBytes
        if let table {
            guard capacity >= at + tableBytes else { return nil }
            memcpy(output + at, table, tableBytes)
            at += tableBytes
        }
        for c in 0..<count {
            let room = min(chunkBytes - 1, capacity - at)
            guard room > 0 else { return nil }
            var n = retina_photo_encode(strip, output + at, room, RetinaFrame.width, c * chunkWords, chunkWords, layout)
            guard n >= 0 else { return nil }
            if n == 0 {
                guard capacity - at >= chunkBytes,
                      retina_photo_forward(strip, output + at, RetinaFrame.width, c * chunkWords, chunkWords, layout) == 0
                else { return nil }
                n = chunkBytes
            }
            output.storeBytes(of: UInt32(n).littleEndian, toByteOffset: 4 + 4 * c, as: UInt32.self)
            at += n
            // Give up early once the pieces so far already exceed their share of a raw strip by a wide margin.
            if at > RetinaFrame.stripBytes - 4 { return nil }
        }
        return at < RetinaFrame.stripBytes - 4 ? at : nil
    }

    /// Decodes a photo record into the packed strip at `dst`. False: invalid record.
    /// `writeOnly`: `dst` is memory nobody reads soon (GPU staging), so the codec never reads it back and, where it
    /// can, writes it past the cache; for a strip that is used right away pass false.
    static func decode(_ record: UnsafeRawBufferPointer, dst: UnsafeMutableRawPointer, writeOnly: Bool = false) -> Bool {
        guard record.count >= headerBytes, record[0] == tag, Int(record[2]) == rows, Int(record[3]) == count
        else { return false }
        let input = record.baseAddress!, layout = Int32(record[1]), base = layout & 15, green = layout & 0x30
        guard layout < 64, base <= 3, base != 0 || green == 0 else { return false }
        let ranked = base == 3
        let above = ranked || (writeOnly && !direct) ? UnsafeMutablePointer<UInt32>.allocate(capacity: RetinaFrame.width) : nil
        let lut = ranked ? UnsafeMutablePointer<UInt32>.allocate(capacity: Int(RETINA_PHOTO_LUT)) : nil
        defer {
            above?.deallocate()
            lut?.deallocate()
        }
        var at = headerBytes
        if let lut {
            guard record.count >= at + tableBytes,
                  retina_photo_palette(input.assumingMemoryBound(to: UInt8.self) + at, lut) == 0 else { return false }
            at += tableBytes
        }
        for c in 0..<count {
            let n = Int(UInt32(littleEndian: record.loadUnaligned(fromByteOffset: 4 + 4 * c, as: UInt32.self)))
            guard (1...chunkBytes).contains(n), at + n <= record.count else { return false }
            let status: Int32
            if let lut {
                status = n == chunkBytes
                    ? retina_photo_inverse_ranked(input + at, dst, RetinaFrame.width, c * chunkWords, chunkWords, green, above, lut,
                                                  writeOnly ? 1 : 0)
                    : retina_photo_decode_ranked(input + at, n, dst, RetinaFrame.width, c * chunkWords, chunkWords, green, above,
                                                 lut, writeOnly ? 1 : 0)
            } else {
                status = n == chunkBytes
                    ? retina_photo_inverse(input + at, dst, RetinaFrame.width, c * chunkWords, chunkWords, layout, above)
                    : retina_photo_decode(input + at, n, dst, RetinaFrame.width, c * chunkWords, chunkWords, layout, above)
            }
            guard status == 0 else { return false }
            at += n
        }
        return at == record.count
    }
}

/// Chunked strip (capability `retina.gpu-lz4.v1`, GPU decode path): tag 7 `[7][filter][rows][n][n x u32 LE size]
/// [payloads]`. The filtered strip is cut into n chunks of `rows` rows, each an independent LZ4 raw block (standard
/// LZ4 block format), so the receiver's GPU can decode all chunks of a frame in parallel and only compressed bytes
/// cross PCIe. A chunk whose size equals its decoded size is stored as is. The horizontal predictor restarts at
/// every chunk; temporal residuals are per pixel.
public enum RetinaChunked {
    public static let tag: UInt8 = 7
    public static let rows = 2
    public static let chunkBytes = RetinaFrame.pitch * rows
    public static let count = RetinaFrame.rows / rows
    public static let headerBytes = 4 + 4 * count

    /// Host side: filter (as chosen for the whole strip) + per-chunk LZ4 raw into `output`; returns the record size,
    /// or nil when it would not be smaller than a raw strip.
    static func encode(_ strip: UnsafeRawPointer, old: UnsafeRawPointer?, residual: UnsafeMutableRawPointer,
                       output: UnsafeMutableRawPointer, capacity: Int, scratch: UnsafeMutableRawPointer? = nil) -> Int? {
        let filter = StripFilter.choose(strip, old: old)
        let source: UnsafeRawPointer
        switch filter {
        case .plain:
            source = strip
        case .horizontal:
            horizontal(strip, dst: residual, decoding: false)
            source = UnsafeRawPointer(residual)
        case .temporal:
            filter.apply(strip, dst: residual, prior: old, priorPitch: RetinaFrame.pitch, outputPitch: RetinaFrame.pitch,
                         decoding: false)
            source = UnsafeRawPointer(residual)
        }
        let out = output.assumingMemoryBound(to: UInt8.self)
        out[0] = tag
        out[1] = filter.rawValue
        out[2] = UInt8(rows)
        out[3] = UInt8(count)
        var at = headerBytes
        for c in 0..<count {
            let room = min(chunkBytes - 1, capacity - at)
            guard room > 0 else { return nil }
            let chunk = source + c * chunkBytes
            var n = compression_encode_buffer(out + at, room, chunk.assumingMemoryBound(to: UInt8.self), chunkBytes,
                                              scratch, COMPRESSION_LZ4_RAW)
            if n == 0 {
                guard capacity - at >= chunkBytes else { return nil }
                memcpy(out + at, chunk, chunkBytes)
                n = chunkBytes
            }
            output.storeBytes(of: UInt32(n).littleEndian, toByteOffset: 4 + 4 * c, as: UInt32.self)
            at += n
        }
        return at < RetinaFrame.stripBytes - 4 ? at : nil
    }

    /// Left predictor over 16-byte vectors, restarted at every chunk.
    static func horizontal(_ src: UnsafeRawPointer, dst: UnsafeMutableRawPointer, decoding: Bool) {
        for c in 0..<count {
            var left = SIMD4<UInt32>.zero
            let base = c * chunkBytes
            for offset in stride(from: base, to: base + chunkBytes, by: 16) {
                let a = src.loadUnaligned(fromByteOffset: offset, as: SIMD4<UInt32>.self)
                let out = decoding ? a &+ left : a &- left
                dst.storeBytes(of: out, toByteOffset: offset, as: SIMD4<UInt32>.self)
                left = decoding ? out : a
            }
        }
    }

    /// Parsed header: filter raw value and each chunk's (payload offset in the record, size). Validates everything.
    static func parse(_ record: UnsafeRawBufferPointer) throws -> (filter: UInt8, chunks: [(offset: Int, size: Int)]) {
        guard record.count >= headerBytes, record[0] == tag, (1...3).contains(record[1]), Int(record[2]) == rows,
              Int(record[3]) == count else { throw VideoError.invalidFrame }
        var chunks = [(offset: Int, size: Int)]()
        var at = headerBytes
        for c in 0..<count {
            let n = Int(UInt32(littleEndian: record.loadUnaligned(fromByteOffset: 4 + 4 * c, as: UInt32.self)))
            guard (1...chunkBytes).contains(n), at + n <= record.count else { throw VideoError.invalidFrame }
            chunks.append((at, n))
            at += n
        }
        guard at == record.count else { throw VideoError.invalidFrame }
        return (record[1], chunks)
    }

    /// CPU reference decode of a chunked record into a packed strip at `dst` (`prior`: frame n-1's strip, packed).
    static func decode(_ record: UnsafeRawBufferPointer, prior: UnsafeRawPointer?, dst: UnsafeMutableRawPointer,
                       scratch: UnsafeMutableRawPointer) throws {
        let (filterValue, chunks) = try parse(record)
        guard let filter = StripFilter(rawValue: filterValue), filter != .temporal || prior != nil else {
            throw VideoError.invalidFrame
        }
        let target = filter == .plain ? dst : scratch
        for (c, chunk) in chunks.enumerated() {
            let out = target + c * chunkBytes
            if chunk.size == chunkBytes {
                memcpy(out, record.baseAddress! + chunk.offset, chunkBytes)
            } else {
                let n = compression_decode_buffer(out.assumingMemoryBound(to: UInt8.self), chunkBytes,
                                                  record.bindMemory(to: UInt8.self).baseAddress! + chunk.offset,
                                                  chunk.size, nil, COMPRESSION_LZ4_RAW)
                guard n == chunkBytes else { throw VideoError.invalidFrame }
            }
        }
        switch filter {
        case .plain: break
        case .horizontal: horizontal(scratch, dst: dst, decoding: true)
        case .temporal:
            filter.apply(scratch, dst: dst, prior: prior, priorPitch: RetinaFrame.pitch, outputPitch: RetinaFrame.pitch,
                         decoding: true)
        }
    }
}

/// Strip stash (capability `retina.strip-cache.v1`): both ends keep `slots` strips. Record tag 5 REUSE
/// `[5][slot u16 BE]` sets strip i to the cached strip (any index). Tag 6 STASH `[6][slot u16 BE][inner record]` also
/// copies the PRIOR frame's strip i into the slot; the inner record (tags 1-5, never raw, never 6) decodes strip i.
/// A slot is never both stashed and reused in one frame, and is only reused after a STASH filled it.
public enum RetinaStripCache {
    public static let reuseTag: UInt8 = 5
    public static let stashTag: UInt8 = 6
    public static let defaultSlots = 128
    /// Keeps `3 + inner.count < stripBytes`, so a STASH record is never mistaken for a raw strip.
    static let maxStashInnerBytes = RetinaFrame.stripBytes - 4

    /// 64-bit fingerprint of 8 KB sampled across all 64 rows (staggered columns). Only a candidate filter: every
    /// match is confirmed with memcmp.
    static func fingerprint(_ base: UnsafeRawPointer, pitch: Int) -> UInt64 {
        var h0: UInt64 = 0x9E37_79B9_7F4A_7C15, h1: UInt64 = 0xBF58_476D_1CE4_E5B9
        var h2: UInt64 = 0x94D0_49BB_1331_11EB, h3: UInt64 = 0xD6E8_FEB8_6659_FD93
        for row in 0..<RetinaFrame.rows {
            let line = base.advanced(by: row * pitch)
            let start = ((row * 37) % 160) * 8  // max offset 159*8 + 3*1280 + 3840 = 20152 < 20480 - 8
            for k in stride(from: 0, to: 16, by: 4) {
                let o = start + k * 80
                h0 = (h0 ^ line.loadUnaligned(fromByteOffset: o, as: UInt64.self)) &* 0x9E37_79B1_85EB_CA87
                h1 = (h1 ^ line.loadUnaligned(fromByteOffset: o + 1280, as: UInt64.self)) &* 0xC2B2_AE3D_27D4_EB4F
                h2 = (h2 ^ line.loadUnaligned(fromByteOffset: o + 2560, as: UInt64.self)) &* 0x1656_67B1_9E37_79F9
                h3 = (h3 ^ line.loadUnaligned(fromByteOffset: o + 3840, as: UInt64.self)) &* 0x85EB_CA77_C2B2_AE63
            }
        }
        var h = (h0 ^ (h1 >> 27)) ^ ((h2 << 13) ^ (h3 >> 31))
        h ^= h >> 30; h &*= 0xBF58_476D_1CE4_E5B9
        h ^= h >> 27; h &*= 0x94D0_49BB_1331_11EB
        return h ^ (h >> 31)
    }
    static func slot(_ record: UnsafeRawBufferPointer) -> Int {
        Int(record[1]) << 8 | Int(record[2])
    }
}

/// Host mirror of the viewer's strip stash: contents, fingerprints, LRU stamps and the strip index each came from.
final class HostStripCache {
    typealias F = RetinaFrame
    let count: Int
    /// Per-strip cap, so a ticking clock or a spinner evicts its own old states instead of whole cached desktops.
    let maxPerStrip: Int
    private let storage: UnsafeMutableRawPointer
    private(set) var fingerprints: [UInt64]
    private(set) var valid: [Bool]
    private var lru: [UInt64]
    private var origin: [Int]
    private var clock: UInt64 = 0
    init?(slots: Int) {
        guard slots > 0, slots <= Int(UInt16.max) else { return nil }
        var memory: UnsafeMutableRawPointer?
        guard posix_memalign(&memory, 16384, slots * F.stripBytes) == 0, let memory else { return nil }
        count = slots
        maxPerStrip = max(3, slots / F.count + 1)
        storage = memory
        fingerprints = [UInt64](repeating: 0, count: slots)
        valid = [Bool](repeating: false, count: slots)
        lru = [UInt64](repeating: 0, count: slots)
        origin = [Int](repeating: -1, count: slots)
    }
    deinit { free(storage) }
    func slotPointer(_ slot: Int) -> UnsafeMutableRawPointer { storage + slot * F.stripBytes }
    /// Read-only (safe from parallel workers while no stash is being committed).
    func findMatch(_ base: UnsafeRawPointer, pitch: Int, fingerprint fp: UInt64) -> Int? {
        for s in 0..<count where valid[s] && fingerprints[s] == fp {
            let cached = UnsafeRawPointer(storage + s * F.stripBytes)
            let same = pitch == F.pitch
                ? memcmp(base, cached, F.stripBytes) == 0
                : (0..<F.rows).allSatisfy { memcmp(base + $0 * pitch, cached + $0 * F.pitch, F.pitch) == 0 }
            if same { return s }
        }
        return nil
    }
    func pickVictim(forStrip strip: Int, pinned: [Bool]) -> Int? {
        var owned = 0, ownedVictim: Int?
        for s in 0..<count where valid[s] && origin[s] == strip {
            owned += 1
            if !pinned[s], ownedVictim == nil || lru[s] < lru[ownedVictim!] { ownedVictim = s }
        }
        if owned >= maxPerStrip, let ownedVictim { return ownedVictim }
        if let empty = (0..<count).first(where: { !valid[$0] && !pinned[$0] }) { return empty }
        var best: Int?
        for s in 0..<count where !pinned[s] && (best == nil || lru[s] < lru[best!]) { best = s }
        return best
    }
    func touch(_ slot: Int) { clock &+= 1; lru[slot] = clock }
    func commit(slot: Int, from strip: UnsafeRawPointer, fingerprint: UInt64, originStrip: Int) {
        memcpy(storage + slot * F.stripBytes, strip, F.stripBytes)
        clock &+= 1
        fingerprints[slot] = fingerprint
        valid[slot] = true
        lru[slot] = clock
        origin[slot] = originStrip
    }
}

/// Both codecs have a single serial owner. The transport closes a session on any partial frame.
///
/// Two persistent reference frames alternate (no per-frame strip allocations). Change detection, the frame-wide scroll
/// vote and strip encoding all run on every core. `next` holds frame n-2 when frame n is encoded, so strips that
/// changed in n-1 but not in n are carried over from `prev` before it becomes the reference.
/// A Data holding a memcpy of `count` bytes. `Data(bytes:count:)` hands large page-aligned copies to `vm_copy`, a kernel
/// call: with every encoder worker copying photo or video strips at once they queued on the VM map lock and then took
/// copy-on-write faults when the reused scratch buffer was written again. On a 1080p video region that cost more CPU
/// than the LZ4 compression and caused the 25-60 ms encode spikes.
@inline(__always) func copiedData(_ source: UnsafeRawPointer, count: Int) -> Data {
    guard count > 0, let copy = malloc(count) else { return Data(bytes: source, count: count) }
    memcpy(copy, source, count)
    return Data(bytesNoCopy: copy, count: count, deallocator: .free)
}

/// Hands out indices 0, 1, 2, ... to concurrent workers.
private final class StripClaim: @unchecked Sendable {
    private let lock = NSLock()
    private var value = 0
    func next(below limit: Int) -> Int? {
        lock.lock()
        defer { lock.unlock() }
        guard value < limit else { return nil }
        value += 1
        return value - 1
    }
}

public final class RetinaEncoder {
    /// In-place fast path (`retina.inPlaceFast`, default off; `INPLACE=1` in benches turns it on): a strip whose
    /// sampled pixels nearly all changed by a small amount (a crossfade, a fade to black, a brightness change) skips
    /// the motion search and the motion record, which cannot win there (no tile is reproduced by any shift), and goes
    /// straight to the filtered strip. Partial changes (typing, a moving window) keep the motion path, whose
    /// dirty-tile records are far cheaper for them.
    /// Off by default: byte-exact, but with the scroll sentinels it saves only ~0.4 ms of ~8 ms on full-screen fades,
    /// which already run at 60 fps; not worth the residual risk of a low-contrast scroll losing its motion records.
    static let inPlaceFastPath = ProcessInfo.processInfo.environment["INPLACE"] != nil
        || (UserDefaults.standard.object(forKey: "retina.inPlaceFast") as? Bool ?? false)
    static let inPlaceSentinel = Int(ProcessInfo.processInfo.environment["INPLACE_SENTINEL"] ?? "") ?? 4
    /// Samples 16 rows x 64 columns of the strip against the reference (16 offsets inside every 80 px motion tile),
    /// leaving early as soon as the strip cannot qualify, so ordinary frames pay for a row or two at most.
    static func changesInPlace(_ src: UnsafeRawPointer, _ old: UnsafeRawPointer, depth8: Bool) -> Bool {
        let shift: UInt32 = depth8 ? 8 : 10, mask: UInt32 = depth8 ? 0xFF : 0x3FF
        let small = depth8 ? 9 : 36, large = depth8 ? 12 : 48
        let maxSamples = (F.rows / 4) * (F.width / 80)
        let maxUnchanged = maxSamples / 10, maxLarge = maxSamples / 10, maxTotal = small * maxSamples
        var unchanged = 0, largeDeltas = 0, total = 0
        for row in stride(from: 0, to: F.rows, by: 4) {
            let s = src + row * F.pitch, o = old + row * F.pitch
            for x in stride(from: (row * 13) % 80, to: F.width, by: 80) {
                let a = s.loadUnaligned(fromByteOffset: x * 4, as: UInt32.self)
                let b = o.loadUnaligned(fromByteOffset: x * 4, as: UInt32.self)
                if a == b {
                    unchanged += 1
                    if unchanged > maxUnchanged { return false }
                    continue
                }
                var d = 0
                for c in 0..<3 {
                    let sh = shift * UInt32(c)
                    d += abs(Int((a >> sh) & mask) - Int((b >> sh) & mask))
                }
                total += d
                if total > maxTotal { return false }
                if d > large {
                    largeDeltas += 1
                    if largeDeltas > maxLarge { return false }
                }
            }
        }
        return true
    }

    typealias F = RetinaFrame
    private var number: UInt64 = 0
    private let motionCopies: Bool
    private var refs: [UnsafeMutableRawPointer] = []
    private var current = 0, hasPrev = false
    /// GPU change scan (`retina.gpuDiff`, default on; NO_GPUDIFF=1 in benches), chosen per frame by `gpuPolicy`.
    /// Read when the encoder is made: a new session picks up a changed setting, the host need not restart.
    private let gpuDiffEnabled: Bool
    /// The GPU scans a frame only when the frame before it changed at most this many of the 45 strips
    /// (`retina.gpuScanMaxStrips`, GPU_SCAN_MAX in benches; 45 = whenever the policy says so, the rule until 0.5.8).
    /// The GPU pass is serial time in front of pass 1, while the CPU's memcmp runs inside pass 1's parallel loop, so
    /// on frames that change a lot the GPU scan only adds to an encode that is already long. Live, on the same
    /// build, with the policy landing on either path: window scroll 53-56 fps on the GPU against 58 on the CPU (the
    /// capture delivers 3 to 5 frames a second less) and 2 ms more to the glass; a scrolling screen the same. On
    /// small changes the GPU keeps its place: 1 ms more at the median, but a p95 of 13-14 ms to the glass against
    /// 17-21, and almost none of the CPU time.
    private let gpuScanMaxStrips: Int
    /// Strips that changed in the frame before this one (0 when it brought nothing new).
    private var recentChanged = 0
    private var gpuDiffStorage: RetinaGPUDiff?, gpuDiffTried = false
    private var gpuDiff: RetinaGPUDiff? {
        if !gpuDiffTried {
            gpuDiffTried = true
            gpuDiffStorage = gpuDiffEnabled ? RetinaGPUDiff() : nil
        }
        return gpuDiffStorage
    }
    private var gpuPolicy = RetinaGPUDiffPolicy()
    private var gpuFrames = 0, gpuFormat: OSType = 0
    /// Set when a spot check found the GPU scan disagreeing with a synced CPU read; the GPU path stays off after that.
    public private(set) var gpuDiffFailure: String?
    /// Last frame: whether the GPU scanned it, and the scan (lock or GPU pass + pass 1) time in ms.
    public private(set) var lastScan: (gpu: Bool, ms: Double) = (false, 0)
    public var scanSummary: String { gpuDiffFailure.map { "GPU scan off: \($0)" } ?? gpuPolicy.summary }
    /// Strips that changed in the last encoded frame; the first frame sets every strip, so the never-written second
    /// buffer is filled completely by the carry of frame 1.
    private var lastMask: UInt64 = 0
    private final class Scratch {
        var residual = Data(count: F.stripBytes)
        var output = Data(count: F.stripBytes)
        /// Compression scratch for LZ4 raw chunks (without it every call allocates its own).
        let lz4 = UnsafeMutableRawPointer.allocate(
            byteCount: max(1, compression_encode_scratch_buffer_size(COMPRESSION_LZ4_RAW)), alignment: 64)
        /// Rank words of the strip being encoded and its table of codes (photo layout 3); allocated on first use.
        private(set) var ranks: UnsafeMutableRawPointer?
        let table = UnsafeMutablePointer<UInt8>.allocate(capacity: RetinaPhoto.tableBytes)
        /// The strip as rank words, or nil when a field uses more than 256 codes.
        func rank(_ strip: UnsafeRawPointer) -> UnsafeRawPointer? {
            if ranks == nil { ranks = UnsafeMutableRawPointer.allocate(byteCount: F.stripBytes, alignment: 64) }
            return retina_photo_rank(strip, F.stripBytes / 4, table, ranks) == 0 ? UnsafeRawPointer(ranks) : nil
        }
        deinit {
            lz4.deallocate()
            ranks?.deallocate()
            table.deallocate()
        }
    }
    private var scratch: [Scratch] = []
    /// Pass-2 encode threads. `retina.encodeWorkers` (or RETINA_WORKERS in benches) overrides the default, to test
    /// leaving more cores to WindowServer: the encoder's own load measurably costs capture frames under CPU pressure.
    private static let workerLimit: Int = {
        let env = Int(ProcessInfo.processInfo.environment["RETINA_WORKERS"] ?? "") ?? 0
        let pref = UserDefaults.standard.integer(forKey: "retina.encodeWorkers")
        let n = env > 0 ? env : pref
        return n > 0 ? min(max(n, 1), 16) : max(4, ProcessInfo.processInfo.activeProcessorCount - 2)
    }()
    private let cache: HostStripCache?
    private let stashMinAge: Double
    /// Fingerprint of each strip of the previous frame, and when it last changed (seconds).
    private var prevFP = [UInt64](repeating: 0, count: RetinaFrame.count)
    private var lastChanged = [Double](repeating: 0, count: RetinaFrame.count)
    /// Statistics of the last encoded frame (REUSE records, STASH records).
    public private(set) var lastCacheStats = (reused: 0, stashed: 0)
    /// `stripCacheSlots` > 0 enables REUSE/STASH records (the viewer must have announced `retina.strip-cache.v1`).
    /// A strip is stashed when it is about to change after resting for `stashMinAge` seconds.
    private let gpuChunks: Bool
    /// `gpuChunks` writes full strips as chunked LZ4 raw records (`RetinaChunked`; the viewer announced
    /// `retina.gpu-lz4.v1`).
    /// Field layout for photo records (`RetinaPhoto`); nil when the viewer did not announce them.
    private let photoLayout: Int32?
    /// Strips sent as photo records in the last encoded frame.
    public private(set) var lastPhotoStrips = 0
    /// Which strips those were. While at least `photoModeStrips` strips are pictures in motion (video over much of
    /// the screen), a strip that was one in the last frame skips its own motion search, except every 4th, whose
    /// votes still form the frame-wide scroll hint that pass 2 tries on every strip. The search found nothing to
    /// copy in such strips and was 13 to 18% of the encoder's CPU on full-screen video.
    private var wasPhoto = [Bool](repeating: false, count: RetinaFrame.count)
    private static let photoModeStrips = 16, photoSentinel = 4
    private static let photoSearchAll = ProcessInfo.processInfo.environment["PHOTO_SEARCH_ALL"] != nil
    /// `photo`: the viewer announced `retina.photo-filter.v3`; `depth8` picks the BGRA8 field layout for them.
    /// `photoRank`: the viewer asked for rank words (`retina.photo-rank.v1`), used wherever a strip allows them.
    public init(motionCopies: Bool = false, stripCacheSlots: Int = 0, stashMinAge: Double = 0.25, gpuChunks: Bool = false,
                photo: Bool = false, photoRank: Bool = false, depth8: Bool = false) {
        self.motionCopies = motionCopies
        self.gpuChunks = gpuChunks
        // 10-bit sessions use layout 2: the virtual display is 8-bit, so its 10-bit codes sit about 4 apart.
        let layout10 = Int32(ProcessInfo.processInfo.environment["PHOTO_LAYOUT"] ?? "") ?? (photoRank ? 3 : 2)
        photoLayout = photo && ProcessInfo.processInfo.environment["NO_PHOTO"] == nil ? (depth8 ? 1 : layout10) : nil
        cache = stripCacheSlots > 0 ? HostStripCache(slots: stripCacheSlots) : nil
        self.stashMinAge = stashMinAge
        let environment = ProcessInfo.processInfo.environment
        gpuDiffEnabled = environment["NO_GPUDIFF"] == nil
            && (UserDefaults.standard.object(forKey: "retina.gpuDiff") as? Bool ?? true)
        let limit = Int(environment["GPU_SCAN_MAX"] ?? "")
            ?? (UserDefaults.standard.object(forKey: "retina.gpuScanMaxStrips") as? Int ?? 8)
        gpuScanMaxStrips = min(max(limit, 0), RetinaFrame.count)
    }
    deinit {
        gpuDiffStorage = nil  // its MTLBuffers wrap `refs` without copying: release them before the memory goes
        refs.forEach { free($0) }
    }

    /// `time` (seconds, monotonic) drives the stash policy; replay tests pass simulated times for identical output.
    /// Compares the GPU flags with memcmp on the (already locked) surface, all strips in parallel.
    private func spotCheck(_ base: UnsafeRawPointer, prev: UnsafeMutableRawPointer, mask: [Bool]) -> String? {
        var wrong = [Bool](repeating: false, count: F.count)
        wrong.withUnsafeMutableBufferPointer { w in
            DispatchQueue.concurrentPerform(iterations: F.count) { i in
                w[i] = (memcmp(base + i * F.stripBytes, prev + i * F.stripBytes, F.stripBytes) != 0) != mask[i]
            }
        }
        return wrong.firstIndex(of: true).map { "strip \($0) flag differs from memcmp" }
    }

    public func encode(_ pixel: CVPixelBuffer, time: Double? = nil) throws -> RetinaFrame? {
        let now = time ?? ProcessInfo.processInfo.systemUptime
        guard CVPixelBufferGetWidth(pixel) == F.width, CVPixelBufferGetHeight(pixel) == F.height,
            F.isRetinaFormat(CVPixelBufferGetPixelFormatType(pixel))
        else { throw VideoError.invalidFrame }
        let scanStart = DispatchTime.now().uptimeNanoseconds
        if refs.isEmpty {
            var a: UnsafeMutableRawPointer?, b: UnsafeMutableRawPointer?
            guard posix_memalign(&a, 16384, F.stripBytes * F.count) == 0, let a else { throw VideoError.invalidFrame }
            guard posix_memalign(&b, 16384, F.stripBytes * F.count) == 0, let b else {
                free(a)
                throw VideoError.invalidFrame
            }
            refs = [a, b]
        }
        let prev = refs[current], next = refs[current ^ 1]
        // GPU scan: flags the changed strips without the CPU reading unchanged ones; the lock that follows no longer
        // waits (the GPU read already waited for WindowServer). The references are only ever written by the CPU.
        var gpuMask: [Bool]?, gpuTried = false
        // Only a frame that follows a small change is the policy's to place (see `gpuScanMaxStrips`).
        let policyFrame = hasPrev && gpuDiffFailure == nil && recentChanged <= gpuScanMaxStrips
        if policyFrame, let gpu = gpuDiff, gpuPolicy.useGPU() {
            gpuTried = true
            gpuMask = gpu.run(pixel, prev: prev)
        }
        guard CVPixelBufferLockBaseAddress(pixel, .readOnly) == kCVReturnSuccess else { throw VideoError.invalidFrame }
        defer { CVPixelBufferUnlockBaseAddress(pixel, .readOnly) }
        let pitch = CVPixelBufferGetBytesPerRow(pixel)
        guard let base = CVPixelBufferGetBaseAddress(pixel), pitch >= F.pitch else { throw VideoError.invalidFrame }
        if gpuMask != nil, pitch != F.pitch { gpuMask = nil }
        // Spot check against memcmp on the first GPU frame, after a pixel-format change and every 300 GPU frames,
        // before anything uses the flags; its time is left out of the policy's measurement.
        var checkNs: UInt64 = 0
        if let mask = gpuMask {
            gpuFrames += 1
            let format = CVPixelBufferGetPixelFormatType(pixel)
            if gpuFrames == 1 || format != gpuFormat || gpuFrames % 300 == 0 {
                gpuFormat = format
                let c0 = DispatchTime.now().uptimeNanoseconds
                if let reason = spotCheck(base, prev: prev, mask: mask) {
                    gpuDiffFailure = reason
                    gpuDiffStorage = nil
                    gpuMask = nil  // this frame is scanned on the CPU below
                    NSLog("RetinaEncoder: GPU change scan disabled: %@", reason)
                }
                checkNs = DispatchTime.now().uptimeNanoseconds - c0
            }
        }
        let scannedOnGPU = gpuMask != nil
        let hasPrevAtStart = hasPrev
        let rows: [UnsafeRawPointer] = motionCopies && hasPrev
            ? (0..<F.height).map { UnsafeRawPointer(prev + $0 * F.pitch) } : []

        // Pass 1, all strips in parallel: what changed, and each changed strip's own motion estimate.
        // With the strip stash, each changed strip is also fingerprinted and looked up (read-only); a hit skips the
        // motion estimate and every filter.
        var flags = [Bool](repeating: !hasPrev, count: F.count)
        var votes = [(x: Int, y: Int)](repeating: (0, 0), count: F.count)
        var newFP = [UInt64](repeating: 0, count: F.count)
        var reuseSlot = [Int](repeating: -1, count: F.count)
        var inPlace = [Bool](repeating: false, count: F.count)
        let depth8 = CVPixelBufferGetPixelFormatType(pixel) == kCVPixelFormatType_32BGRA
        let cache = self.cache
        let photoBefore = wasPhoto
        let photoMode = !Self.photoSearchAll && photoBefore.reduce(0) { $0 + ($1 ? 1 : 0) } >= Self.photoModeStrips
        if hasPrev || cache != nil {
            flags.withUnsafeMutableBufferPointer { flag in
                votes.withUnsafeMutableBufferPointer { vote in
                    newFP.withUnsafeMutableBufferPointer { fpOut in
                        reuseSlot.withUnsafeMutableBufferPointer { reuseOut in
                          inPlace.withUnsafeMutableBufferPointer { placeOut in
                            DispatchQueue.concurrentPerform(iterations: F.count) { i in
                                let src = base + i * F.rows * pitch
                                if hasPrev {
                                    if let gpuMask {
                                        if !gpuMask[i] { return }
                                    } else {
                                        let old = prev + i * F.stripBytes
                                        let same = pitch == F.pitch
                                            ? memcmp(src, old, F.stripBytes) == 0
                                            : (0..<F.rows).allSatisfy { memcmp(src + $0 * pitch, old + $0 * F.pitch, F.pitch) == 0 }
                                        if same { return }
                                    }
                                    flag[i] = true
                                }
                                if let cache {
                                    let fp = RetinaStripCache.fingerprint(src, pitch: pitch)
                                    fpOut[i] = fp
                                    if hasPrev, let hit = cache.findMatch(src, pitch: pitch, fingerprint: fp) {
                                        reuseOut[i] = hit
                                        return
                                    }
                                }
                                if hasPrev, !rows.isEmpty, pitch == F.pitch {
                                    if Self.inPlaceFastPath,
                                       Self.changesInPlace(src, UnsafeRawPointer(prev + i * F.stripBytes), depth8: depth8) {
                                        placeOut[i] = true
                                        // Every 4th in-place strip still searches, as a sentinel: a low-contrast page
                                        // that scrolls looks like a fade to the sampler, and these votes form the hint
                                        // that pass 2 then tries on every in-place strip (0.001 vs 1.3 MB per frame).
                                        if i % Self.inPlaceSentinel == 0 {
                                            vote[i] = RetinaMotion.estimateOffset(src, index: i, rows: rows)
                                        }
                                    } else if !photoMode || !photoBefore[i] || i % Self.photoSentinel == 0 {
                                        vote[i] = RetinaMotion.estimateOffset(src, index: i, rows: rows)
                                    }
                                }
                            }
                          }
                        }
                    }
                }
            }
        }
        // Scan + pass 1 time (pass 2 is the same on both paths), then the spot check, outside the timing.
        if gpuTried, let gpu = gpuDiffStorage {
            let ms = Double(DispatchTime.now().uptimeNanoseconds - scanStart - checkNs) / 1e6
            lastScan = (scannedOnGPU, ms)
            if !(scannedOnGPU && gpu.lastWasCold) { gpuPolicy.record(gpu: true, ms: ms, failed: !scannedOnGPU) }
        } else if hasPrevAtStart, gpuDiffStorage != nil {
            let ms = Double(DispatchTime.now().uptimeNanoseconds - scanStart) / 1e6
            lastScan = (false, ms)
            // A frame the strip rule sent to the CPU carries the pass 1 work of a large change: not the policy's.
            if policyFrame { gpuPolicy.record(gpu: false, ms: ms) }
        }
        var changed = [Int](), mask: UInt64 = 0
        for i in 0..<F.count where flags[i] {
            changed.append(i)
            mask |= 1 << UInt64(i)
        }
        recentChanged = changed.count
        guard !changed.isEmpty else { return nil }

        // One frame-wide scroll vector: the most common non-zero per-strip estimate (needs two votes). Ties go to the
        // smaller, then first-seen vector, so the same frames always produce the same bytes.
        var hint: (x: Int, y: Int)?
        if !rows.isEmpty, changed.count > 1 {
            var counts = [(x: Int, y: Int, n: Int)]()
            for i in changed where reuseSlot[i] < 0 && (votes[i].x != 0 || votes[i].y != 0) {
                if let k = counts.firstIndex(where: { $0.x == votes[i].x && $0.y == votes[i].y }) { counts[k].n += 1 }
                else { counts.append((votes[i].x, votes[i].y, 1)) }
            }
            var best: (x: Int, y: Int, n: Int)?
            for c in counts where best == nil || c.n > best!.n
                || (c.n == best!.n && abs(c.x) + abs(c.y) < abs(best!.x) + abs(best!.y)) { best = c }
            if let best, best.n >= 2 { hint = (best.x, best.y) }
        }

        // Stash plan (serial, ascending strips, so output is deterministic): a strip about to change after resting for
        // stashMinAge is kept, unless that content is already cached or planned. Slots reused or stashed in this frame
        // are pinned, so no slot is both written and read by one frame.
        var stashSlot = [Int](repeating: -1, count: F.count)
        if let cache, hasPrev {
            var pinned = [Bool](repeating: false, count: cache.count)
            for i in changed where reuseSlot[i] >= 0 { pinned[reuseSlot[i]] = true }
            var planned = [Int]()
            for i in changed where now - lastChanged[i] >= stashMinAge {
                let old = UnsafeRawPointer(prev + i * F.stripBytes), fp = prevFP[i]
                if cache.findMatch(old, pitch: F.pitch, fingerprint: fp) != nil { continue }
                if planned.contains(where: { prevFP[$0] == fp && memcmp(old, prev + $0 * F.stripBytes, F.stripBytes) == 0 }) {
                    continue
                }
                if let victim = cache.pickVictim(forStrip: i, pinned: pinned) {
                    stashSlot[i] = victim
                    pinned[victim] = true
                    planned.append(i)
                }
            }
        }

        // `next` was last written for frame n-2 (never, after the first frame, whose lastMask is every strip).
        let carry = hasPrev ? lastMask & ~mask : 0
        let carried = (0..<F.count).filter { carry & (1 << UInt64($0)) != 0 }
        let workers = min(Self.workerLimit, max(changed.count, carried.count))
        while scratch.count < workers { scratch.append(Scratch()) }
        let useVotes = pitch == F.pitch

        // Pass 2: copy each changed strip into `next` once, then encode it from there (hot in cache).
        var payloads = [Data?](repeating: nil, count: F.count)
        let pool = scratch
        // Changed strips are handed out one at a time (a photo strip costs several times a UI strip, so a fixed
        // stride left most workers idle while one finished its share).
        let claim = StripClaim()
        payloads.withUnsafeMutableBufferPointer { out in
            DispatchQueue.concurrentPerform(iterations: workers) { worker in
                for slot in stride(from: worker, to: carried.count, by: workers) {
                    let i = carried[slot]
                    memcpy(next + i * F.stripBytes, prev + i * F.stripBytes, F.stripBytes)
                }
                let work = pool[worker]
                while let slot = claim.next(below: changed.count) {
                    let i = changed[slot]
                    let src = base + i * F.rows * pitch, dst = next + i * F.stripBytes
                    if pitch == F.pitch {
                        memcpy(dst, src, F.stripBytes)
                    } else {
                        for row in 0..<F.rows { memcpy(dst + row * F.pitch, src + row * pitch, F.pitch) }
                    }
                    let old: UnsafeRawPointer? = hasPrev ? UnsafeRawPointer(prev + i * F.stripBytes) : nil
                    func wrap(_ inner: Data) -> Data {
                        let slot = stashSlot[i]
                        guard slot >= 0, inner.count <= RetinaStripCache.maxStashInnerBytes else { return inner }
                        var record = Data(capacity: 3 + inner.count)
                        record.append(RetinaStripCache.stashTag)
                        record.append(UInt8(slot >> 8))
                        record.append(UInt8(slot & 0xFF))
                        record.append(inner)
                        return record
                    }
                    if reuseSlot[i] >= 0 {
                        let slot = reuseSlot[i]
                        out[i] = wrap(Data([RetinaStripCache.reuseTag, UInt8(slot >> 8), UInt8(slot & 0xFF)]))
                        continue
                    }
                    // An in-place strip still gets the frame-wide scroll hint tried (with its zero vote, so no search):
                    // a low-contrast page scrolling under the hint looks like a fade to the sampler.
                    var motionPlan: RetinaMotion.Plan?
                    if !rows.isEmpty, !inPlace[i] || hint != nil {
                        motionPlan = RetinaMotion.plan(dst, index: i, rows: rows, hint: hint,
                                                       estimated: useVotes || inPlace[i] ? votes[i] : nil)
                    }
                    // A strip that a motion record cannot mostly copy (more than `photoFirstTiles` of its 40 tiles would
                    // be residuals) and that the photo codec wins on samples is a picture in motion: take the photo
                    // record without computing the motion residual and its LZ4, a third of the encoder's CPU on
                    // full-screen video for a record that then lost to the photo one. At 12 tiles this also covers a
                    // video in a window from 1920 pixels wide, whose strips the motion record used to carry as LZ4
                    // residuals at twice the size (2560 x 1440 window: 10.0 against 5.4 MB per frame). Measured down
                    // to 4: below 8, sideways scrolls start losing strips to the photo record and grow.
                    var photoTried = false
                    if (motionPlan?.dirtyTiles ?? Int.max) > Self.photoFirstTiles, let photoLayout, Self.photoFirst {
                        photoTried = true
                        if let record = Self.photoRecord(dst, old: old, layout: photoLayout, work: work) {
                            out[i] = wrap(record)
                            continue
                        }
                    }
                    let motion = motionPlan.flatMap {
                        RetinaMotion.encode(dst, index: i, rows: rows, plan: $0, scratch: &work.residual, output: &work.output)
                    }
                    // A motion record with at most half its tiles dirty is kept without trying the full-strip
                    // filters: that trial (filter + LZ4 of 1.3 MB) rarely wins and dominated scroll encode time.
                    // A large one (a narrower video window) is still measured against the photo record; below
                    // `photoRivalBytes` the photo record of a whole strip cannot win and trying it doubled the
                    // CPU of plain scrolls.
                    if let motion, motion.count < 2048 || RetinaMotion.dirtyTiles(motion) <= 20 {
                        if motion.count >= Self.photoRivalBytes, !photoTried, let photoLayout, Self.photoFirst,
                           let record = Self.photoRecord(dst, old: old, layout: photoLayout, work: work),
                           record.count < motion.count {
                            out[i] = wrap(record)
                        } else {
                            out[i] = wrap(motion)
                        }
                        continue
                    }
                    let photo = photoTried ? nil : photoLayout
                    let full = gpuChunks ? Self.encodeChunked(dst, old: old, work: work, photo: photo)
                        : Self.encodeStrip(dst, old: old, work: work, photo: photo)
                    if let motion, motion.count < full.count { out[i] = wrap(motion) } else { out[i] = wrap(full) }
                }
            }
        }
        // Commit encoder state only once the frame exists, so a throwing init cannot desync it from `number`.
        let frame = try F(number: number, mask: mask, strips: changed.map { payloads[$0]! })
        if photoLayout != nil {
            var count = 0
            for i in 0..<F.count {
                var photo = false
                if let s = payloads[i] {
                    let inner = s.count < F.stripBytes && s.first == RetinaStripCache.stashTag && s.count > 3 ? s[s.startIndex + 3] : s.first
                    photo = s.count < F.stripBytes && inner == RetinaPhoto.tag
                }
                // An unchanged strip keeps its mark: a paused or slower video is still a picture in motion.
                if payloads[i] != nil { wasPhoto[i] = photo }
                if photo { count += 1 }
            }
            lastPhotoStrips = count
        }
        if let cache {
            var reused = 0, stashed = [Int]()
            for i in changed {
                if let record = payloads[i], record.first == RetinaStripCache.stashTag { stashed.append(i) }
                if reuseSlot[i] >= 0 { cache.touch(reuseSlot[i]); reused += 1 }
            }
            // Mirror exactly the stashes that went out (a wrap can be skipped for an oversized inner record).
            for i in stashed {
                cache.commit(slot: stashSlot[i], from: prev + i * F.stripBytes, fingerprint: prevFP[i], originStrip: i)
            }
            for i in changed {
                prevFP[i] = newFP[i]
                lastChanged[i] = now
            }
            lastCacheStats = (reused, stashed.count)
        }
        self.hasPrev = true
        lastMask = mask
        current ^= 1
        number &+= 1
        return frame
    }

    /// Chunked record (`RetinaChunked`), or the raw strip when it cannot be smaller.
    private static func encodeChunked(_ strip: UnsafeRawPointer, old: UnsafeRawPointer?, work: Scratch, photo: Int32?) -> Data {
        if let photo, let plan = photoPlan(strip, old: old, over: StripFilter.choose(strip, old: old), layout: photo, work: work),
           let record = encodePhoto(strip, plan: plan, work: work) { return record }
        let n = work.residual.withUnsafeMutableBytes { residual in
            work.output.withUnsafeMutableBytes { output in
                RetinaChunked.encode(strip, old: old, residual: residual.baseAddress!, output: output.baseAddress!,
                                     capacity: output.count, scratch: work.lz4)
            }
        }
        if let n { return work.output.withUnsafeBytes { copiedData($0.baseAddress!, count: n) } }
        return copiedData(strip, count: F.stripBytes)
    }

    /// Filter (plain / horizontal / temporal) + LZ4 of one strip, or the raw strip when LZ4 cannot shrink it.
    private static func encodeStrip(_ strip: UnsafeRawPointer, old: UnsafeRawPointer?, work: Scratch, photo: Int32?) -> Data {
        let filter = StripFilter.choose(strip, old: old)
        if let photo, let plan = photoPlan(strip, old: old, over: filter, layout: photo, work: work),
           let record = encodePhoto(strip, plan: plan, work: work) { return record }
        let n = work.output.withUnsafeMutableBytes { dst -> Int in
            let destination = dst.bindMemory(to: UInt8.self).baseAddress!
            destination[0] = filter.rawValue
            func compress(_ ptr: UnsafeRawPointer) -> Int {
                compression_encode_buffer(destination + 1, F.stripBytes - 2, ptr.assumingMemoryBound(to: UInt8.self),
                                          F.stripBytes, nil, COMPRESSION_LZ4)
            }
            if filter == .plain { return compress(strip) }
            return work.residual.withUnsafeMutableBytes { tmp in
                filter.apply(strip, dst: tmp.baseAddress!, prior: filter == .temporal ? old : nil, priorPitch: F.pitch,
                             outputPitch: F.pitch, decoding: false)
                return compress(tmp.baseAddress!)
            }
        }
        if n > 0 { return work.output.withUnsafeBytes { copiedData($0.baseAddress!, count: n + 1) } }
        return copiedData(strip, count: F.stripBytes)
    }

    /// How to write a strip as a photo record: the codec's layout with its green bits, and whether the codec is fed
    /// the strip's rank words (record layout 3) instead of its pixels.
    private struct PhotoPlan {
        let mode: Int32, ranked: Bool
    }

    /// The photo record to write for this strip, or nil when `filter` + LZ4 is expected to do as well: the photo
    /// codec must win by at least 1/4 on four 4 KB samples spread over the strip (each sample coded both ways: ~3%
    /// of the strip's own encode). The margin covers what a 4 KB sample cannot show: over a whole strip LZ4 also
    /// matches repeats up to 64 KB back. At 1/8 desktop switches grew 2%; at 1/3 crossfades lost most of their gain.
    /// The same samples, sized by colour field, choose the green bits. `layout` 3 asks for rank words where the strip
    /// allows them (at most 256 codes per field) and layout 2 elsewhere.
    private static func photoPlan(_ strip: UnsafeRawPointer, old: UnsafeRawPointer?, over filter: StripFilter, layout: Int32,
                                  work: Scratch) -> PhotoPlan? {
        let words = 1024, bytes = words * 4
        func position(_ k: Int) -> Int { (8 + 16 * k) * F.pitch + (512 + k * 1024) * 4 }
        var other = 0
        work.residual.withUnsafeMutableBytes { tmp in
            work.output.withUnsafeMutableBytes { out in
                let sample = tmp.baseAddress!, packed = out.bindMemory(to: UInt8.self).baseAddress!
                func size(_ p: UnsafeRawPointer) -> Int {
                    let n = compression_encode_buffer(packed, bytes, p.assumingMemoryBound(to: UInt8.self), bytes, work.lz4,
                                                      COMPRESSION_LZ4_RAW)
                    return n == 0 ? bytes : n
                }
                for k in 0..<4 {
                    let at = position(k)
                    let cur = strip + at
                    switch filter {
                    case .plain:
                        other += size(cur)
                    case .horizontal:
                        for i in stride(from: 0, to: bytes, by: 16) {
                            let d = cur.loadUnaligned(fromByteOffset: i, as: SIMD4<UInt32>.self)
                                &- cur.loadUnaligned(fromByteOffset: i - 16, as: SIMD4<UInt32>.self)
                            sample.storeBytes(of: d, toByteOffset: i, as: SIMD4<UInt32>.self)
                        }
                        other += size(sample)
                    case .temporal:
                        guard let old else { other += bytes; break }
                        for i in stride(from: 0, to: bytes, by: 16) {
                            let d = cur.loadUnaligned(fromByteOffset: i, as: SIMD4<UInt32>.self)
                                &- old.loadUnaligned(fromByteOffset: at + i, as: SIMD4<UInt32>.self)
                            sample.storeBytes(of: d, toByteOffset: i, as: SIMD4<UInt32>.self)
                        }
                        other += size(sample)
                    }
                }
            }
        }
        /// The four samples through the photo codec: their size with the better green bits, and those bits.
        func photo(_ base: UnsafeRawPointer, _ layout: Int32) -> (size: Int, green: Int32) {
            if layout == 0 {
                var total = 0
                for k in 0..<4 {
                    let cur = base + position(k)
                    let coded = retina_photo_sample(cur, cur - F.pitch, words, layout)
                    total += coded > 0 ? min(coded, bytes) : bytes
                }
                return (total, 0)
            }
            var sum = (0, 0, 0, 0, 0, 0)
            for k in 0..<4 {
                var part = (0, 0, 0, 0, 0, 0)
                let cur = base + position(k)
                let status = withUnsafeMutablePointer(to: &part) {
                    $0.withMemoryRebound(to: Int.self, capacity: 6) {
                        retina_photo_sample_fields(cur, cur - F.pitch, words, layout, $0)
                    }
                }
                guard status == 0 else { return (4 * bytes, 0) }
                sum.0 += part.0; sum.1 += part.1; sum.2 += part.2; sum.3 += part.3; sum.4 += part.4; sum.5 += part.5
            }
            let blue = sum.3 < sum.0, red = sum.4 < sum.2
            let size = sum.1 + sum.5 + (blue ? sum.3 : sum.0) + (red ? sum.4 : sum.2)
            return (min(size, 4 * bytes), (blue ? 16 : 0) | (red ? 32 : 0))
        }
        func wins(_ size: Int) -> Bool { size * 4 < other * 3 }
        guard layout == 3 else {
            let plain = photo(strip, layout)
            return wins(plain.size) ? PhotoPlan(mode: layout | plain.green, ranked: false) : nil
        }
        // Rank words take a pass over the whole strip, and are about a fifth smaller than layout 2: no need to make
        // them when layout 2 is not even level with the other filter.
        let plain = photo(strip, 2)
        guard plain.size < other else { return nil }
        guard let ranks = work.rank(strip) else {
            return wins(plain.size) ? PhotoPlan(mode: 2 | plain.green, ranked: false) : nil
        }
        // The table of codes is 384 bytes a strip, 5 at the scale of the samples (1/80 of the strip).
        let ranked = photo(ranks, 1)
        return wins(ranked.size + 5) ? PhotoPlan(mode: 1 | ranked.green, ranked: true) : nil
    }

    /// `PHOTO_LAST=1` (benches): the order before, motion record first and the photo record only as its rival.
    private static let photoFirst = ProcessInfo.processInfo.environment["PHOTO_LAST"] == nil
    private static let photoFirstTiles = 12, photoRivalBytes = 64 << 10

    /// The photo record when the samples say it beats the word-wise filter + LZ4 (`photoPlan`), else nil.
    private static func photoRecord(_ strip: UnsafeRawPointer, old: UnsafeRawPointer?, layout: Int32, work: Scratch) -> Data? {
        guard let plan = photoPlan(strip, old: old, over: StripFilter.choose(strip, old: old), layout: layout, work: work)
        else { return nil }
        return encodePhoto(strip, plan: plan, work: work)
    }

    /// Photo record (`RetinaPhoto`), or nil when it would not be smaller than the raw strip.
    private static func encodePhoto(_ strip: UnsafeRawPointer, plan: PhotoPlan, work: Scratch) -> Data? {
        let n = work.output.withUnsafeMutableBytes { output -> Int? in
            if plan.ranked, let ranks = work.ranks {
                return RetinaPhoto.encode(ranks, layout: plan.mode, table: work.table, output: output.baseAddress!,
                                          capacity: output.count)
            }
            return RetinaPhoto.encode(strip, layout: plan.mode, output: output.baseAddress!, capacity: output.count)
        }
        return n.map { n in work.output.withUnsafeBytes { copiedData($0.baseAddress!, count: n) } }
    }
}

public final class RetinaDecoder {
    private var previous: CVPixelBuffer?
    private var pool: CVPixelBufferPool?
    private var next: UInt64 = 0
    private let cacheSlots: Int
    private var cache: UnsafeMutableRawPointer?
    private var cacheValid: [Bool]
    private let depth8: Bool
    /// `stripCacheSlots` > 0 accepts REUSE/STASH records (`RetinaStripCache`); `depth8` makes 8-bit BGRA buffers.
    public init(stripCacheSlots: Int = 0, depth8: Bool = false) {
        self.depth8 = depth8
        cacheSlots = max(0, min(stripCacheSlots, Int(UInt16.max)))
        cacheValid = [Bool](repeating: false, count: cacheSlots)
    }
    deinit { if let cache { free(cache) } }
    public func decode(_ frame: RetinaFrame) throws -> CVPixelBuffer {
        typealias F = RetinaFrame
        guard frame.number == next, previous != nil || frame.mask == F.fullMask else { throw VideoError.invalidFrame }
        if pool == nil {
            let attrs: [CFString: Any] = [
                kCVPixelBufferWidthKey: F.width, kCVPixelBufferHeightKey: F.height,
                kCVPixelBufferPixelFormatTypeKey: F.pixelFormat(depth8: depth8),
                kCVPixelBufferIOSurfacePropertiesKey: [:], kCVPixelBufferMetalCompatibilityKey: true,
            ]
            guard CVPixelBufferPoolCreate(nil, nil, attrs as CFDictionary, &pool) == 0 else {
                throw VideoError.invalidFrame
            }
        }
        var allocation: CVPixelBuffer?
        guard let pool, CVPixelBufferPoolCreatePixelBuffer(nil, pool, &allocation) == 0, let result = allocation else {
            throw VideoError.invalidFrame
        }
        CVBufferSetAttachment(
            result, kCVImageBufferCGColorSpaceKey, CGColorSpace(name: CGColorSpace.displayP3)!, .shouldPropagate)
        guard CVPixelBufferLockBaseAddress(result, []) == 0 else { throw VideoError.invalidFrame }
        defer { CVPixelBufferUnlockBaseAddress(result, []) }
        if let previous, CVPixelBufferLockBaseAddress(previous, .readOnly) != 0 { throw VideoError.invalidFrame }
        let old = previous
        defer { if let old { CVPixelBufferUnlockBaseAddress(old, .readOnly) } }
        let pitch = CVPixelBufferGetBytesPerRow(result)
        guard let base = CVPixelBufferGetBaseAddress(result), pitch >= F.pitch else { throw VideoError.invalidFrame }
        let oldBase = old.flatMap(CVPixelBufferGetBaseAddress)
        let oldPitch = old.map(CVPixelBufferGetBytesPerRow) ?? 0
        var records = frame.strips.makeIterator()
        var scratch = Data(count: F.stripBytes + 1)
        if cacheSlots > 0, cache == nil {
            var memory: UnsafeMutableRawPointer?
            guard posix_memalign(&memory, 16384, cacheSlots * F.stripBytes) == 0, let memory else {
                throw VideoError.invalidFrame
            }
            cache = memory
        }
        var stashes = [(strip: Int, slot: Int)](), stashed = Set<Int>(), reused = Set<Int>()
        for i in 0..<F.count {
            let dst = base.advanced(by: i * F.rows * pitch)
            func copy(_ src: UnsafeRawPointer, sourcePitch: Int) {
                if sourcePitch == F.pitch && pitch == F.pitch {
                    memcpy(dst, src, F.stripBytes)
                } else {
                    for y in 0..<F.rows {
                        memcpy(dst.advanced(by: y * pitch), src.advanced(by: y * sourcePitch), F.pitch)
                    }
                }
            }
            if frame.mask & (1 << i) == 0 {
                guard let oldBase else { throw VideoError.invalidFrame }
                copy(oldBase.advanced(by: i * F.rows * oldPitch), sourcePitch: oldPitch)
                continue
            }
            guard let strip = records.next(), (1...F.stripBytes).contains(strip.count) else {
                throw VideoError.invalidFrame
            }
            try strip.withUnsafeBytes { whole in
                if strip.count == F.stripBytes {
                    copy(whole.baseAddress!, sourcePitch: F.pitch)
                    return
                }
                var input = whole
                if input[0] == RetinaStripCache.stashTag {
                    guard cache != nil, oldBase != nil, input.count >= 4 else { throw VideoError.invalidFrame }
                    let slot = RetinaStripCache.slot(input)
                    guard slot < cacheSlots, stashed.insert(slot).inserted else { throw VideoError.invalidFrame }
                    input = UnsafeRawBufferPointer(rebasing: input[3...])
                    guard input[0] != RetinaStripCache.stashTag else { throw VideoError.invalidFrame }
                    stashes.append((i, slot))
                }
                if input[0] == RetinaStripCache.reuseTag {
                    guard let cache, input.count == 3 else { throw VideoError.invalidFrame }
                    let slot = RetinaStripCache.slot(input)
                    guard slot < cacheSlots, cacheValid[slot], !stashed.contains(slot) else { throw VideoError.invalidFrame }
                    reused.insert(slot)
                    copy(cache + slot * F.stripBytes, sourcePitch: F.pitch)
                    return
                }
                if input[0] == RetinaMotion.tag {
                    guard let oldBase else { throw VideoError.invalidFrame }
                    try RetinaMotion.decode(input, index: i, prior: oldBase, priorPitch: oldPitch,
                        dst: dst, pitch: pitch, scratch: &scratch)
                    return
                }
                if input[0] == RetinaChunked.tag {
                    // Packed working copies (the reference favours clarity over speed).
                    var packedPrior: [UInt8]? = nil
                    if let oldBase {
                        var p = [UInt8](repeating: 0, count: F.stripBytes)
                        p.withUnsafeMutableBytes { out in
                            for y in 0..<F.rows {
                                memcpy(out.baseAddress! + y * F.pitch, oldBase + (i * F.rows + y) * oldPitch, F.pitch)
                            }
                        }
                        packedPrior = p
                    }
                    var packed = [UInt8](repeating: 0, count: F.stripBytes), work = [UInt8](repeating: 0, count: F.stripBytes)
                    try packed.withUnsafeMutableBytes { out in
                        try work.withUnsafeMutableBytes { tmp in
                            if let packedPrior {
                                try packedPrior.withUnsafeBytes {
                                    try RetinaChunked.decode(input, prior: $0.baseAddress!, dst: out.baseAddress!,
                                                             scratch: tmp.baseAddress!)
                                }
                            } else {
                                try RetinaChunked.decode(input, prior: nil, dst: out.baseAddress!, scratch: tmp.baseAddress!)
                            }
                        }
                        copy(UnsafeRawPointer(out.baseAddress!), sourcePitch: F.pitch)
                    }
                    return
                }
                if input[0] == RetinaPhoto.tag {
                    var packed = [UInt8](repeating: 0, count: F.stripBytes)
                    let ok = packed.withUnsafeMutableBytes { RetinaPhoto.decode(input, dst: $0.baseAddress!) }
                    guard ok else { throw VideoError.invalidFrame }
                    packed.withUnsafeBytes { copy($0.baseAddress!, sourcePitch: F.pitch) }
                    return
                }
                guard input.count > 1, let filter = StripFilter(rawValue: input[0]),
                    filter != .temporal || oldBase != nil
                else { throw VideoError.invalidFrame }
                try scratch.withUnsafeMutableBytes { tmp in
                    let n = compression_decode_buffer(
                        tmp.bindMemory(to: UInt8.self).baseAddress!, F.stripBytes + 1,
                        input.bindMemory(to: UInt8.self).baseAddress! + 1, input.count - 1, nil, COMPRESSION_LZ4)
                    guard n == F.stripBytes else { throw VideoError.invalidFrame }
                    if filter == .plain {
                        copy(tmp.baseAddress!, sourcePitch: F.pitch)
                    } else {
                        filter.apply(
                            tmp.baseAddress!, dst: dst, prior: oldBase?.advanced(by: i * F.rows * oldPitch),
                            priorPitch: oldPitch, outputPitch: pitch, decoding: true)
                    }
                }
            }
        }
        // Stashes copy the PRIOR frame's strips, so they can land after the loop (no slot is stashed and reused).
        guard stashed.isDisjoint(with: reused) else { throw VideoError.invalidFrame }
        if let cache, let oldBase {
            for (strip, slot) in stashes {
                let src = oldBase.advanced(by: strip * F.rows * oldPitch), dst = cache + slot * F.stripBytes
                if oldPitch == F.pitch { memcpy(dst, src, F.stripBytes) }
                else { for y in 0..<F.rows { memcpy(dst + y * F.pitch, src + y * oldPitch, F.pitch) } }
                cacheValid[slot] = true
            }
        }
        previous = result
        next &+= 1
        return result
    }
}

/// Marks a decoder buffer as read by GPU work, so the decoder does not rewrite it while a copy is in flight.
public final class RetinaFrameToken: NSObject {
    public let base: UnsafeMutableRawPointer
    public let length: Int
    private let condition = NSCondition()
    private var inFlight = 0
    init(base: UnsafeMutableRawPointer, length: Int) {
        self.base = base
        self.length = length
    }
    public func begin() { condition.lock(); inFlight += 1; condition.unlock() }
    public func end() {
        condition.lock()
        inFlight -= 1
        if inFlight == 0 { condition.broadcast() }
        condition.unlock()
    }
    /// Blocks until no GPU copy reads this buffer. No timeout: rewriting memory the GPU is still copying would put
    /// a mixed frame on screen, and completion handlers always run.
    func waitIdle() {
        condition.lock()
        while inFlight > 0 { condition.wait() }
        condition.unlock()
    }
    /// A GPU view of `base`, created by the consumer and kept for the buffer's lifetime.
    public var gpuBuffer: AnyObject?
}

/// Viewer fast path. Two persistent page-aligned buffers alternate; only strips that changed in this frame are decoded
/// (in parallel), and strips that changed only in the previous frame are carried over. The returned buffer carries
/// `maskKey` (dirty strips) and `tokenKey` (the buffer's memory) so the surface can DMA just those strips into its
/// VRAM copy of the screen.
public final class RetinaFastDecoder {
    public static let maskKey = "net.dualscreen.retina.dirtyMask" as CFString
    public static let tokenKey = "net.dualscreen.retina.token" as CFString
    private var buffers: [(pixel: CVPixelBuffer, token: RetinaFrameToken)] = []
    private var index = 0
    private var next: UInt64 = 0
    private var lastMask: UInt64 = 0
    /// Per-worker decode scratch, allocated once: zero-filling 4 × 1.3 MB on every frame cost the 2017 iMac.
    private final class ScratchBox { var data = Data(count: RetinaFrame.stripBytes + 1) }
    private var scratch: [ScratchBox] = []
    public private(set) var lastDecodeMilliseconds = 0.0
    private let depth8: Bool
    public init(depth8: Bool = false) { self.depth8 = depth8 }

    private static func makeBuffer(depth8: Bool) throws -> (CVPixelBuffer, RetinaFrameToken) {
        typealias F = RetinaFrame
        let length = F.pitch * F.height
        var memory: UnsafeMutableRawPointer?
        guard posix_memalign(&memory, 16384, length) == 0, let memory else { throw VideoError.invalidFrame }
        memset(memory, 0, length)
        var pixel: CVPixelBuffer?
        // The pixel buffer owns the memory and frees it when the last reference (decoder, surface, GPU) goes.
        guard CVPixelBufferCreateWithBytes(nil, F.width, F.height, F.pixelFormat(depth8: depth8), memory, F.pitch,
                                           { _, base in if let base { free(UnsafeMutableRawPointer(mutating: base)) } }, nil, nil,
                                           &pixel) == kCVReturnSuccess, let pixel
        else { free(memory); throw VideoError.invalidFrame }
        CVBufferSetAttachment(
            pixel, kCVImageBufferCGColorSpaceKey, CGColorSpace(name: CGColorSpace.displayP3)!, .shouldPropagate)
        let token = RetinaFrameToken(base: memory, length: length)
        CVBufferSetAttachment(pixel, tokenKey, token, .shouldNotPropagate)
        return (pixel, token)
    }

    public func decode(_ frame: RetinaFrame) throws -> CVPixelBuffer {
        typealias F = RetinaFrame
        let start = DispatchTime.now().uptimeNanoseconds
        guard frame.number == next, next > 0 || frame.mask == F.fullMask else { throw VideoError.invalidFrame }
        if buffers.isEmpty {
            let a = try Self.makeBuffer(depth8: depth8), b = try Self.makeBuffer(depth8: depth8)
            buffers = [(a.0, a.1), (b.0, b.1)]
        }
        let dst = buffers[index].pixel, src = buffers[index ^ 1].pixel
        // The surface's GPU copy out of this buffer (two frames back) must finish before it is rewritten.
        buffers[index].token.waitIdle()
        guard CVPixelBufferLockBaseAddress(dst, []) == kCVReturnSuccess else { throw VideoError.invalidFrame }
        defer { CVPixelBufferUnlockBaseAddress(dst, []) }
        guard CVPixelBufferLockBaseAddress(src, .readOnly) == kCVReturnSuccess else { throw VideoError.invalidFrame }
        defer { CVPixelBufferUnlockBaseAddress(src, .readOnly) }
        let pitch = CVPixelBufferGetBytesPerRow(dst), oldPitch = CVPixelBufferGetBytesPerRow(src)
        guard let base = CVPixelBufferGetBaseAddress(dst), let srcBase = CVPixelBufferGetBaseAddress(src),
            pitch >= F.pitch, oldPitch >= F.pitch
        else { throw VideoError.invalidFrame }
        let oldBase: UnsafeMutableRawPointer? = next > 0 ? srcBase : nil
        // dst still holds frame n-2: the strips that changed in frame n-1 (and not now) are carried over from src,
        // in parallel with the decode (disjoint strips).
        var carried = [Int]()
        if oldBase != nil {
            let carry = lastMask & ~frame.mask
            for i in 0..<F.count where carry & (1 << UInt64(i)) != 0 { carried.append(i) }
        }
        var jobs = [(index: Int, strip: Data)]()
        var records = frame.strips.makeIterator()
        for i in 0..<F.count where frame.mask & (1 << UInt64(i)) != 0 {
            guard let strip = records.next() else { throw VideoError.invalidFrame }
            jobs.append((i, strip))
        }
        let workers = max(1, min(ProcessInfo.processInfo.activeProcessorCount, max(jobs.count, carried.count), 4))
        while scratch.count < workers { scratch.append(ScratchBox()) }
        let pool = scratch
        let failure = NSLock()
        var failed = false
        DispatchQueue.concurrentPerform(iterations: workers) { worker in
            if let oldBase {
                for slot in stride(from: worker, to: carried.count, by: workers) {
                    let i = carried[slot]
                    let d = base.advanced(by: i * F.rows * pitch), s = oldBase.advanced(by: i * F.rows * oldPitch)
                    if pitch == F.pitch && oldPitch == F.pitch { memcpy(d, s, F.stripBytes) } else {
                        for y in 0..<F.rows { memcpy(d.advanced(by: y * pitch), s.advanced(by: y * oldPitch), F.pitch) }
                    }
                }
            }
            let box = pool[worker]
            for slot in stride(from: worker, to: jobs.count, by: workers) {
                let job = jobs[slot]
                do {
                    try Self.decodeStrip(job.strip, index: job.index, dst: base.advanced(by: job.index * F.rows * pitch),
                                         pitch: pitch, oldBase: oldBase, oldPitch: oldPitch, scratch: &box.data)
                } catch {
                    failure.lock(); failed = true; failure.unlock()
                    return
                }
            }
        }
        if failed { throw VideoError.invalidFrame }
        CVBufferSetAttachment(dst, Self.maskKey, NSNumber(value: frame.mask), .shouldNotPropagate)
        lastMask = frame.mask
        index ^= 1
        next &+= 1
        lastDecodeMilliseconds = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        return dst
    }

    private static func decodeStrip(
        _ strip: Data, index i: Int, dst: UnsafeMutableRawPointer, pitch: Int,
        oldBase: UnsafeMutableRawPointer?, oldPitch: Int, scratch: inout Data
    ) throws {
        typealias F = RetinaFrame
        guard (1...F.stripBytes).contains(strip.count) else { throw VideoError.invalidFrame }
        func copy(_ src: UnsafeRawPointer, sourcePitch: Int) {
            if sourcePitch == F.pitch && pitch == F.pitch { memcpy(dst, src, F.stripBytes) } else {
                for y in 0..<F.rows { memcpy(dst.advanced(by: y * pitch), src.advanced(by: y * sourcePitch), F.pitch) }
            }
        }
        try strip.withUnsafeBytes { input in
            if strip.count == F.stripBytes {
                copy(input.baseAddress!, sourcePitch: F.pitch)
                return
            }
            if input[0] == RetinaMotion.tag {
                guard let oldBase else { throw VideoError.invalidFrame }
                try RetinaMotion.decode(input, index: i, prior: oldBase, priorPitch: oldPitch,
                    dst: dst, pitch: pitch, scratch: &scratch)
                return
            }
            if input[0] == RetinaPhoto.tag {
                var packed = [UInt8](repeating: 0, count: F.stripBytes)
                let ok = packed.withUnsafeMutableBytes { RetinaPhoto.decode(input, dst: $0.baseAddress!) }
                guard ok else { throw VideoError.invalidFrame }
                packed.withUnsafeBytes { copy($0.baseAddress!, sourcePitch: F.pitch) }
                return
            }
            guard strip.count > 1, let filter = StripFilter(rawValue: input[0]),
                filter != .temporal || oldBase != nil
            else { throw VideoError.invalidFrame }
            try scratch.withUnsafeMutableBytes { tmp in
                let n = compression_decode_buffer(
                    tmp.bindMemory(to: UInt8.self).baseAddress!, F.stripBytes + 1,
                    input.bindMemory(to: UInt8.self).baseAddress! + 1, strip.count - 1, nil, COMPRESSION_LZ4)
                guard n == F.stripBytes else { throw VideoError.invalidFrame }
                if filter == .plain {
                    copy(tmp.baseAddress!, sourcePitch: F.pitch)
                } else {
                    filter.apply(
                        tmp.baseAddress!, dst: dst, prior: oldBase?.advanced(by: i * F.rows * oldPitch),
                        priorPitch: oldPitch, outputPitch: pitch, decoding: true)
                }
            }
        }
    }
}
