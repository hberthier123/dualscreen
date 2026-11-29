import CRetinaPhoto
import Compression
import CoreGraphics
import CoreVideo
import Foundation
import ImageIO
import Metal

/// SDR Display P3, packed little-endian RGB10. Each bit denotes 64 complete scanlines.
public struct RetinaFrame: Sendable {
    public static let width = 5120, height = 2880, rows = 64
    public static let pitch = width * 4, stripBytes = pitch * rows, count = height / rows
    public static let fullMask = (UInt64(1) << count) - 1
    /// Optional `NSNumber` (UInt64 45-bit strip mask) attached by `DesktopStream` from `SCStreamFrameInfo.dirtyRects`.
    public static let dirtyMaskKey: CFString = "net.dualscreen.retina.dirtyMask" as CFString
    /// Set by `DesktopStream` while it offers the last capture a second time for the settling scan: a full scan of
    /// a picture that has stopped changing. What it finds is sent, and is not a sign that the picture moves.
    public static let settleKey: CFString = "net.dualscreen.retina.settle" as CFString
    public let number: UInt64, mask: UInt64
    public let strips: [Data]
    static let headerBytes = 20
    fileprivate(set) var packedWire: DispatchData?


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

    /// GPU photo staging uses word offsets from the start of the strip. The block table lets a
    /// whole Metal threadgroup skip an empty first-piece block. The group table gives the offset
    /// and plane mask for each 128 pixels. Each present plane contributes four adjacent words.
    static let blocksPerPiece = chunkWords / Int(RETINA_PHOTO_BLOCK)
    static let groupPixels = Int(RETINA_PHOTO_GROUP_PIXELS)
    static let groupsPerPiece = chunkWords / groupPixels
    public static let regionTable = 0
    public static let regionLUT = regionTable + 2 * count * blocksPerPiece
    static let groupTable = regionLUT + Int(RETINA_PHOTO_LUT)
    public static let regionPlanes = groupTable + 2 * count * groupsPerPiece
    public static let regionBytes = (regionPlanes + count * chunkWords) * 4

    /// A photo record into that form at `region` (`regionBytes` of room, 32-byte aligned, write-only memory is
    /// fine). Returns the bytes used, or nil for an invalid record.
    static func unpack(_ record: UnsafeRawBufferPointer, region: UnsafeMutableRawPointer) -> Int? {
        guard rows == 2, record.count >= headerBytes, record[0] == tag, Int(record[2]) == rows, Int(record[3]) == count
        else { return nil }
        let input = record.baseAddress!, layout = Int32(record[1]), base = layout & 15, green = layout & 0x30
        guard layout < 64, base <= 3, base != 0 || green == 0 else { return nil }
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
            let written = retina_photo_grouped_planes(input + at, n, chunkWords, n == chunkBytes ? 0 : 1,
                words + used, UInt32(used), words + regionTable + 2 * blocksPerPiece * c,
                words + groupTable + 2 * groupsPerPiece * c)
            guard written >= 0 else { return nil }
            used += written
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
    public static let phaseReuseTag: UInt8 = 11
    public static let defaultSlots = 128
    /// Keeps `3 + inner.count < stripBytes`, so a STASH record is never mistaken for a raw strip.
    static let maxStashInnerBytes = RetinaFrame.stripBytes - 4

    /// Deterministic 32-bit fingerprint of one 5120-pixel strip row (matches GPU `enc_row_fp32` bit-for-bit).
    static func rowFingerprint32(_ row: UnsafeRawPointer) -> UInt32 {
        var h: UInt32 = 0x811C_9DC5
        for k in 0..<64 {
            let x = k &* 80 &+ ((k &* 13) % 79)
            h ^= row.loadUnaligned(fromByteOffset: x &* 4, as: UInt32.self)
            h &*= 0x9E37_79B1
            h ^= h >> 16
        }
        h &*= 0x85EB_CA6B
        h ^= h >> 13
        h &*= 0xC2B2_AE35
        return h ^ (h >> 16)
    }

    static func packPhaseReuse(rA: Int, slotA: Int, slotB: Int) -> Data {
        Data([
            phaseReuseTag,
            UInt8(rA),
            UInt8((slotA >> 8) & 0xFF), UInt8(slotA & 0xFF),
            UInt8((slotB >> 8) & 0xFF), UInt8(slotB & 0xFF),
        ])
    }

    static func parsePhaseReuse(_ record: UnsafeRawBufferPointer) -> (rA: Int, slotA: Int, slotB: Int)? {
        guard record.count == 6, record[0] == phaseReuseTag else { return nil }
        let rA = Int(record[1])
        guard rA >= 1, rA < RetinaFrame.rows else { return nil }
        return (rA, Int(record[2]) << 8 | Int(record[3]), Int(record[4]) << 8 | Int(record[5]))
    }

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
    var rawStorage: UnsafeMutableRawPointer { storage }
    var storageBytes: Int { count * F.stripBytes }
    private(set) var version: UInt64 = 0
    private(set) var fingerprints: [UInt64]
    private(set) var rowFingerprints: [UInt32]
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
        rowFingerprints = [UInt32](repeating: 0, count: slots * F.rows)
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
    /// Two-slot vertical phase reuse across cached strips (`dst[0..<rA] = slotA[(64-rA)..<64]`,
    /// `dst[rA..<64] = slotB[0..<(64-rA)]`). Read-only against committed slots.
    func findPhaseMatch(_ base: UnsafeRawPointer, pitch: Int) -> (rA: Int, slotA: Int, slotB: Int)? {
        let fp0 = RetinaStripCache.rowFingerprint32(base)
        let fpEnd = RetinaStripCache.rowFingerprint32(base + (F.rows - 1) * pitch)
        for slotA in 0..<count where valid[slotA] {
            let baseA = slotA * F.rows
            for kA in 1..<F.rows where rowFingerprints[baseA + kA] == fp0 {
                let rA = F.rows - kA
                let kB = rA > 0 ? F.rows - rA - 1 : 0
                let fpSplitEnd = RetinaStripCache.rowFingerprint32(base + (rA - 1) * pitch)
                guard rowFingerprints[baseA + F.rows - 1] == fpSplitEnd else { continue }
                let fpSplitNext = RetinaStripCache.rowFingerprint32(base + rA * pitch)
                var candidateB = -1
                for slotB in 0..<count where valid[slotB] {
                    let baseB = slotB * F.rows
                    if rowFingerprints[baseB + kB] == fpEnd && rowFingerprints[baseB] == fpSplitNext {
                        candidateB = slotB; break
                    }
                }
                guard candidateB >= 0 else { continue }
                let ptrA = UnsafeRawPointer(storage + slotA * F.stripBytes)
                var matchA = true
                for y in 0..<rA {
                    if memcmp(base + y * pitch, ptrA + (kA + y) * F.pitch, F.pitch) != 0 {
                        matchA = false; break
                    }
                }
                guard matchA else { continue }
                for slotB in candidateB..<count where valid[slotB] {
                    let baseB = slotB * F.rows
                    guard rowFingerprints[baseB + kB] == fpEnd, rowFingerprints[baseB] == fpSplitNext else { continue }
                    let ptrB = UnsafeRawPointer(storage + slotB * F.stripBytes)
                    var matchB = true
                    for y in 0..<(F.rows - rA) {
                        if memcmp(base + (rA + y) * pitch, ptrB + y * F.pitch, F.pitch) != 0 {
                            matchB = false; break
                        }
                    }
                    if matchB { return (rA, slotA, slotB) }
                }
            }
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
        let dst = storage + slot * F.stripBytes
        memcpy(dst, strip, F.stripBytes)
        let fpBase = slot * F.rows
        for y in 0..<F.rows {
            rowFingerprints[fpBase + y] = RetinaStripCache.rowFingerprint32(UnsafeRawPointer(dst) + y * F.pitch)
        }
        clock &+= 1
        fingerprints[slot] = fingerprint
        valid[slot] = true
        lru[slot] = clock
        origin[slot] = originStrip
        version &+= 1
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

/// Reusable frame-level slab pool for GPU-compacted strips so 45 strips per frame share one pre-mapped buffer
/// instead of triggering 45 x 60 = 2,700 large malloc/munmap syscalls per second on full-screen 5K video.
private final class GPUStripArena: @unchecked Sendable {
    final class Slab {
        let buffer: MTLBuffer
        var capacity: Int { buffer.length }
        var base: UnsafeMutableRawPointer { buffer.contents() }
        init?(capacity: Int, device: MTLDevice) {
            guard let buffer = device.makeBuffer(length: capacity, options: .storageModeShared) else { return nil }
            self.buffer = buffer
        }
    }
    final class Lease {
        let slab: Slab
        let pool: GPUStripArena
        init(_ slab: Slab, _ pool: GPUStripArena) { self.slab = slab; self.pool = pool }
        deinit { pool.give(slab) }
    }
    private let lock = NSLock()
    private var available = [Slab]()
    func take(minCapacity: Int, device: MTLDevice) -> Lease? {
        lock.lock()
        let idx = available.firstIndex { $0.capacity >= minCapacity }
        let existing = idx.map { available.remove(at: $0) }
        lock.unlock()
        if let existing { return Lease(existing, self) }
        let cap = max(minCapacity, 16 << 20)
        guard let fresh = Slab(capacity: (cap + 16383) & ~16383, device: device) else { return nil }
        return Lease(fresh, self)
    }
    private func give(_ slab: Slab) {
        lock.lock()
        if available.count < 3 { available.append(slab) }
        lock.unlock()
    }
}

/// Hands out indices 0, 1, 2, ... to concurrent workers.
final class StripClaim: @unchecked Sendable {
    private let lock = NSLock()
    private var value = 0
    func next(below limit: Int) -> Int? {
        lock.lock()
        defer { lock.unlock() }
        guard value < limit else { return nil }
        value += 1
        return value - 1
    }
    /// Whether anything below `limit` is still unclaimed.
    func hasLeft(below limit: Int) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return value < limit
    }
}

/// How many threads a pass of the encoder gets (internal for its tests). Most of what the encoder does to a scrolled or lightly changed frame
/// is comparing and copying memory, and a thread per core does not finish that sooner: every core waits for the
/// same memory. A scrolling page took 1.7 ms on twelve threads and 13 ms of processor time, 2.1 ms on three and 7.
/// Pictures (video) are arithmetic and do divide. So a pass starts with as many threads as the last frame's thread
/// time per item says this one needs to finish in `target` ms, and a pass that is not done after `patience` ms (the
/// content just became heavier) gets every thread for the rest. Items are claimed one at a time, so which thread
/// does which, and how many there are, never changes what is produced.
final class RetinaPace {
    private let target: Double, patience: Double
    /// Thread milliseconds per item on the last pass (before any: a guess that gives the first pass every thread).
    private var cost = 4.0
    private(set) var last: (planned: Int, used: Int) = (0, 0)
    private(set) var lastThreadMs: Double = 0
    /// `target` 0: every pass on all its threads, as until 0.6.0.
    init(target: Double, patience: Double) {
        self.target = target.isFinite ? min(max(target, 0), 1000) : 0
        self.patience = patience.isFinite ? min(max(patience, 0), 1000) : 0
    }
    /// `interval`: the burst this pass belongs to (`retina_interval_begin`); every thread joins it while it works.
    func run(items: Int, limit: Int, minWorkers: Int = 1, interval: UnsafeMutableRawPointer? = nil, _ body: (_ worker: Int, _ item: Int) -> Void) {
        guard items > 0 else { lastThreadMs = 0; return }
        let limit = max(1, min(limit, items))
        let floor = max(1, min(limit, minWorkers))
        let wanted = target > 0 ? (cost * Double(items) / target).rounded(.up) : Double(limit)
        let planned = wanted >= Double(limit) ? limit : max(floor, Int(wanted))
        let claim = StripClaim()
        let start = DispatchTime.now().uptimeNanoseconds, deadline = UInt64(patience * 1e6)
        var busy = [UInt64](repeating: 0, count: limit)
        busy.withUnsafeMutableBufferPointer { busy in
            func work(_ worker: Int, impatient: Bool) {
                var token = retina_interval_token()
                let joined = interval != nil && retina_interval_join(interval, &token) == 0
                // A thread still joined when it goes back to its pool ends the process: leave on every way out.
                defer { if joined { retina_interval_leave(interval, &token) } }
                let began = DispatchTime.now().uptimeNanoseconds
                while !(impatient && DispatchTime.now().uptimeNanoseconds - start > deadline),
                      let item = claim.next(below: items) { body(worker, item) }
                busy[worker] += DispatchTime.now().uptimeNanoseconds - began
            }
            if planned <= 1 { work(0, impatient: limit > 1) }
            else { DispatchQueue.concurrentPerform(iterations: planned) { work($0, impatient: planned < limit) } }
            if planned < limit, claim.hasLeft(below: items) {
                DispatchQueue.concurrentPerform(iterations: limit) { work($0, impatient: false) }
                last = (planned, limit)
            } else {
                last = (planned, planned)
            }
        }
        // Quick to rise, slower to fall.
        let totalMs = Double(busy.reduce(0, +)) / 1e6
        lastThreadMs = totalMs
        let spent = totalMs / Double(items)
        cost = spent > cost ? spent : (cost + spent) / 2
    }
}

#if os(macOS)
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
    /// GPU change scan (`retina.gpuDiff`; NO_GPUDIFF=1 in benches), chosen per frame by `gpuPolicy`. On by default
    /// only without the work interval: inside one the processor compares a whole frame in about a millisecond, where
    /// the GPU's answer takes five to come back (and the wait was most of the encode time of a light frame).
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
    /// The scroll vectors of the last frames, newest first: guesses that let the motion search of the next frame
    /// drop its other candidates early (`RetinaMotion.estimate`). They change its cost, never its result.
    private var recentScrolls = [(x: Int, y: Int)]()
    private var gpuDiffStorage: RetinaGPUDiff?, gpuDiffTried = false
    private var gpuDiff: RetinaGPUDiff? {
        if !gpuDiffTried {
            gpuDiffTried = true
            gpuDiffStorage = gpuDiffEnabled ? RetinaGPUDiff() : nil
        }
        return gpuDiffStorage
    }
    private var gpuPolicy = RetinaGPUDiffPolicy()
    private enum GPUEncodeMode: String { case adaptive, always, efficient, off }
    /// Full Metal GPU encoder mode on Apple Silicon (`retina.gpuEncodeMode` / `RETINA_GPU_MODE`: `adaptive` default,
    /// `always`, `efficient` (what the host app registers), or `off`). `NO_GPUENC=1` or `retina.gpuEncode = NO` forces `off`.
    /// In `adaptive` mode, light desktop/typing/scrolling and post-idle wake frames run on the CPU work-interval path
    /// (~1.1–2.5 ms, avoiding the 4.5–8 ms warm GPU floor and 25–36 ms GPU power-rail wake spikes), while video,
    /// photo, windowed tile-masked chroma, and high-CPU-duty frames automatically run on the Metal GPU encoder.
    private let gpuEncodeMode: GPUEncodeMode
    private let gpuEncodeEnabled: Bool
    private var gpuModeActive = true
    private var gpuLightStreak = 0
    private var gpuPromotedForDuty = false
    private var cpuHighDutyStreak = 0
    private var gpuScrollCooldownUntil: Double = -1
    /// `efficient` mode: every frame runs on the Metal encoder (a 5K scroll costs ~15% of a core there against ~50%
    /// on the CPU path, whose tile compare and reference copy move ~180 MB a frame), except for two seconds after
    /// the GPU path ran slower than the frame interval allows for six frames in a row (someone else owns the GPU).
    private var gpuHoldoffUntil: Double = -1
    private var gpuSlowStreak = 0
    private static let efficientSlowMs = 14.0
    private static let efficientSmallStrips = 4
    private var rawPrevStale = false
    private var lastGPUEncodeAt: Double = -1
    private var lastGPUWarmAt: Double = -1
    private var gpuKeepaliveActive = false
    private var lastCPUEncodeAt: Double = -1
    private var cpuDutyEMA: Double = 0
    // Policy input can be replayed independently of the machine running the encoder.
    var cpuTimingSample: ((Double, Double) -> (wall: Double, workers: Double))?
    private var cpuMsEMA: Double?
    private var gpuEncoderStorage: RetinaGPUEncoder?, gpuEncoderTried = false
    private var gpuEncoder: RetinaGPUEncoder? {
        if !gpuEncoderTried {
            gpuEncoderTried = true
            gpuEncoderStorage = gpuEncodeEnabled ? RetinaGPUEncoder() : nil
        }
        return gpuEncoderStorage
    }
    private var gpuEncodePolicy = RetinaGPUEncodePolicy()
    private let gpuStripArena = GPUStripArena()
    private var gpuFrames = 0, gpuFormat: OSType = 0
    /// ScreenCaptureKit's dirty rectangles bound the change scan (`dirtyHint`). A full scan checks them on the
    /// first five hinted frames, then on every 60th and whenever a second has passed since the last full scan (so
    /// a quiet screen, a frame a second, is checked on every frame). A strip that changed outside the rectangles
    /// is sent by that same frame, and the hints are then left unused until `dirtyHintResumeAt`: 5 s, doubling
    /// with each miss inside ten minutes, up to five minutes. They used to stay off for the rest of the session,
    /// which sent every frame, also the unchanged ones, to the GPU.
    ///
    /// Not every such strip is a miss. macOS dithers its glass materials (a window's three buttons, a sidebar)
    /// anew whenever it composites them, without a dirty rectangle: some pixels of the material move by one
    /// step, which nobody sees. Every session met that within its first frames, and until 0.7.24 that one
    /// strip turned the hints off. A change of at most `hintNoiseSteps` steps per channel is counted as
    /// `dirtyHintNoise` and leaves the hints on: the scan that found it sends the strip all the same.
    /// Two steps up to 0.7.25. A day of work then showed fifteen misses, twelve of them of three or four steps
    /// in the same glass material near the bottom of the screen, and with each one doubling the pause the hints
    /// were off for up to five minutes at a time.
    private var dirtyHintResumeAt: Double = -1, dirtyHintFrames = 0
    private var lastFullScanAt: Double = -1, lastHintMissAt: Double = -1, hintMissStreak = 0
    static func hintNoiseSteps(depth8: Bool) -> Int { depth8 ? 1 : 4 }
    /// Verification scans that found a change outside the hint, and the last one, for the host log.
    public private(set) var dirtyHintMisses = 0
    public private(set) var lastDirtyHintMiss: (hint: UInt64, missed: UInt64, onGPU: Bool)?
    /// Verification scans whose only finds outside the hint were dither (see above), and the last one's strips.
    public private(set) var dirtyHintNoise = 0
    public private(set) var lastDirtyHintNoise: UInt64 = 0
    /// What the last miss looked like: where in its first strips the capture differs from the frame before.
    public private(set) var lastDirtyHintMissDetail = ""
    private var encodeCalls = 0, previousOnGPU = false
    /// Where strip `i` of the capture differs from `compared`: a description, the pixels that differ and the largest
    /// difference in one channel (in the capture's own steps: 8 or 10 bits). Stops at the first row that holds a
    /// difference above `limit`.
    private static func measureStrip(_ i: Int, base: UnsafeRawPointer, pitch: Int, compared: UnsafeRawPointer,
                                     depth8: Bool, limit: Int = .max) -> (text: String, pixels: Int, delta: Int) {
        var minX = Int.max, maxX = -1, minY = Int.max, maxY = -1, count = 0, delta = 0
        let bits: UInt32 = depth8 ? 8 : 10, field: UInt32 = (1 << bits) - 1
        var old0: UInt32 = 0, new0: UInt32 = 0
        for y in 0..<F.rows where delta <= limit {
            let row = base + (i * F.rows + y) * pitch, before = compared + i * F.stripBytes + y * F.pitch
            guard memcmp(row, before, F.pitch) != 0 else { continue }
            let src = row.assumingMemoryBound(to: UInt32.self), old = before.assumingMemoryBound(to: UInt32.self)
            for x in 0..<F.width where src[x] != old[x] {
                if count == 0 { old0 = old[x]; new0 = src[x] }
                count += 1
                minX = min(minX, x); maxX = max(maxX, x); minY = min(minY, y); maxY = max(maxY, y)
                for c in 0..<3 {
                    let a = Int((src[x] >> (UInt32(c) * bits)) & field), b = Int((old[x] >> (UInt32(c) * bits)) & field)
                    delta = max(delta, abs(a - b))
                }
            }
        }
        return (String(format: "strip %d: %d px x %d-%d y %d-%d %08x>%08x max step %d", i, count, minX, maxX, minY, maxY,
                       old0, new0, delta), count, delta)
    }
    /// The largest step in one channel over the strips of `strips`, measured on as many threads as there are
    /// strips to measure (a miss across a whole window is thirty of them): the first two strips' descriptions,
    /// then the largest step of all and its strip. Until 0.7.25 the text held the first two strips only, and a
    /// miss read "max step 2" twice when the step that made it one was in a third.
    private static func measure(_ strips: UInt64, base: UnsafeRawPointer, pitch: Int, compared: UnsafeRawPointer,
                                depth8: Bool) -> (delta: Int, text: String) {
        let list = (0..<F.count).filter { strips & (1 << UInt64($0)) != 0 }
        guard !list.isEmpty else { return (0, "") }
        var found = [(text: String, pixels: Int, delta: Int)](repeating: ("", 0, 0), count: list.count)
        found.withUnsafeMutableBufferPointer { out in
            DispatchQueue.concurrentPerform(iterations: list.count) { k in
                out[k] = measureStrip(list[k], base: base, pitch: pitch, compared: compared, depth8: depth8)
            }
        }
        let worst = found.indices.max { found[$0].delta < found[$1].delta } ?? 0
        return (found[worst].delta, found.prefix(2).map(\.text).joined(separator: "; ")
                + String(format: "; largest step %d in strip %d, %d strips", found[worst].delta, list[worst], list.count))
    }
    /// Whether the last frame's change scan was bounded by a hint of at most `efficientSmallStrips` strips.
    public private(set) var lastHintWasSmall = false
    /// "ok" or "paused Ns", then the verification scans that found dither and those that found a miss, with the
    /// last miss.
    public var dirtyHintSummary: String {
        let now = ProcessInfo.processInfo.systemUptime
        var text = now < dirtyHintResumeAt ? String(format: "paused %.0fs", dirtyHintResumeAt - now) : "ok"
        if dirtyHintNoise > 0 { text += String(format: ", dither %d (last 0x%llx)", dirtyHintNoise, lastDirtyHintNoise) }
        if dirtyHintMisses > 0, let last = lastDirtyHintMiss {
            text += String(format: ", %d missed (last 0x%llx outside 0x%llx on %@%@)", dirtyHintMisses, last.missed, last.hint,
                           last.onGPU ? "GPU" : "CPU", lastDirtyHintMissDetail.isEmpty ? "" : "; " + lastDirtyHintMissDetail)
        }
        return text
    }
    /// A verification scan found `missed` changed outside `hint`. `measured`: the largest step among the strips
    /// that could be compared with the frame before, nil when some could not.
    private func dirtyHintChecked(hint: UInt64, missed: UInt64, measured: (delta: Int, text: String)?, depth8: Bool, onGPU: Bool, now: Double) {
        if let measured, measured.delta <= Self.hintNoiseSteps(depth8: depth8) {
            dirtyHintNoise += 1
            lastDirtyHintNoise = missed
            return
        }
        dirtyHintMisses += 1
        lastDirtyHintMiss = (hint, missed, onGPU)
        lastDirtyHintMissDetail = String(format: "frame %d after %@", encodeCalls, previousOnGPU ? "GPU" : "CPU")
            + (measured.map { "; " + $0.text } ?? "")
        hintMissStreak = lastHintMissAt >= 0 && now - lastHintMissAt < 600 ? hintMissStreak + 1 : 1
        lastHintMissAt = now
        dirtyHintResumeAt = now + min(300.0, 5.0 * pow(2.0, Double(min(hintMissStreak - 1, 8))))
        dirtyHintFrames = 0
        NSLog("RetinaEncoder: dirtyRects missed strips 0x%llx (hint 0x%llx, %@ scan); hints paused %.0f s", missed, hint,
              onGPU ? "GPU" : "CPU", dirtyHintResumeAt - now)
    }
    /// Set when a spot check found the GPU scan disagreeing with a synced CPU read; the GPU path stays off after that.
    public private(set) var gpuDiffFailure: String?
    /// Last frame: whether the GPU scanned it, and the scan (lock or GPU pass + pass 1) time in ms.
    public private(set) var lastScan: (gpu: Bool, ms: Double) = (false, 0)
    /// Whether the last encoded/scanned frame ran on the full Metal GPU encoder.
    public private(set) var lastEncodedOnGPU = false
    /// Strips sent as Tag 9 `RetinaChroma` (4:2:2 or 4:2:0) in the last encoded frame.
    public private(set) var lastChromaStrips = 0
    /// Tests: the reference the next frame is predicted from (what a viewer holds after decoding the last frame).
    var referenceFrameForTesting: UnsafeRawPointer? { hasPrev ? UnsafeRawPointer(refs[current]) : nil }
    /// "Hybrid(CPU|GPU) gpu X cpu Y ms" or legacy mode string for host diagnostics.
    public var scanSummary: String {
        if let gpuDiffFailure { return "GPU off: \(gpuDiffFailure)" }
        if gpuEncodeMode == .adaptive, let gpuEnc = gpuEncoderStorage {
            let active = gpuEncodePolicy.usingGPU ? (gpuModeActive ? "GPU" : "CPU") : "CPU-fallback"
            let backend = gpuEnc.usesMetal4 ? "M4" : "M3"
            return String(format: "Hybrid(%@·%@) gpu %.1f cpu %.1f ms", active, backend, gpuEncodePolicy.gpuMs ?? -1, cpuMsEMA ?? -1)
        }
        if gpuEncodeMode == .efficient, let gpuEnc = gpuEncoderStorage {
            return String(format: "Efficient(%@·%@) gpu %.1f cpu %.1f ms", lastEncodedOnGPU ? "GPU" : "CPU",
                          gpuEnc.usesMetal4 ? "M4" : "M3", gpuEncodePolicy.gpuMs ?? -1, cpuMsEMA ?? -1)
        }
        if gpuEncodeEnabled, let gpuEnc = gpuEncoderStorage {
            return "\(gpuEncodePolicy.summary) (\(gpuEnc.usesMetal4 ? "M4" : "M3"))"
        }
        return gpuDiffEnabled ? gpuPolicy.summary : String(format: "CPU gpu -1.0 cpu %.1f ms", cpuMsEMA ?? gpuPolicy.cpuMs ?? -1)
    }
    /// Strips that changed in the last encoded frame; the first frame sets every strip, so the never-written second
    /// buffer is filled completely by the carry of frame 1.
    private var lastMask: UInt64 = 0
    /// Whether the viewer announced `RetinaTicket.chroma` (Tag 9 YCoCg 4:2:2 / 4:2:0).
    private let chromaEnabled: Bool
    private let predict420: Bool
    private let chromaTiles: Bool
    private let motionV2: Bool
    private let qualityLock = NSLock()
    private var requestedQualityMode: RetinaQualityMode
    private var appliedQualityMode: RetinaQualityMode
    /// Strips in `refs[current]` that currently hold Tag 9 chroma reconstructions (vs raw pixels in `rawPrev`).
    private var prevChromaMask: UInt64 = 0
    /// Strips forced to re-encode on the next frame (e.g. after switching live to a sharper quality mode).
    private var pendingRefreshMask: UInt64 = 0
    /// Raw copy of frame n-1, lazily allocated only once Tag 9 chroma is used, so unchanged detection compares raw
    /// against raw (zero infinite retransmit on paused video) while `refs` stays bit-exact with the viewer (zero drift).
    private var rawPrev: UnsafeMutableRawPointer?
    /// Active quality mode (live-switchable via `setQualityMode`).
    public var qualityMode: RetinaQualityMode {
        qualityLock.lock()
        defer { qualityLock.unlock() }
        return requestedQualityMode
    }
    /// Switch quality/chroma mode live without tearing down the channel or virtual display.
    public func setQualityMode(_ mode: RetinaQualityMode) {
        qualityLock.lock()
        requestedQualityMode = mode
        qualityLock.unlock()
    }
    /// Dispatches a 1-thread Metal 4 keepalive (~0.15 ms) when the GPU encoder has been idle between `minGap` and 30 s,
    /// keeping the core `MTLResidencySet` wired so the first frame of the next movement burst never hits a 28-52 ms
    /// cold-wake stall. Must be called serially with `encode(...)`.
    public func keepGPUWarm(time: Double? = nil, minGap: Double = 0.35) {
        gpuKeepaliveActive = true
        guard hasPrev, gpuEncodeEnabled, gpuDiffFailure == nil,
              let gpuEnc = gpuEncoderStorage, gpuEnc.usesMetal4 else { return }
        let now = time ?? ProcessInfo.processInfo.systemUptime
        let lastActive = max(lastGPUEncodeAt, lastCPUEncodeAt)
        guard lastActive >= 0, now - lastActive < 30.0 else { return }
        let lastGPU = max(lastGPUEncodeAt, lastGPUWarmAt)
        guard lastGPU < 0 || now - lastGPU >= minGap else { return }
        gpuEnc.keepWarm()
        lastGPUWarmAt = now
    }
    private final class Scratch {
        var residual = Data(count: F.stripBytes)
        var output = Data(count: F.stripBytes)
        /// Compression scratch for LZ4 raw chunks (without it every call allocates its own).
        let lz4 = UnsafeMutableRawPointer.allocate(
            byteCount: max(1, compression_encode_scratch_buffer_size(COMPRESSION_LZ4_RAW)), alignment: 64)
        /// Compression scratch for framed LZ4 (motion dirty tiles & strip fallback; eliminates 64 KB malloc/free per strip).
        let lz4Frame = UnsafeMutableRawPointer.allocate(
            byteCount: max(1, compression_encode_scratch_buffer_size(COMPRESSION_LZ4)), alignment: 64)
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
            lz4Frame.deallocate()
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
        if n > 0 { return min(max(n, 1), 16) }
        let cores = ProcessInfo.processInfo.activeProcessorCount
        // On high-core Apple Silicon (12+ cores), cap default workers at 8 so at least 4-6 cores remain dedicated
        // to WindowServer and foreground apps during heavy 5K movement (preventing 30-50 fps compositor drops).
        return cores >= 12 ? min(8, cores - 4) : max(4, cores - 2)
    }()
    /// Thread pacing of the two passes (`RetinaPace`): pass 2 aims at `retina.passTargetMs` (2 ms; RETINA_PASS_TARGET in
    /// benches; 0 = every frame on all threads, as until 0.6.0). Pass 1 only compares, samples and votes: memory work,
    /// where each thread added costs more than it saves. It aims at 2.5 ms (RETINA_SCAN_TARGET), which a frame where
    /// little changed meets on one thread: against 0.8 ms that is half the processor time of such a frame, for
    /// 0.4 ms, and a tenth less on a scrolling page for 0.7 ms. After a frame that went out mostly as pictures
    /// (video: `lastWasPictures`) it aims at 0.5 ms instead: there the threads cost the same in total (pass 2 is
    /// two hundred times that work), and at 2.5 ms a full-screen video frame left 1.7 ms later.
    private static let passTarget: Double = ProcessInfo.processInfo.environment["RETINA_PASS_TARGET"].flatMap(Double.init)
        ?? (UserDefaults.standard.object(forKey: "retina.passTargetMs") as? Double ?? 2.0)
    /// Pass-1 contiguous diff scan worker cap (`RETINA_SCAN_WORKERS`, default 4): 4 contiguous strip bands cut
    /// 59 MB IOSurface `memcmp` wall-clock latency in half under macOS compositor load with zero lock contention.
    private static let scanWorkerLimit: Int = {
        let env = Int(ProcessInfo.processInfo.environment["RETINA_SCAN_WORKERS"] ?? "") ?? 0
        let pref = UserDefaults.standard.integer(forKey: "retina.scanWorkers")
        let n = env > 0 ? env : pref
        return min(workerLimit, n > 0 ? min(max(n, 1), 16) : 4)
    }()
    private static let scanTarget: Double = ProcessInfo.processInfo.environment["RETINA_SCAN_TARGET"].flatMap(Double.init)
        ?? (RetinaEncoder.passTarget > 0 ? 0.9 : 0)
    private let scanPace = RetinaPace(target: RetinaEncoder.scanTarget, patience: RetinaEncoder.scanTarget + 0.5)
    /// More than 8 strips of the last frame were encoded as pictures. Not `photoMode`: that also holds for a desktop
    /// picture that was sent once and has not changed since.
    private var lastWasPictures = false
    private let busyScanPace = RetinaPace(target: min(RetinaEncoder.scanTarget, 0.5), patience: min(RetinaEncoder.scanTarget, 0.5) + 0.7)
    private let encodePace = RetinaPace(target: RetinaEncoder.passTarget, patience: RetinaEncoder.passTarget + 1.5)
    /// The frame's work declared to macOS as a burst with a deadline (`retina_interval_create`), so the cores run it
    /// at full speed instead of the speed a mostly idle thread gets. `retina.workInterval` NO (RETINA_NO_INTERVAL
    /// in benches) turns it off; the deadline is `retina.workDeadlineMs` (RETINA_DEADLINE, 4 ms).
    private let interval: UnsafeMutableRawPointer? = {
        guard ProcessInfo.processInfo.environment["RETINA_NO_INTERVAL"] == nil,
              UserDefaults.standard.object(forKey: "retina.workInterval") as? Bool ?? true else { return nil }
        return retina_interval_create("net.dualscreen.retina.encode")
    }()
    private static let intervalDeadline: UInt64 = {
        let ms = ProcessInfo.processInfo.environment["RETINA_DEADLINE"].flatMap(Double.init)
            ?? (UserDefaults.standard.object(forKey: "retina.workDeadlineMs") as? Double ?? 4)
        return UInt64(max(0.5, min(16, ms)) * 1e6)
    }()
    public var usesWorkInterval: Bool { interval != nil }
    /// Threads the last frame's pass 1 and pass 2 started with and ended with, for logs and benches.
    public var lastWorkers: (scan: (planned: Int, used: Int), encode: (planned: Int, used: Int)) { (scanPace.last, encodePace.last) }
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
    /// A strip changes like a video while it has four or more dirty tiles, none of them a copy of the frame before
    /// (a scroll), in frame after frame no more than `videoGap` apart. After `videoFrames` of those (half a second
    /// at 60 fps) the GPU encoder judges its text by density (`dirty_text_or_ui`). A scroll, a keystroke or a pause
    /// ends the run.
    static let videoFrames = 30, videoGap = 0.2
    private var videoRun = [Int](repeating: 0, count: RetinaFrame.count)
    private var videoSeenAt = [Double](repeating: -1, count: RetinaFrame.count)
    /// `retina.sharpenAtRest` and `retina.videoRule` (host defaults, on unless set to NO, read as they are used;
    /// `RETINA_NO_SHARPEN` and `RETINA_NO_VIDEO_RULE` in benches): see `encode(atRest:)` and `videoFrames`.
    private static let benchNoSharpen = ProcessInfo.processInfo.environment["RETINA_NO_SHARPEN"] != nil
    private static let benchNoVideoRule = ProcessInfo.processInfo.environment["RETINA_NO_VIDEO_RULE"] != nil
    static var sharpenAtRest: Bool { !benchNoSharpen && (UserDefaults.standard.object(forKey: "retina.sharpenAtRest") as? Bool ?? true) }
    static var videoRule: Bool { !benchNoVideoRule && (UserDefaults.standard.object(forKey: "retina.videoRule") as? Bool ?? true) }
    /// Frames that sent chroma strips again, lossless, because the picture or those strips had come to rest.
    public private(set) var restRefreshes = 0
    /// A chroma strip that has not changed for this long is at rest, whatever else on the screen still moves.
    /// A frame that carries other changes takes at most `restBatch` such strips along (a screen of photos at rest
    /// beside a scroll would otherwise cost that scroll a frame); the settling scan takes all there are.
    static let restSeconds = 0.25, restBatch = 4
    /// When each strip last changed.
    private var changedAt = [Double](repeating: -1, count: RetinaFrame.count)
    private static let photoSearchAll = ProcessInfo.processInfo.environment["PHOTO_SEARCH_ALL"] != nil
    /// `photo`: the viewer announced `retina.photo-filter.v3`; `depth8` picks the BGRA8 field layout for them.
    /// `photoRank`: the viewer asked for rank words (`retina.photo-rank.v1`), used wherever a strip allows them.
    /// `chroma`: the viewer announced `retina.chroma.v1` (Tag 9 YCoCg 4:2:2 / 4:2:0); `qualityMode` picks lossless vs
    /// Smart Sharp Text + 4:2:2/4:2:0 vs 4:2:2/4:2:0 (default `.lossless444` so direct API callers stay bit-exact).
    public init(motionCopies: Bool = false, stripCacheSlots: Int = 0, stashMinAge: Double = 0.25, gpuChunks: Bool = false,
                photo: Bool = false, photoRank: Bool = false, depth8: Bool = false,
                chroma: Bool = false, predict420: Bool = false, chromaTiles: Bool = false, motionV2: Bool = false,
                qualityMode: RetinaQualityMode = .lossless444) {
        self.motionCopies = motionCopies
        self.motionV2 = motionV2 && ProcessInfo.processInfo.environment["NO_MOTION_V2"] == nil
        self.gpuChunks = gpuChunks
        // 10-bit sessions use layout 2: the virtual display is 8-bit, so its 10-bit codes sit about 4 apart.
        let layout10 = Int32(ProcessInfo.processInfo.environment["PHOTO_LAYOUT"] ?? "") ?? (photoRank ? 3 : 2)
        photoLayout = photo && ProcessInfo.processInfo.environment["NO_PHOTO"] == nil ? (depth8 ? 1 : layout10) : nil
        self.chromaEnabled = chroma && ProcessInfo.processInfo.environment["NO_CHROMA"] == nil
        self.predict420 = predict420
        self.chromaTiles = chromaTiles && ProcessInfo.processInfo.environment["NO_CHROMA_TILES"] == nil
        self.requestedQualityMode = qualityMode
        self.appliedQualityMode = qualityMode
        cache = stripCacheSlots > 0 ? HostStripCache(slots: stripCacheSlots) : nil
        self.stashMinAge = stashMinAge
        let environment = ProcessInfo.processInfo.environment
        let legacyDisabled = UserDefaults.standard.object(forKey: "retina.gpuEncode") as? Bool == false
        let rawMode = (environment["RETINA_GPU_MODE"]
            ?? UserDefaults.standard.string(forKey: "retina.gpuEncodeMode")
            ?? (legacyDisabled ? "off" : "adaptive")).lowercased()
        let parsedMode: GPUEncodeMode = environment["NO_GPUENC"] != nil ? .off : (GPUEncodeMode(rawValue: rawMode) ?? .adaptive)
        gpuEncodeMode = parsedMode
        gpuEncodeEnabled = parsedMode != .off
        gpuDiffEnabled = environment["NO_GPUDIFF"] == nil
            && (UserDefaults.standard.object(forKey: "retina.gpuDiff") as? Bool ?? (interval == nil || environment["GPU_SCAN_MAX"] != nil))
        let limit = Int(environment["GPU_SCAN_MAX"] ?? "")
            ?? (UserDefaults.standard.object(forKey: "retina.gpuScanMaxStrips") as? Int ?? 8)
        gpuScanMaxStrips = min(max(limit, 0), RetinaFrame.count)
    }
    deinit {
        gpuEncoderStorage = nil  // its MTLBuffers wrap `refs` and `rawPrev` without copying: release before freeing
        gpuDiffStorage = nil  // its MTLBuffers wrap `refs` without copying: release them before the memory goes
        retina_interval_destroy(interval)
        if let rawPrev { free(rawPrev) }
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

    /// `atRest`: nothing has changed for a while and this is the capture again (the settling scan). Whatever the
    /// display still shows as chroma is sent once more, lossless, and nothing of this frame goes out as chroma: a
    /// paused video, a picture that has come to a stop and anything the text classifier misjudged while it moved
    /// are exact a quarter of a second after they stop.
    public func encode(_ pixel: CVPixelBuffer, time: Double? = nil, dirtyHint: UInt64 = RetinaFrame.fullMask,
                       atRest: Bool = false) throws -> RetinaFrame? {
        let frame = try encodeFrame(pixel, time: time, dirtyHint: dirtyHint, atRest: atRest)
        if UserDefaults.standard.bool(forKey: "diag.captureCheck") { checkCapture(pixel) }
        return frame
    }
    // `diag.captureCheck` (host default, read on every frame): after each frame, the capture is read again through a
    // CPU lock, which waits for every write WindowServer still had pending on the surface, and compared with what the
    // encoder now holds as the previous frame. A strip that differs inside the strips this frame scanned was read
    // before it was written (or the references are wrong); outside them, it changed without a dirty rectangle.
    private var lastScanMask = RetinaFrame.fullMask
    private var missDumps = 0
    /// `diag.captureCheck`: writes strips `first...last` of the capture and of what it was compared with as PNGs
    /// (8-bit captures only, the first eight per process) into the temporary directory.
    private func dumpStrips(_ first: Int, _ last: Int, base: UnsafeRawPointer, pitch: Int, compared: UnsafeRawPointer, tag: String) {
        guard missDumps < 8, UserDefaults.standard.bool(forKey: "diag.captureCheck") else { return }
        missDumps += 1
        let rows = (last - first + 1) * F.rows
        func write(_ name: String, _ row: (Int) -> UnsafeRawPointer) {
            var data = Data(count: rows * F.pitch)
            data.withUnsafeMutableBytes { raw in
                for y in 0..<rows { memcpy(raw.baseAddress! + y * F.pitch, row(y), F.pitch) }
            }
            guard let provider = CGDataProvider(data: data as CFData),
                  let image = CGImage(width: F.width, height: rows, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: F.pitch,
                                      space: CGColorSpace(name: CGColorSpace.displayP3)!,
                                      bitmapInfo: CGBitmapInfo(rawValue: CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.noneSkipFirst.rawValue),
                                      provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
            else { return }
            let url = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("dualscreen-miss-\(missDumps)-\(tag)-strips\(first)-\(last)-\(name).png")
            if let out = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil) {
                CGImageDestinationAddImage(out, image, nil)
                CGImageDestinationFinalize(out)
            }
        }
        write("new") { base + (first * F.rows + $0) * pitch }
        write("old") { UnsafeRawPointer(compared) + first * F.stripBytes + $0 * F.pitch }
    }
    private var captureChecks = 0, staleScanned = (gpu: 0, cpu: 0), lastCaptureFailure = ""
    /// Frames with a change outside every dirty rectangle, by its largest step in one channel (1, 2, 3-8, more),
    /// and the largest one seen.
    private var unhinted = [0, 0, 0, 0], worstUnhinted = (delta: 0, pixels: 0, text: "")
    public var captureCheckSummary: String {
        guard captureChecks > 0 else { return "" }
        var text = String(format: " | check %d frames: read stale on GPU %d CPU %d%@; unhinted by step 1: %d, 2: %d, 3-8: %d, more: %d",
                          captureChecks, staleScanned.gpu, staleScanned.cpu,
                          lastCaptureFailure.isEmpty ? "" : " (last " + lastCaptureFailure + ")",
                          unhinted[0], unhinted[1], unhinted[2], unhinted[3])
        if worstUnhinted.delta > 0 { text += "; worst " + worstUnhinted.text }
        return text
    }
    private func checkCapture(_ pixel: CVPixelBuffer) {
        guard hasPrev, CVPixelBufferLockBaseAddress(pixel, .readOnly) == kCVReturnSuccess else { return }
        defer { CVPixelBufferUnlockBaseAddress(pixel, .readOnly) }
        let pitch = CVPixelBufferGetBytesPerRow(pixel)
        guard let base = CVPixelBufferGetBaseAddress(pixel), pitch >= F.pitch else { return }
        let depth8 = CVPixelBufferGetPixelFormatType(pixel) == kCVPixelFormatType_32BGRA
        let held: UnsafeMutableRawPointer = (rawPrev != nil && prevChromaMask != 0) ? rawPrev! : refs[current]
        var differs = [Bool](repeating: false, count: F.count)
        differs.withUnsafeMutableBufferPointer { w in
            DispatchQueue.concurrentPerform(iterations: F.count) { i in
                let src = base + i * F.rows * pitch, old = held + i * F.stripBytes
                w[i] = pitch == F.pitch
                    ? memcmp(src, old, F.stripBytes) != 0
                    : !(0..<F.rows).allSatisfy { memcmp(src + $0 * pitch, old + $0 * F.pitch, F.pitch) == 0 }
            }
        }
        captureChecks += 1
        var mask: UInt64 = 0
        for i in 0..<F.count where differs[i] { mask |= 1 << UInt64(i) }
        guard mask != 0 else { return }
        let scanned = mask & lastScanMask
        if scanned != 0 {
            if lastEncodedOnGPU { staleScanned.gpu += 1 } else { staleScanned.cpu += 1 }
            lastCaptureFailure = String(
                format: "frame %d on %@: 0x%llx differ (scanned 0x%llx), held %@, chroma 0x%llx; %@", encodeCalls,
                lastEncodedOnGPU ? "GPU" : "CPU", mask, lastScanMask, held == rawPrev ? "rawPrev" : "refs", prevChromaMask,
                Self.measureStrip(scanned.trailingZeroBitCount, base: base, pitch: pitch, compared: held, depth8: depth8).text)
            return
        }
        var delta = 0, pixels = 0, text = ""
        for i in 0..<F.count where mask & (1 << UInt64(i)) != 0 {
            let m = Self.measureStrip(i, base: base, pitch: pitch, compared: held, depth8: depth8)
            pixels += m.pixels
            if m.delta > delta { delta = m.delta; text = m.text }
        }
        unhinted[delta <= 1 ? 0 : delta == 2 ? 1 : delta <= 8 ? 2 : 3] += 1
        if depth8 {
            let low = mask.trailingZeroBitCount, high = 63 - mask.leadingZeroBitCount
            dumpStrips(low, min(high, low + 5), base: base, pitch: pitch, compared: held, tag: "check")
        }
        if delta > worstUnhinted.delta || (delta == worstUnhinted.delta && pixels > worstUnhinted.pixels) {
            worstUnhinted = (delta, pixels, String(format: "frame %d on %@: 0x%llx outside 0x%llx, %d px; %@", encodeCalls,
                                                   lastEncodedOnGPU ? "GPU" : "CPU", mask, lastScanMask, pixels, text))
        }
    }
    private func encodeFrame(_ pixel: CVPixelBuffer, time: Double? = nil, dirtyHint: UInt64 = RetinaFrame.fullMask,
                             atRest: Bool = false) throws -> RetinaFrame? {
        let now = time ?? ProcessInfo.processInfo.systemUptime
        encodeCalls += 1
        previousOnGPU = lastEncodedOnGPU
        guard CVPixelBufferGetWidth(pixel) == F.width, CVPixelBufferGetHeight(pixel) == F.height,
            F.isRetinaFormat(CVPixelBufferGetPixelFormatType(pixel))
        else { throw VideoError.invalidFrame }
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
        let depth8 = CVPixelBufferGetPixelFormatType(pixel) == kCVPixelFormatType_32BGRA

        // Check for a live quality-mode change; upgrading sharpness refreshes any strips currently shown in chroma.
        let mode = qualityMode
        if mode != appliedQualityMode {
            let restoreChroma = appliedQualityMode == .smart420LowBandwidth
            if prevChromaMask != 0,
               restoreChroma || mode.sharpnessRank > appliedQualityMode.sharpnessRank || mode.is420 != appliedQualityMode.is420 {
                pendingRefreshMask |= prevChromaMask
            }
            appliedQualityMode = mode
        }
        // Strips the display still holds as chroma and that go out once more, lossless: all of them when the whole
        // picture rests (the settling scan), else those that have not changed for `restSeconds` while others did.
        // A video paused beside a spinner never sees a settling scan.
        // Only in the modes that promise native text (`protectsText`): 4:2:2 and 4:2:0 chosen as such stay so.
        let sharpen = mode.protectsText && Self.sharpenAtRest
        let resting = atRest && sharpen
        var exactMask: UInt64 = 0
        if prevChromaMask != 0, sharpen {
            if atRest {
                exactMask = prevChromaMask
            } else {
                var taken = 0
                for i in 0..<F.count where taken < Self.restBatch && prevChromaMask & (1 << UInt64(i)) != 0
                    && (now - changedAt[i] >= Self.restSeconds || now < changedAt[i]) {
                    exactMask |= 1 << UInt64(i)
                    taken += 1
                }
            }
            if exactMask != 0 {
                pendingRefreshMask |= exactMask
                restRefreshes += 1
            }
        }
        let activeChroma = chromaEnabled && mode.usesChroma && !resting
        if activeChroma, rawPrev == nil {
            var r: UnsafeMutableRawPointer?
            if posix_memalign(&r, 16384, F.stripBytes * F.count) == 0, let r {
                if hasPrev { memcpy(r, prev, F.stripBytes * F.count) }
                rawPrev = r
            }
        }
        let diffSource: UnsafeMutableRawPointer = (rawPrev != nil && prevChromaMask != 0) ? rawPrev! : prev

        // Narrow scan to SCStream's reported `dirtyRects` strips when available; periodically run a full 45-strip
        // verification scan (first 5 frames + every 60th frame) and auto-disable hints if WindowServer ever under-reports.
        let sanitizedHint = (dirtyHint == 0 ? F.fullMask : (dirtyHint & F.fullMask))
        let verifyDirtyHint: Bool
        let effectiveDirtyMask: UInt64
        let hintsPaused = now < dirtyHintResumeAt
        if hasPrev && !hintsPaused && sanitizedHint != F.fullMask {
            dirtyHintFrames += 1
            verifyDirtyHint = dirtyHintFrames <= 5 || dirtyHintFrames % 60 == 0
                || lastFullScanAt < 0 || now - lastFullScanAt >= 1.0 || now < lastFullScanAt
            effectiveDirtyMask = verifyDirtyHint ? F.fullMask : (sanitizedHint | pendingRefreshMask)
        } else {
            verifyDirtyHint = false
            effectiveDirtyMask = F.fullMask
        }
        if effectiveDirtyMask == F.fullMask { lastFullScanAt = now }
        lastScanMask = effectiveDirtyMask | pendingRefreshMask
        let smallHint = hasPrev && !hintsPaused && pendingRefreshMask == 0 && sanitizedHint != F.fullMask
            && sanitizedHint.nonzeroBitCount <= Self.efficientSmallStrips
        lastHintWasSmall = smallHint

        // Full Metal GPU encoder path (Apple Silicon unified memory): runs outside `os_workgroup` so waiting on
        // GPU command buffers does not spin CPU P-cores at max frequency.
        // In `adaptive` mode, cold post-idle wake frames (>120 ms on M3, >2.0 s on M4 where keepalive keeps GPU
        // residency warm) demote to the CPU path, while active bursts stay smoothly on Metal 4 without thrashing.
        var wantGPU = false
        let isM4 = gpuEncoderStorage?.usesMetal4 == true
        let idleDemoteGap = (isM4 && gpuKeepaliveActive) ? 2.0 : 0.12
        // Evaluate the adaptive backoff once per frame. Efficient mode has its own measured holdoff.
        let gpuAvailable = gpuEncodeEnabled && gpuDiffFailure == nil
        let mayEncodeOnGPU = gpuAvailable && (gpuEncodeMode != .adaptive || gpuEncodePolicy.useGPU())
        if mayEncodeOnGPU {
            if gpuEncodeMode == .always {
                wantGPU = true
            } else if gpuEncodeMode == .efficient {
                // A keystroke, a caret or a spinner touches a few strips: sooner and cheaper on the CPU, and the
                // unchanged frames of the display clock (one dirty strip) then cost no GPU pass at all.
                wantGPU = !smallHint && now >= gpuHoldoffUntil
            } else if !self.hasPrev || pendingRefreshMask.nonzeroBitCount >= 4 {
                wantGPU = true
            } else if gpuModeActive && lastGPUEncodeAt >= 0 && now - lastGPUEncodeAt > idleDemoteGap {
                gpuModeActive = false
                gpuLightStreak = 0
                gpuPromotedForDuty = false
                wantGPU = false
            } else if gpuModeActive && !lastWasPictures
                && gpuEncodePolicy.isContended(vsCPU: cpuMsEMA, now: now, usesMetal4: isM4)
            {
                // Under genuine system GPU saturation, keep non-video desktop work on CPU.
                gpuModeActive = false
                gpuLightStreak = 0
                gpuPromotedForDuty = false
                wantGPU = false
            } else {
                wantGPU = gpuModeActive
            }
        }
        if wantGPU, let gpuEnc = gpuEncoder {
            if let outcome = try encodeOnGPU(
                pixel: pixel, now: now, prev: prev, next: next, diffSource: diffSource,
                depth8: depth8, mode: mode, activeChroma: activeChroma, gpuEnc: gpuEnc,
                syncRawPrev: rawPrevStale, dirtyHintMask: effectiveDirtyMask,
                verifyDirtyHint: verifyDirtyHint, rawDirtyHint: sanitizedHint, exactMask: exactMask
            ) {
                if rawPrevStale { rawPrevStale = false }
                return outcome.frame
            }
        }
        lastEncodedOnGPU = false
        let lockAndScanStart = DispatchTime.now().uptimeNanoseconds
        // GPU scan: flags the changed strips without the CPU reading unchanged ones; the lock that follows no longer
        // waits (the GPU read already waited for WindowServer). The references are only ever written by the CPU.
        var gpuMask: [Bool]?, gpuTried = false
        // Only a frame that follows a small change is the policy's to place (see `gpuScanMaxStrips`).
        let policyFrame = hasPrev && gpuDiffFailure == nil && recentChanged <= gpuScanMaxStrips && pendingRefreshMask == 0
        if policyFrame, let gpu = gpuDiff, gpuPolicy.useGPU() {
            gpuTried = true
            gpuMask = gpu.run(pixel, prev: diffSource)
        }
        guard CVPixelBufferLockBaseAddress(pixel, .readOnly) == kCVReturnSuccess else { throw VideoError.invalidFrame }
        var pixelLocked = true
        defer { if pixelLocked { CVPixelBufferUnlockBaseAddress(pixel, .readOnly) } }
        let pitch = CVPixelBufferGetBytesPerRow(pixel)
        guard var base = CVPixelBufferGetBaseAddress(pixel), pitch >= F.pitch else { throw VideoError.invalidFrame }
        // Start the realtime work interval AFTER WindowServer's IOSurface lock completes so ~3 ms IOKit trap wait
        // never exhausts the tight CPU deadline budget or inflates CPU compute time measurements.
        let computeStart = DispatchTime.now().uptimeNanoseconds
        let scanStart = gpuTried ? lockAndScanStart : computeStart
        var burst = retina_interval_token()
        var burstActive = interval != nil && retina_interval_begin(interval, Self.intervalDeadline, &burst) == 0
        defer { if burstActive { retina_interval_end(interval, &burst) } }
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
                if let reason = spotCheck(base, prev: diffSource, mask: mask) {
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

        // Pass 1A: fast contiguous-band change detection (zero lock contention, zero motion work on unchanged strips).
        var flags = [Bool](repeating: !hasPrev, count: F.count)
        let forceMask = pendingRefreshMask
        var diffThreadMs = 0.0
        if hasPrev {
            if let gpuMask {
                for i in 0..<F.count {
                    flags[i] = ((forceMask & (1 << UInt64(i))) != 0) || gpuMask[i]
                }
            } else {
                let scanMask = effectiveDirtyMask
                let scanCount = scanMask.nonzeroBitCount
                let diffWorkers = min(Self.scanWorkerLimit, max(1, scanCount))
                let burstPtr = burstActive ? interval : nil
                let basePtr = base
                var workerNs = [UInt64](repeating: 0, count: diffWorkers)
                flags.withUnsafeMutableBufferPointer { flag in
                    workerNs.withUnsafeMutableBufferPointer { wNs in
                        func checkStrip(_ i: Int) {
                            let bit = UInt64(1) << UInt64(i)
                            if (forceMask & bit) != 0 {
                                flag[i] = true
                                return
                            }
                            if (scanMask & bit) == 0 { return }
                            let src = basePtr + i * F.rows * pitch
                            let old = diffSource + i * F.stripBytes
                            let same = pitch == F.pitch
                                ? memcmp(src, old, F.stripBytes) == 0
                                : (0..<F.rows).allSatisfy { memcmp(src + $0 * pitch, old + $0 * F.pitch, F.pitch) == 0 }
                            if !same { flag[i] = true }
                        }
                        if diffWorkers == 1 {
                            let t0 = DispatchTime.now().uptimeNanoseconds
                            for i in 0..<F.count { checkStrip(i) }
                            wNs[0] = DispatchTime.now().uptimeNanoseconds - t0
                        } else {
                            DispatchQueue.concurrentPerform(iterations: diffWorkers) { w in
                                var tok = retina_interval_token()
                                let joined = burstPtr != nil && retina_interval_join(burstPtr, &tok) == 0
                                defer { if joined { retina_interval_leave(burstPtr, &tok) } }
                                let t0 = DispatchTime.now().uptimeNanoseconds
                                let lo = (w * F.count) / diffWorkers
                                let hi = ((w + 1) * F.count) / diffWorkers
                                for i in lo..<hi { checkStrip(i) }
                                wNs[w] = DispatchTime.now().uptimeNanoseconds - t0
                            }
                        }
                    }
                }
                diffThreadMs = Double(workerNs.reduce(0, +)) / 1e6
            }
        }
        var changed = [Int](), mask: UInt64 = 0
        for i in 0..<F.count where flags[i] {
            changed.append(i)
            mask |= 1 << UInt64(i)
        }
        if verifyDirtyHint {
            let missed = mask & ~forceMask & ~sanitizedHint
            if missed != 0 {
                let measured = Self.measure(missed, base: base, pitch: pitch, compared: diffSource, depth8: depth8)
                if depth8, measured.delta > Self.hintNoiseSteps(depth8: depth8) {
                    let low = missed.trailingZeroBitCount, high = 63 - missed.leadingZeroBitCount
                    dumpStrips(low, min(high, low + 5), base: base, pitch: pitch, compared: diffSource, tag: "hint")
                }
                dirtyHintChecked(hint: sanitizedHint, missed: missed, measured: measured, depth8: depth8, onGPU: false, now: now)
            }
        }
        recentChanged = changed.count
        if changed.isEmpty {
            if gpuTried, let gpu = gpuDiffStorage {
                let ms = Double(DispatchTime.now().uptimeNanoseconds - scanStart - checkNs) / 1e6
                lastScan = (scannedOnGPU, ms)
                if !(scannedOnGPU && gpu.lastWasCold) { gpuPolicy.record(gpu: true, ms: ms, failed: !scannedOnGPU) }
            } else if hasPrevAtStart {
                let ms = Double(DispatchTime.now().uptimeNanoseconds - scanStart) / 1e6
                lastScan = (false, ms)
                if policyFrame { gpuPolicy.record(gpu: false, ms: ms) }
            }
            let cpuWallMs = Double(DispatchTime.now().uptimeNanoseconds - computeStart) / 1e6
            let dtMs = lastCPUEncodeAt >= 0 ? max(16.0, (now - lastCPUEncodeAt) * 1000.0) : 1000.0
            lastCPUEncodeAt = now
            let instantDuty = min(Double(Self.workerLimit), diffThreadMs / dtMs)
            cpuDutyEMA = dtMs > 500.0 ? instantDuty * 0.3 : (cpuDutyEMA * 0.7 + instantDuty * 0.3)
            cpuMsEMA = cpuMsEMA.map { $0 + (cpuWallMs - $0) * 0.2 } ?? cpuWallMs
            lastWasPictures = false
            return nil
        }

        // Pass 1B: fingerprint, strip-cache lookup, and motion estimation ONLY on changed strips across full width.
        var votes = [(x: Int, y: Int)](repeating: (0, 0), count: F.count)
        var newFP = [UInt64](repeating: 0, count: F.count)
        var reuseSlot = [Int](repeating: -1, count: F.count)
        var phaseReuse = [(rA: Int, slotA: Int, slotB: Int)?](repeating: nil, count: F.count)
        var inPlace = [Bool](repeating: false, count: F.count)
        let cache = self.cache
        let photoBefore = wasPhoto
        let photoMode = !Self.photoSearchAll && photoBefore.reduce(0) { $0 + ($1 ? 1 : 0) } >= Self.photoModeStrips
        let guesses = recentScrolls, hasPrev = self.hasPrev, useMotionV2 = self.motionV2
        if hasPrev || cache != nil {
            let basePtr = base
            votes.withUnsafeMutableBufferPointer { vote in
                newFP.withUnsafeMutableBufferPointer { fpOut in
                    reuseSlot.withUnsafeMutableBufferPointer { reuseOut in
                        phaseReuse.withUnsafeMutableBufferPointer { phaseOut in
                            inPlace.withUnsafeMutableBufferPointer { placeOut in
                                func pass1Motion(_ i: Int) {
                                    let src = basePtr + i * F.rows * pitch
                                    if let cache {
                                        let fp = RetinaStripCache.fingerprint(src, pitch: pitch)
                                        fpOut[i] = fp
                                        if hasPrev, let hit = cache.findMatch(src, pitch: pitch, fingerprint: fp) {
                                            reuseOut[i] = hit
                                            return
                                        }
                                        if useMotionV2, hasPrev, pitch == F.pitch,
                                           let pHit = cache.findPhaseMatch(src, pitch: pitch) {
                                            phaseOut[i] = pHit
                                            return
                                        }
                                    }
                                    if hasPrev, !rows.isEmpty, pitch == F.pitch {
                                        if Self.inPlaceFastPath,
                                           Self.changesInPlace(src, UnsafeRawPointer(prev + i * F.stripBytes), depth8: depth8) {
                                            placeOut[i] = true
                                            if i % Self.inPlaceSentinel == 0 {
                                                vote[i] = RetinaMotion.estimateOffset(src, index: i, rows: rows, guesses: guesses)
                                            }
                                        } else if !photoMode || !photoBefore[i] || i % Self.photoSentinel == 0 {
                                            vote[i] = RetinaMotion.estimateOffset(src, index: i, rows: rows, guesses: guesses)
                                        }
                                    }
                                }
                                let motionLimit = min(Self.workerLimit, changed.count)
                                let motionMin = changed.count >= 8 ? motionLimit : 1
                                (lastWasPictures ? busyScanPace : scanPace)
                                    .run(items: changed.count, limit: motionLimit, minWorkers: motionMin,
                                         interval: burstActive ? interval : nil) { _, k in pass1Motion(changed[k]) }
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
        } else if hasPrevAtStart {
            // Also with the GPU scan off: the log's scan time comes from here.
            let ms = Double(DispatchTime.now().uptimeNanoseconds - scanStart) / 1e6
            lastScan = (false, ms)
            // A frame the strip rule sent to the CPU carries the pass 1 work of a large change: not the policy's.
            if policyFrame { gpuPolicy.record(gpu: false, ms: ms) }
        }

        // One frame-wide scroll vector: the most common non-zero per-strip estimate (needs two votes). Ties go to the
        // smaller, then first-seen vector, so the same frames always produce the same bytes.
        var hint: (x: Int, y: Int)?
        if !rows.isEmpty, changed.count > 1 {
            var counts = [(x: Int, y: Int, n: Int)]()
            for i in changed where reuseSlot[i] < 0 && phaseReuse[i] == nil && (votes[i].x != 0 || votes[i].y != 0) {
                if let k = counts.firstIndex(where: { $0.x == votes[i].x && $0.y == votes[i].y }) { counts[k].n += 1 }
                else { counts.append((votes[i].x, votes[i].y, 1)) }
            }
            var best: (x: Int, y: Int, n: Int)?
            for c in counts where best == nil || c.n > best!.n
                || (c.n == best!.n && abs(c.x) + abs(c.y) < abs(best!.x) + abs(best!.y)) { best = c }
            if let best, best.n >= 2 { hint = (best.x, best.y) }
        }
        // Same-frame GPU burst promotion: sudden heavy non-scroll changes OR heavy non-flat scroll reveals (>= 6
        // strips even when `hint != nil`) hand the very same frame directly to the Metal GPU encoder (~2–4 ms).
        if hasPrev,
           gpuEncodeMode == .adaptive, mayEncodeOnGPU, gpuDiffFailure == nil,
           let gpuEnc = gpuEncoder,
           (!gpuEncodePolicy.isContended(vsCPU: cpuMsEMA, now: now, usesMetal4: gpuEnc.usesMetal4) || (cpuMsEMA ?? 99) >= 8.0)
        {
            var unmatched = 0, heavyReveal = 0
            for i in changed where reuseSlot[i] < 0 && phaseReuse[i] == nil && votes[i].x == 0 && votes[i].y == 0 {
                unmatched += 1
                if let h = hint, useMotionV2, !inPlace[i] {
                    // Two 256 px windows on row 32. One is heavy when it is neither where it was (a stationary strip
                    // with a small change elsewhere) nor where the scroll puts it, and is not flat UI.
                    let src = base + i * F.rows * pitch
                    let row = i * F.rows + 32, refRow = row + h.y
                    var heavy = false
                    for (c, flatRow) in [(1280, 31), (2560, 16)] where !heavy {
                        let cur = src + 32 * pitch + c * 4
                        if memcmp(cur, prev + row * F.pitch + c * 4, 1024) == 0 { continue }
                        if refRow >= 0, refRow < F.height, c + h.x >= 0, c + h.x + 256 <= F.width,
                           memcmp(cur, prev + refRow * F.pitch + (c + h.x) * 4, 1024) == 0 { continue }
                        if memcmp(src + flatRow * pitch + c * 4, src + (flatRow + 1) * pitch + c * 4, 1024) == 0 { continue }
                        heavy = true
                    }
                    if heavy { heavyReveal += 1 }
                }
            }
            let promote = hint == nil ? (unmatched >= 15) : (useMotionV2 && gpuEnc.usesMetal4 && heavyReveal >= 6)
            if promote {
                CVPixelBufferUnlockBaseAddress(pixel, .readOnly)
                pixelLocked = false
                if burstActive { retina_interval_end(interval, &burst); burstActive = false }
                if let outcome = try encodeOnGPU(
                    pixel: pixel, now: now, prev: prev, next: next, diffSource: diffSource,
                    depth8: depth8, mode: mode, activeChroma: activeChroma, gpuEnc: gpuEnc,
                    syncRawPrev: rawPrevStale, dirtyHintMask: effectiveDirtyMask,
                    verifyDirtyHint: false, rawDirtyHint: sanitizedHint, exactMask: exactMask
                ) {
                    if rawPrevStale { rawPrevStale = false }
                    gpuModeActive = true
                    gpuLightStreak = 0
                    gpuPromotedForDuty = false
                    return outcome.frame
                }
                guard CVPixelBufferLockBaseAddress(pixel, .readOnly) == kCVReturnSuccess else { throw VideoError.invalidFrame }
                pixelLocked = true
                guard let reBase = CVPixelBufferGetBaseAddress(pixel) else { throw VideoError.invalidFrame }
                base = reBase
            }
        }
        // Remember where this frame moved (also a single strip's vote) for the next frame's search.
        for i in changed where reuseSlot[i] < 0 && phaseReuse[i] == nil && (votes[i].x != 0 || votes[i].y != 0) {
            let moved = hint ?? votes[i]
            recentScrolls.removeAll { $0.x == moved.x && $0.y == moved.y }
            recentScrolls.insert(moved, at: 0)
            if recentScrolls.count > 3 { recentScrolls.removeLast() }
            break
        }

        // Stash plan (serial, ascending strips, so output is deterministic): a strip about to change after resting for
        // stashMinAge is kept, unless that content is already cached or planned. Slots reused or stashed in this frame
        // are pinned, so no slot is both written and read by one frame.
        var stashSlot = [Int](repeating: -1, count: F.count)
        if let cache, hasPrev {
            var pinned = [Bool](repeating: false, count: cache.count)
            for i in changed {
                if reuseSlot[i] >= 0 { pinned[reuseSlot[i]] = true }
                if let p = phaseReuse[i] { pinned[p.slotA] = true; pinned[p.slotB] = true }
            }
            var planned = [Int]()
            for i in changed where now - lastChanged[i] >= stashMinAge && (prevChromaMask & (1 << UInt64(i))) == 0 {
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
        // Skip copying into `rawPrev` while no chroma strips exist (saves 59 MB/frame on desktop scrolls);
        // any strip that transitions into Tag 9 chroma saves its raw strip before in-place reconstruction.
        let keepRawPrev = rawPrev != nil && prevChromaMask != 0
        var payloads = [Data?](repeating: nil, count: F.count)
        let pool = scratch
        // Changed strips are handed out one at a time (a photo strip costs several times a UI strip, so a fixed
        // stride left most workers idle while one finished its share).
        payloads.withUnsafeMutableBufferPointer { out in
            // The carried strips first, then the changed ones, each claimed by whichever thread is free.
            let burstMin = changed.count >= 8 ? workers : 1
            let basePtr = base
            encodePace.run(items: carried.count + changed.count, limit: workers, minWorkers: burstMin,
                           interval: burstActive ? interval : nil) { worker, item in
                if item < carried.count {
                    let i = carried[item]
                    memcpy(next + i * F.stripBytes, prev + i * F.stripBytes, F.stripBytes)
                    return
                }
                let work = pool[worker]
                do {
                    let i = changed[item - carried.count]
                    let src = basePtr + i * F.rows * pitch, dst = next + i * F.stripBytes
                    if pitch == F.pitch {
                        memcpy(dst, src, F.stripBytes)
                    } else {
                        for row in 0..<F.rows { memcpy(dst + row * F.pitch, src + row * pitch, F.pitch) }
                    }
                    if keepRawPrev, let rawPrev { memcpy(rawPrev + i * F.stripBytes, dst, F.stripBytes) }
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
                        return
                    }
                    if let p = phaseReuse[i] {
                        out[i] = wrap(RetinaStripCache.packPhaseReuse(rA: p.rA, slotA: p.slotA, slotB: p.slotB))
                        return
                    }
                    // An in-place strip still gets the frame-wide scroll hint tried (with its zero vote, so no search):
                    // a low-contrast page scrolling under the hint looks like a fade to the sampler.
                    var motionPlan: RetinaMotion.Plan?
                    if !rows.isEmpty, !inPlace[i] || hint != nil {
                        motionPlan = RetinaMotion.plan(dst, index: i, rows: rows, hint: hint,
                                                       estimated: useVotes || inPlace[i] ? votes[i] : nil,
                                                       allowSplit: useMotionV2)
                    }
                    // Tag 9 RetinaChroma on CPU fallback when enabled & strip passes Smart Text protection.
                    if (motionPlan?.dirtyTiles ?? Int.max) > Self.photoFirstTiles, activeChroma,
                       exactMask & (1 << UInt64(i)) == 0,
                       (!mode.protectsText || RetinaChroma.isVideoStrip(basePtr, pitch: pitch, index: i, depth8: depth8)) {
                        if !keepRawPrev, let rawPrev { memcpy(rawPrev + i * F.stripBytes, dst, F.stripBytes) }
                        let n = work.output.withUnsafeMutableBytes { outBuf -> Int? in
                            RetinaChroma.encode(dst, is420: mode.is420, depth8: depth8,
                                                mergeChroma: mode == .smart420LowBandwidth, reconstructed: dst,
                                                output: outBuf.baseAddress!, capacity: outBuf.count)
                        }
                        if let n {
                            out[i] = wrap(work.output.withUnsafeBytes { copiedData($0.baseAddress!, count: n) })
                            return
                        }
                        // Overflowed (rare noise): restore exact raw pixels into `dst` from `rawPrev` before lossless fallback.
                        if let rawPrev { memcpy(dst, rawPrev + i * F.stripBytes, F.stripBytes) }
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
                            return
                        }
                    }
                    let motion = motionPlan.flatMap {
                        useMotionV2
                            ? RetinaMotion.encodeV2(dst, index: i, rows: rows, plan: $0, scratch: &work.residual, output: &work.output)
                            : RetinaMotion.encode(dst, index: i, rows: rows, plan: $0, scratch: &work.residual,
                                                  output: &work.output, lz4Scratch: work.lz4Frame)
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
                        return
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
        let oldPrevChromaMask = prevChromaMask
        var photoCount = 0, chromaCount = 0, heavyCount = 0, stationaryDirtyCount = 0
        for i in 0..<F.count {
            guard let s = payloads[i] else { continue }
            if s.count == F.stripBytes {
                heavyCount += 1
                if photoLayout != nil || activeChroma { wasPhoto[i] = false }
                prevChromaMask &= ~(1 << UInt64(i))
                continue
            }
            let wrapped = s.first == RetinaStripCache.stashTag && s.count > 3
            let baseIdx = wrapped ? 3 : 0
            let inner = s[s.startIndex + baseIdx]
            let isPhoto = inner == RetinaPhoto.tag
            let isChroma = inner == RetinaChroma.tag
            if photoLayout != nil || activeChroma { wasPhoto[i] = isPhoto || isChroma }
            if isPhoto { photoCount += 1; heavyCount += 1 }
            if isChroma {
                chromaCount += 1
                heavyCount += 1
                prevChromaMask |= 1 << UInt64(i)
            } else if inner == RetinaMotion.tag || inner == RetinaMotion.v2Tag {
                let minHdr = inner == RetinaMotion.v2Tag ? 24 : 21
                if s.count >= baseIdx + minHdr {
                    let dyOff = inner == RetinaMotion.v2Tag ? 4 : 3
                    let movOff = inner == RetinaMotion.v2Tag ? 6 : 5
                    let dirOff = inner == RetinaMotion.v2Tag ? 14 : 13
                    let (dy, movedMask, dirtyMask) = s.withUnsafeBytes { b in
                        (Int(Int16(bigEndian: b.loadUnaligned(fromByteOffset: baseIdx + dyOff, as: Int16.self))),
                         UInt64(bigEndian: b.loadUnaligned(fromByteOffset: baseIdx + movOff, as: UInt64.self)),
                         UInt64(bigEndian: b.loadUnaligned(fromByteOffset: baseIdx + dirOff, as: UInt64.self)))
                    }
                    if movedMask == 0 && dirtyMask.nonzeroBitCount >= 4 {
                        stationaryDirtyCount += 1
                    }
                    let all40: UInt64 = (1 << 40) - 1
                    let hasCleanStat = (dirtyMask | movedMask) != all40
                    let hasCleanMoved = (movedMask & ~dirtyMask) != 0
                    var retainsChroma = false
                    if hasCleanStat && (oldPrevChromaMask & (1 << UInt64(i))) != 0 {
                        retainsChroma = true
                    }
                    if !retainsChroma && hasCleanMoved && oldPrevChromaMask != 0 {
                        let s0 = max(0, min(F.count - 1, (i * F.rows + dy) / F.rows))
                        let s1 = max(0, min(F.count - 1, (i * F.rows + F.rows - 1 + dy) / F.rows))
                        if (oldPrevChromaMask & ((1 << UInt64(s0)) | (1 << UInt64(s1)))) != 0 {
                            retainsChroma = true
                        }
                    }
                    if retainsChroma { prevChromaMask |= 1 << UInt64(i) }
                    else { prevChromaMask &= ~(1 << UInt64(i)) }
                } else {
                    prevChromaMask &= ~(1 << UInt64(i))
                }
            } else if inner == RetinaStripCache.reuseTag || inner == RetinaStripCache.phaseReuseTag {
                prevChromaMask &= ~(1 << UInt64(i))
            } else {
                // Only count genuinely heavy full strips (>= 32 KB compressed); tiny flat-UI LZ4 strips are cheaper on CPU
                // and would fall back to CPU on GPU anyway.
                if s.count >= 32_768 { heavyCount += 1 }
                prevChromaMask &= ~(1 << UInt64(i))
            }
        }
        if let rawPrev, oldPrevChromaMask == 0 {
            if prevChromaMask != 0 {
                // First chroma strip emitted on CPU: sync all non-chroma strips into `rawPrev` once.
                for s in 0..<F.count where (prevChromaMask & (1 << UInt64(s))) == 0 {
                    let srcPtr = flags[s] ? next : prev
                    memcpy(rawPrev + s * F.stripBytes, srcPtr + s * F.stripBytes, F.stripBytes)
                }
                rawPrevStale = false
            } else {
                rawPrevStale = true
            }
        }
        let measuredWall = Double(DispatchTime.now().uptimeNanoseconds - computeStart) / 1e6
        let scanThreadMs = diffThreadMs + (lastWasPictures ? busyScanPace : scanPace).lastThreadMs
        let measuredWorkers = scanThreadMs + encodePace.lastThreadMs
        let (cpuComputeMs, cpuThreadMs) = cpuTimingSample?(measuredWall, measuredWorkers) ?? (measuredWall, measuredWorkers)
        let dtMs = lastCPUEncodeAt >= 0 ? max(16.0, (now - lastCPUEncodeAt) * 1000.0) : 1000.0
        lastCPUEncodeAt = now
        let instantDuty = min(Double(Self.workerLimit), cpuThreadMs / dtMs)
        cpuDutyEMA = dtMs > 500.0 ? instantDuty * 0.3 : (cpuDutyEMA * 0.7 + instantDuty * 0.3)
        cpuMsEMA = cpuMsEMA.map { $0 + (cpuComputeMs - $0) * 0.2 } ?? cpuComputeMs
        if gpuEncodeMode == .adaptive, mayEncodeOnGPU, gpuDiffFailure == nil,
           !gpuEncodePolicy.isContended(vsCPU: cpuMsEMA, now: now, usesMetal4: gpuEncoderStorage?.usesMetal4 == true) {
            if now >= gpuScrollCooldownUntil && cpuDutyEMA > 0.45 && changed.count >= 12
                && (hint == nil || cpuComputeMs >= 3.0 || (useMotionV2 && gpuEncoderStorage?.usesMetal4 == true && changed.count >= 8)) {
                cpuHighDutyStreak += 1
            } else {
                cpuHighDutyStreak = 0
            }
            let dutyPromote = cpuHighDutyStreak >= 6
            let shouldPromote = heavyCount >= 4
                || (activeChroma && chromaTiles && stationaryDirtyCount >= 6)
                || (activeChroma && chromaTiles && stationaryDirtyCount >= 4 && cpuDutyEMA > 0.28)
                || dutyPromote
            if shouldPromote {
                gpuModeActive = true
                gpuLightStreak = 0
                gpuPromotedForDuty = dutyPromote
                cpuHighDutyStreak = 0
                lastGPUEncodeAt = now
            }
        }
        lastPhotoStrips = photoCount
        lastChromaStrips = chromaCount
        lastWasPictures = (photoCount + chromaCount) > 8
        pendingRefreshMask = 0
        if let cache {
            var reused = 0, stashed = [Int]()
            for i in changed {
                // Not a raw strip: its first byte is a pixel's, and one that is 6 is no STASH prefix.
                if let record = payloads[i], record.count < F.stripBytes, record.first == RetinaStripCache.stashTag { stashed.append(i) }
                if reuseSlot[i] >= 0 { cache.touch(reuseSlot[i]); reused += 1 }
                else if let p = phaseReuse[i] { cache.touch(p.slotA); cache.touch(p.slotB); reused += 1 }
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
        for i in changed { changedAt[i] = now }
        lastMask = mask
        current ^= 1
        number &+= 1
        return frame
    }

    /// Single-Command-Buffer Metal GPU encoding path on Apple Silicon. Returns nil to fall back seamlessly to CPU `encode`.
    private func encodeOnGPU(
        pixel: CVPixelBuffer, now: Double, prev: UnsafeMutableRawPointer, next: UnsafeMutableRawPointer,
        diffSource: UnsafeMutableRawPointer, depth8: Bool, mode: RetinaQualityMode,
        activeChroma: Bool, gpuEnc: RetinaGPUEncoder, syncRawPrev: Bool = false,
        dirtyHintMask: UInt64 = RetinaFrame.fullMask, verifyDirtyHint: Bool = false,
        rawDirtyHint: UInt64 = RetinaFrame.fullMask, exactMask: UInt64 = 0
    ) throws -> (frame: RetinaFrame?, ())? {
        let t0 = DispatchTime.now().uptimeNanoseconds
        let chromaBefore = prevChromaMask

        // Periodic spot-check (first GPU frame, format change, every 3600 GPU frames = 60s at 60fps): when
        // `diffSource == rawPrev`, `runFrame` updates `rawPrev` in place, so capture expected CPU diff flags first.
        var checkNs: UInt64 = 0
        var preCPUChanged: [Bool]?
        let format = CVPixelBufferGetPixelFormatType(pixel)
        let doSpotCheck = hasPrev && (gpuFrames == 0 || format != gpuFormat || (gpuFrames + 1) % 3600 == 0)
        if doSpotCheck && diffSource == rawPrev {
            let c0 = DispatchTime.now().uptimeNanoseconds
            if CVPixelBufferLockBaseAddress(pixel, .readOnly) == kCVReturnSuccess {
                defer { CVPixelBufferUnlockBaseAddress(pixel, .readOnly) }
                if let base = CVPixelBufferGetBaseAddress(pixel), CVPixelBufferGetBytesPerRow(pixel) == F.pitch {
                    var expected = [Bool](repeating: false, count: F.count)
                    expected.withUnsafeMutableBufferPointer { w in
                        DispatchQueue.concurrentPerform(iterations: F.count) { i in
                            w[i] = memcmp(base + i * F.stripBytes, diffSource + i * F.stripBytes, F.stripBytes) != 0
                        }
                    }
                    preCPUChanged = expected
                }
            }
            checkNs += DispatchTime.now().uptimeNanoseconds - c0
        }

        let photoBefore = wasPhoto
        let photoMode = !Self.photoSearchAll && photoBefore.reduce(0) { $0 + ($1 ? 1 : 0) } >= Self.photoModeStrips
        let skipMotion: [Bool] = (0..<F.count).map { i in
            !motionCopies || (photoMode && photoBefore[i] && i % Self.photoSentinel != 0)
        }
        var eligibleStashMask: UInt64 = 0
        if cache != nil && hasPrev {
            for i in 0..<F.count where now - lastChanged[i] >= stashMinAge && (prevChromaMask & (1 << UInt64(i))) == 0 {
                eligibleStashMask |= 1 << UInt64(i)
            }
        }
        let forceMask = pendingRefreshMask
        var sustained: UInt64 = 0
        for i in 0..<F.count where videoRun[i] >= Self.videoFrames && now >= videoSeenAt[i] && now - videoSeenAt[i] <= Self.videoGap {
            sustained |= 1 << UInt64(i)
        }
        if sustained != 0, !Self.videoRule { sustained = 0 }
        let photoRankEnabled = (photoLayout ?? 0) == 3
        // Pre-lease a pooled 16 MB slab so the GPU packs DR20 wire frames directly inside the SAME command buffer!
        let preLease = (photoLayout != nil || activeChroma || motionCopies || cache != nil)
            ? gpuStripArena.take(minCapacity: 16 << 20, device: gpuEnc.device) : nil

        guard let res = gpuEnc.runFrame(
            pixel: pixel,
            diffSrc: diffSource,
            prevRef: prev,
            nextRef: next,
            rawPrev: rawPrev,
            cache: cache,
            hasPrev: hasPrev,
            depth8: depth8,
            motionCopies: motionCopies,
            motionV2: motionV2,
            photoEnabled: photoLayout != nil,
            photoRank: photoRankEnabled,
            chromaEnabled: activeChroma,
            predict420: predict420,
            chromaTiles: chromaTiles,
            qualityMode: mode,
            lastMask: lastMask,
            forcedChangedMask: forceMask,
            prevChromaMask: prevChromaMask,
            eligibleStashMask: eligibleStashMask,
            frameNumber: number,
            recentScrolls: recentScrolls,
            skipMotion: skipMotion,
            wireOutBuffer: preLease?.slab.buffer,
            syncRawPrev: syncRawPrev,
            dirtyHintMask: doSpotCheck ? F.fullMask : dirtyHintMask,
            sustainedMask: sustained,
            exactMask: exactMask
        ) else {
            gpuEncodePolicy.record(ms: 99, failed: true, now: now)
            return nil
        }
        if hasPrev {
            for i in 0..<F.count where res.stripInfo[i].changed != 0 {
                let plan = res.plans[i], info = res.stripInfo[i]
                let copied = ((plan.movedLo & ~plan.dirtyLo) & info.changedTilesLo) | ((plan.movedHi & ~plan.dirtyHi) & info.changedTilesHi)
                if plan.dirtyCount >= 4, copied == 0, forceMask & (1 << UInt64(i)) == 0, res.reuseSlots[i] < 0 {
                    let running = videoSeenAt[i] >= 0 && now >= videoSeenAt[i] && now - videoSeenAt[i] <= Self.videoGap
                    videoRun[i] = running ? min(videoRun[i] + 1, 1 << 20) : 1
                    videoSeenAt[i] = now
                } else {
                    videoRun[i] = 0
                }
            }
        }

        if hasPrev {
            gpuFrames += 1
            if doSpotCheck {
                gpuFormat = format
                let c0 = DispatchTime.now().uptimeNanoseconds
                let gpuRawChanged = (0..<F.count).map { res.stripInfo[$0].rawChanged != 0 }
                var mismatchReason: String?
                if let expected = preCPUChanged {
                    if let bad = (0..<F.count).first(where: { expected[$0] != gpuRawChanged[$0] }) {
                        mismatchReason = "strip \(bad) flag differs from memcmp"
                    }
                } else if CVPixelBufferLockBaseAddress(pixel, .readOnly) == kCVReturnSuccess {
                    defer { CVPixelBufferUnlockBaseAddress(pixel, .readOnly) }
                    if let base = CVPixelBufferGetBaseAddress(pixel), CVPixelBufferGetBytesPerRow(pixel) == F.pitch {
                        mismatchReason = spotCheck(base, prev: diffSource, mask: gpuRawChanged)
                    }
                }
                checkNs += DispatchTime.now().uptimeNanoseconds - c0
                if let reason = mismatchReason {
                    gpuDiffFailure = reason
                    gpuEncoderStorage = nil
                    gpuDiffStorage = nil
                    if diffSource == rawPrev {
                        pendingRefreshMask = F.fullMask
                    }
                    NSLog("RetinaEncoder: GPU encoder disabled after spot check: %@", reason)
                    return nil
                }
            }
        }

        let gpuMs = Double(DispatchTime.now().uptimeNanoseconds - t0 - checkNs) / 1e6
        if !gpuEnc.lastWasCold { gpuEncodePolicy.record(ms: gpuMs, failed: false, now: now) }
        lastScan = (true, gpuMs)

        var changed = [Int]()
        var mask: UInt64 = 0
        var rawChangedMask: UInt64 = 0
        for i in 0..<F.count {
            if res.stripInfo[i].rawChanged != 0 { rawChangedMask |= 1 << UInt64(i) }
            if res.stripInfo[i].changed != 0 {
                changed.append(i)
                mask |= 1 << UInt64(i)
            }
        }
        if verifyDirtyHint, (rawChangedMask & ~rawDirtyHint) != 0 {
            // `prev` still holds the frame before, as raw pixels wherever that frame was not sent as chroma; a
            // miss in a chroma strip cannot be measured from here and counts as one.
            let missed = rawChangedMask & ~rawDirtyHint
            var measured: (delta: Int, text: String)?
            if missed & chromaBefore == 0, CVPixelBufferLockBaseAddress(pixel, .readOnly) == kCVReturnSuccess {
                let pitch = CVPixelBufferGetBytesPerRow(pixel)
                if let base = CVPixelBufferGetBaseAddress(pixel), pitch >= F.pitch {
                    measured = Self.measure(missed, base: base, pitch: pitch, compared: prev, depth8: depth8)
                }
                CVPixelBufferUnlockBaseAddress(pixel, .readOnly)
            }
            dirtyHintChecked(hint: rawDirtyHint, missed: missed, measured: measured, depth8: depth8, onGPU: true, now: now)
        }
        recentChanged = changed.count
        guard !changed.isEmpty else {
            lastEncodedOnGPU = true
            lastGPUEncodeAt = now
            lastPhotoStrips = 0
            lastChromaStrips = 0
            lastWasPictures = false
            if gpuEncodeMode == .adaptive, hasPrev, gpuModeActive {
                gpuLightStreak += 1
                if gpuLightStreak >= 4 {
                    gpuModeActive = false
                    gpuLightStreak = 0
                    gpuPromotedForDuty = false
                }
            }
            return (nil, ())
        }

        // Update recentScrolls from GPU hint/vote so next frame's motion search hits the fast-path!
        let movedVec = (x: Int(res.hint.movedX), y: Int(res.hint.movedY))
        if movedVec.x != 0 || movedVec.y != 0 {
            recentScrolls.removeAll { $0.x == movedVec.x && $0.y == movedVec.y }
            recentScrolls.insert(movedVec, at: 0)
            if recentScrolls.count > 3 { recentScrolls.removeLast() }
        }

        // Collect GPU REUSE hits and compute deterministic strip-stash plan (same policy as CPU path).
        var reuseSlot = [Int](repeating: -1, count: F.count)
        for i in changed { reuseSlot[i] = Int(res.reuseSlots[i]) }

        var stashSlot = [Int](repeating: -1, count: F.count)
        if let cache, hasPrev, eligibleStashMask != 0 {
            var pinned = [Bool](repeating: false, count: cache.count)
            for i in changed {
                if reuseSlot[i] >= 0 { pinned[reuseSlot[i]] = true }
                else if res.plans[i].route == 11 {
                    pinned[Int(res.plans[i].movedLo)] = true
                    pinned[Int(res.plans[i].movedHi)] = true
                }
            }
            var planned = [Int]()
            for i in changed where now - lastChanged[i] >= stashMinAge && (prevChromaMask & (1 << UInt64(i))) == 0 {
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

        // If GPU already packed the full DR20 wire frame directly into `preLease`, zero CPU memcpy needed!
        let packed = res.wirePacked && preLease != nil
        var slabLease: GPUStripArena.Lease? = packed ? preLease : nil
        var slabCursor = 0
        if !packed {
            var totalGPUBytes = 0
            for i in changed {
                let sz = Int(res.compactSizes[i])
                if sz > 0 { totalGPUBytes += sz + (stashSlot[i] >= 0 ? 3 : 0) }
            }
            if totalGPUBytes > 0 {
                if let preLease, preLease.slab.capacity >= totalGPUBytes {
                    slabLease = preLease
                } else {
                    slabLease = gpuStripArena.take(minCapacity: totalGPUBytes, device: gpuEnc.device)
                }
            }
        }

        var payloads = [Data?](repeating: nil, count: F.count)
        var cpuStrips = [Int]()
        for i in changed {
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
            let plan = res.plans[i]
            let sz = Int(res.compactSizes[i])
            let gpuSerialized = reuseSlot[i] >= 0 || plan.route == 10 || plan.route == 11
                || (plan.route == 1 && plan.dirtyCount == 0)
                || (plan.route >= 2 && plan.route <= 6) || plan.route == 8 || plan.route == 9
            if gpuSerialized && sz > 0 {
                if packed, let lease = slabLease {
                    let dst = lease.slab.base + Int(res.wireStripOffsets[i])
                    payloads[i] = Data(bytesNoCopy: dst, count: sz,
                                       deallocator: .custom { _, _ in withExtendedLifetime(lease) {} })
                } else if let lease = slabLease {
                    let slot = stashSlot[i]
                    let wrapStash = slot >= 0 && sz <= RetinaStripCache.maxStashInnerBytes
                    let dst = lease.slab.base + slabCursor
                    let total = wrapStash ? sz + 3 : sz
                    if wrapStash {
                        dst.storeBytes(of: RetinaStripCache.stashTag, as: UInt8.self)
                        dst.storeBytes(of: UInt8(slot >> 8), toByteOffset: 1, as: UInt8.self)
                        dst.storeBytes(of: UInt8(slot & 0xFF), toByteOffset: 2, as: UInt8.self)
                        memcpy(dst + 3, res.compactOut + i * F.stripBytes, sz)
                    } else {
                        memcpy(dst, res.compactOut + i * F.stripBytes, sz)
                    }
                    slabCursor += total
                    payloads[i] = Data(bytesNoCopy: dst, count: total,
                                       deallocator: .custom { _, _ in withExtendedLifetime(lease) {} })
                } else {
                    payloads[i] = wrap(copiedData(res.compactOut + i * F.stripBytes, count: sz))
                }
                continue
            }
            if reuseSlot[i] >= 0 {
                // `enc_ref_copy` already copied cacheStorage[slot] -> next (and rawPrev) on GPU!
                let slot = reuseSlot[i]
                payloads[i] = wrap(Data([RetinaStripCache.reuseTag, UInt8(slot >> 8), UInt8(slot & 0xFF)]))
                continue
            }
            if plan.route == 11 {
                payloads[i] = wrap(RetinaStripCache.packPhaseReuse(rA: Int(plan.dx), slotA: Int(plan.movedLo), slotB: Int(plan.movedHi)))
                continue
            }
            if (plan.route >= 2 && plan.route <= 6) || plan.route == 8 || plan.route == 9 {
                if (plan.route == 5 || plan.route == 6 || plan.route == 8 || plan.route == 9), let rawPrev {
                    memcpy(next + i * F.stripBytes, rawPrev + i * F.stripBytes, F.stripBytes)
                }
                cpuStrips.append(i)
            } else if plan.route == 1 && plan.dirtyCount == 0 {
                var rec = Data(count: 21)
                let moved = UInt64(plan.movedLo) | (UInt64(plan.movedHi) << 32)
                rec.withUnsafeMutableBytes { dst in
                    dst[0] = RetinaMotion.tag
                    dst.storeBytes(of: Int16(plan.dx).bigEndian, toByteOffset: 1, as: Int16.self)
                    dst.storeBytes(of: Int16(plan.dy).bigEndian, toByteOffset: 3, as: Int16.self)
                    dst.storeBytes(of: moved.bigEndian, toByteOffset: 5, as: UInt64.self)
                    dst.storeBytes(of: UInt64(0).bigEndian, toByteOffset: 13, as: UInt64.self)
                }
                payloads[i] = wrap(rec)
            } else {
                cpuStrips.append(i)
            }
        }

        if !cpuStrips.isEmpty {
            var burst = retina_interval_token()
            let inBurst = interval != nil && retina_interval_begin(interval, Self.intervalDeadline, &burst) == 0
            defer { if inBurst { retina_interval_end(interval, &burst) } }
            let burstInterval = inBurst ? interval : nil
            let workers = max(1, min(Self.workerLimit, cpuStrips.count))
            while scratch.count < workers { scratch.append(Scratch()) }
            let pool = scratch
            let hasPrevLocal = hasPrev
            let gpuChunksLocal = gpuChunks
            let photoLocal = photoLayout
            payloads.withUnsafeMutableBufferPointer { out in
                func finish(_ worker: Int, _ idx: Int) {
                    let i = cpuStrips[idx]
                    let work = pool[worker]
                    let plan = res.plans[i]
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
                    if plan.route == 1, plan.dirtyCount > 0 {
                        let count = Int(plan.dirtyCount) * RetinaGPUEncoder.motionTileWords * 4
                        let cap = 21 + min(count + count / 128 + 64, F.stripBytes - 22)
                        if work.output.count < cap { work.output.count = cap }
                        let moved = UInt64(plan.movedLo) | (UInt64(plan.movedHi) << 32)
                        let dirty = UInt64(plan.dirtyLo) | (UInt64(plan.dirtyHi) << 32)
                        let resPtr = (res.dirtyResiduals + Int(plan.residualOffset) * 4).assumingMemoryBound(to: UInt8.self)
                        let written = work.output.withUnsafeMutableBytes { dst -> Int in
                            dst[0] = RetinaMotion.tag
                            dst.storeBytes(of: Int16(plan.dx).bigEndian, toByteOffset: 1, as: Int16.self)
                            dst.storeBytes(of: Int16(plan.dy).bigEndian, toByteOffset: 3, as: Int16.self)
                            dst.storeBytes(of: moved.bigEndian, toByteOffset: 5, as: UInt64.self)
                            dst.storeBytes(of: dirty.bigEndian, toByteOffset: 13, as: UInt64.self)
                            return compression_encode_buffer(dst.bindMemory(to: UInt8.self).baseAddress! + 21,
                                                             cap - 21, resPtr, count, work.lz4Frame, COMPRESSION_LZ4)
                        }
                        if written > 0 {
                            out[i] = wrap(work.output.withUnsafeBytes { copiedData($0.baseAddress!, count: 21 + written) })
                            return
                        }
                    }
                    let dst = next + i * F.stripBytes
                    let old: UnsafeRawPointer? = hasPrevLocal ? UnsafeRawPointer(prev + i * F.stripBytes) : nil
                    let full = gpuChunksLocal
                        ? Self.encodeChunked(dst, old: old, work: work, photo: photoLocal)
                        : Self.encodeStrip(dst, old: old, work: work, photo: photoLocal)
                    out[i] = wrap(full)
                }
                if workers == 1 {
                    for idx in 0..<cpuStrips.count { finish(0, idx) }
                } else {
                    DispatchQueue.concurrentPerform(iterations: workers) { w in
                        var tok = retina_interval_token()
                        let joined = burstInterval != nil && retina_interval_join(burstInterval, &tok) == 0
                        defer { if joined { retina_interval_leave(burstInterval, &tok) } }
                        for idx in stride(from: w, to: cpuStrips.count, by: workers) { finish(w, idx) }
                    }
                }
            }
        }

        var frame = try F(number: number, mask: mask, strips: changed.map { payloads[$0]! })
        if packed, let lease = slabLease {
            let bytes = UnsafeRawBufferPointer(start: lease.slab.base, count: res.wireTotalBytes)
            frame.packedWire = DispatchData(bytesNoCopy: bytes, deallocator: .custom(nil) { withExtendedLifetime(lease) {} })
        }
        let oldPrevChromaMask = prevChromaMask
        var photoCount = 0, chromaCount = 0
        for i in 0..<F.count {
            guard let s = payloads[i] else { continue }
            let inner = s.count < F.stripBytes && s.first == RetinaStripCache.stashTag && s.count > 3
                ? s[s.startIndex + 3] : s.first
            let isPhoto = s.count < F.stripBytes && inner == RetinaPhoto.tag
            let isChroma = s.count < F.stripBytes && inner == RetinaChroma.tag
            if photoLayout != nil || activeChroma { wasPhoto[i] = isPhoto || isChroma }
            if isPhoto { photoCount += 1 }
            if isChroma {
                chromaCount += 1
                prevChromaMask |= 1 << UInt64(i)
            } else if res.plans[i].route == 1 || res.plans[i].route == 10 {
                // Motion strip: track whether clean stationary OR clean shifted tiles copied from any chroma strip.
                let plan = res.plans[i]
                let dirtyMask = UInt64(plan.dirtyLo) | (UInt64(plan.dirtyHi) << 32)
                let movedMask = UInt64(plan.movedLo) | (UInt64(plan.movedHi) << 32)
                let all40: UInt64 = (1 << 40) - 1
                let hasCleanStat = (dirtyMask | movedMask) != all40
                let hasCleanMoved = (movedMask & ~dirtyMask) != 0
                var retainsChroma = false
                if (hasCleanStat || plan.pad0 != 0) && (oldPrevChromaMask & (1 << UInt64(i))) != 0 {
                    retainsChroma = true
                }
                if !retainsChroma && hasCleanMoved && oldPrevChromaMask != 0 {
                    let s0 = max(0, min(F.count - 1, (i * F.rows + Int(plan.dy)) / F.rows))
                    let s1 = max(0, min(F.count - 1, (i * F.rows + F.rows - 1 + Int(plan.dy)) / F.rows))
                    if (oldPrevChromaMask & ((1 << UInt64(s0)) | (1 << UInt64(s1)))) != 0 {
                        retainsChroma = true
                    }
                }
                if retainsChroma {
                    prevChromaMask |= 1 << UInt64(i)
                } else {
                    prevChromaMask &= ~(1 << UInt64(i))
                }
            } else {
                prevChromaMask &= ~(1 << UInt64(i))
            }
        }
        lastPhotoStrips = photoCount
        lastChromaStrips = chromaCount
        lastEncodedOnGPU = true
        lastGPUEncodeAt = now
        let totalGpuPathMs = Double(DispatchTime.now().uptimeNanoseconds - t0 - checkNs) / 1e6
        if gpuEncodeMode == .efficient {
            gpuSlowStreak = totalGpuPathMs > Self.efficientSlowMs ? gpuSlowStreak + 1 : 0
            if gpuSlowStreak >= 6 {
                gpuSlowStreak = 0
                gpuHoldoffUntil = now + 2.0
            }
        }
        if gpuEncodeMode == .adaptive {
            let gpuContended = gpuEncodePolicy.isContended(vsCPU: cpuMsEMA, now: now, usesMetal4: gpuEnc.usesMetal4)
            let cpuFallbackScroll = photoCount + chromaCount == 0 && cpuStrips.count == changed.count
                && totalGpuPathMs > max(6.5, (cpuMsEMA ?? 5.0) * 1.35)
            if !hasPrev {
                gpuModeActive = true
                gpuLightStreak = 0
                gpuPromotedForDuty = false
            } else if gpuContended && photoCount + chromaCount < 10 {
                gpuLightStreak += 1
                if gpuLightStreak >= 2 {
                    gpuModeActive = false
                    gpuLightStreak = 0
                    gpuPromotedForDuty = false
                    if photoCount + chromaCount == 0 && totalGpuPathMs > 7.0 {
                        gpuScrollCooldownUntil = now + 2.0
                    }
                }
            } else if cpuFallbackScroll {
                gpuLightStreak += 2
                if gpuLightStreak >= 8 {
                    gpuModeActive = false
                    gpuLightStreak = 0
                    gpuPromotedForDuty = false
                    gpuScrollCooldownUntil = now + 2.0
                }
            } else if photoCount + chromaCount >= 2 {
                gpuModeActive = true
                gpuLightStreak = 0
                gpuPromotedForDuty = false
            } else if gpuEnc.usesMetal4 && changed.count >= 4 && (cpuStrips.count < changed.count || (motionV2 && cpuStrips.isEmpty))
                        // A motion v2 scroll coded whole on the GPU stays there past 7 ms (the contention rule above
                        // still ends it): its CPU path costs about 10 ms of thread time per frame.
                        && (totalGpuPathMs <= 7.0 || (motionV2 && cpuStrips.isEmpty && changed.count >= 20)) {
                gpuModeActive = true
                gpuLightStreak = 0
            } else if gpuPromotedForDuty && changed.count >= 20 && totalGpuPathMs <= 7.5 {
                gpuLightStreak = 0
            } else if gpuModeActive {
                gpuLightStreak += 1
                if gpuLightStreak >= 8 {
                    gpuModeActive = false
                    gpuLightStreak = 0
                    gpuPromotedForDuty = false
                    if photoCount + chromaCount == 0 && totalGpuPathMs > 7.0 {
                        gpuScrollCooldownUntil = now + 2.0
                    }
                }
            }
        }
        lastWasPictures = (photoCount + chromaCount) > 8
        pendingRefreshMask = 0
        if let cache {
            var reused = 0, stashed = [Int]()
            for i in changed {
                // Not a raw strip: its first byte is a pixel's, and one that is 6 is no STASH prefix.
                if let record = payloads[i], record.count < F.stripBytes, record.first == RetinaStripCache.stashTag { stashed.append(i) }
                if reuseSlot[i] >= 0 { cache.touch(reuseSlot[i]); reused += 1 }
                else if res.plans[i].route == 11 {
                    cache.touch(Int(res.plans[i].movedLo))
                    cache.touch(Int(res.plans[i].movedHi))
                    reused += 1
                }
            }
            for i in stashed {
                cache.commit(slot: stashSlot[i], from: prev + i * F.stripBytes, fingerprint: prevFP[i], originStrip: i)
            }
            for i in changed {
                let info = res.stripInfo[i]
                prevFP[i] = UInt64(info.fpLo) | (UInt64(info.fpHi) << 32)
                lastChanged[i] = now
            }
            lastCacheStats = (reused, stashed.count)
        }
        self.hasPrev = true
        for i in changed { changedAt[i] = now }
        lastMask = mask
        current ^= 1
        number &+= 1
        return (frame, ())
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
                                          F.stripBytes, work.lz4Frame, COMPRESSION_LZ4)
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

#endif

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
                if input[0] == RetinaStripCache.phaseReuseTag {
                    guard let cache, let p = RetinaStripCache.parsePhaseReuse(input),
                          p.slotA < cacheSlots, p.slotB < cacheSlots,
                          cacheValid[p.slotA], cacheValid[p.slotB],
                          !stashed.contains(p.slotA), !stashed.contains(p.slotB)
                    else { throw VideoError.invalidFrame }
                    reused.insert(p.slotA)
                    reused.insert(p.slotB)
                    let srcA = UnsafeRawPointer(cache + p.slotA * F.stripBytes) + (F.rows - p.rA) * F.pitch
                    let srcB = UnsafeRawPointer(cache + p.slotB * F.stripBytes)
                    for y in 0..<p.rA { memcpy(dst + y * pitch, srcA + y * F.pitch, F.pitch) }
                    for y in 0..<(F.rows - p.rA) { memcpy(dst + (p.rA + y) * pitch, srcB + y * F.pitch, F.pitch) }
                    return
                }
                if input[0] == RetinaMotion.tag || input[0] == RetinaMotion.v2Tag {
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
                if input[0] == RetinaChroma.tag {
                    var packed = [UInt8](repeating: 0, count: F.stripBytes)
                    var packedPrior: [UInt8]? = nil
                    if input.count >= 2 && (input[1] & RetinaChroma.tileMaskedBit) != 0, let oldBase {
                        var p = [UInt8](repeating: 0, count: F.stripBytes)
                        p.withUnsafeMutableBytes { out in
                            for y in 0..<F.rows {
                                memcpy(out.baseAddress! + y * F.pitch, oldBase + (i * F.rows + y) * oldPitch, F.pitch)
                            }
                        }
                        packedPrior = p
                    }
                    let ok = packed.withUnsafeMutableBytes { out -> Bool in
                        if let packedPrior {
                            return packedPrior.withUnsafeBytes { RetinaChroma.decode(input, dst: out.baseAddress!, prior: $0.baseAddress!) }
                        }
                        return RetinaChroma.decode(input, dst: out.baseAddress!)
                    }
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
            if input[0] == RetinaMotion.tag || input[0] == RetinaMotion.v2Tag {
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
            if input[0] == RetinaChroma.tag {
                var packed = [UInt8](repeating: 0, count: F.stripBytes)
                var packedPrior: [UInt8]? = nil
                if input.count >= 2 && (input[1] & RetinaChroma.tileMaskedBit) != 0, let oldBase {
                    var p = [UInt8](repeating: 0, count: F.stripBytes)
                    p.withUnsafeMutableBytes { out in
                        for y in 0..<F.rows {
                            memcpy(out.baseAddress! + y * F.pitch, oldBase + (i * F.rows + y) * oldPitch, F.pitch)
                        }
                    }
                    packedPrior = p
                }
                let ok = packed.withUnsafeMutableBytes { out -> Bool in
                    if let packedPrior {
                        return packedPrior.withUnsafeBytes { RetinaChroma.decode(input, dst: out.baseAddress!, prior: $0.baseAddress!) }
                    }
                    return RetinaChroma.decode(input, dst: out.baseAddress!)
                }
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
