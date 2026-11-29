import CRetinaPhoto
import Foundation
import simd

/// 5K transmission quality mode (`retina.qualityMode` UserDefaults string; live-switchable on the host).
/// The smart modes keep text, UI, and scrolling in native 5K lossless 4:4:4, and use
/// YCoCg 4:2:2 or 4:2:0 for continuous-tone photo and video strips.
public enum RetinaQualityMode: String, CaseIterable, Codable, Sendable {
    /// 100% bit-exact lossless 4:4:4 RGB (10-bit or 8-bit) on every strip.
    case lossless444 = "lossless444"
    /// Native 5K lossless 4:4:4 on all text, UI, and scrolling; YCoCg 4:2:2 on video/photo strips.
    case smart422 = "smart422"
    /// Native 5K lossless 4:4:4 on all text, UI, and scrolling; YCoCg 4:2:0 on video/photo strips.
    case smart420 = "smart420"
    /// The smart 4:2:0 path with nearby video chroma values rounded to a shared midpoint.
    case smart420LowBandwidth = "smart420LowBandwidth"
    /// Full 5K native luma + 4:2:2 chroma on all non-motion strips (motion copies stay bit-exact).
    case chroma422 = "chroma422"
    /// Full 5K native luma + 4:2:0 chroma on all non-motion strips (motion copies stay bit-exact).
    case chroma420 = "chroma420"

    public static let defaultsKey = "retina.qualityMode"

    /// Current preferred quality mode from environment (`RETINA_QUALITY`) or UserDefaults (`retina.qualityMode`).
    /// Defaults to `.smart422` so text stays native 5K lossless 4:4:4 while 60 fps video drops bandwidth and host CPU.
    public static var current: RetinaQualityMode {
        if let env = ProcessInfo.processInfo.environment["RETINA_QUALITY"],
           let mode = RetinaQualityMode(rawValue: env) {
            return mode
        }
        if let raw = UserDefaults.standard.string(forKey: defaultsKey),
           let mode = RetinaQualityMode(rawValue: raw) {
            return mode
        }
        return .smart422
    }

    /// True when the mode may emit Tag 9 `RetinaChroma` strips (requires peer `RetinaTicket.chroma`).
    public var usesChroma: Bool { self != .lossless444 }
    /// True when text/UI strips are strictly protected as lossless 4:4:4.
    public var protectsText: Bool { self != .chroma422 && self != .chroma420 }
    /// True for 4:2:0 chroma subsampling, false for 4:2:2.
    public var is420: Bool { self == .smart420 || self == .smart420LowBandwidth || self == .chroma420 }

    /// Relative sharpness rank (higher is sharper); upgrading triggers an immediate refresh of chroma strips.
    var sharpnessRank: Int {
        switch self {
        case .chroma420: return 0
        case .chroma422: return 1
        case .smart420, .smart420LowBandwidth: return 2
        case .smart422: return 3
        case .lossless444: return 4
        }
    }

    public var shortLabel: String {
        switch self {
        case .lossless444: return "Lossless 4:4:4"
        case .smart422: return "Sharp Text · 4:2:2"
        case .smart420: return "Sharp Text · 4:2:0"
        case .smart420LowBandwidth: return "Sharp Text · 4:2:0 (Lower Bandwidth)"
        case .chroma422: return "4:2:2"
        case .chroma420: return "4:2:0"
        }
    }
}

/// Chroma-subsampled strip codec (capability `retina.chroma.v1`): tag 9
/// `[9][mode][pieceRows][pieceCount][pieceCount x u32 LE size][payloads]`.
///
/// Uses exact reversible-style integer YCoCg with full native 5K luma (5120×2880, zero grayscale error) and
/// subsampled Co/Cg chroma, coded with `CRetinaPhoto`'s bit-transposed sparse plane coder (`layout = 1`, 2048-word
/// blocks, `pieceWords = 10240 = 5 × 2048`).
///
/// `mode` byte:
///   bit 0: 0 = YCoCg 4:2:2 (`widthWords = 2560`, 4 rows/piece, 16 pieces = 80 blocks; word = `[Y0, Y1, Co, Cg]`)
///          1 = YCoCg 4:2:0 (`widthWords = 1280`, 8 rows/piece, 8 luma + 4 chroma = 12 pieces = 60 blocks;
///              luma word = `[Y0, Y1, Y2, Y3]`, chroma word = `[Co0, Cg0, Co1, Cg1]`)
///   bit 1: 0 = RGB10 output (`(c8 << 2) | (c8 >> 6)`, alpha = 3), 1 = BGRA8 output (alpha = 255).
///   bit 2: 4:2:0 only. Consecutive luma samples and the two chroma pairs in each word are differenced modulo 256.
///   bit 3: Tile-masked mode (`retina.chroma-tiles.v1`). Encodes only dirty 128×64 tiles from a 40-bit tile mask;
///          clean tiles are copied untouched from the prior frame (preserving 100% native 4:4:4 text/UI around video).
///          Wire layout: `[9][mode|8][tileCount][blockCount][maskLo:u32 LE][maskHi:u8][0][0][0][blockCount x u32 LE sizes][blocks]`.
///
/// CPU encode/decode and Metal GPU encode/decode use identical unsigned-shift integer math so reconstructed pixels
/// match bit-for-bit across host and viewer with zero temporal drift.
public enum RetinaChroma {
    public static let tag: UInt8 = 9
    public static let tileMaskedBit: UInt8 = 8
    public static let blockWords = Int(RETINA_PHOTO_BLOCK)  // 2048
    public static let blockBytes = blockWords * 4  // 8192
    public static let pieceWords = 10_240  // 5 * RETINA_PHOTO_BLOCK (2048)
    public static let pieceBytes = pieceWords * 4  // 40,960 bytes
    public static let blocksPerPiece = pieceWords / Int(RETINA_PHOTO_BLOCK)  // 5
    public static let maskedHeaderFixed = 12  // [9][mode][tileCount][blockCount][maskLo:4][maskHi:1][0,0,0]

    // 4:2:2 geometry: 2560 words/row x 64 rows = 163,840 words = 16 pieces of 4 rows = 80 blocks.
    public static let width422 = RetinaFrame.width / 2  // 2560
    public static let rows422 = 4
    public static let count422 = RetinaFrame.rows / rows422  // 16
    public static let blocks422 = count422 * blocksPerPiece  // 80
    public static let headerBytes422 = 4 + 4 * count422  // 68

    // 4:2:0 geometry: 1280 words/row x 64 luma rows (8 pieces = 40 blocks) + 1280 x 32 chroma rows (4 pieces = 20 blocks).
    public static let width420 = RetinaFrame.width / 4  // 1280
    public static let rows420 = 8
    public static let lumaPieces420 = RetinaFrame.rows / rows420  // 8
    public static let chromaPieces420 = (RetinaFrame.rows / 2) / rows420  // 4
    public static let count420 = lumaPieces420 + chromaPieces420  // 12
    public static let lumaBlocks420 = lumaPieces420 * blocksPerPiece  // 40
    public static let chromaBlocks420 = chromaPieces420 * blocksPerPiece  // 20
    public static let blocks420 = lumaBlocks420 + chromaBlocks420  // 60
    public static let headerBytes420 = 4 + 4 * count420  // 52

    // GPU staging region layout (in 32-bit words; all fit comfortably inside RetinaGPUDecoder.jobBytes).
    // All pieces (including piece 0!) unpack on the GPU via `retina_chroma_unpack` + `retina_chroma_row0`,
    // eliminating CPU bit-untranspose & uncached staging reads in `restore` (~60% less iMac CPU decode time!).
    // 4:2:2 region: [table: 2*80 = 160][planes: <= 80*2048 = 163840]
    public static let region422Table = 0
    public static let region422Planes = 2 * blocks422  // 160
    public static let region422Bytes = (region422Planes + blocks422 * blockWords) * 4  // 656,000

    // 4:2:0 region: [table: 2*60 = 120][planes: <= 60*2048 = 122880]
    public static let region420Table = 0
    public static let region420Planes = 2 * blocks420  // 120
    public static let region420Bytes = (region420Planes + blocks420 * blockWords) * 4  // 492,000

    // Tile-masked region: [table: 2*80 = 160][planes: <= 80*2048 = 163840]
    public static let regionMaskedTable = 0
    public static let regionMaskedPlanes = 2 * blocks422  // 160
    public static let regionMaskedBytes = (regionMaskedPlanes + blocks422 * blockWords) * 4  // 656,000

    public struct MaskedHeader {
        public let mode: UInt8
        public let is420: Bool
        public let depth8: Bool
        public let predict420: Bool
        public let tileCount: Int
        public let blockCount: Int
        public let maskLo: UInt32
        public let maskHi: UInt32
        public let headerBytes: Int
    }

    @inline(__always) public static func modeByte(is420: Bool, depth8: Bool) -> UInt8 {
        (is420 ? 1 : 0) | (depth8 ? 2 : 0)
    }

    static func supportsMode(_ mode: UInt8) -> Bool {
        guard (mode & ~15) == 0 else { return false }
        let base = mode & 7
        return base < 4 || base == 5 || base == 7
    }

    static func parseMaskedHeader(_ record: UnsafeRawBufferPointer) -> MaskedHeader? {
        guard record.count >= maskedHeaderFixed, record[0] == tag else { return nil }
        let mode = record[1]
        guard (mode & tileMaskedBit) != 0, supportsMode(mode) else { return nil }
        let is420 = (mode & 1) != 0
        let depth8 = (mode & 2) != 0
        let predict420 = (mode & 4) != 0
        let tileCount = Int(record[2])
        let blockCount = Int(record[3])
        guard (1...39).contains(tileCount), record[9] == 0, record[10] == 0, record[11] == 0 else { return nil }
        let expectedBlocks = is420 ? (tileCount + (tileCount + 1) / 2) : (tileCount * 2)
        guard blockCount == expectedBlocks else { return nil }
        let maskLo = UInt32(littleEndian: record.loadUnaligned(fromByteOffset: 4, as: UInt32.self))
        let maskHi = UInt32(record[8])
        let mask = UInt64(maskLo) | (UInt64(maskHi) << 32)
        guard mask.nonzeroBitCount == tileCount else { return nil }
        let hdr = maskedHeaderFixed + 4 * blockCount
        guard record.count >= hdr else { return nil }
        return MaskedHeader(mode: mode, is420: is420, depth8: depth8, predict420: predict420,
                            tileCount: tileCount, blockCount: blockCount,
                            maskLo: maskLo, maskHi: maskHi, headerBytes: hdr)
    }

    /// Add four bytes independently so a carry cannot cross a sample boundary.
    @inline(__always) private static func addBytes(_ a: UInt32, _ b: UInt32) -> UInt32 {
        ((a & 0x7f7f_7f7f) + (b & 0x7f7f_7f7f)) ^ ((a ^ b) & 0x8080_8080)
    }

    @inline(__always) private static func unzig8(_ z: UInt32) -> UInt32 {
        ((z >> 1) & 0x7f7f_7f7f) ^ ((z & 0x0101_0101) &* 0xFF)
    }

    @inline(__always) private static func restoreLuma(_ word: UInt32) -> UInt32 {
        let pairs = addBytes(word, word << 8)
        return addBytes(pairs, pairs << 16)
    }

    /// Unpacks one 2048-word plane-coded (or uncoded raw 8192B) block into 2048 unzigzagged residual words.
    private static func decodeBlockResiduals(_ input: UnsafeRawPointer, size: Int,
                                             out: UnsafeMutablePointer<UInt32>) -> Bool {
        var planes = [UInt32](repeating: 0, count: blockWords)
        var entry: (UInt32, UInt32) = (0, 0)
        let ok = planes.withUnsafeMutableBufferPointer { pBuf in
            withUnsafeMutablePointer(to: &entry) { ePtr in
                ePtr.withMemoryRebound(to: UInt32.self, capacity: 2) { tbl in
                    retina_photo_planes(input, size, blockWords, size == blockBytes ? 0 : 1,
                                        pBuf.baseAddress!, 0, tbl) >= 0
                }
            }
        }
        guard ok else { return false }
        let present = entry.1
        if present == 0 {
            out.initialize(repeating: 0, count: blockWords)
            return true
        }
        // Build word[32*g + j] from the packed present bit-planes (64 words per present plane).
        var planeBase = [Int](repeating: -1, count: 32)
        var off = 0
        for p in 0..<32 where (present & (UInt32(1) << UInt32(p))) != 0 {
            planeBase[p] = off
            off += 64
        }
        for g in 0..<64 {
            let base = g * 32
            for j in 0..<32 { out[base + j] = 0 }
            for p in 0..<32 {
                let pb = planeBase[p]
                if pb < 0 { continue }
                let bits = planes[pb + g]
                if bits == 0 { continue }
                let setBit = UInt32(1) << UInt32(p)
                var m = bits
                while m != 0 {
                    let j = m.trailingZeroBitCount
                    out[base + j] |= setBit
                    m &= m - 1
                }
            }
            for j in 0..<32 { out[base + j] = unzig8(out[base + j]) }
        }
        return true
    }

    @inline(__always) private static func extractRGB(_ px: UInt32, depth8: Bool) -> (r: Int, g: Int, b: Int) {
        if depth8 {
            return (Int((px >> 16) & 0xFF), Int((px >> 8) & 0xFF), Int(px & 0xFF))
        }
        return (Int((px >> 22) & 0xFF), Int((px >> 12) & 0xFF), Int((px >> 2) & 0xFF))
    }

    @inline(__always) private static func clampByte(_ v: Int) -> UInt32 {
        v <= 0 ? 0 : (v >= 255 ? 255 : UInt32(v))
    }

    @inline(__always) public static func packPixel(r: Int, g: Int, b: Int, depth8: Bool) -> UInt32 {
        let ur = clampByte(r), ug = clampByte(g), ub = clampByte(b)
        if depth8 {
            return 0xFF00_0000 | (ur << 16) | (ug << 8) | ub
        }
        let r10 = (ur << 2) | (ur >> 6)
        let g10 = (ug << 2) | (ug >> 6)
        let b10 = (ub << 2) | (ub >> 6)
        return 0xC000_0000 | (r10 << 20) | (g10 << 10) | b10
    }

    @inline(__always) public static func ycocgToPixel(y: UInt32, co: UInt32, cg: UInt32, depth8: Bool) -> UInt32 {
        let yi = Int(y)
        let coi = Int(co) - 128
        let cgi = Int(cg) - 128
        let t = yi - cgi
        return packPixel(r: t + coi, g: yi + cgi, b: t - coi, depth8: depth8)
    }

    @inline(__always) private static func colorComponents(_ word: UInt32, depth8: Bool) -> SIMD3<Int32> {
        let (r, g, b) = extractRGB(word, depth8: depth8)
        return SIMD3(Int32((r + 2 * g + b + 2) >> 2), Int32((r - b + 256) >> 1), Int32((2 * g - r - b + 512) >> 2))
    }

    /// The smart presets keep text lossless. Inspect a narrow band on either side of the
    /// strip as well, so a glyph crossing its boundary keeps its antialiased tips.
    static func isVideoStrip(_ frame: UnsafeRawPointer, pitch: Int, index: Int, depth8: Bool) -> Bool {
        let w = RetinaFrame.width, rows = RetinaFrame.rows
        let start = index * rows, end = start + rows
        var flat = 0, crispY = 0, sharpFlatC = 0
        for row in max(0, start - 16)..<min(RetinaFrame.height, end + 16) {
            let inside = row >= start && row < end
            let sampleStrokes = row.isMultiple(of: 2)
            if !inside && !sampleStrokes { continue }
            let px = (frame + row * pitch).assumingMemoryBound(to: UInt32.self)
            var prev2 = px[0], prev = prev2, cur = px[1]
            var leftFlank = colorComponents(prev2, depth8: depth8)
            var previous = leftFlank, current = colorComponents(cur, depth8: depth8)
            var narrow = 0
            for x in 1..<w {
                let next = x + 1 < w ? px[x + 1] : cur
                let rightFlank = colorComponents(next, depth8: depth8)
                if inside {
                    if cur == prev { flat += 1 }
                    if abs(current.x - previous.x) >= 32 && previous.x == leftFlank.x { crispY += 1 }
                    let chromaStep = max(abs(current.y - previous.y), abs(current.z - previous.z))
                    if chromaStep >= 16 && (prev == prev2 || cur == next) { sharpFlatC += 1 }
                }
                if sampleStrokes {
                    if x.isMultiple(of: 128) { narrow = 0 }
                    let peak = simd_max(previous, current) &- simd_max(leftFlank, rightFlank)
                    let trough = simd_min(leftFlank, rightFlank) &- simd_min(previous, current)
                    if any(simd_max(peak, trough) .>= SIMD3(48, 20, 20)) {
                        narrow += 1
                        if narrow >= 5 { return false }
                    }
                }
                prev2 = prev
                prev = cur
                cur = next
                leftFlank = previous
                previous = current
                current = rightFlank
            }
            if flat >= 262_000 || (flat >= 82_000 && (crispY > 0 || sharpFlatC > 0)) || crispY >= 64 || sharpFlatC >= 48 {
                return false
            }
        }
        return true
    }

    /// Each 4:2:0 word holds chroma for two neighboring 2×2 patches; pairs of adjacent chroma rows form a 4×4 pixel
    /// patch (2×2 chroma samples). Sharing a channel only within two codes leaves luma 100% exact and matches
    /// horizontal pair-merge identically on vertically uniform stripes while cutting video chroma bytes in half.
    @inline(__always) private static func mergeSimilarChroma(_ left: inout UInt32, _ right: inout UInt32) {
        if max(left, right) - min(left, right) <= 2 {
            let midpoint = (left + right + 1) >> 1
            left = midpoint
            right = midpoint
        }
    }

    @inline(__always) private static func mergeSimilarChromaQuad(
        _ a: inout UInt32, _ b: inout UInt32, _ c: inout UInt32, _ d: inout UInt32
    ) {
        let mn = min(min(a, b), min(c, d))
        let mx = max(max(a, b), max(c, d))
        if mx - mn <= 2 {
            let mid = (a + b + c + d + 2) >> 2
            a = mid; b = mid; c = mid; d = mid
        } else {
            mergeSimilarChroma(&a, &b)
            mergeSimilarChroma(&c, &d)
        }
    }

    /// CPU encoder: encodes one packed strip as Tag 9 (`4:2:2` or `4:2:0`), writing the exact reconstructed
    /// pixels to `reconstructed` (if non-nil, `RetinaFrame.stripBytes`) so encoder and decoder stay bit-identical.
    /// Returns record size in bytes, or nil if it would not shrink below a raw strip.
    public static func encode(_ strip: UnsafeRawPointer, is420: Bool, depth8: Bool,
                              reconstructed: UnsafeMutableRawPointer?,
                              output: UnsafeMutableRawPointer, capacity: Int) -> Int? {
        encode(strip, is420: is420, depth8: depth8, mergeChroma: false, reconstructed: reconstructed,
               output: output, capacity: capacity)
    }

    static func encode(_ strip: UnsafeRawPointer, is420: Bool, depth8: Bool, mergeChroma: Bool,
                       reconstructed: UnsafeMutableRawPointer?,
                       output: UnsafeMutableRawPointer, capacity: Int) -> Int? {
        let out = output.assumingMemoryBound(to: UInt8.self)
        let mode = modeByte(is420: is420, depth8: depth8)
        let src = strip.assumingMemoryBound(to: UInt32.self)
        let recon = reconstructed?.assumingMemoryBound(to: UInt32.self)

        if !is420 {
            let header = headerBytes422
            guard capacity > header else { return nil }
            out[0] = tag
            out[1] = mode
            out[2] = UInt8(rows422)
            out[3] = UInt8(count422)
            var packed = [UInt32](repeating: 0, count: width422 * RetinaFrame.rows)
            for y in 0..<RetinaFrame.rows {
                let rowOff = y * RetinaFrame.width
                let outOff = y * width422
                for x in 0..<width422 {
                    let (r0, g0, b0) = extractRGB(src[rowOff + 2 * x], depth8: depth8)
                    let (r1, g1, b1) = extractRGB(src[rowOff + 2 * x + 1], depth8: depth8)
                    let y0 = UInt32((r0 + 2 * g0 + b0 + 2) >> 2)
                    let y1 = UInt32((r1 + 2 * g1 + b1 + 2) >> 2)
                    let rA = (r0 + r1 + 1) >> 1
                    let gA = (g0 + g1 + 1) >> 1
                    let bA = (b0 + b1 + 1) >> 1
                    let co = UInt32((rA - bA + 256) >> 1)
                    let cg = UInt32((2 * gA - rA - bA + 512) >> 2)
                    packed[outOff + x] = y0 | (y1 << 8) | (co << 16) | (cg << 24)
                    if let recon {
                        recon[rowOff + 2 * x] = ycocgToPixel(y: y0, co: co, cg: cg, depth8: depth8)
                        recon[rowOff + 2 * x + 1] = ycocgToPixel(y: y1, co: co, cg: cg, depth8: depth8)
                    }
                }
            }
            return packed.withUnsafeBytes { buf -> Int? in
                let base = buf.baseAddress!
                var at = header
                for c in 0..<count422 {
                    let room = min(pieceBytes - 1, capacity - at)
                    guard room > 0 else { return nil }
                    var n = retina_photo_encode(base, output + at, room, width422, c * pieceWords, pieceWords, 1)
                    guard n >= 0 else { return nil }
                    if n == 0 {
                        guard capacity - at >= pieceBytes,
                              retina_photo_forward(base, output + at, width422, c * pieceWords, pieceWords, 1) == 0
                        else { return nil }
                        n = pieceBytes
                    }
                    output.storeBytes(of: UInt32(n).littleEndian, toByteOffset: 4 + 4 * c, as: UInt32.self)
                    at += n
                    if at > RetinaFrame.stripBytes - 4 { return nil }
                }
                return at < RetinaFrame.stripBytes - 4 ? at : nil
            }
        } else {
            let header = headerBytes420
            guard capacity > header else { return nil }
            out[0] = tag
            out[1] = mode
            out[2] = UInt8(rows420)
            out[3] = UInt8(count420)
            var luma = [UInt32](repeating: 0, count: width420 * RetinaFrame.rows)
            var chroma = [UInt32](repeating: 0, count: width420 * (RetinaFrame.rows / 2))
            for cy in 0..<(RetinaFrame.rows / 2) {
                let rTop = (2 * cy) * RetinaFrame.width
                let rBot = (2 * cy + 1) * RetinaFrame.width
                let lTop = (2 * cy) * width420
                let lBot = (2 * cy + 1) * width420
                let cOff = cy * width420
                for x in 0..<width420 {
                    let x0 = 4 * x
                    let (r00, g00, b00) = extractRGB(src[rTop + x0], depth8: depth8)
                    let (r01, g01, b01) = extractRGB(src[rTop + x0 + 1], depth8: depth8)
                    let (r02, g02, b02) = extractRGB(src[rTop + x0 + 2], depth8: depth8)
                    let (r03, g03, b03) = extractRGB(src[rTop + x0 + 3], depth8: depth8)
                    let (r10, g10, b10) = extractRGB(src[rBot + x0], depth8: depth8)
                    let (r11, g11, b11) = extractRGB(src[rBot + x0 + 1], depth8: depth8)
                    let (r12, g12, b12) = extractRGB(src[rBot + x0 + 2], depth8: depth8)
                    let (r13, g13, b13) = extractRGB(src[rBot + x0 + 3], depth8: depth8)

                    let y00 = UInt32((r00 + 2 * g00 + b00 + 2) >> 2)
                    let y01 = UInt32((r01 + 2 * g01 + b01 + 2) >> 2)
                    let y02 = UInt32((r02 + 2 * g02 + b02 + 2) >> 2)
                    let y03 = UInt32((r03 + 2 * g03 + b03 + 2) >> 2)
                    let y10 = UInt32((r10 + 2 * g10 + b10 + 2) >> 2)
                    let y11 = UInt32((r11 + 2 * g11 + b11 + 2) >> 2)
                    let y12 = UInt32((r12 + 2 * g12 + b12 + 2) >> 2)
                    let y13 = UInt32((r13 + 2 * g13 + b13 + 2) >> 2)

                    let rA0 = (r00 + r01 + r10 + r11 + 2) >> 2
                    let gA0 = (g00 + g01 + g10 + g11 + 2) >> 2
                    let bA0 = (b00 + b01 + b10 + b11 + 2) >> 2
                    let co0 = UInt32((rA0 - bA0 + 256) >> 1)
                    let cg0 = UInt32((2 * gA0 - rA0 - bA0 + 512) >> 2)

                    let rA1 = (r02 + r03 + r12 + r13 + 2) >> 2
                    let gA1 = (g02 + g03 + g12 + g13 + 2) >> 2
                    let bA1 = (b02 + b03 + b12 + b13 + 2) >> 2
                    let co1 = UInt32((rA1 - bA1 + 256) >> 1)
                    let cg1 = UInt32((2 * gA1 - rA1 - bA1 + 512) >> 2)

                    luma[lTop + x] = y00 | (y01 << 8) | (y02 << 16) | (y03 << 24)
                    luma[lBot + x] = y10 | (y11 << 8) | (y12 << 16) | (y13 << 24)
                    chroma[cOff + x] = co0 | (cg0 << 8) | (co1 << 16) | (cg1 << 24)
                }
            }
            if mergeChroma {
                for cyPair in stride(from: 0, to: RetinaFrame.rows / 2, by: 2) {
                    let c0 = cyPair * width420
                    let c1 = (cyPair + 1) * width420
                    for x in 0..<width420 {
                        let w0 = chroma[c0 + x], w1 = chroma[c1 + x]
                        var co00 = w0 & 0xFF, cg00 = (w0 >> 8) & 0xFF, co01 = (w0 >> 16) & 0xFF, cg01 = (w0 >> 24) & 0xFF
                        var co10 = w1 & 0xFF, cg10 = (w1 >> 8) & 0xFF, co11 = (w1 >> 16) & 0xFF, cg11 = (w1 >> 24) & 0xFF
                        mergeSimilarChromaQuad(&co00, &co01, &co10, &co11)
                        mergeSimilarChromaQuad(&cg00, &cg01, &cg10, &cg11)
                        chroma[c0 + x] = co00 | (cg00 << 8) | (co01 << 16) | (cg01 << 24)
                        chroma[c1 + x] = co10 | (cg10 << 8) | (co11 << 16) | (cg11 << 24)
                    }
                }
            }
            if let recon {
                for cy in 0..<(RetinaFrame.rows / 2) {
                    let rTop = (2 * cy) * RetinaFrame.width
                    let rBot = (2 * cy + 1) * RetinaFrame.width
                    let lTop = (2 * cy) * width420
                    let lBot = (2 * cy + 1) * width420
                    let cOff = cy * width420
                    for x in 0..<width420 {
                        let x0 = 4 * x
                        let lt = luma[lTop + x], lb = luma[lBot + x], cw = chroma[cOff + x]
                        let co0 = cw & 0xFF, cg0 = (cw >> 8) & 0xFF, co1 = (cw >> 16) & 0xFF, cg1 = (cw >> 24) & 0xFF
                        recon[rTop + x0]     = ycocgToPixel(y: lt & 0xFF,         co: co0, cg: cg0, depth8: depth8)
                        recon[rTop + x0 + 1] = ycocgToPixel(y: (lt >> 8) & 0xFF,  co: co0, cg: cg0, depth8: depth8)
                        recon[rTop + x0 + 2] = ycocgToPixel(y: (lt >> 16) & 0xFF, co: co1, cg: cg1, depth8: depth8)
                        recon[rTop + x0 + 3] = ycocgToPixel(y: (lt >> 24) & 0xFF, co: co1, cg: cg1, depth8: depth8)
                        recon[rBot + x0]     = ycocgToPixel(y: lb & 0xFF,         co: co0, cg: cg0, depth8: depth8)
                        recon[rBot + x0 + 1] = ycocgToPixel(y: (lb >> 8) & 0xFF,  co: co0, cg: cg0, depth8: depth8)
                        recon[rBot + x0 + 2] = ycocgToPixel(y: (lb >> 16) & 0xFF, co: co1, cg: cg1, depth8: depth8)
                        recon[rBot + x0 + 3] = ycocgToPixel(y: (lb >> 24) & 0xFF, co: co1, cg: cg1, depth8: depth8)
                    }
                }
            }
            return luma.withUnsafeBytes { lBuf -> Int? in
                chroma.withUnsafeBytes { cBuf -> Int? in
                    let lBase = lBuf.baseAddress!, cBase = cBuf.baseAddress!
                    var at = header
                    for c in 0..<lumaPieces420 {
                        let room = min(pieceBytes - 1, capacity - at)
                        guard room > 0 else { return nil }
                        var n = retina_photo_encode(lBase, output + at, room, width420, c * pieceWords, pieceWords, 1)
                        guard n >= 0 else { return nil }
                        if n == 0 {
                            guard capacity - at >= pieceBytes,
                                  retina_photo_forward(lBase, output + at, width420, c * pieceWords, pieceWords, 1) == 0
                            else { return nil }
                            n = pieceBytes
                        }
                        output.storeBytes(of: UInt32(n).littleEndian, toByteOffset: 4 + 4 * c, as: UInt32.self)
                        at += n
                        if at > RetinaFrame.stripBytes - 4 { return nil }
                    }
                    for c in 0..<chromaPieces420 {
                        let idx = lumaPieces420 + c
                        let room = min(pieceBytes - 1, capacity - at)
                        guard room > 0 else { return nil }
                        var n = retina_photo_encode(cBase, output + at, room, width420, c * pieceWords, pieceWords, 1)
                        guard n >= 0 else { return nil }
                        if n == 0 {
                            guard capacity - at >= pieceBytes,
                                  retina_photo_forward(cBase, output + at, width420, c * pieceWords, pieceWords, 1) == 0
                            else { return nil }
                            n = pieceBytes
                        }
                        output.storeBytes(of: UInt32(n).littleEndian, toByteOffset: 4 + 4 * idx, as: UInt32.self)
                        at += n
                        if at > RetinaFrame.stripBytes - 4 { return nil }
                    }
                    return at < RetinaFrame.stripBytes - 4 ? at : nil
                }
            }
        }
    }

    /// CPU reference decoder into a packed 5K strip at `dst`. `prior` is required for tile-masked records (`mode | 8`).
    public static func decode(_ record: UnsafeRawBufferPointer, dst: UnsafeMutableRawPointer,
                              prior: UnsafeRawPointer? = nil) -> Bool {
        guard record.count >= 4, record[0] == tag else { return false }
        let mode = record[1]
        guard supportsMode(mode) else { return false }
        if (mode & tileMaskedBit) != 0 {
            return decodeMasked(record, dst: dst, prior: prior)
        }
        let is420 = (mode & 1) != 0
        let depth8 = (mode & 2) != 0
        let input = record.baseAddress!
        let out = dst.assumingMemoryBound(to: UInt32.self)

        if !is420 {
            guard record.count >= headerBytes422, Int(record[2]) == rows422, Int(record[3]) == count422 else { return false }
            var packed = [UInt32](repeating: 0, count: width422 * RetinaFrame.rows)
            let ok = packed.withUnsafeMutableBytes { buf -> Bool in
                let base = buf.baseAddress!
                var at = headerBytes422
                for c in 0..<count422 {
                    let n = Int(UInt32(littleEndian: record.loadUnaligned(fromByteOffset: 4 + 4 * c, as: UInt32.self)))
                    guard (1...pieceBytes).contains(n), at + n <= record.count else { return false }
                    let status = n == pieceBytes
                        ? retina_photo_inverse(input + at, base, width422, c * pieceWords, pieceWords, 1, nil)
                        : retina_photo_decode(input + at, n, base, width422, c * pieceWords, pieceWords, 1, nil)
                    guard status == 0 else { return false }
                    at += n
                }
                return at == record.count
            }
            guard ok else { return false }
            for y in 0..<RetinaFrame.rows {
                let rowOff = y * RetinaFrame.width
                let inOff = y * width422
                for x in 0..<width422 {
                    let w = packed[inOff + x]
                    let y0 = w & 0xFF, y1 = (w >> 8) & 0xFF, co = (w >> 16) & 0xFF, cg = (w >> 24) & 0xFF
                    out[rowOff + 2 * x] = ycocgToPixel(y: y0, co: co, cg: cg, depth8: depth8)
                    out[rowOff + 2 * x + 1] = ycocgToPixel(y: y1, co: co, cg: cg, depth8: depth8)
                }
            }
            return true
        } else {
            guard record.count >= headerBytes420, Int(record[2]) == rows420, Int(record[3]) == count420 else { return false }
            var luma = [UInt32](repeating: 0, count: width420 * RetinaFrame.rows)
            var chroma = [UInt32](repeating: 0, count: width420 * (RetinaFrame.rows / 2))
            let ok = luma.withUnsafeMutableBytes { lBuf -> Bool in
                chroma.withUnsafeMutableBytes { cBuf -> Bool in
                    let lBase = lBuf.baseAddress!, cBase = cBuf.baseAddress!
                    var at = headerBytes420
                    for c in 0..<lumaPieces420 {
                        let n = Int(UInt32(littleEndian: record.loadUnaligned(fromByteOffset: 4 + 4 * c, as: UInt32.self)))
                        guard (1...pieceBytes).contains(n), at + n <= record.count else { return false }
                        let status = n == pieceBytes
                            ? retina_photo_inverse(input + at, lBase, width420, c * pieceWords, pieceWords, 1, nil)
                            : retina_photo_decode(input + at, n, lBase, width420, c * pieceWords, pieceWords, 1, nil)
                        guard status == 0 else { return false }
                        at += n
                    }
                    for c in 0..<chromaPieces420 {
                        let idx = lumaPieces420 + c
                        let n = Int(UInt32(littleEndian: record.loadUnaligned(fromByteOffset: 4 + 4 * idx, as: UInt32.self)))
                        guard (1...pieceBytes).contains(n), at + n <= record.count else { return false }
                        let status = n == pieceBytes
                            ? retina_photo_inverse(input + at, cBase, width420, c * pieceWords, pieceWords, 1, nil)
                            : retina_photo_decode(input + at, n, cBase, width420, c * pieceWords, pieceWords, 1, nil)
                        guard status == 0 else { return false }
                        at += n
                    }
                    return at == record.count
                }
            }
            guard ok else { return false }
            for cy in 0..<(RetinaFrame.rows / 2) {
                let rTop = (2 * cy) * RetinaFrame.width
                let rBot = (2 * cy + 1) * RetinaFrame.width
                let lTop = (2 * cy) * width420
                let lBot = (2 * cy + 1) * width420
                let cOff = cy * width420
                for x in 0..<width420 {
                    var lt = luma[lTop + x], lb = luma[lBot + x], cw = chroma[cOff + x]
                    if mode & 4 != 0 {
                        lt = restoreLuma(lt)
                        lb = restoreLuma(lb)
                        cw = addBytes(cw, cw << 16)
                    }
                    let co0 = cw & 0xFF, cg0 = (cw >> 8) & 0xFF, co1 = (cw >> 16) & 0xFF, cg1 = (cw >> 24) & 0xFF
                    let x0 = 4 * x
                    out[rTop + x0]     = ycocgToPixel(y: lt & 0xFF,         co: co0, cg: cg0, depth8: depth8)
                    out[rTop + x0 + 1] = ycocgToPixel(y: (lt >> 8) & 0xFF,  co: co0, cg: cg0, depth8: depth8)
                    out[rTop + x0 + 2] = ycocgToPixel(y: (lt >> 16) & 0xFF, co: co1, cg: cg1, depth8: depth8)
                    out[rTop + x0 + 3] = ycocgToPixel(y: (lt >> 24) & 0xFF, co: co1, cg: cg1, depth8: depth8)
                    out[rBot + x0]     = ycocgToPixel(y: lb & 0xFF,         co: co0, cg: cg0, depth8: depth8)
                    out[rBot + x0 + 1] = ycocgToPixel(y: (lb >> 8) & 0xFF,  co: co0, cg: cg0, depth8: depth8)
                    out[rBot + x0 + 2] = ycocgToPixel(y: (lb >> 16) & 0xFF, co: co1, cg: cg1, depth8: depth8)
                    out[rBot + x0 + 3] = ycocgToPixel(y: (lb >> 24) & 0xFF, co: co1, cg: cg1, depth8: depth8)
                }
            }
            return true
        }
    }

    private static func decodeMasked(_ record: UnsafeRawBufferPointer, dst: UnsafeMutableRawPointer,
                                     prior: UnsafeRawPointer?) -> Bool {
        guard let prior else { return false }
        memcpy(dst, prior, RetinaFrame.stripBytes)
        return decodeDirtyTiles(record, dst: dst)
    }

    /// Writes only the columns included in this record. Clean columns belong to the previous frame.
    static func decodeDirtyTiles(_ record: UnsafeRawBufferPointer, dst: UnsafeMutableRawPointer) -> Bool {
        guard let h = parseMaskedHeader(record) else { return false }
        let input = record.baseAddress!
        let out = dst.assumingMemoryBound(to: UInt32.self)
        let mask = UInt64(h.maskLo) | (UInt64(h.maskHi) << 32)

        var dirtyCols = [Int]()
        dirtyCols.reserveCapacity(h.tileCount)
        for col in 0..<40 where (mask & (UInt64(1) << UInt64(col))) != 0 {
            dirtyCols.append(col)
        }

        // Decode all block residuals (each block = 2048 unzigzagged residual words).
        var blocks = [UInt32](repeating: 0, count: h.blockCount * blockWords)
        var at = h.headerBytes
        let blocksOk = blocks.withUnsafeMutableBufferPointer { buf -> Bool in
            for b in 0..<h.blockCount {
                let n = Int(UInt32(littleEndian: record.loadUnaligned(fromByteOffset: maskedHeaderFixed + 4 * b, as: UInt32.self)))
                guard (1...blockBytes).contains(n), at + n <= record.count else { return false }
                guard decodeBlockResiduals(input + at, size: n, out: buf.baseAddress! + b * blockWords) else { return false }
                at += n
            }
            return at == record.count
        }
        guard blocksOk else { return false }

        if !h.is420 {
            for (t, col) in dirtyCols.enumerated() {
                let base = t * 2 * blockWords
                let xBase = col * 128
                // Row 0: left predictor across 64 words.
                var acc = [UInt32](repeating: 0, count: 64)
                var left: UInt32 = 0
                for lx in 0..<64 {
                    left = addBytes(left, blocks[base + lx])
                    acc[lx] = left
                    let y0 = left & 0xFF, y1 = (left >> 8) & 0xFF, co = (left >> 16) & 0xFF, cg = (left >> 24) & 0xFF
                    out[xBase + 2 * lx]     = ycocgToPixel(y: y0, co: co, cg: cg, depth8: h.depth8)
                    out[xBase + 2 * lx + 1] = ycocgToPixel(y: y1, co: co, cg: cg, depth8: h.depth8)
                }
                for y in 1..<RetinaFrame.rows {
                    let rowOff = y * RetinaFrame.width + xBase
                    let bRow = base + y * 64
                    for lx in 0..<64 {
                        let w = addBytes(acc[lx], blocks[bRow + lx])
                        acc[lx] = w
                        let y0 = w & 0xFF, y1 = (w >> 8) & 0xFF, co = (w >> 16) & 0xFF, cg = (w >> 24) & 0xFF
                        out[rowOff + 2 * lx]     = ycocgToPixel(y: y0, co: co, cg: cg, depth8: h.depth8)
                        out[rowOff + 2 * lx + 1] = ycocgToPixel(y: y1, co: co, cg: cg, depth8: h.depth8)
                    }
                }
            }
            return true
        } else {
            let lumaTotal = h.tileCount * blockWords
            for (t, col) in dirtyCols.enumerated() {
                let lBase = t * blockWords
                let cBase = lumaTotal + t * 1024
                let xBase = col * 128
                var lAcc = [UInt32](repeating: 0, count: 32)
                var cAcc = [UInt32](repeating: 0, count: 32)
                var leftL: UInt32 = 0, leftC: UInt32 = 0
                for lx in 0..<32 {
                    leftL = addBytes(leftL, blocks[lBase + lx])
                    leftC = addBytes(leftC, blocks[cBase + lx])
                    lAcc[lx] = leftL
                    cAcc[lx] = leftC
                }
                for cy in 0..<(RetinaFrame.rows / 2) {
                    if cy > 0 {
                        let cRow = cBase + cy * 32
                        let lRowTop = lBase + (2 * cy) * 32
                        for lx in 0..<32 {
                            cAcc[lx] = addBytes(cAcc[lx], blocks[cRow + lx])
                            lAcc[lx] = addBytes(lAcc[lx], blocks[lRowTop + lx])
                        }
                    }
                    let rTop = (2 * cy) * RetinaFrame.width + xBase
                    let rBot = (2 * cy + 1) * RetinaFrame.width + xBase
                    let lRowBot = lBase + (2 * cy + 1) * 32
                    for lx in 0..<32 {
                        var lt = lAcc[lx]
                        let lbRaw = addBytes(lt, blocks[lRowBot + lx])
                        lAcc[lx] = lbRaw
                        var lb = lbRaw
                        var cw = cAcc[lx]
                        if h.predict420 {
                            lt = restoreLuma(lt)
                            lb = restoreLuma(lb)
                            cw = addBytes(cw, cw << 16)
                        }
                        let co0 = cw & 0xFF, cg0 = (cw >> 8) & 0xFF, co1 = (cw >> 16) & 0xFF, cg1 = (cw >> 24) & 0xFF
                        let x0 = 4 * lx
                        out[rTop + x0]     = ycocgToPixel(y: lt & 0xFF,         co: co0, cg: cg0, depth8: h.depth8)
                        out[rTop + x0 + 1] = ycocgToPixel(y: (lt >> 8) & 0xFF,  co: co0, cg: cg0, depth8: h.depth8)
                        out[rTop + x0 + 2] = ycocgToPixel(y: (lt >> 16) & 0xFF, co: co1, cg: cg1, depth8: h.depth8)
                        out[rTop + x0 + 3] = ycocgToPixel(y: (lt >> 24) & 0xFF, co: co1, cg: cg1, depth8: h.depth8)
                        out[rBot + x0]     = ycocgToPixel(y: lb & 0xFF,         co: co0, cg: cg0, depth8: h.depth8)
                        out[rBot + x0 + 1] = ycocgToPixel(y: (lb >> 8) & 0xFF,  co: co0, cg: cg0, depth8: h.depth8)
                        out[rBot + x0 + 2] = ycocgToPixel(y: (lb >> 16) & 0xFF, co: co1, cg: cg1, depth8: h.depth8)
                        out[rBot + x0 + 3] = ycocgToPixel(y: (lb >> 24) & 0xFF, co: co1, cg: cg1, depth8: h.depth8)
                    }
                }
            }
            return true
        }
    }

    /// Unpacks a Tag 9 record (full-strip or tile-masked) into GPU staging (`RetinaGPUDecoder` 2-pass coalesced kernels).
    /// Returns bytes written to `region`, or nil on invalid record.
    static func unpack(_ record: UnsafeRawBufferPointer, region: UnsafeMutableRawPointer) -> Int? {
        guard record.count >= 4, record[0] == tag else { return nil }
        let mode = record[1]
        guard supportsMode(mode) else { return nil }
        let input = record.baseAddress!
        let words = region.assumingMemoryBound(to: UInt32.self)

        if (mode & tileMaskedBit) != 0 {
            guard let h = parseMaskedHeader(record) else { return nil }
            var at = h.headerBytes
            var used = regionMaskedPlanes
            for b in 0..<h.blockCount {
                let n = Int(UInt32(littleEndian: record.loadUnaligned(fromByteOffset: maskedHeaderFixed + 4 * b, as: UInt32.self)))
                guard (1...blockBytes).contains(n), at + n <= record.count else { return nil }
                let written = retina_photo_planes(input + at, n, blockWords, n == blockBytes ? 0 : 1,
                                                  words + used, UInt32(used),
                                                  words + regionMaskedTable + 2 * b)
                guard written >= 0 else { return nil }
                used += written
                at += n
            }
            return at == record.count ? used * 4 : nil
        }

        let is420 = (mode & 1) != 0

        if !is420 {
            guard record.count >= headerBytes422, Int(record[2]) == rows422, Int(record[3]) == count422 else { return nil }
            var at = headerBytes422
            var used = region422Planes
            for c in 0..<count422 {
                let n = Int(UInt32(littleEndian: record.loadUnaligned(fromByteOffset: 4 + 4 * c, as: UInt32.self)))
                guard (1...pieceBytes).contains(n), at + n <= record.count else { return nil }
                let written = retina_photo_planes(input + at, n, pieceWords, n == pieceBytes ? 0 : 1,
                                                  words + used, UInt32(used),
                                                  words + region422Table + 2 * blocksPerPiece * c)
                guard written >= 0 else { return nil }
                used += written
                at += n
            }
            return at == record.count ? used * 4 : nil
        } else {
            guard record.count >= headerBytes420, Int(record[2]) == rows420, Int(record[3]) == count420 else { return nil }
            var at = headerBytes420
            var used = region420Planes
            // Luma pieces 0..<8 (blocks 0..<40)
            for c in 0..<lumaPieces420 {
                let n = Int(UInt32(littleEndian: record.loadUnaligned(fromByteOffset: 4 + 4 * c, as: UInt32.self)))
                guard (1...pieceBytes).contains(n), at + n <= record.count else { return nil }
                let written = retina_photo_planes(input + at, n, pieceWords, n == pieceBytes ? 0 : 1,
                                                  words + used, UInt32(used),
                                                  words + region420Table + 2 * blocksPerPiece * c)
                guard written >= 0 else { return nil }
                used += written
                at += n
            }
            // Chroma pieces 0..<4 (blocks 40..<60)
            for c in 0..<chromaPieces420 {
                let idx = lumaPieces420 + c
                let n = Int(UInt32(littleEndian: record.loadUnaligned(fromByteOffset: 4 + 4 * idx, as: UInt32.self)))
                guard (1...pieceBytes).contains(n), at + n <= record.count else { return nil }
                let written = retina_photo_planes(input + at, n, pieceWords, n == pieceBytes ? 0 : 1,
                                                  words + used, UInt32(used),
                                                  words + region420Table + 2 * (lumaBlocks420 + blocksPerPiece * c))
                guard written >= 0 else { return nil }
                used += written
                at += n
            }
            return at == record.count ? used * 4 : nil
        }
    }
}
