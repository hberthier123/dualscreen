import CRetinaPhoto
import Compression
import Foundation

/// One optional RGB10 strip record. Clean tiles are copied from the preceding frame.
enum RetinaMotion {
    typealias F = RetinaFrame
    static let tag: UInt8 = 4
    static let v2Tag: UInt8 = 10
    static let blockWords = Int(RETINA_PHOTO_BLOCK)
    private static let tile = 128, tileBytes = tile * 4
    private static let columns = F.width / tile, limit = 128, header = 21, v2Header = 24
    private static let validBits = (UInt64(1) << columns) - 1

    /// Retain all reference bytes for the complete synchronous worker group.
    static func withRows<T>(_ strips: [Data], body: ([UnsafeRawPointer]) -> T) -> T {
        guard strips.count == F.count else { return body([]) }
        var rows = [UnsafeRawPointer]()
        rows.reserveCapacity(F.height)
        func pin(_ index: Int) -> T {
            if index == strips.count { return body(rows) }
            return strips[index].withUnsafeBytes { buffer in
                let start = buffer.baseAddress!
                for y in 0..<F.rows { rows.append(start.advanced(by: y * F.pitch)) }
                return pin(index + 1)
            }
        }
        return pin(0)
    }

    fileprivate struct Offset: Hashable {
        var x = 0, y = 0
    }

    /// What a motion record is decided on before any residual is computed: the offset, and per tile whether it is an
    /// exact copy of the old frame at that offset or in place.
    struct Plan {
        fileprivate let offset: Offset, shiftedExact: UInt64, stationaryExact: UInt64
        /// Horizontal split-seam mode: `0` = whole strip, `0x80 | splitY` = bottom `[splitY..<rows)` moves while
        /// top `[0..<splitY)` stays stationary, `0xC0 | splitY` = top `[0..<splitY)` moves while bottom stays stationary.
        let splitInfo: UInt8
        fileprivate init(offset: Offset, shiftedExact: UInt64, stationaryExact: UInt64, splitInfo: UInt8 = 0) {
            self.offset = offset
            self.shiftedExact = shiftedExact
            self.stationaryExact = stationaryExact
            self.splitInfo = splitInfo
        }
        /// Tiles the record would carry as residuals (the count `dirtyTiles(_:)` reads back from the record).
        var dirtyTiles: Int { RetinaMotion.columns - (shiftedExact | stationaryExact).nonzeroBitCount }
        var motionOffset: (x: Int, y: Int) { (offset.x, offset.y) }
    }

    // Matching uses colour distance. WindowServer can dither the same source pixel
    // differently at two screen coordinates. Reconstruction still uses its exact bits.
    private static func error(_ a: UInt32, _ b: UInt32) -> Int {
        let blue = abs(Int(a & 1023) - Int(b & 1023))
        let green = abs(Int((a >> 10) & 1023) - Int((b >> 10) & 1023))
        let red = abs(Int((a >> 20) & 1023) - Int((b >> 20) & 1023))
        return min(128, red + green + blue)
    }

    /// `guesses`: offsets that are likely this time (the scrolls of the last frames). They only save work: each is
    /// one of the candidates of the search below, so the best candidate costs no more than a guess does, and with
    /// that bound a candidate that cannot win is dropped after a few anchors instead of most of them. The search,
    /// its order and its ties are untouched, so the result is the same with or without guesses. A page scrolling 48
    /// rows a frame used to cost 190 candidates of about a hundred anchors each before the right one came up.
    private static func estimate(_ src: UnsafeRawPointer, _ top: Int, _ rows: [UnsafeRawPointer],
                                 guesses: [(x: Int, y: Int)] = []) -> Offset {
        var anchors = [(x: Int, y: Int, value: UInt32)](), stationary = 0
        for col in 0..<columns {
            for point in [(29, 9), (77, 24), (49, 41), (105, 54)] {
                let x = col * tile + point.0, y = top + point.1
                let v = src.loadUnaligned(fromByteOffset: point.1 * F.pitch + x * 4, as: UInt32.self)
                let cost = error(v, rows[y].loadUnaligned(fromByteOffset: x * 4, as: UInt32.self))
                if cost == 0 { continue }
                anchors.append((x, y, v))
                stationary += cost
            }
        }
        guard !anchors.isEmpty else { return Offset() }
        var best = Offset(), bestCost = stationary
        /// Cost of a candidate, or nil as soon as it reaches `stop`.
        func cost(of offset: Offset, below stop: Int) -> Int? {
            var cost = 0
            for a in anchors {
                let x = a.x + offset.x
                if x < 0 || x >= F.width { cost += 128 }
                else { cost += error(a.value, rows[a.y + offset.y].loadUnaligned(fromByteOffset: x * 4, as: UInt32.self)) }
                if cost >= stop { return nil }
            }
            return cost
        }
        // One more than the cheapest guess: a candidate at or above it is not the minimum.
        var bound = Int.max
        for guess in guesses where (guess.x == 0) != (guess.y == 0) && abs(guess.x) <= limit && abs(guess.y) <= limit
            && top + guess.y >= 0 && top + guess.y + F.rows <= F.height {
            if let known = cost(of: Offset(x: guess.x, y: guess.y), below: min(bestCost, bound)) { bound = known + 1 }
        }
        func consider(_ offset: Offset) {
            guard top + offset.y >= 0, top + offset.y + F.rows <= F.height else { return }
            guard let found = cost(of: offset, below: min(bestCost, bound)) else { return }
            bestCost = found
            best = offset
        }
        for n in 1...limit {
            consider(Offset(y: n))
            consider(Offset(y: -n))
            consider(Offset(x: n))
            consider(Offset(x: -n))
            if bestCost == 0 { break }
        }
        return bestCost * 10 <= stationary * 9 ? best : Offset()
    }

    /// Tiles among `candidates` of the strip at `src` that equal, byte for byte, the old picture `offset` away
    /// (`retina_tiles_equal`: one sweep in address order).
    private static func equalTiles(_ src: UnsafeRawPointer, _ top: Int, _ rows: [UnsafeRawPointer], _ offset: Offset,
                                   _ candidates: UInt64) -> UInt64 {
        guard candidates != 0 else { return 0 }
        return rows.withUnsafeBufferPointer { all in
            (all.baseAddress! + top + offset.y).withMemoryRebound(to: UnsafeRawPointer?.self, capacity: F.rows) {
                retina_tiles_equal(src, F.pitch, $0, offset.x * 4, F.rows, tileBytes, candidates)
            }
        }
    }

    /// Bitmask of tiles that `offset` reproduces exactly (only tiles whose shifted source fits on screen).
    private static func exactMask(_ src: UnsafeRawPointer, _ top: Int, _ rows: [UnsafeRawPointer], _ offset: Offset) -> UInt64 {
        guard offset.x != 0 || offset.y != 0 else { return 0 }
        var candidates: UInt64 = 0
        for col in 0..<columns where col * tile + offset.x >= 0 && col * tile + offset.x + tile <= F.width {
            candidates |= UInt64(1) << col
        }
        return equalTiles(src, top, rows, offset, candidates)
    }

    private static func useOffset(_ offset: Offset, _ col: Int, _ top: Int, _ src: UnsafeRawPointer,
                                  _ rows: [UnsafeRawPointer]) -> Bool {
        let left = col * tile
        guard (offset.x != 0 || offset.y != 0), left + offset.x >= 0,
            left + offset.x + tile <= F.width else { return false }
        var score = 0
        for y in [3, 31, 60] {
            for x in [left + 7, left + 61, left + 119] {
                let p = src.loadUnaligned(fromByteOffset: y * F.pitch + x * 4, as: UInt32.self)
                let old = rows[top + y].loadUnaligned(fromByteOffset: x * 4, as: UInt32.self)
                let moved = rows[top + y + offset.y].loadUnaligned(fromByteOffset: (x + offset.x) * 4, as: UInt32.self)
                score += error(p, old) - error(p, moved)
            }
        }
        return score > 0
    }

    /// Per-strip offset estimate, exposed so the encoder can vote on one frame-wide scroll vector.
    static func estimateOffset(_ src: UnsafeRawPointer, index: Int, rows: [UnsafeRawPointer],
                               guesses: [(x: Int, y: Int)] = []) -> (x: Int, y: Int) {
        guard !rows.isEmpty else { return (0, 0) }
        let o = estimate(src, index * F.rows, rows, guesses: guesses)
        return (o.x, o.y)
    }

    static func validMoveRange(_ splitInfo: UInt8) -> (start: Int, end: Int)? {
        if splitInfo == 0 { return (0, F.rows) }
        guard (splitInfo & 0x80) != 0 else { return nil }
        let splitY = Int(splitInfo & 0x3F)
        guard splitY >= 1, splitY < F.rows else { return nil }
        return (splitInfo & 0x40) != 0 ? (0, splitY) : (splitY, F.rows)
    }

    @inline(__always) private static func sub8(_ a: UInt32, _ b: UInt32) -> UInt32 {
        let h8: UInt32 = 0x8080_8080
        return ((a | h8) &- (b & ~h8)) ^ ((a ^ ~b) & h8)
    }
    @inline(__always) private static func zig8(_ v: UInt32) -> UInt32 {
        let l8: UInt32 = 0x0101_0101
        return ((v << 1) & 0xFEFE_FEFE) ^ (((v >> 7) & l8) &* 0xFF)
    }
    @inline(__always) private static func sub8x4(_ a: SIMD4<UInt32>, _ b: SIMD4<UInt32>) -> SIMD4<UInt32> {
        let h8 = SIMD4<UInt32>(repeating: 0x8080_8080)
        return ((a | h8) &- (b & ~h8)) ^ ((a ^ ~b) & h8)
    }
    @inline(__always) private static func add8x4(_ a: SIMD4<UInt32>, _ b: SIMD4<UInt32>) -> SIMD4<UInt32> {
        let h8 = SIMD4<UInt32>(repeating: 0x8080_8080)
        return ((a & ~h8) &+ (b & ~h8)) ^ ((a ^ b) & h8)
    }
    @inline(__always) private static func zig8x4(_ v: SIMD4<UInt32>) -> SIMD4<UInt32> {
        let l8 = SIMD4<UInt32>(repeating: 0x0101_0101)
        return ((v &<< 1) & SIMD4<UInt32>(repeating: 0xFEFE_FEFE)) ^ (((v &>> 7) & l8) &* 0xFF)
    }
    @inline(__always) private static func unzig8x4(_ z: SIMD4<UInt32>) -> SIMD4<UInt32> {
        let l8 = SIMD4<UInt32>(repeating: 0x0101_0101)
        return ((z &>> 1) & SIMD4<UInt32>(repeating: 0x7F7F_7F7F)) ^ ((z & l8) &* 0xFF)
    }

    private static func splitExactMask(_ src: UnsafeRawPointer, _ top: Int, _ rows: [UnsafeRawPointer],
                                       _ offset: Offset, splitInfo: UInt8, stationaryKnown: UInt64) -> (shifted: UInt64, stationary: UInt64) {
        guard offset.x != 0 || offset.y != 0, offset.x == 0 || offset.y == 0,
              abs(offset.x) <= limit, abs(offset.y) <= limit,
              let range = validMoveRange(splitInfo),
              top + range.start + offset.y >= 0, top + range.end + offset.y <= F.height
        else { return (0, stationaryKnown) }
        var stationary = stationaryKnown
        var shifted: UInt64 = 0
        for col in 0..<columns {
            let bit = UInt64(1) << col
            if stationary & bit != 0 { continue }
            let x = col * tile
            if x + offset.x < 0 || x + offset.x + tile > F.width { continue }
            var sameStat = true, sameSplit = true
            for y in 0..<F.rows {
                let sRow = src + y * F.pitch + x * 4
                let moveRow = y >= range.start && y < range.end
                if sameStat && memcmp(sRow, rows[top + y] + x * 4, tileBytes) != 0 { sameStat = false }
                let refRow = moveRow ? rows[top + y + offset.y] + (x + offset.x) * 4 : rows[top + y] + x * 4
                if sameSplit && memcmp(sRow, refRow, tileBytes) != 0 { sameSplit = false }
                if !sameStat && !sameSplit { break }
            }
            if sameStat { stationary |= bit }
            else if sameSplit { shifted |= bit }
        }
        return (shifted, stationary)
    }

    private static func discoverSplitPlan(_ src: UnsafeRawPointer, _ top: Int, _ rows: [UnsafeRawPointer],
                                          offset: Offset, baseExactCount: Int) -> Plan? {
        guard offset.x != 0 || offset.y != 0, offset.x == 0 || offset.y == 0,
              abs(offset.x) <= limit, abs(offset.y) <= limit else { return nil }
        let statWhole = equalTiles(src, top, rows, Offset(), validBits)
        let wholeInBounds = top + offset.y >= 0 && top + offset.y + F.rows <= F.height
        let shiftWhole = wholeInBounds ? exactMask(src, top, rows, offset) : 0
        let unmatched = validBits & ~(shiftWhole | statWhole)
        guard unmatched != 0 else { return nil }

        // Probe up to 3 unmatched columns (first, middle, last) to find transition rows cleanly past scrollbars/sidebars.
        var cols = [Int]()
        cols.reserveCapacity(columns)
        for c in 0..<columns where unmatched & (UInt64(1) << c) != 0 { cols.append(c) }
        let probeIndices: [Int] = cols.count <= 3 ? cols : [cols[0], cols[cols.count / 2], cols[cols.count - 1]]
        var candidates = [UInt8]()
        candidates.reserveCapacity(12)
        func addCandidate(_ code: UInt8) {
            if !candidates.contains(code) { candidates.append(code) }
        }
        for col in probeIndices {
            let x = col * tile
            let fitsX = x + offset.x >= 0 && x + offset.x + tile <= F.width
            // Sticky top: stationary from row 0 down -> first differing row ends stationary region (`0x80 | splitY`).
            var y = 0
            while y < F.rows, memcmp(src + y * F.pitch + x * 4, rows[top + y] + x * 4, tileBytes) == 0 { y += 1 }
            if y >= 1 && y < F.rows { addCandidate(0x80 | UInt8(y)) }
            // Sticky bottom: stationary from bottom up -> first differing row + 1 begins stationary region (`0xC0 | splitY`).
            y = F.rows - 1
            while y >= 0, memcmp(src + y * F.pitch + x * 4, rows[top + y] + x * 4, tileBytes) == 0 { y -= 1 }
            if y + 1 >= 1 && y + 1 < F.rows { addCandidate(0xC0 | UInt8(y + 1)) }
            // Shifted region from top down (`0xC0 | splitY`) or bottom up (`0x80 | splitY`) catches flat stationary rows.
            if fitsX {
                y = 0
                while y < F.rows {
                    let sy = top + y + offset.y
                    guard sy >= 0, sy < F.height,
                          memcmp(src + y * F.pitch + x * 4, rows[sy] + (x + offset.x) * 4, tileBytes) == 0 else { break }
                    y += 1
                }
                if y >= 1 && y < F.rows { addCandidate(0xC0 | UInt8(y)) }
                y = F.rows - 1
                while y >= 0 {
                    let sy = top + y + offset.y
                    guard sy >= 0, sy < F.height,
                          memcmp(src + y * F.pitch + x * 4, rows[sy] + (x + offset.x) * 4, tileBytes) == 0 else { break }
                    y -= 1
                }
                if y + 1 >= 1 && y + 1 < F.rows { addCandidate(0x80 | UInt8(y + 1)) }
            }
        }
        var best: Plan?
        var bestExact = max(baseExactCount, (shiftWhole | statWhole).nonzeroBitCount)
        for code in candidates {
            let pair = splitExactMask(src, top, rows, offset, splitInfo: code, stationaryKnown: statWhole)
            guard pair.shifted != 0 else { continue }
            let count = (pair.shifted | pair.stationary).nonzeroBitCount
            if count > bestExact {
                bestExact = count
                best = Plan(offset: offset, shiftedExact: pair.shifted, stationaryExact: pair.stationary, splitInfo: code)
            }
        }
        return best
    }

    private static func useOffsetInRange(_ offset: Offset, _ col: Int, _ top: Int, _ yStart: Int, _ yEnd: Int,
                                         _ src: UnsafeRawPointer, _ rows: [UnsafeRawPointer]) -> Bool {
        guard yEnd > yStart else { return false }
        let x0 = col * tile
        let spanY = yEnd - yStart
        let ys = [yStart + spanY / 5, yStart + spanY / 2, yStart + (spanY * 4) / 5]
        let xs = [x0 + 16, x0 + tile / 2, x0 + tile - 16]
        var statErr = 0, shiftErr = 0
        for y in ys {
            let sy = top + y + offset.y
            guard sy >= 0, sy < F.height else { return false }
            let sRow = src + y * F.pitch
            let stRow = rows[top + y]
            let mvRow = rows[sy]
            for x in xs {
                let p = sRow.loadUnaligned(fromByteOffset: x * 4, as: UInt32.self)
                statErr += error(p, stRow.loadUnaligned(fromByteOffset: x * 4, as: UInt32.self))
                shiftErr += error(p, mvRow.loadUnaligned(fromByteOffset: (x + offset.x) * 4, as: UInt32.self))
            }
        }
        return shiftErr < statErr
    }

    /// The plan for a strip, or nil when a motion record has nothing to offer (no motion and no unchanged tile: a
    /// space switch or full repaint; the record would be all residual).
    /// `hint` is the frame's dominant scroll vector: a strip whose own estimate landed on flat colour or a repeating
    /// pattern still finds the real motion, because the candidate with more exact tiles wins. `estimated` reuses the
    /// encoder's vote for this strip.
    static func plan(_ src: UnsafeRawPointer, index: Int, rows: [UnsafeRawPointer], hint: (x: Int, y: Int)? = nil,
                     estimated: (x: Int, y: Int)? = nil, allowSplit: Bool = false) -> Plan? {
        guard !rows.isEmpty else { return nil }
        let top = index * F.rows
        var offset = estimated.map { Offset(x: $0.x, y: $0.y) } ?? estimate(src, top, rows)
        var shiftedExact = exactMask(src, top, rows, offset)
        // With every tile already an exact copy the hint has nothing to add (it only wins with more exact tiles).
        if shiftedExact != validBits, let hint, hint.x != offset.x || hint.y != offset.y, hint.x == 0 || hint.y == 0,
           abs(hint.x) <= limit, abs(hint.y) <= limit, top + hint.y >= 0, top + hint.y + F.rows <= F.height {
            let candidate = Offset(x: hint.x, y: hint.y)
            let mask = exactMask(src, top, rows, candidate)
            if mask.nonzeroBitCount > shiftedExact.nonzeroBitCount {
                offset = candidate
                shiftedExact = mask
            }
        }
        let stationaryExact = equalTiles(src, top, rows, Offset(), validBits & ~shiftedExact)
        var best = (offset.x == 0 && offset.y == 0 && stationaryExact == 0)
            ? nil
            : Plan(offset: offset, shiftedExact: shiftedExact, stationaryExact: stationaryExact)
        if allowSplit, (shiftedExact | stationaryExact) != validBits {
            let baseExact = best.map { ($0.shiftedExact | $0.stationaryExact).nonzeroBitCount } ?? 0
            if offset.x != 0 || offset.y != 0,
               let splitPlan = discoverSplitPlan(src, top, rows, offset: offset, baseExactCount: baseExact) {
                best = splitPlan
            }
            if let hint, (hint.x != offset.x || hint.y != offset.y) {
                let hOff = Offset(x: hint.x, y: hint.y)
                let curExact = best.map { ($0.shiftedExact | $0.stationaryExact).nonzeroBitCount } ?? 0
                if let hintSplit = discoverSplitPlan(src, top, rows, offset: hOff, baseExactCount: curExact) {
                    best = hintSplit
                }
            }
        }
        return best
    }

    /// Store wrapping packed-word residuals only for tiles differing from their prediction.
    /// The record is compressed into `output` (reused scratch) and copied out at its final size, so no strip-sized
    /// buffer is allocated per call.
    static func encode(_ src: UnsafeRawPointer, index: Int, rows: [UnsafeRawPointer], scratch: inout Data,
                       output: inout Data, hint: (x: Int, y: Int)? = nil, estimated: (x: Int, y: Int)? = nil,
                       lz4Scratch: UnsafeMutableRawPointer? = nil) -> Data? {
        guard let plan = plan(src, index: index, rows: rows, hint: hint, estimated: estimated) else { return nil }
        return encode(src, index: index, rows: rows, plan: plan, scratch: &scratch, output: &output, lz4Scratch: lz4Scratch)
    }

    static func encode(_ src: UnsafeRawPointer, index: Int, rows: [UnsafeRawPointer], plan: Plan, scratch: inout Data,
                       output: inout Data, lz4Scratch: UnsafeMutableRawPointer? = nil) -> Data? {
        let top = index * F.rows
        var offset = plan.offset
        let shiftedExact = plan.shiftedExact, stationaryExact = plan.stationaryExact
        let canShift = offset.x != 0 || offset.y != 0
        var moved: UInt64 = 0, dirty: UInt64 = 0
        let count = scratch.withUnsafeMutableBytes { (tmp: UnsafeMutableRawBufferPointer) -> Int in
            var size = 0
            for col in 0..<columns {
                let bit = UInt64(1) << col
                let left = col * tile
                let fits = canShift && left + offset.x >= 0 && left + offset.x + tile <= F.width
                // An exact copy wins either way. The 9-point vote in useOffset misses tiles whose samples land on
                // flat colour, which turned clean scrolled tiles into full residual tiles (~8 KB per strip live).
                var shift = false, exact = false
                if shiftedExact & bit != 0 {
                    shift = true
                    exact = true
                } else if stationaryExact & bit != 0 {
                    exact = true
                } else {
                    shift = fits && useOffset(offset, col, top, src, rows)
                }
                if shift { moved |= bit }
                if exact { continue }
                let x = col * tile, from = x + (shift ? offset.x : 0), y0 = top + (shift ? offset.y : 0)
                let current = src.advanced(by: x * 4)
                dirty |= bit
                for y in 0..<F.rows {
                    let a = current + y * F.pitch, b = rows[y0 + y] + from * 4
                    let out = tmp.baseAddress! + size
                    for n in stride(from: 0, to: tileBytes, by: 16) {
                        let diff = a.loadUnaligned(fromByteOffset: n, as: SIMD4<UInt32>.self)
                            &- b.loadUnaligned(fromByteOffset: n, as: SIMD4<UInt32>.self)
                        out.storeBytes(of: diff, toByteOffset: n, as: SIMD4<UInt32>.self)
                    }
                    size += tileBytes
                }
            }
            return size
        }
        if moved == 0 {
            if dirty == validBits { return nil }
            offset = Offset()
        }
        let capacity = header + min(count + count / 128 + 64, F.stripBytes - header - 1)
        if output.count < capacity { output.count = capacity }
        let written = output.withUnsafeMutableBytes { (dst: UnsafeMutableRawBufferPointer) -> Int in
            dst[0] = tag
            dst.storeBytes(of: Int16(offset.x).bigEndian, toByteOffset: 1, as: Int16.self)
            dst.storeBytes(of: Int16(offset.y).bigEndian, toByteOffset: 3, as: Int16.self)
            dst.storeBytes(of: moved.bigEndian, toByteOffset: 5, as: UInt64.self)
            dst.storeBytes(of: dirty.bigEndian, toByteOffset: 13, as: UInt64.self)
            guard count > 0 else { return 0 }
            return scratch.withUnsafeBytes { src in
                compression_encode_buffer(dst.bindMemory(to: UInt8.self).baseAddress! + header, capacity - header,
                    src.bindMemory(to: UInt8.self).baseAddress!, count, lz4Scratch, COMPRESSION_LZ4)
            }
        }
        // Fall back to the existing strip modes if this record would exceed the framing limit.
        if count > 0 && written == 0 { return nil }
        // Copy out exactly the record: a prefix slice would share `output` and force a full copy on its next reuse.
        return output.withUnsafeBytes { copiedData($0.baseAddress!, count: header + written) }
    }

    /// Tag 10 bit-plane residual encoder with optional horizontal split-seam support.
    static func encodeV2(_ src: UnsafeRawPointer, index: Int, rows: [UnsafeRawPointer], scratch: inout Data,
                         output: inout Data, hint: (x: Int, y: Int)? = nil, estimated: (x: Int, y: Int)? = nil,
                         allowSplit: Bool = true) -> Data? {
        guard let plan = plan(src, index: index, rows: rows, hint: hint, estimated: estimated, allowSplit: allowSplit)
        else { return nil }
        return encodeV2(src, index: index, rows: rows, plan: plan, scratch: &scratch, output: &output)
    }

    static func encodeV2(_ src: UnsafeRawPointer, index: Int, rows: [UnsafeRawPointer], plan: Plan, scratch: inout Data,
                         output: inout Data) -> Data? {
        guard let moveRange = validMoveRange(plan.splitInfo) else { return nil }
        let top = index * F.rows
        var offset = plan.offset
        let shiftedExact = plan.shiftedExact, stationaryExact = plan.stationaryExact
        let canShift = offset.x != 0 || offset.y != 0
        let shiftYInBounds = !canShift || (top + moveRange.start + offset.y >= 0 && top + moveRange.end + offset.y <= F.height)
        var moved: UInt64 = 0, dirty: UInt64 = 0
        var dirtyCols = [Int]()
        dirtyCols.reserveCapacity(columns)
        for col in 0..<columns {
            let bit = UInt64(1) << col
            let left = col * tile
            let fits = canShift && shiftYInBounds && left + offset.x >= 0 && left + offset.x + tile <= F.width
            var shift = false, exact = false
            if shiftedExact & bit != 0 {
                shift = fits
                exact = fits
            } else if stationaryExact & bit != 0 {
                exact = true
            } else if fits {
                shift = plan.splitInfo == 0
                    ? useOffset(offset, col, top, src, rows)
                    : useOffsetInRange(offset, col, top, moveRange.start, moveRange.end, src, rows)
            }
            if shift { moved |= bit }
            if !exact {
                dirty |= bit
                dirtyCols.append(col)
            }
        }
        let splitInfo = moved != 0 ? plan.splitInfo : 0
        if moved == 0 {
            if dirty == validBits { return nil }
            offset = Offset()
        }
        let dirtyTilesCount = dirtyCols.count
        let blockCount = dirtyTilesCount * 4
        if dirtyTilesCount == 0 {
            if output.count < v2Header { output.count = v2Header }
            return output.withUnsafeMutableBytes { dst in
                dst[0] = v2Tag
                dst[1] = splitInfo
                dst.storeBytes(of: Int16(offset.x).bigEndian, toByteOffset: 2, as: Int16.self)
                dst.storeBytes(of: Int16(offset.y).bigEndian, toByteOffset: 4, as: Int16.self)
                dst.storeBytes(of: moved.bigEndian, toByteOffset: 6, as: UInt64.self)
                dst.storeBytes(of: UInt64(0).bigEndian, toByteOffset: 14, as: UInt64.self)
                dst.storeBytes(of: UInt16(0).bigEndian, toByteOffset: 22, as: UInt16.self)
                return copiedData(dst.baseAddress!, count: v2Header)
            }
        }
        let neededBytes = dirtyTilesCount * tileBytes * F.rows
        if scratch.count < neededBytes { scratch.count = neededBytes }
        scratch.withUnsafeMutableBytes { tmp in
            var size = 0
            for col in dirtyCols {
                let bit = UInt64(1) << col
                let shift = moved & bit != 0
                let x = col * tile
                let current = src.advanced(by: x * 4)
                for y in 0..<F.rows {
                    let useShift = shift && y >= moveRange.start && y < moveRange.end
                    let from = x + (useShift ? offset.x : 0)
                    let y0 = top + (useShift ? offset.y : 0)
                    let a = current + y * F.pitch, b = rows[y0 + y] + from * 4
                    let out = tmp.baseAddress! + size
                    for n in stride(from: 0, to: tileBytes, by: 16) {
                        let cur = a.loadUnaligned(fromByteOffset: n, as: SIMD4<UInt32>.self)
                        let pred = b.loadUnaligned(fromByteOffset: n, as: SIMD4<UInt32>.self)
                        out.storeBytes(of: zig8x4(sub8x4(cur, pred)), toByteOffset: n, as: SIMD4<UInt32>.self)
                    }
                    size += tileBytes
                }
            }
        }
        let capacity = F.stripBytes - 1
        if output.count < capacity { output.count = capacity }
        let written = output.withUnsafeMutableBytes { (dst: UnsafeMutableRawBufferPointer) -> Int in
            dst[0] = v2Tag
            dst[1] = splitInfo
            dst.storeBytes(of: Int16(offset.x).bigEndian, toByteOffset: 2, as: Int16.self)
            dst.storeBytes(of: Int16(offset.y).bigEndian, toByteOffset: 4, as: Int16.self)
            dst.storeBytes(of: moved.bigEndian, toByteOffset: 6, as: UInt64.self)
            dst.storeBytes(of: dirty.bigEndian, toByteOffset: 14, as: UInt64.self)
            dst.storeBytes(of: UInt16(blockCount).bigEndian, toByteOffset: 22, as: UInt16.self)
            return scratch.withUnsafeBytes { srcBuf in
                let words = srcBuf.bindMemory(to: UInt32.self).baseAddress!
                return retina_motion_planes_encode(words, dst.baseAddress! + v2Header, capacity - v2Header, blockCount)
            }
        }
        guard written > 0 else { return nil }
        return output.withUnsafeBytes { copiedData($0.baseAddress!, count: v2Header + written) }
    }

    /// Dirty-tile count of an encoded motion record (Tag 4 or Tag 10 header field), for the encoder's keep-or-retry decision.
    static func dirtyTiles(_ record: Data) -> Int {
        if record.count >= v2Header, record.first == v2Tag {
            return record.withUnsafeBytes { UInt64(bigEndian: $0.loadUnaligned(fromByteOffset: 14, as: UInt64.self)) }
                .nonzeroBitCount
        }
        guard record.count >= header, record.first == tag else { return columns }
        return record.withUnsafeBytes { UInt64(bigEndian: $0.loadUnaligned(fromByteOffset: 13, as: UInt64.self)) }
            .nonzeroBitCount
    }

    /// The header of a Tag 10 record for strip `index`, accepted by the rules of `decodeV2`, for a decoder that
    /// rebuilds the strip elsewhere (`RetinaGPUDecoder`). `blocks` residual blocks follow the header (4 per dirty
    /// tile, in tile order: block b of a tile holds its rows 16b ..< 16b + 16). nil: invalid record.
    static func fieldsV2(_ input: UnsafeRawBufferPointer, index: Int)
        -> (splitInfo: UInt8, dx: Int, dy: Int, moved: UInt64, dirty: UInt64, blocks: Int)? {
        guard input.count >= v2Header, input[0] == v2Tag else { return nil }
        let splitInfo = input[1]
        let dx = Int(Int16(bigEndian: input.loadUnaligned(fromByteOffset: 2, as: Int16.self)))
        let dy = Int(Int16(bigEndian: input.loadUnaligned(fromByteOffset: 4, as: Int16.self)))
        let moved = UInt64(bigEndian: input.loadUnaligned(fromByteOffset: 6, as: UInt64.self))
        let dirty = UInt64(bigEndian: input.loadUnaligned(fromByteOffset: 14, as: UInt64.self))
        let blocks = Int(UInt16(bigEndian: input.loadUnaligned(fromByteOffset: 22, as: UInt16.self)))
        let top = index * F.rows
        guard let moveRange = validMoveRange(splitInfo),
              splitInfo == 0 || moved != 0,
              (moved | dirty) & ~validBits == 0, abs(dx) <= limit, abs(dy) <= limit, dx == 0 || dy == 0,
              (dx == 0 && dy == 0) == (moved == 0),
              top + moveRange.start + dy >= 0, top + moveRange.end + dy <= F.height,
              dx >= 0 || moved & 1 == 0, dx <= 0 || moved & (1 << (columns - 1)) == 0,
              blocks == dirty.nonzeroBitCount * 4,
              blocks == 0 ? input.count == v2Header : input.count > v2Header
        else { return nil }
        return (splitInfo, dx, dy, moved, dirty, blocks)
    }

    /// Bytes `unpackV2` needs at its region for a record of `blocks` residual blocks.
    static func regionBytesV2(blocks: Int) -> Int { blocks * (2 + blockWords) * 4 }

    /// The residual blocks of a Tag 10 record (accepted by `fieldsV2`) in the form a GPU kernel finishes
    /// (`retina_chroma_unpack`), in 32-bit words at `region` (32-byte aligned, write-only memory is fine): two words
    /// per block (word index of its first plane, mask of its planes present), then the planes that are not absent.
    /// The CPU runs only the plane coder. Returns the bytes used, or nil for an invalid record.
    static func unpackV2(_ input: UnsafeRawBufferPointer, blocks: Int, region: UnsafeMutableRawPointer) -> Int? {
        guard blocks > 0, input.count > v2Header else { return nil }
        let words = region.assumingMemoryBound(to: UInt32.self)
        let written = retina_photo_planes(input.baseAddress! + v2Header, input.count - v2Header, blocks * blockWords, 1,
                                          words + 2 * blocks, UInt32(2 * blocks), words)
        return written >= 0 ? (2 * blocks + written) * 4 : nil
    }

    /// The same blocks decoded on the CPU: `blocks * blockWords` words at `words`, each the per-byte difference a
    /// pixel adds to its prediction (the zigzag already undone). False: invalid record.
    static func differencesV2(_ input: UnsafeRawBufferPointer, blocks: Int, words: UnsafeMutableRawPointer) -> Bool {
        guard blocks > 0, input.count > v2Header,
              retina_motion_planes_decode(input.baseAddress! + v2Header, input.count - v2Header,
                                          words.assumingMemoryBound(to: UInt32.self), blocks) == 0
        else { return false }
        for n in stride(from: 0, to: blocks * blockWords * 4, by: 16) {
            let zig = words.loadUnaligned(fromByteOffset: n, as: SIMD4<UInt32>.self)
            words.storeBytes(of: unzig8x4(zig), toByteOffset: n, as: SIMD4<UInt32>.self)
        }
        return true
    }

    static func decodeV2(_ input: UnsafeRawBufferPointer, index: Int, prior: UnsafeRawPointer,
                         priorPitch: Int, dst: UnsafeMutableRawPointer, pitch: Int, scratch: inout Data) throws {
        guard input.count >= v2Header, input[0] == v2Tag else { throw VideoError.invalidFrame }
        let splitInfo = input[1]
        let dx = Int(Int16(bigEndian: input.loadUnaligned(fromByteOffset: 2, as: Int16.self)))
        let dy = Int(Int16(bigEndian: input.loadUnaligned(fromByteOffset: 4, as: Int16.self)))
        let moved = UInt64(bigEndian: input.loadUnaligned(fromByteOffset: 6, as: UInt64.self))
        let dirty = UInt64(bigEndian: input.loadUnaligned(fromByteOffset: 14, as: UInt64.self))
        let blockCount = Int(UInt16(bigEndian: input.loadUnaligned(fromByteOffset: 22, as: UInt16.self)))
        let top = index * F.rows
        guard let moveRange = validMoveRange(splitInfo),
              splitInfo == 0 || moved != 0,
              (moved | dirty) & ~validBits == 0, abs(dx) <= limit, abs(dy) <= limit, dx == 0 || dy == 0,
              (dx == 0 && dy == 0) == (moved == 0),
              top + moveRange.start + dy >= 0, top + moveRange.end + dy <= F.height,
              dx >= 0 || moved & 1 == 0, dx <= 0 || moved & (1 << (columns - 1)) == 0,
              blockCount == dirty.nonzeroBitCount * 4
        else { throw VideoError.invalidFrame }
        let count = dirty.nonzeroBitCount * tileBytes * F.rows
        if scratch.count < count { scratch.count = count }
        try scratch.withUnsafeMutableBytes { tmp in
            if count == 0 {
                guard input.count == v2Header else { throw VideoError.invalidFrame }
            } else {
                guard input.count > v2Header else { throw VideoError.invalidFrame }
                let words = tmp.bindMemory(to: UInt32.self).baseAddress!
                guard retina_motion_planes_decode(input.baseAddress! + v2Header, input.count - v2Header, words, blockCount) == 0
                else { throw VideoError.invalidFrame }
            }
            var consumed = 0, col = 0
            while col < columns {
                let bit = UInt64(1) << col, shift = moved & bit != 0
                let x = col * tile
                if dirty & bit == 0 {
                    var end = col + 1
                    while end < columns, dirty & (1 << end) == 0, (moved & (1 << end) != 0) == shift { end += 1 }
                    let length = (end - col) * tileBytes
                    for y in 0..<F.rows {
                        let useShift = shift && y >= moveRange.start && y < moveRange.end
                        let from = x + (useShift ? dx : 0)
                        let y0 = top + (useShift ? dy : 0)
                        memcpy(dst + y * pitch + x * 4, prior + (y0 + y) * priorPitch + from * 4, length)
                    }
                    col = end
                } else {
                    for y in 0..<F.rows {
                        let useShift = shift && y >= moveRange.start && y < moveRange.end
                        let from = x + (useShift ? dx : 0)
                        let y0 = top + (useShift ? dy : 0)
                        let base = prior + (y0 + y) * priorPitch + from * 4
                        let residual = tmp.baseAddress! + consumed, out = dst + y * pitch + x * 4
                        for n in stride(from: 0, to: tileBytes, by: 16) {
                            let pred = base.loadUnaligned(fromByteOffset: n, as: SIMD4<UInt32>.self)
                            let zig = residual.loadUnaligned(fromByteOffset: n, as: SIMD4<UInt32>.self)
                            out.storeBytes(of: add8x4(pred, unzig8x4(zig)), toByteOffset: n, as: SIMD4<UInt32>.self)
                        }
                        consumed += tileBytes
                    }
                    col += 1
                }
            }
        }
    }

    static func decode(_ input: UnsafeRawBufferPointer, index: Int, prior: UnsafeRawPointer,
                       priorPitch: Int, dst: UnsafeMutableRawPointer, pitch: Int, scratch: inout Data) throws {
        if let first = input.first, first == v2Tag {
            try decodeV2(input, index: index, prior: prior, priorPitch: priorPitch, dst: dst, pitch: pitch, scratch: &scratch)
            return
        }
        guard input.count >= header else { throw VideoError.invalidFrame }
        let dx = Int(Int16(bigEndian: input.loadUnaligned(fromByteOffset: 1, as: Int16.self)))
        let dy = Int(Int16(bigEndian: input.loadUnaligned(fromByteOffset: 3, as: Int16.self)))
        let moved = UInt64(bigEndian: input.loadUnaligned(fromByteOffset: 5, as: UInt64.self))
        let dirty = UInt64(bigEndian: input.loadUnaligned(fromByteOffset: 13, as: UInt64.self))
        let top = index * F.rows
        guard (moved | dirty) & ~validBits == 0, abs(dx) <= limit, abs(dy) <= limit, dx == 0 || dy == 0,
            (dx == 0 && dy == 0) == (moved == 0), top + dy >= 0, top + dy + F.rows <= F.height,
            dx >= 0 || moved & 1 == 0, dx <= 0 || moved & (1 << (columns - 1)) == 0
        else { throw VideoError.invalidFrame }
        let count = dirty.nonzeroBitCount * tileBytes * F.rows
        try scratch.withUnsafeMutableBytes { tmp in
            if count == 0 {
                guard input.count == header else { throw VideoError.invalidFrame }
            } else {
                guard input.count > header, compression_decode_buffer(tmp.bindMemory(to: UInt8.self).baseAddress!,
                    count + 1, input.bindMemory(to: UInt8.self).baseAddress! + header, input.count - header,
                    nil, COMPRESSION_LZ4) == count else { throw VideoError.invalidFrame }
            }
            var consumed = 0, col = 0
            while col < columns {
                let bit = UInt64(1) << col, shift = moved & bit != 0
                let x = col * tile, from = x + (shift ? dx : 0), y0 = top + (shift ? dy : 0)
                if dirty & bit == 0 {
                    var end = col + 1
                    while end < columns, dirty & (1 << end) == 0, (moved & (1 << end) != 0) == shift { end += 1 }
                    let length = (end - col) * tileBytes
                    for y in 0..<F.rows {
                        memcpy(dst + y * pitch + x * 4, prior + (y0 + y) * priorPitch + from * 4, length)
                    }
                    col = end
                } else {
                    for y in 0..<F.rows {
                        let base = prior + (y0 + y) * priorPitch + from * 4
                        let residual = tmp.baseAddress! + consumed, out = dst + y * pitch + x * 4
                        for n in stride(from: 0, to: tileBytes, by: 16) {
                            let value = residual.loadUnaligned(fromByteOffset: n, as: SIMD4<UInt32>.self)
                                &+ base.loadUnaligned(fromByteOffset: n, as: SIMD4<UInt32>.self)
                            out.storeBytes(of: value, toByteOffset: n, as: SIMD4<UInt32>.self)
                        }
                        consumed += tileBytes
                    }
                    col += 1
                }
            }
        }
    }
}
