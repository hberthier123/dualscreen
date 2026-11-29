#if os(macOS)
    import CoreVideo
    import Foundation
    @testable import Media
    import Metal
    import XCTest

    /// Host-side motion v2 (`retina.motion-v2.v1`): Tag 10 motion records (bit-plane residuals, split seam) and Tag 11
    /// phase reuse, on the CPU path, both Metal backends and the adaptive mix of them. Every frame is decoded by the
    /// CPU decoders and compared with the source and with the encoder's own reference.
    final class RetinaMotionV2EncoderTests: XCTestCase {
        private typealias F = RetinaFrame
        private static let frameBytes = F.pitch * F.height

        private enum Path: String, CaseIterable { case cpu, metal3, metal4, adaptive, adaptive3 }

        private struct Random {
            var state: UInt64
            mutating func next() -> UInt64 {
                state ^= state << 13
                state ^= state >> 7
                state ^= state << 17
                return state
            }
            mutating func below(_ n: Int) -> Int { Int(next() % UInt64(n)) }
        }

        // MARK: - Pictures

        private static func pack(_ r8: Int, _ g8: Int, _ b8: Int, depth8: Bool) -> UInt32 {
            let r = UInt32(max(0, min(255, r8))), g = UInt32(max(0, min(255, g8))), b = UInt32(max(0, min(255, b8)))
            if depth8 { return 0xFF00_0000 | (r << 16) | (g << 8) | b }
            return 0xC000_0000 | (((r << 2) | (r >> 6)) << 20) | (((g << 2) | (g >> 6)) << 10) | ((b << 2) | (b >> 6))
        }

        /// Text-like rows that repeat nowhere: glyph boxes of 10 x 18 pixels whose strokes and colour come from a hash
        /// of their line and column. Outside `textX` the row is background.
        private static func textRow(_ out: UnsafeMutablePointer<UInt32>, y: Int, seed: Int, depth8: Bool,
                                    textX: Range<Int> = 0..<RetinaFrame.width) {
            let bg = pack(26 + seed % 5, 28, 34, depth8: depth8)
            let line = y / 18, gy = y % 18
            for x in 0..<F.width {
                guard textX.contains(x) else { out[x] = bg; continue }
                let column = x / 10, gx = x % 10
                var h = UInt32(truncatingIfNeeded: line &* 0x9E37_79B1) ^ UInt32(truncatingIfNeeded: column &* 0x85EB_CA6B)
                    ^ UInt32(truncatingIfNeeded: seed &* 0xC2B2_AE35)
                h ^= h >> 15; h &*= 0x2C1B_3C6D; h ^= h >> 12
                let k = Int(h & 7), blank = (h >> 3) & 7 == 0
                let stroke = !blank && ((gx >= 1 && gx <= 8 && (gy == 2 + k || gy == 14 - k))
                    || (gy >= 2 && gy <= 14 && (gx == 1 + (k & 3) || gx == 8 - (k & 3))))
                out[x] = stroke
                    ? pack(150 + Int((h >> 8) & 63), 120 + Int((h >> 14) & 127), 90 + Int((h >> 21) & 127), depth8: depth8)
                    : bg
            }
        }

        /// A camera-like picture: smooth colour with a little noise, so only the photo codec (or chroma) shrinks it.
        private static func photoRow(_ out: UnsafeMutablePointer<UInt32>, y: Int, phase: Int, depth8: Bool,
                                     x0: Int = 0, x1: Int = RetinaFrame.width) {
            for x in x0..<x1 {
                let d = ((x &* 37 ^ y &* 91 ^ phase &* 13) & 3) - 1
                let r = Int(128.0 + 92.0 * sin(Double(x + phase * 11) * 0.019 + Double(y) * 0.015)) + d
                let g = Int(128.0 + 92.0 * cos(Double(x - phase * 7) * 0.017 - Double(y) * 0.021)) - d
                let b = Int(128.0 + 92.0 * sin(Double(x + y + phase * 9) * 0.016)) + d
                out[x] = pack(r, g, b, depth8: depth8)
            }
        }

        /// A tall page of text rows, rendered once.
        private final class Page {
            let rows: Int
            let words: UnsafeMutablePointer<UInt32>
            init(rows: Int, seed: Int, depth8: Bool, textX: Range<Int> = 0..<RetinaFrame.width) {
                self.rows = rows
                words = .allocate(capacity: rows * RetinaFrame.width)
                for y in 0..<rows {
                    RetinaMotionV2EncoderTests.textRow(words + y * RetinaFrame.width, y: y, seed: seed, depth8: depth8, textX: textX)
                }
            }
            deinit { words.deallocate() }
            func row(_ y: Int) -> UnsafeMutablePointer<UInt32> { words + y * RetinaFrame.width }
        }

        private func draw(_ pixel: CVPixelBuffer, _ body: (UnsafeMutablePointer<UInt32>) -> Void) {
            CVPixelBufferLockBaseAddress(pixel, [])
            defer { CVPixelBufferUnlockBaseAddress(pixel, []) }
            precondition(CVPixelBufferGetBytesPerRow(pixel) == F.pitch)
            body(CVPixelBufferGetBaseAddress(pixel)!.assumingMemoryBound(to: UInt32.self))
        }

        /// First strip where `pixel` differs from the packed frame at `expected`, or nil when they are the same.
        private func firstDifference(_ pixel: CVPixelBuffer, _ expected: UnsafeRawPointer) -> Int? {
            CVPixelBufferLockBaseAddress(pixel, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(pixel, .readOnly) }
            let base = CVPixelBufferGetBaseAddress(pixel)!, pitch = CVPixelBufferGetBytesPerRow(pixel)
            if pitch == F.pitch, memcmp(base, expected, Self.frameBytes) == 0 { return nil }
            for y in 0..<F.height where memcmp(base + y * pitch, expected + y * F.pitch, F.pitch) != 0 { return y / F.rows }
            return nil
        }

        // MARK: - Records

        private struct Record {
            var strip = 0, bytes = 0
            var stashed = false
            /// Inner tag; 0 for a raw strip.
            var tag: UInt8 = 0
            var splitInfo: UInt8 = 0
            var dx = 0, dy = 0
            var moved: UInt64 = 0, dirty: UInt64 = 0
            var blocks = 0
            var rA = 0, slotA = 0, slotB = 0
            var dirtyTiles: Int { dirty.nonzeroBitCount }
        }

        private func records(_ frame: RetinaFrame) -> [Int: Record] {
            var out = [Int: Record]()
            var next = frame.strips.makeIterator()
            for i in 0..<F.count where frame.mask & (1 << UInt64(i)) != 0 {
                let data = next.next()!
                var r = Record(strip: i, bytes: data.count)
                if data.count < F.stripBytes {
                    data.withUnsafeBytes { whole in
                        var b = whole
                        if b[0] == RetinaStripCache.stashTag, b.count > 3 {
                            r.stashed = true
                            b = UnsafeRawBufferPointer(rebasing: b[3...])
                        }
                        r.tag = b[0]
                        if r.tag == RetinaMotion.v2Tag, b.count >= 24 {
                            r.splitInfo = b[1]
                            r.dx = Int(Int16(bigEndian: b.loadUnaligned(fromByteOffset: 2, as: Int16.self)))
                            r.dy = Int(Int16(bigEndian: b.loadUnaligned(fromByteOffset: 4, as: Int16.self)))
                            r.moved = UInt64(bigEndian: b.loadUnaligned(fromByteOffset: 6, as: UInt64.self))
                            r.dirty = UInt64(bigEndian: b.loadUnaligned(fromByteOffset: 14, as: UInt64.self))
                            r.blocks = Int(UInt16(bigEndian: b.loadUnaligned(fromByteOffset: 22, as: UInt16.self)))
                        } else if r.tag == RetinaMotion.tag, b.count >= 21 {
                            r.dx = Int(Int16(bigEndian: b.loadUnaligned(fromByteOffset: 1, as: Int16.self)))
                            r.dy = Int(Int16(bigEndian: b.loadUnaligned(fromByteOffset: 3, as: Int16.self)))
                            r.moved = UInt64(bigEndian: b.loadUnaligned(fromByteOffset: 5, as: UInt64.self))
                            r.dirty = UInt64(bigEndian: b.loadUnaligned(fromByteOffset: 13, as: UInt64.self))
                        } else if r.tag == RetinaStripCache.phaseReuseTag, let p = RetinaStripCache.parsePhaseReuse(b) {
                            (r.rA, r.slotA, r.slotB) = p
                        }
                    }
                }
                out[i] = r
            }
            return out
        }

        private func wireBytes(_ frame: RetinaFrame) -> Data {
            var expected = Data("DR20".utf8)
            withUnsafeBytes(of: frame.number.bigEndian) { expected.append(contentsOf: $0) }
            withUnsafeBytes(of: frame.mask.bigEndian) { expected.append(contentsOf: $0) }
            for strip in frame.strips {
                withUnsafeBytes(of: UInt32(strip.count).bigEndian) { expected.append(contentsOf: $0) }
                expected.append(strip)
            }
            return expected
        }

        // MARK: - One encoder with its decoders

        /// An encoder on one path, the reference decoder, and the fast decoder where the stream has no strip cache
        /// (`RetinaFastDecoder` has none). `check` decodes a frame everywhere and compares.
        private final class Session {
            let path: Path, depth8: Bool, lossless: Bool
            let pixel: CVPixelBuffer
            let encoder: RetinaEncoder
            let decoder: RetinaDecoder
            let fast: RetinaFastDecoder?
            private var started = false
            private(set) var frames = 0, bytes = 0
            /// Tags of every record sent, by inner tag (0 = raw strip).
            var tagCounts = [UInt8: Int]()
            var gpuFrames = 0, packedFrames = 0
            var summary: String {
                let tags = tagCounts.sorted { $0.key < $1.key }.map { "t\($0.key)=\($0.value)" }.joined(separator: " ")
                return "[v2] \(path.rawValue)/\(backend) d8=\(depth8) frames \(frames) gpu \(gpuFrames) packed \(packedFrames) "
                    + "bytes \(bytes) \(tags)"
            }

            init(path: Path, depth8: Bool, cacheSlots: Int = 32, mode: RetinaQualityMode = .lossless444,
                 motionV2: Bool = true) throws {
                self.path = path
                self.depth8 = depth8
                lossless = mode == .lossless444
                pixel = try RetinaFrame.buffer(depth8: depth8)
                setenv("RETINA_GPU_MODE", path == .cpu ? "off" : (path == .adaptive || path == .adaptive3 ? "adaptive" : "always"), 1)
                encoder = RetinaEncoder(motionCopies: true, stripCacheSlots: cacheSlots, photo: true, photoRank: !depth8,
                                        depth8: depth8, chroma: !lossless, predict420: true, chromaTiles: !lossless,
                                        motionV2: motionV2, qualityMode: mode)
                unsetenv("RETINA_GPU_MODE")
                decoder = RetinaDecoder(stripCacheSlots: cacheSlots, depth8: depth8)
                fast = cacheSlots == 0 ? RetinaFastDecoder(depth8: depth8) : nil
            }

            func encode(time: Double) throws -> RetinaFrame? {
                // The Metal backend is chosen when the first frame makes the GPU encoder.
                if !started, path == .metal3 || path == .adaptive3 { setenv("NO_METAL4", "1", 1) }
                defer { if !started { unsetenv("NO_METAL4"); started = true } }
                let frame = try encoder.encode(pixel, time: time)
                if let frame {
                    frames += 1
                    bytes += frame.strips.reduce(0) { $0 + $1.count }
                    if encoder.lastEncodedOnGPU { gpuFrames += 1 }
                    if frame.packedWire != nil { packedFrames += 1 }
                }
                return frame
            }

            var backend: String {
                let s = encoder.scanSummary
                return s.contains("M4") ? "M4" : (s.contains("M3") ? "M3" : "CPU")
            }
        }

        private func metal4Available() -> Bool {
            guard let device = MTLCreateSystemDefaultDevice(), device.hasUnifiedMemory else { return false }
            if #available(macOS 26.0, *) { return device.supportsFamily(.metal4) }
            return false
        }

        private func usable(_ paths: [Path]) -> [Path] {
            let unified = MTLCreateSystemDefaultDevice()?.hasUnifiedMemory == true
            return paths.filter { path in
                switch path {
                case .cpu: return true
                case .metal3, .adaptive3: return unified
                case .metal4, .adaptive: return metal4Available()
                }
            }
        }

        /// Decodes `frame` on every decoder of the session and compares with the encoder's reference (always) and
        /// with the source picture (lossless sessions, or `exact`).
        private func check(_ s: Session, _ frame: RetinaFrame, _ label: String, exact: Bool? = nil,
                           file: StaticString = #filePath, line: UInt = #line) throws {
            let name = "\(label) [\(s.path.rawValue) d8=\(s.depth8)]"
            for r in records(frame).values { s.tagCounts[r.tag, default: 0] += 1 }
            let decoded = try s.decoder.decode(frame)
            let reference = try XCTUnwrap(s.encoder.referenceFrameForTesting, file: file, line: line)
            if let strip = firstDifference(decoded, reference) {
                XCTFail("\(name): decoder and encoder reference differ at strip \(strip)", file: file, line: line)
            }
            if let fast = s.fast {
                let quick = try fast.decode(frame)
                if let strip = firstDifference(quick, reference) {
                    XCTFail("\(name): fast decoder differs at strip \(strip)", file: file, line: line)
                }
            }
            if exact ?? s.lossless {
                CVPixelBufferLockBaseAddress(s.pixel, .readOnly)
                defer { CVPixelBufferUnlockBaseAddress(s.pixel, .readOnly) }
                if let strip = firstDifference(decoded, CVPixelBufferGetBaseAddress(s.pixel)!) {
                    XCTFail("\(name): decoded picture differs from the source at strip \(strip)", file: file, line: line)
                }
            }
        }

        // MARK: - Split seams

        /// A middle pane scrolling 28 rows a frame between a sticky header that ends inside strip 1 and a bottom bar
        /// that starts inside strip 43. Returns nothing; asserts on the records of every scroll frame.
        private func scrollBetweenStickyBars(path: Path, depth8: Bool, cacheSlots: Int, margins: Bool) throws {
            let headerEnd = 100, barStart = 2790, step = 28, frames = 8
            let textX = margins ? 1920..<3200 : 0..<F.width
            let page = Page(rows: barStart - headerEnd + step * (frames + 2), seed: 3, depth8: depth8, textX: textX)
            let s = try Session(path: path, depth8: depth8, cacheSlots: cacheSlots)
            var top = step * (frames + 1)
            func compose() {
                draw(s.pixel) { p in
                    for y in headerEnd..<barStart { memcpy(p + y * F.width, page.row(top + y - headerEnd), F.pitch) }
                }
            }
            draw(s.pixel) { p in
                for y in 0..<headerEnd { Self.textRow(p + y * F.width, y: y, seed: 11, depth8: depth8) }
                for y in barStart..<F.height { Self.textRow(p + y * F.width, y: y, seed: 12, depth8: depth8) }
            }
            compose()
            try check(s, try XCTUnwrap(s.encode(time: 0)), "first")

            let seamTop = headerEnd / F.rows, seamBottom = barStart / F.rows
            for k in 1...frames {
                top -= step  // the page moves down: every pane row shows what was 28 rows above it
                compose()
                // An edit inside the moving text on two of the frames: residual tiles in a moving strip.
                let edited = k == 4 || k == 6
                if edited {
                    draw(s.pixel) { p in
                        var row = [UInt32](repeating: 0, count: F.width)
                        for y in 1500..<1540 {
                            Self.textRow(&row, y: y + k, seed: 40 + k, depth8: depth8)
                            for x in 2500..<2700 { p[y * F.width + x] = row[x] }
                        }
                    }
                }
                let frame = try XCTUnwrap(s.encode(time: 1.0 + Double(k) / 60))
                let label = "scroll \(k) margins=\(margins)"
                try check(s, frame, label)
                let recs = records(frame)
                XCTAssertNil(recs[0], "\(label): the header strip did not change")
                XCTAssertNil(recs[F.count - 1], "\(label): the bar strip did not change")

                // The strip where the pane ends: its top 38 rows move, its bottom stays. No tile is dirty.
                let bottom = try XCTUnwrap(recs[seamBottom], label)
                XCTAssertEqual(bottom.tag, RetinaMotion.v2Tag, "\(label) [\(path)]: bottom seam tag")
                XCTAssertEqual(bottom.splitInfo, 0xC0 | UInt8(barStart % F.rows), "\(label) [\(path)]: bottom seam split")
                XCTAssertEqual(bottom.dy, -step, "\(label) [\(path)]: bottom seam dy")
                XCTAssertEqual(bottom.dirtyTiles, 0, "\(label) [\(path)]: bottom seam dirty tiles")
                XCTAssertNotEqual(bottom.moved, 0, "\(label) [\(path)]")

                // The strip where the pane starts shows 28 new rows: only the tiles with text in them are dirty.
                let upper = try XCTUnwrap(recs[seamTop], label)
                if k == 3 || k == 4 {
                    let total = frame.strips.reduce(0) { $0 + $1.count }
                    print("[v2] \(path.rawValue) d8=\(depth8) margins=\(margins) frame \(k): \(total) bytes; top seam tag \(upper.tag) "
                        + "dirty \(upper.dirtyTiles) split \(upper.splitInfo) \(upper.bytes) bytes; bottom seam \(bottom.bytes) bytes")
                }
                if margins {
                    XCTAssertEqual(upper.tag, RetinaMotion.v2Tag, "\(label) [\(path)]: top seam tag")
                    XCTAssertLessThanOrEqual(upper.dirtyTiles, 10, "\(label) [\(path)]: top seam dirty tiles")
                    XCTAssertEqual(upper.blocks, upper.dirtyTiles * 4, "\(label) [\(path)]")
                    XCTAssertLessThan(upper.bytes, 200_000, "\(label) [\(path)]: top seam bytes")
                }

                // Everything between moves as a whole strip.
                var movingBytes = 0
                for i in (seamTop + 1)..<seamBottom {
                    let r = try XCTUnwrap(recs[i], "\(label) strip \(i)")
                    movingBytes += r.bytes
                    // With a strip cache, what the first scroll frame stashed comes back 28 rows further on: a phase
                    // reuse (6 bytes) is taken before the motion record (24 bytes).
                    if cacheSlots > 0, r.tag == RetinaStripCache.phaseReuseTag, !(edited && (1500 / F.rows...1539 / F.rows).contains(i)) {
                        XCTAssertEqual(r.rA, (step * k) % F.rows, "\(label) [\(path)] strip \(i): phase")
                        continue
                    }
                    XCTAssertEqual(r.tag, RetinaMotion.v2Tag, "\(label) [\(path)] strip \(i): tag")
                    XCTAssertEqual(r.splitInfo, 0, "\(label) [\(path)] strip \(i): split")
                    XCTAssertEqual(r.dy, -step, "\(label) [\(path)] strip \(i): dy")
                    let touched = edited && (1500 / F.rows...1539 / F.rows).contains(i)
                    if touched {
                        XCTAssertGreaterThan(r.dirtyTiles, 0, "\(label) [\(path)] strip \(i): the edit is residual tiles")
                        XCTAssertLessThanOrEqual(r.dirtyTiles, 3, "\(label) [\(path)] strip \(i)")
                        XCTAssertEqual(r.blocks, r.dirtyTiles * 4, "\(label) [\(path)] strip \(i)")
                        XCTAssertGreaterThan(r.bytes, 24 + 8 * r.blocks, "\(label) [\(path)] strip \(i): bit planes present")
                    } else if !(k == 5 || k == 7) {
                        // (The frame after an edit puts the page's own text back: residual tiles again.)
                        XCTAssertEqual(r.dirtyTiles, 0, "\(label) [\(path)] strip \(i): dirty tiles")
                    }
                }
                XCTAssertLessThan(movingBytes, edited || k == 5 || k == 7 ? 100_000 : 41 * 64,
                                  "\(label) [\(path)]: moving strips total")

                if path != .cpu {
                    XCTAssertTrue(s.encoder.lastEncodedOnGPU, "\(label) [\(path)]")
                    XCTAssertEqual(s.backend, path == .metal4 ? "M4" : "M3", "\(label): backend")
                    // The first scroll frame stashes the resting strips (the CPU wraps those records); after it the
                    // GPU packs the whole frame into the wire slab: no record went through the CPU.
                    if k > 1 {
                        let packed = try XCTUnwrap(frame.packedWire, "\(label) [\(path)]: GPU did not pack the wire frame")
                        XCTAssertEqual(Data(packed), wireBytes(frame), "\(label) [\(path)]: packed wire bytes")
                    }
                } else {
                    XCTAssertFalse(s.encoder.lastEncodedOnGPU)
                }
            }
            print(s.summary, "seam margins=\(margins)")
        }

        func testSplitSeamScrollOnCPU() throws {
            try scrollBetweenStickyBars(path: .cpu, depth8: false, cacheSlots: 32, margins: true)
            try scrollBetweenStickyBars(path: .cpu, depth8: true, cacheSlots: 0, margins: false)
        }

        func testSplitSeamScrollOnMetal3PacksTheWireFrame() throws {
            guard !usable([.metal3]).isEmpty else { throw XCTSkip("Requires a unified-memory Metal device") }
            try scrollBetweenStickyBars(path: .metal3, depth8: true, cacheSlots: 32, margins: true)
            try scrollBetweenStickyBars(path: .metal3, depth8: false, cacheSlots: 0, margins: false)
        }

        func testSplitSeamScrollOnMetal4PacksTheWireFrame() throws {
            guard !usable([.metal4]).isEmpty else { throw XCTSkip("Requires macOS 26 and a Metal 4 GPU") }
            try scrollBetweenStickyBars(path: .metal4, depth8: false, cacheSlots: 32, margins: true)
            try scrollBetweenStickyBars(path: .metal4, depth8: true, cacheSlots: 0, margins: false)
        }

        // MARK: - Phase reuse

        /// A band of ten strips alternates between a page that was stashed and other content; the page comes back 13,
        /// 29 and 51 rows lower than it was stashed, which no 64-row-aligned cache entry matches.
        private func phaseReuse(path: Path, depth8: Bool) throws {
            let first = 10, count = 10, y0 = first * F.rows, y1 = (first + count) * F.rows
            let pageA = Page(rows: F.height, seed: 21, depth8: depth8)
            let pageB = Page(rows: F.height, seed: 22, depth8: depth8)
            let s = try Session(path: path, depth8: depth8, cacheSlots: 32)
            draw(s.pixel) { p in memcpy(p, pageA.words, Self.frameBytes) }
            try check(s, try XCTUnwrap(s.encode(time: 0)), "page A")

            var time = 1.0
            func showB(_ label: String) throws -> [Int: Record] {
                draw(s.pixel) { p in memcpy(p + y0 * F.width, pageB.row(y0), (y1 - y0) * F.pitch) }
                let frame = try XCTUnwrap(s.encode(time: time))
                time += 1
                try check(s, frame, label)
                return records(frame)
            }
            let away = try showB("page B")
            XCTAssertEqual(away.count, count)
            XCTAssertTrue(away.values.allSatisfy { $0.stashed }, "[\(path)] page A's band was stashed")

            for (round, phase) in [13, 29, 51].enumerated() {
                // Rows of the band show page A `phase` rows lower: strip i = the end of A's strip i-1, then A's strip i.
                draw(s.pixel) { p in memcpy(p + y0 * F.width, pageA.row(y0 - phase), (y1 - y0) * F.pitch) }
                let frame = try XCTUnwrap(s.encode(time: time))
                time += 1
                let label = "phase \(phase)"
                try check(s, frame, label)
                let recs = records(frame)
                XCTAssertEqual(recs.count, count, label)
                var slots = Set<Int>()
                for i in (first + 1)..<(first + count) {
                    let r = try XCTUnwrap(recs[i], "\(label) strip \(i)")
                    XCTAssertEqual(r.tag, RetinaStripCache.phaseReuseTag, "\(label) [\(path)] strip \(i): tag")
                    // The band 13 rows down was stashed too, so 29 is also 16 rows of that one (and 51 = 29 + 22).
                    let earlier = round == 0 ? phase : phase - [13, 29, 51][round - 1]
                    XCTAssertTrue(r.rA == phase || r.rA == earlier, "\(label) [\(path)] strip \(i): rows from the first slot \(r.rA)")
                    XCTAssertEqual(r.bytes - (r.stashed ? 3 : 0), 6, "\(label) [\(path)] strip \(i)")
                    slots.insert(r.slotA)
                    slots.insert(r.slotB)
                }
                XCTAssertEqual(slots.count, count, "\(label) [\(path)]: ten cached strips rebuilt nine")
                XCTAssertEqual(s.encoder.lastCacheStats.reused, count - 1, "\(label) [\(path)]")
                if path != .cpu { XCTAssertTrue(s.encoder.lastEncodedOnGPU, "\(label) [\(path)]") }

                // Back to page B: from the second time on it is an aligned cache hit (Tag 5).
                let back = try showB("page B again \(round)")
                XCTAssertTrue(back.values.allSatisfy { $0.tag == RetinaStripCache.reuseTag },
                              "[\(path)] page B comes back as REUSE: \(back.values.map(\.tag))")
            }
            print(s.summary, "phase")
        }

        func testPhaseReuseOnCPU() throws {
            try phaseReuse(path: .cpu, depth8: false)
            try phaseReuse(path: .cpu, depth8: true)
        }

        func testPhaseReuseOnMetal3() throws {
            guard !usable([.metal3]).isEmpty else { throw XCTSkip("Requires a unified-memory Metal device") }
            try phaseReuse(path: .metal3, depth8: false)
        }

        func testPhaseReuseOnMetal4() throws {
            guard !usable([.metal4]).isEmpty else { throw XCTSkip("Requires macOS 26 and a Metal 4 GPU") }
            try phaseReuse(path: .metal4, depth8: true)
        }

        // MARK: - Long sequences

        /// A desktop that scrolls both ways, is typed into, plays a small video, swaps a band of strips back and
        /// forth (aligned and at a phase) and pauses. After every frame the reference decoder must hold exactly the
        /// encoder's reference, and in lossless sessions exactly the source.
        private func longSequence(path: Path, depth8: Bool, cacheSlots: Int, mode: RetinaQualityMode, frames: Int,
                                  seed: UInt64, pauses: Int = 4) throws -> Session {
            let s = try Session(path: path, depth8: depth8, cacheSlots: cacheSlots, mode: mode)
            let headerEnd = 64 + 41, barStart = 2880 - 64 - 23
            let page = Page(rows: 6000, seed: 5, depth8: depth8)
            let other = Page(rows: 12 * F.rows, seed: 6, depth8: depth8)
            var top = 1500, random = Random(state: seed), time = 0.0
            let band = 20 * F.rows..<28 * F.rows
            let saved = UnsafeMutablePointer<UInt32>.allocate(capacity: band.count * F.width)
            defer { saved.deallocate() }
            var savedValid = false

            draw(s.pixel) { p in
                for y in 0..<headerEnd { Self.textRow(p + y * F.width, y: y, seed: 31, depth8: depth8) }
                for y in headerEnd..<barStart { memcpy(p + y * F.width, page.row(top + y - headerEnd), F.pitch) }
                for y in barStart..<F.height { Self.textRow(p + y * F.width, y: y, seed: 32, depth8: depth8) }
            }
            try check(s, try XCTUnwrap(s.encode(time: time)), "frame 0")

            var steady = 0, direction = 1
            for n in 1...frames {
                time += 1.0 / 60
                var what = random.below(96 + pauses)
                if what >= 96 { what = 92 } else if what >= 92 { what = 96 }  // 92: pause, 96: repaint
                // Runs of the same scroll, as a wheel gives them.
                if steady > 0 { steady -= 1; what = 0 }
                var label = "frame \(n): "
                var expectChange = true
                draw(s.pixel) { p in
                    switch what {
                    case 0..<40:
                        if steady == 0, what != 0 || random.below(3) == 0 {
                            steady = 2 + random.below(5)
                            direction = random.below(2) == 0 ? 1 : -1
                        }
                        let dy = direction * [28, 28, 7, 48, 64, 100, 127, 3][random.below(8)]
                        guard top + dy >= 0, top + dy + (barStart - headerEnd) <= page.rows else { expectChange = false; return }
                        top += dy
                        // The pane's own pixels move (edits and video travel with it); the page fills what comes in.
                        let rows = barStart - headerEnd
                        if dy > 0 {
                            memmove(p + headerEnd * F.width, p + (headerEnd + dy) * F.width, (rows - dy) * F.pitch)
                            for y in (barStart - dy)..<barStart { memcpy(p + y * F.width, page.row(top + y - headerEnd), F.pitch) }
                        } else {
                            memmove(p + (headerEnd - dy) * F.width, p + headerEnd * F.width, (rows + dy) * F.pitch)
                            for y in headerEnd..<(headerEnd - dy) { memcpy(p + y * F.width, page.row(top + y - headerEnd), F.pitch) }
                        }
                        label += "scroll \(dy)"
                    case 40..<50:
                        let dx = [3, -7, 16, -64, 128, -128][random.below(6)]
                        for y in 0..<F.height {
                            let row = p + y * F.width
                            if dx > 0 {
                                memmove(row, row + dx, (F.width - dx) * 4)
                                for x in (F.width - dx)..<F.width { row[x] = Self.pack(90, (y * 3) & 255, 200, depth8: depth8) }
                            } else {
                                memmove(row - dx, row, (F.width + dx) * 4)
                                for x in 0..<(-dx) { row[x] = Self.pack((y * 5) & 255, 170, 50, depth8: depth8) }
                            }
                        }
                        label += "sideways \(dx)"
                    case 50..<65:
                        let x0 = random.below(F.width - 400), y0 = 200 + random.below(2400), w = 20 + random.below(380)
                        var row = [UInt32](repeating: 0, count: F.width)
                        for y in y0..<(y0 + 10 + random.below(60)) {
                            Self.textRow(&row, y: y, seed: 50 + n, depth8: depth8)
                            for x in x0..<(x0 + w) { p[y * F.width + x] = row[x] }
                        }
                        label += "typing"
                    case 65..<80:
                        let y0 = 700 + random.below(3) * 37
                        for y in y0..<(y0 + 500) { Self.photoRow(p + y * F.width, y: y, phase: n, depth8: depth8, x0: 1300, x1: 2900) }
                        label += "video"
                    case 80..<92:
                        // Swap the band with what it showed before (cache REUSE), or bring that back at a phase (Tag 11).
                        let rowBytes = F.pitch
                        let now = UnsafeMutablePointer<UInt32>.allocate(capacity: band.count * F.width)
                        defer { now.deallocate() }
                        memcpy(now, p + band.lowerBound * F.width, band.count * rowBytes)
                        if !savedValid {
                            memcpy(p + band.lowerBound * F.width, other.row(0), band.count * rowBytes)
                        } else {
                            let phase = [0, 0, 13, 29, 51][random.below(5)]
                            memcpy(p + (band.lowerBound + phase) * F.width, saved, (band.count - phase) * rowBytes)
                            for y in 0..<phase { memcpy(p + (band.lowerBound + y) * F.width, other.row(band.count + y), rowBytes) }
                            label += "phase \(phase) "
                        }
                        memcpy(saved, now, band.count * rowBytes)
                        savedValid = true
                        label += "band swap"
                    case 92:
                        time += 0.4 + Double(random.below(3))
                        expectChange = false
                        label += "pause"
                    default:
                        // A whole new picture: nothing to copy from.
                        for y in headerEnd..<barStart {
                            if y < 1500 { Self.photoRow(p + y * F.width, y: y, phase: 1000 + n, depth8: depth8) }
                            else { Self.textRow(p + y * F.width, y: y, seed: 70 + n, depth8: depth8) }
                        }
                        label += "repaint"
                    }
                }
                guard let frame = try s.encode(time: time) else {
                    XCTAssertFalse(expectChange, "\(label): no frame")
                    continue
                }
                try check(s, frame, label + (s.encoder.lastEncodedOnGPU ? " (GPU)" : " (CPU)"))
            }
            // Whatever was sent with reduced chroma is sent again exactly once the mode asks for it.
            if mode != .lossless444 {
                s.encoder.setQualityMode(.lossless444)
                if let frame = try s.encode(time: time + 1) { try check(s, frame, "lossless upgrade", exact: true) }
            }
            print(s.summary, "long \(mode)")
            return s
        }

        func testLongSequenceStaysExactOnCPU() throws {
            _ = try longSequence(path: .cpu, depth8: false, cacheSlots: 32, mode: .lossless444, frames: 50, seed: 0x1234_5678_9ABC)
            _ = try longSequence(path: .cpu, depth8: true, cacheSlots: 0, mode: .lossless444, frames: 40, seed: 0x0F0F_1234_7777)
        }

        func testLongSequenceStaysExactOnMetal3() throws {
            guard !usable([.metal3]).isEmpty else { throw XCTSkip("Requires a unified-memory Metal device") }
            let s = try longSequence(path: .metal3, depth8: true, cacheSlots: 32, mode: .lossless444, frames: 50, seed: 0x2222_3333_4444)
            XCTAssertEqual(s.backend, "M3")
            _ = try longSequence(path: .metal3, depth8: false, cacheSlots: 0, mode: .lossless444, frames: 40, seed: 0x5151_0000_ABCD)
        }

        func testLongSequenceStaysExactOnMetal4() throws {
            guard !usable([.metal4]).isEmpty else { throw XCTSkip("Requires macOS 26 and a Metal 4 GPU") }
            let s = try longSequence(path: .metal4, depth8: false, cacheSlots: 32, mode: .lossless444, frames: 50, seed: 0x7777_1111_2222)
            XCTAssertEqual(s.backend, "M4")
            _ = try longSequence(path: .metal4, depth8: true, cacheSlots: 0, mode: .lossless444, frames: 40, seed: 0x3141_5926_5358)
        }

        /// The adaptive mix: frames move between the CPU and the GPU as the content changes.
        func testLongSequenceStaysExactAcrossCPUAndGPUFrames() throws {
            guard !usable([.adaptive3]).isEmpty else { throw XCTSkip("Requires a unified-memory Metal device") }
            for path in usable([.adaptive, .adaptive3]) {
                let a = try longSequence(path: path, depth8: path == .adaptive3, cacheSlots: 32, mode: .lossless444, frames: 90,
                                         seed: 0x9999_8888_7777, pauses: 22)
                XCTAssertGreaterThan(a.gpuFrames, 3, "\(path): frames on the GPU")
                XCTAssertGreaterThan(a.frames - a.gpuFrames, 3, "\(path): frames on the CPU")
                _ = try longSequence(path: path, depth8: path == .adaptive, cacheSlots: 0, mode: .lossless444, frames: 60,
                                     seed: 0x4242_4242_4242, pauses: 22)
            }
        }

        /// Chroma modes: picture strips are reduced, everything the decoder holds still equals the encoder's
        /// reference, and the switch back to lossless restores the source.
        func testLongSequenceWithChromaModesKeepsEncoderAndDecoderInStep() throws {
            for (n, path) in usable([.cpu, .metal3, .metal4, .adaptive, .adaptive3]).enumerated() {
                let d8 = path == .metal3 || path == .cpu || path == .adaptive3
                _ = try longSequence(path: path, depth8: d8, cacheSlots: path == .cpu ? 0 : 32,
                                     mode: path == .metal4 || path == .adaptive3 ? .smart422 : .smart420LowBandwidth, frames: 40,
                                     seed: 0x6000_0000_0001 &+ UInt64(n * 977), pauses: path == .adaptive || path == .adaptive3 ? 22 : 6)
            }
        }

        // MARK: - Same-frame promotion

        /// Text scrolls on the CPU after an idle gap; then six strips of a photograph come in at the bottom while it
        /// keeps scrolling. That frame goes to the GPU instead of being photo-encoded once on the CPU.
        func testHeavyRevealDuringAScrollIsEncodedOnTheGPUInTheSameFrame() throws {
            guard metal4Available() else { throw XCTSkip("Same-frame scroll promotion needs the Metal 4 backend") }
            for depth8 in [false, true] {
                let s = try Session(path: .adaptive, depth8: depth8, cacheSlots: 32)
                let page = Page(rows: F.height + 400, seed: 9, depth8: depth8)
                var top = 0
                func compose(photoRows: Int, phase: Int) {
                    draw(s.pixel) { p in
                        for y in 0..<(F.height - photoRows) { memcpy(p + y * F.width, page.row(top + y), F.pitch) }
                        for y in (F.height - photoRows)..<F.height { Self.photoRow(p + y * F.width, y: y, phase: phase, depth8: depth8) }
                    }
                }
                compose(photoRows: 0, phase: 0)
                try check(s, try XCTUnwrap(s.encode(time: 0)), "first")
                XCTAssertTrue(s.encoder.lastEncodedOnGPU)
                guard s.backend == "M4" else { throw XCTSkip("The encoder did not start on Metal 4") }

                // After a pause the light frames run on the CPU.
                var time = 2.0
                for k in 0..<3 {
                    top += 24
                    compose(photoRows: 0, phase: 0)
                    try check(s, try XCTUnwrap(s.encode(time: time)), "text scroll \(k)")
                    XCTAssertFalse(s.encoder.lastEncodedOnGPU, "d8=\(depth8): text scroll \(k) stays on the CPU")
                    time += 1.0 / 60
                }
                // The scroll goes on and six strips of a photograph enter.
                top += 24
                compose(photoRows: 6 * F.rows, phase: 3)
                let frame = try XCTUnwrap(s.encode(time: time))
                XCTAssertTrue(s.encoder.lastEncodedOnGPU, "d8=\(depth8): the reveal frame itself is encoded on the GPU")
                try check(s, frame, "reveal")
                let recs = records(frame)
                XCTAssertGreaterThanOrEqual(recs.values.filter { $0.tag == RetinaPhoto.tag }.count, 6, "d8=\(depth8)")
                // The text above it still goes out as copies: motion records, or strips the cache holds at a phase.
                XCTAssertGreaterThanOrEqual(recs.values.filter {
                    ($0.tag == RetinaMotion.v2Tag && $0.dy == 24 && $0.dirtyTiles == 0) || $0.tag == RetinaStripCache.phaseReuseTag
                }.count, 36, "d8=\(depth8)")

                // And the frames after it stay there while the picture keeps coming.
                time += 1.0 / 60
                top += 24
                compose(photoRows: 6 * F.rows + 24, phase: 3)
                try check(s, try XCTUnwrap(s.encode(time: time)), "after reveal")
                XCTAssertTrue(s.encoder.lastEncodedOnGPU, "d8=\(depth8)")
            }
        }

        /// Strips that sit still while something small changes in them do not count as a reveal: a scroll with a
        /// blinking patch in eight stationary photo strips stays on the CPU.
        func testStationaryStripsDuringAScrollDoNotPromoteTheFrame() throws {
            guard metal4Available() else { throw XCTSkip("Same-frame scroll promotion needs the Metal 4 backend") }
            let depth8 = false
            let s = try Session(path: .adaptive, depth8: depth8, cacheSlots: 32)
            let page = Page(rows: F.height + 400, seed: 21, depth8: depth8)
            let still = 8 * F.rows
            var top = 0
            func compose(blink: Int) {
                draw(s.pixel) { p in
                    for y in 0..<(F.height - still) { memcpy(p + y * F.width, page.row(top + y), F.pitch) }
                    for y in (F.height - still)..<F.height {
                        Self.photoRow(p + y * F.width, y: y, phase: 3, depth8: depth8)
                        if blink > 0, (10..<20).contains(y % F.rows) {
                            for x in 200..<264 { p[y * F.width + x] = Self.pack((x + blink * 37) & 0xFF, 40, 200, depth8: depth8) }
                        }
                    }
                }
            }
            compose(blink: 0)
            try check(s, try XCTUnwrap(s.encode(time: 0)), "first")
            guard s.backend == "M4" else { throw XCTSkip("The encoder did not start on Metal 4") }
            top += 24
            compose(blink: 1)
            let frame = try XCTUnwrap(s.encode(time: 2.0))
            XCTAssertFalse(s.encoder.lastEncodedOnGPU, "a stationary strip with a small change is not a heavy reveal")
            try check(s, frame, "scroll with blinking patch")
            XCTAssertEqual(frame.mask.nonzeroBitCount, F.count)
        }

        // MARK: - Off means off

        /// Without the capability no Tag 10 or Tag 11 record is ever written, on any path.
        func testWithoutMotionV2NoNewRecordIsWritten() throws {
            for path in usable([.cpu, .metal3, .metal4]) {
                let s = try Session(path: path, depth8: false, cacheSlots: 32, motionV2: false)
                let page = Page(rows: F.height + 200, seed: 14, depth8: false)
                var seen = Set<UInt8>()
                for k in 0..<5 {
                    draw(s.pixel) { p in
                        for y in 100..<2790 { memcpy(p + y * F.width, page.row(y + (4 - k) * 28), F.pitch) }
                    }
                    guard let frame = try s.encode(time: Double(k)) else { continue }
                    let decoded = try s.decoder.decode(frame)
                    CVPixelBufferLockBaseAddress(s.pixel, .readOnly)
                    XCTAssertNil(firstDifference(decoded, CVPixelBufferGetBaseAddress(s.pixel)!), "[\(path)] frame \(k)")
                    CVPixelBufferUnlockBaseAddress(s.pixel, .readOnly)
                    for r in records(frame).values { seen.insert(r.tag) }
                }
                XCTAssertFalse(seen.contains(RetinaMotion.v2Tag), "[\(path)] tags \(seen.sorted())")
                XCTAssertFalse(seen.contains(RetinaStripCache.phaseReuseTag), "[\(path)] tags \(seen.sorted())")
                XCTAssertTrue(seen.contains(RetinaMotion.tag), "[\(path)] tags \(seen.sorted())")
            }
        }
    }
#endif
