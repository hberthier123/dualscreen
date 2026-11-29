#if os(macOS)
    import CoreVideo
    import Foundation
    @testable import Media
    import Metal
    import XCTest

    /// Motion v2 on the viewer: Tag 10 (bit-plane motion records, split seams) and Tag 11 (row-phase reuse) through
    /// `RetinaDecoder`, `RetinaFastDecoder` and `RetinaGPUDecoder`. Every stream comes from the CPU encoder path
    /// (`RETINA_GPU_MODE=off`), so nothing here depends on the host's Metal kernels.
    final class RetinaMotionV2DecoderTests: XCTestCase {
        private typealias F = RetinaFrame
        private static let frameBytes = F.pitch * F.height
        private static let headerRows = 150, barTop = 2700  // the header ends 22 rows into strip 2, the bar starts 12 rows into strip 42
        private var savedMode: String?

        override func setUp() {
            super.setUp()
            savedMode = ProcessInfo.processInfo.environment["RETINA_GPU_MODE"]
            setenv("RETINA_GPU_MODE", "off", 1)
        }
        override func tearDown() {
            if let savedMode { setenv("RETINA_GPU_MODE", savedMode, 1) } else { unsetenv("RETINA_GPU_MODE") }
            super.tearDown()
        }

        // MARK: Pictures

        private static func mix(_ a: Int, _ b: Int, _ seed: UInt32) -> UInt32 {
            var h = UInt32(truncatingIfNeeded: a) &* 0x9E37_79B1 ^ UInt32(truncatingIfNeeded: b) &* 0x85EB_CA6B ^ seed &* 0xC2B2_AE35
            h ^= h >> 15; h &*= 0x2C1B_3C6D
            h ^= h >> 12; h &*= 0x297A_2D39
            return h ^ (h >> 15)
        }
        private static func pack(_ r: UInt32, _ g: UInt32, _ b: UInt32, depth8: Bool) -> UInt32 {
            if depth8 { return 0xFF00_0000 | (r << 16) | (g << 8) | b }
            return 0xC000_0000 | (((r << 2) | (r >> 6)) << 20) | (((g << 2) | (g >> 6)) << 10) | ((b << 2) | (b >> 6))
        }
        /// A page of text-like marks: 12 x 20 cells, one in five empty, the others a two-colour pattern that differs
        /// on every row and column. Nothing repeats and no row or column is flat, so a scroll has exactly one answer
        /// and a seam exactly one place.
        private static func page(rows: Int, seed: UInt32, depth8: Bool) -> UnsafeMutablePointer<UInt32> {
            let words = UnsafeMutablePointer<UInt32>.allocate(capacity: F.width * rows)
            let ground = pack(246, 244, 240, depth8: depth8)
            DispatchQueue.concurrentPerform(iterations: rows) { y in
                let row = words + y * F.width, cy = y / 20
                for cx in 0..<(F.width + 11) / 12 {
                    let h = mix(cx, cy, seed), blank = h % 5 == 0
                    let ink = pack(20 + (h >> 8) % 60, 20 + (h >> 14) % 60, 30 + (h >> 20) % 90, depth8: depth8)
                    let line = mix(cx &+ 7919, y, seed ^ 0xA5A5) | 0x801
                    for x in (cx * 12)..<min(F.width, cx * 12 + 12) {
                        row[x] = !blank && (line >> UInt32(x % 12)) & 1 == 1 ? ink : ground
                    }
                }
            }
            return words
        }
        /// A smooth picture with fine grain (a photograph, as far as the codec can tell).
        private static func picture(into words: UnsafeMutablePointer<UInt32>, rows: Range<Int>, seed: UInt32, depth8: Bool) {
            for y in rows {
                for x in 0..<F.width {
                    let n = mix(x, y, seed) & 7
                    let r = UInt32(128.0 + 100.0 * sin(Double(x) * 0.011 + Double(y) * 0.017 + Double(seed))) + n
                    let g = UInt32(128.0 + 100.0 * cos(Double(x) * 0.013 - Double(y) * 0.009)) + n
                    let b = UInt32(128.0 + 100.0 * sin(Double(x + y) * 0.007)) + n
                    words[y * F.width + x] = pack(min(r, 255), min(g, 255), min(b, 255), depth8: depth8)
                }
            }
        }
        /// Every bit random: no codec makes it smaller.
        private static func noise(into words: UnsafeMutablePointer<UInt32>, rows: Range<Int>, seed: UInt32, depth8: Bool) {
            for y in rows {
                for x in 0..<F.width {
                    let h = mix(x, y, seed)
                    words[y * F.width + x] = depth8 ? (h | 0xFF00_0000) : (h | 0xC000_0000)
                }
            }
        }

        // MARK: Records

        private struct Record {
            let strip: Int
            /// 0: a raw strip. Otherwise the record's tag, inside a STASH prefix when `stashed`.
            let tag: UInt8
            let stashed: Bool
            let body: Data
            var splitInfo: UInt8 { body[body.startIndex + 1] }
            /// Dirty tiles of a Tag 4 or Tag 10 record.
            var dirtyTiles: Int { RetinaMotion.dirtyTiles(Data(body)) }
        }
        private func records(_ frame: RetinaFrame) -> [Record] {
            var out = [Record](), next = frame.strips.makeIterator()
            for i in 0..<F.count where frame.mask & (1 << UInt64(i)) != 0 {
                let strip = next.next()!
                if strip.count == F.stripBytes {
                    out.append(Record(strip: i, tag: 0, stashed: false, body: strip))
                } else if strip[strip.startIndex] == RetinaStripCache.stashTag {
                    let body = strip.dropFirst(3)
                    out.append(Record(strip: i, tag: body[body.startIndex], stashed: true, body: body))
                } else {
                    out.append(Record(strip: i, tag: strip[strip.startIndex], stashed: false, body: strip))
                }
            }
            return out
        }
        private final class Census {
            var tags = [UInt8: Int](), stashes = 0, seams = [UInt8: Int](), residualRecords = 0, residualTiles = 0, frames = 0
            /// The splitInfo bytes seen, and the seam records that also carry residual tiles.
            var seamCodes = Set<UInt8>(), seamsWithResiduals = 0
            func add(_ records: [Record]) {
                frames += 1
                for r in records {
                    tags[r.tag, default: 0] += 1
                    if r.stashed { stashes += 1 }
                    if r.tag == RetinaMotion.v2Tag {
                        if r.splitInfo != 0 {
                            seams[r.splitInfo & 0xC0, default: 0] += 1
                            seamCodes.insert(r.splitInfo)
                            if r.dirtyTiles > 0 { seamsWithResiduals += 1 }
                        }
                        let dirty = r.dirtyTiles
                        if dirty > 0 { residualRecords += 1; residualTiles += dirty }
                    }
                }
            }
            var summary: String {
                let names: [UInt8: String] = [0: "raw", 1: "plain", 2: "horizontal", 3: "temporal", 4: "motion", 5: "REUSE",
                                              7: "chunked", 8: "photo", 9: "chroma", 10: "motion-v2", 11: "phase-REUSE"]
                let list = tags.keys.sorted().map { "\(names[$0] ?? "tag \($0)") \(tags[$0]!)" }.joined(separator: ", ")
                return "\(frames) frames: \(list); STASH \(stashes); seams 0x80 \(seams[0x80] ?? 0), 0xC0 \(seams[0xC0] ?? 0); "
                    + "Tag 10 with residuals \(residualRecords) (\(residualTiles) tiles)"
            }
        }

        // MARK: Decoders

        /// The three decoders on one stream. `RetinaFastDecoder` has no strip stash (the viewer only announces the
        /// stash with the GPU decoder), so it joins only when the stream was made without one.
        private final class Rig {
            let device: MTLDevice, queue: MTLCommandQueue
            let reference: RetinaDecoder, fast: RetinaFastDecoder?, gpu: RetinaGPUDecoder
            /// A second GPU decoder on the paths the defaults do not take: residual blocks decoded on the CPU
            /// (`retina.gpuPhoto` NO) and whole-strip copies by the blit engine (`retina.gpuCopyKernel` NO).
            let alternate: RetinaGPUDecoder?
            let readback: MTLBuffer
            private(set) var cpuMs = [Double](), gpuMs = [Double]()
            init(cacheSlots: Int, depth8: Bool, chunks: Bool = false, fast: Bool? = nil, alternate: Bool = false) throws {
                device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
                queue = try XCTUnwrap(device.makeCommandQueue())
                reference = RetinaDecoder(stripCacheSlots: cacheSlots, depth8: depth8)
                self.fast = fast ?? (cacheSlots == 0 && !chunks) ? RetinaFastDecoder(depth8: depth8) : nil
                gpu = try XCTUnwrap(RetinaGPUDecoder(device: device, queue: queue, cacheSlots: cacheSlots, chunks: chunks,
                                                     depth8: depth8))
                if alternate {
                    let other = try XCTUnwrap(RetinaGPUDecoder(device: device, queue: queue, cacheSlots: cacheSlots,
                                                               chunks: chunks, depth8: depth8))
                    other.motionPlanesOnCPU = true
                    other.copyKernelEnabled = false
                    self.alternate = other
                } else {
                    self.alternate = nil
                }
                readback = try XCTUnwrap(device.makeBuffer(length: RetinaMotionV2DecoderTests.frameBytes, options: .storageModeShared))
            }
            func differs(_ pixel: CVPixelBuffer, from expected: UnsafeRawPointer) -> Bool {
                CVPixelBufferLockBaseAddress(pixel, .readOnly)
                defer { CVPixelBufferUnlockBaseAddress(pixel, .readOnly) }
                let base = CVPixelBufferGetBaseAddress(pixel)!, pitch = CVPixelBufferGetBytesPerRow(pixel)
                if pitch == RetinaFrame.pitch { return memcmp(base, expected, RetinaMotionV2DecoderTests.frameBytes) != 0 }
                return (0..<RetinaFrame.height).contains { memcmp(base + $0 * pitch, expected + $0 * RetinaFrame.pitch, RetinaFrame.pitch) != 0 }
            }
            /// `decoder`'s picture of `frame` in `readback`; the main decoder's times are noted.
            func decodeOnGPU(_ frame: RetinaFrame, with decoder: RetinaGPUDecoder? = nil) throws {
                let decoder = decoder ?? gpu
                let decoded = try decoder.decode(frame)
                let cb = try XCTUnwrap(queue.makeCommandBuffer()), blit = try XCTUnwrap(cb.makeBlitCommandEncoder())
                blit.copy(from: decoded.buffer, sourceOffset: 0, to: readback, destinationOffset: 0, size: readback.length)
                blit.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                decoded.releasePin()
                guard cb.status == .completed else { throw VideoError.invalidFrame }
                guard decoder === gpu else { return }
                cpuMs.append(decoder.lastDecodeMilliseconds)
                gpuMs.append(decoder.lastBatches.reduce(0) { $0 + ($1.command.gpuEndTime - $1.command.gpuStartTime) } * 1000)
            }
            /// Decodes `frame` everywhere. `expected`: the picture it must give, byte for byte. `wire`: the same
            /// frame as the GPU decoders get it (read back from a packed slab).
            func check(_ frame: RetinaFrame, wire: RetinaFrame? = nil, expected: UnsafeRawPointer, _ label: String,
                       file: StaticString = #filePath, line: UInt = #line) throws {
                XCTAssertFalse(differs(try reference.decode(frame), from: expected), "\(label): RetinaDecoder differs", file: file, line: line)
                if let fast {
                    XCTAssertFalse(differs(try fast.decode(frame), from: expected), "\(label): RetinaFastDecoder differs", file: file, line: line)
                }
                try decodeOnGPU(wire ?? frame)
                XCTAssertEqual(memcmp(readback.contents(), expected, readback.length), 0,
                               "\(label): RetinaGPUDecoder differs, first at \(firstGPUDifference(from: expected))", file: file, line: line)
                if let alternate {
                    try decodeOnGPU(wire ?? frame, with: alternate)
                    XCTAssertEqual(memcmp(readback.contents(), expected, readback.length), 0,
                                   "\(label): RetinaGPUDecoder (CPU planes, blit copies) differs, first at \(firstGPUDifference(from: expected))",
                                   file: file, line: line)
                }
            }
            /// Every decoder must refuse `frame`, and stay as it was.
            func refuse(_ frame: RetinaFrame, _ label: String, file: StaticString = #filePath, line: UInt = #line) {
                XCTAssertThrowsError(try reference.decode(frame), "\(label): RetinaDecoder took it", file: file, line: line)
                if let fast { XCTAssertThrowsError(try fast.decode(frame), "\(label): RetinaFastDecoder took it", file: file, line: line) }
                XCTAssertThrowsError(try gpu.decode(frame), "\(label): RetinaGPUDecoder took it", file: file, line: line)
                if let alternate {
                    XCTAssertThrowsError(try alternate.decode(frame), "\(label): RetinaGPUDecoder (CPU planes) took it", file: file, line: line)
                }
            }
            /// First strip and row where the picture in `readback` differs from `expected` (diagnostics).
            func firstGPUDifference(from expected: UnsafeRawPointer) -> String {
                for y in 0..<RetinaFrame.height where memcmp(readback.contents() + y * RetinaFrame.pitch, expected + y * RetinaFrame.pitch, RetinaFrame.pitch) != 0 {
                    return "strip \(y / RetinaFrame.rows) row \(y % RetinaFrame.rows)"
                }
                return "none"
            }
            static func median(_ values: [Double]) -> Double { values.isEmpty ? 0 : values.sorted()[values.count / 2] }
            /// Medians of the main GPU decoder since the last call: `decode` on the CPU, and its command buffers on the GPU.
            func takeTimes() -> (cpu: Double, gpu: Double, frames: Int) {
                defer { cpuMs.removeAll(); gpuMs.removeAll() }
                return (Rig.median(cpuMs), Rig.median(gpuMs), cpuMs.count)
            }
        }

        /// A 5K screen: a stationary header and bottom bar from `chrome`, and between them a pane that shows `page`
        /// from (`scrollX`, `scrollY`), wrapping sideways.
        private final class Screen {
            let words = UnsafeMutablePointer<UInt32>.allocate(capacity: RetinaFrame.width * RetinaFrame.height)
            let pixel: CVPixelBuffer
            let depth8: Bool
            init(depth8: Bool) throws {
                self.depth8 = depth8
                pixel = try RetinaFrame.buffer(depth8: depth8)
            }
            deinit { words.deallocate() }
            var bytes: UnsafeRawPointer { UnsafeRawPointer(words) }
            func row(_ y: Int) -> UnsafeMutablePointer<UInt32> { words + y * RetinaFrame.width }
            func pane(_ page: UnsafePointer<UInt32>, scrollX: Int, scrollY: Int, rows: Range<Int>) {
                let w = RetinaFrame.width, x0 = ((scrollX % w) + w) % w
                DispatchQueue.concurrentPerform(iterations: rows.count) { k in
                    let y = rows.lowerBound + k, src = page + (scrollY + y) * w, dst = words + y * w
                    memcpy(dst, src + x0, (w - x0) * 4)
                    if x0 > 0 { memcpy(dst + (w - x0), src, x0 * 4) }
                }
            }
            func rows(_ range: Range<Int>, from image: UnsafePointer<UInt32>, at source: Int) {
                memcpy(words + range.lowerBound * RetinaFrame.width, image + source * RetinaFrame.width, range.count * RetinaFrame.pitch)
            }
            /// The screen as the pixel buffer the encoder takes.
            func commit() -> CVPixelBuffer {
                CVPixelBufferLockBaseAddress(pixel, [])
                defer { CVPixelBufferUnlockBaseAddress(pixel, []) }
                let base = CVPixelBufferGetBaseAddress(pixel)!, pitch = CVPixelBufferGetBytesPerRow(pixel)
                if pitch == RetinaFrame.pitch { memcpy(base, words, RetinaFrame.pitch * RetinaFrame.height) } else {
                    for y in 0..<RetinaFrame.height { memcpy(base + y * pitch, words + y * RetinaFrame.width, RetinaFrame.pitch) }
                }
                return pixel
            }
        }

        private func encoder(cacheSlots: Int, depth8: Bool, v2: Bool = true, chunks: Bool = false) -> RetinaEncoder {
            RetinaEncoder(motionCopies: true, stripCacheSlots: cacheSlots, gpuChunks: chunks, photo: true, photoRank: !depth8,
                          depth8: depth8, motionV2: v2)
        }

        /// Two-colour marks (changed text) over a rectangle of `words` (rows of 5120).
        private static func marks(into words: UnsafeMutablePointer<UInt32>, x: Range<Int>, y: Range<Int>, seed: UInt32, depth8: Bool) {
            let ground = pack(250, 250, 235, depth8: depth8), ink = pack(150 + seed % 90, 20, 40, depth8: depth8)
            for row in y {
                for col in x { words[row * F.width + col] = mix(col / 2, row, seed) & 1 == 1 ? ink : ground }
            }
        }

        /// The page behind the header and above the bottom bar, as one test scrolls and edits it.
        private final class Stage {
            let page: UnsafeMutablePointer<UInt32>, chrome: UnsafeMutablePointer<UInt32>, pageRows: Int
            let screen: Screen
            var x = 0, y: Int
            var time = 0.0
            init(depth8: Bool, seed: UInt32, pageRows: Int = 9000, start: Int = 3000) throws {
                self.pageRows = pageRows
                page = RetinaMotionV2DecoderTests.page(rows: pageRows, seed: seed, depth8: depth8)
                chrome = RetinaMotionV2DecoderTests.page(rows: RetinaFrame.height, seed: seed ^ 0x5EED, depth8: depth8)
                screen = try Screen(depth8: depth8)
                y = start
                screen.rows(0..<RetinaFrame.height, from: chrome, at: 0)
                show()
            }
            deinit { page.deallocate(); chrome.deallocate() }
            static let pane = RetinaMotionV2DecoderTests.headerRows..<RetinaMotionV2DecoderTests.barTop
            func show() { screen.pane(page, scrollX: x, scrollY: y, rows: Stage.pane) }
            /// The next frame of `encoder`, 1/60 s after the last unless `after` says otherwise.
            func encode(_ encoder: RetinaEncoder, after: Double = 1.0 / 60) throws -> RetinaFrame? {
                time += after
                let frame = try encoder.encode(screen.commit(), time: time)
                XCTAssertFalse(encoder.lastEncodedOnGPU, "the streams of these tests come from the CPU encoder")
                return frame
            }
            /// Marks over a rectangle of the screen's pane, written into the page so that they scroll with it.
            func type(x: Range<Int>, y rows: Range<Int>, seed: UInt32) {
                precondition(rows.lowerBound >= Stage.pane.lowerBound && rows.upperBound <= Stage.pane.upperBound)
                let w = RetinaFrame.width, left = (((x.lowerBound + self.x) % w) + w) % w
                RetinaMotionV2DecoderTests.marks(into: page, x: left..<min(w, left + x.count),
                                                 y: (y + rows.lowerBound)..<(y + rows.upperBound), seed: seed, depth8: screen.depth8)
                show()
            }
            /// The header and the bar again (after something else filled the screen), and the pane.
            func restore() {
                screen.rows(0..<Stage.pane.lowerBound, from: chrome, at: 0)
                screen.rows(Stage.pane.upperBound..<RetinaFrame.height, from: chrome, at: Stage.pane.upperBound)
                show()
            }
        }

        // MARK: Scenes

        /// A pane scrolling under a stationary header that ends inside strip 2 and above a stationary bar that starts
        /// inside strip 42: the strips at the two edges are Tag 10 records with a seam (0x80 | 22: the rows from 22
        /// down move; 0xC0 | 12: the rows above 12 move), the ones between plain Tag 10 copies.
        func testSplitSeamsUnderAHeaderAndAboveABottomBar() throws {
            for depth8 in [false, true] {
                let stage = try Stage(depth8: depth8, seed: depth8 ? 21 : 11)
                let enc = encoder(cacheSlots: 0, depth8: depth8), rig = try Rig(cacheSlots: 0, depth8: depth8, alternate: true)
                try rig.check(try XCTUnwrap(stage.encode(enc)), expected: stage.screen.bytes, "d8=\(depth8) first frame")
                _ = rig.takeTimes()
                func scroll(dx: Int, dy: Int, frames: Int, _ label: String) throws -> Census {
                    let census = Census()
                    for n in 0..<frames {
                        stage.x += dx
                        stage.y += dy
                        stage.show()
                        let frame = try XCTUnwrap(stage.encode(enc)), all = records(frame)
                        census.add(all)
                        XCTAssertGreaterThanOrEqual(all.filter { $0.tag == RetinaMotion.v2Tag }.count, 38, "d8=\(depth8) \(label) \(n)")
                        XCTAssertFalse(all.contains { $0.tag == RetinaMotion.tag }, "a v2 stream carries no Tag 4")
                        try rig.check(frame, expected: stage.screen.bytes, "d8=\(depth8) \(label) \(n)")
                    }
                    let t = rig.takeTimes()
                    print("motion-v2 d8=\(depth8) \(label): \(census.summary); GPU decoder median \(String(format: "%.2f ms CPU, %.2f ms GPU", t.cpu, t.gpu))")
                    return census
                }
                // The content moves up by 28 rows a frame: the header's edge is the seam.
                let up = try scroll(dx: 0, dy: 28, frames: 6, "up 28")
                XCTAssertEqual(up.seams[0x80], 6, "d8=\(depth8): one 0x80 seam strip a frame under the header")
                XCTAssertEqual(up.seamCodes, [0x80 | 22])
                // The other way: the bar's edge is the seam.
                let down = try scroll(dx: 0, dy: -28, frames: 6, "down 28")
                XCTAssertEqual(down.seams[0xC0], 6, "d8=\(depth8): one 0xC0 seam strip a frame above the bar")
                XCTAssertEqual(down.seamCodes, [0xC0 | 12])
                // Sideways both seams are there at once, and the column that comes in is a residual tile of every strip.
                for (dx, label) in [(28, "left 28"), (-28, "right 28"), (128, "left 128")] {
                    let side = try scroll(dx: dx, dy: 0, frames: 4, label)
                    XCTAssertEqual(side.seams[0x80], 4, "d8=\(depth8) \(label)")
                    XCTAssertEqual(side.seams[0xC0], 4, "d8=\(depth8) \(label)")
                    XCTAssertEqual(side.seamCodes, [0x80 | 22, 0xC0 | 12])
                    XCTAssertGreaterThanOrEqual(side.seamsWithResiduals, 8, "d8=\(depth8) \(label): seam strips with residual tiles")
                    XCTAssertGreaterThanOrEqual(side.residualRecords, 4 * 38, "d8=\(depth8) \(label)")
                }
                // Odd amounts, and the largest the search finds.
                for (dy, label) in [(1, "up 1"), (-3, "down 3"), (127, "up 127"), (-128, "down 128")] {
                    let odd = try scroll(dx: 0, dy: dy, frames: 2, label)
                    XCTAssertEqual(odd.seams[dy > 0 ? 0x80 : 0xC0], 2, "d8=\(depth8) \(label)")
                }
            }
        }

        /// Text changing inside the moving pane: Tag 10 records whose changed tiles travel as bit-plane residuals,
        /// with the scroll, without it, and across the seam strips.
        func testTextChangingInsideTheMovingRegion() throws {
            for depth8 in [false, true] {
                let stage = try Stage(depth8: depth8, seed: depth8 ? 22 : 12)
                let enc = encoder(cacheSlots: 0, depth8: depth8), rig = try Rig(cacheSlots: 0, depth8: depth8, alternate: true)
                try rig.check(try XCTUnwrap(stage.encode(enc)), expected: stage.screen.bytes, "d8=\(depth8) first frame")
                _ = rig.takeTimes()
                let moving = Census(), still = Census()
                for n in 0..<10 {
                    // A line of text a few tiles wide, one that crosses a strip boundary, one tile at each screen
                    // edge, and one in each seam strip.
                    let seed = UInt32(100 + n)
                    stage.y += n < 5 ? 28 : -28
                    stage.show()
                    stage.type(x: (700 + 37 * n)..<(1500 + 37 * n), y: (900 + 11 * n)..<(930 + 11 * n), seed: seed)
                    stage.type(x: 3000..<3300, y: 1400..<1420, seed: seed &+ 1)  // rows 1400...1419: strips 21 and 22
                    stage.type(x: 0..<40, y: 2000..<2010, seed: seed &+ 2)
                    stage.type(x: 5090..<5120, y: 2100..<2110, seed: seed &+ 3)
                    stage.type(x: 2000..<2200, y: 160..<180, seed: seed &+ 4)  // strip 2, below the header's edge
                    stage.type(x: 2400..<2600, y: 2690..<2698, seed: seed &+ 5)  // strip 42, above the bar's edge
                    let frame = try XCTUnwrap(stage.encode(enc)), all = records(frame)
                    moving.add(all)
                    XCTAssertGreaterThanOrEqual(all.filter { $0.tag == RetinaMotion.v2Tag && $0.dirtyTiles > 0 && $0.dirtyTiles <= 8 }.count, 6,
                                                "d8=\(depth8) scroll + text \(n)")
                    try rig.check(frame, expected: stage.screen.bytes, "d8=\(depth8) scroll + text \(n)")
                }
                var t = rig.takeTimes()
                print("motion-v2 d8=\(depth8) scroll + text: \(moving.summary); GPU decoder median \(String(format: "%.2f ms CPU, %.2f ms GPU", t.cpu, t.gpu))")
                XCTAssertGreaterThanOrEqual(moving.seamsWithResiduals, 10, "d8=\(depth8): text inside the seam strips")
                for n in 0..<6 {
                    // The same without a scroll: nothing moves, the changed tiles are residuals against the tile in place.
                    stage.type(x: (400 + 53 * n)..<(1700 + 53 * n), y: (1000 + 64 * n)..<(1090 + 64 * n), seed: UInt32(300 + n))
                    let frame = try XCTUnwrap(stage.encode(enc)), all = records(frame)
                    still.add(all)
                    XCTAssertTrue(all.allSatisfy { $0.tag == RetinaMotion.v2Tag && $0.dirtyTiles > 0 && $0.splitInfo == 0 },
                                  "d8=\(depth8) text \(n): \(all.map { $0.tag })")
                    try rig.check(frame, expected: stage.screen.bytes, "d8=\(depth8) text \(n)")
                }
                t = rig.takeTimes()
                print("motion-v2 d8=\(depth8) text only: \(still.summary); GPU decoder median \(String(format: "%.2f ms CPU, %.2f ms GPU", t.cpu, t.gpu))")
            }
        }

        /// Content that rested long enough to be stashed, scrolled away and back in at another row phase: every
        /// strip that is the tail of one cached strip over the head of the next is a 6-byte Tag 11 record.
        func testRowPhaseReuseOfStashedStrips() throws {
            for (depth8, slots) in [(false, 32), (true, 48)] {
                let page = Self.page(rows: 10000, seed: depth8 ? 23 : 13, depth8: depth8)
                defer { page.deallocate() }
                let screen = try Screen(depth8: depth8)
                let enc = encoder(cacheSlots: slots, depth8: depth8), rig = try Rig(cacheSlots: slots, depth8: depth8, alternate: true)
                var time = 0.0
                func show(_ y: Int, after: Double, _ label: String) throws -> [Record] {
                    time += after
                    screen.pane(page, scrollX: 0, scrollY: y, rows: 0..<F.height)
                    let frame = try XCTUnwrap(enc.encode(screen.commit(), time: time))
                    XCTAssertFalse(enc.lastEncodedOnGPU)
                    try rig.check(frame, wire: try slab(frame), expected: screen.bytes, "d8=\(depth8) \(label)")
                    return records(frame)
                }
                let home = 3000, cached = min(slots, F.count)
                _ = try show(home, after: 0, "home")
                // Away after a rest: the strips of `home` go to the stash as they are replaced.
                let away = try show(home + 2880, after: 1, "away")
                XCTAssertEqual(away.filter { $0.stashed }.count, cached, "d8=\(depth8): STASH records")
                _ = rig.takeTimes()
                var phaseTimes = [Double](), phaseGPU = [Double]()
                for (n, phase) in [13, 29, 51].enumerated() {
                    // Back, `phase` rows lower on the screen: strip i is the last `phase` rows of old strip i - 1 over
                    // the first 64 - phase of old strip i. The view it replaces has rested, so where a slot is free
                    // the Tag 11 record also carries a STASH prefix.
                    let back = try show(home - phase, after: 1, "phase \(phase)")
                    let hits = back.filter { $0.tag == RetinaStripCache.phaseReuseTag }
                    XCTAssertEqual(hits.map { $0.strip }, Array(1..<cached), "d8=\(depth8) phase \(phase)")
                    XCTAssertTrue(hits.allSatisfy { $0.body.count == 6 && Int($0.body[$0.body.startIndex + 1]) == phase },
                                  "d8=\(depth8) phase \(phase): 6 bytes, rA = the phase")
                    if slots > F.count, n == 0 {
                        XCTAssertGreaterThan(hits.filter { $0.stashed }.count, 0, "d8=\(depth8): Tag 11 inside a STASH prefix")
                    }
                    let t = rig.takeTimes()
                    phaseTimes.append(t.cpu)
                    phaseGPU.append(t.gpu)
                    // Away again without a rest (nothing new is stashed, the cached strips stay).
                    _ = try show(home + 2880 + 300 * n, after: 0.05, "away \(n)")
                    _ = rig.takeTimes()
                }
                // Scrolled the other way the tail/head pair is the next one down: rA = 64 - 20.
                let up = try show(home + 20, after: 0.05, "phase 44 from above").filter { $0.tag == RetinaStripCache.phaseReuseTag }
                XCTAssertEqual(up.map { $0.strip }, Array(0..<(cached - 1)), "d8=\(depth8)")
                XCTAssertTrue(up.allSatisfy { Int($0.body[$0.body.startIndex + 1]) == 44 })
                _ = try show(home + 2880, after: 0.05, "away")
                _ = rig.takeTimes()
                // And at the phase it was stashed at: plain REUSE, for the comparison of cost.
                let same = try show(home, after: 0.05, "REUSE")
                XCTAssertEqual(same.filter { $0.tag == RetinaStripCache.reuseTag }.count, cached, "d8=\(depth8)")
                let reuse = rig.takeTimes()
                print(String(format: "motion-v2 d8=\(depth8) \(slots) slots: Tag 11 frame (\(cached - 1) strips) %.2f ms CPU, %.2f ms GPU; REUSE frame (\(cached) strips) %.2f ms CPU, %.2f ms GPU",
                             Rig.median(phaseTimes), Rig.median(phaseGPU), reuse.cpu, reuse.gpu))
            }
        }

        /// Tag 11 as bytes, without an encoder: slot numbers above 255 (both bytes of each slot in use), every phase
        /// from 1 to 63, inside and outside a STASH prefix.
        func testRowPhaseReuseRecordsWithTwoByteSlots() throws {
            let slots = 300, depth8 = false
            let page = Self.page(rows: F.height, seed: 31, depth8: depth8)
            defer { page.deallocate() }
            let rig = try Rig(cacheSlots: slots, depth8: depth8, alternate: true)
            let expected = UnsafeMutablePointer<UInt32>.allocate(capacity: F.width * F.height)
            defer { expected.deallocate() }
            memcpy(expected, page, Self.frameBytes)
            let raw = (0..<F.count).map { Data(bytes: page + $0 * F.width * F.rows, count: F.stripBytes) }
            try rig.check(try RetinaFrame(number: 0, mask: F.fullMask, strips: raw), expected: expected, "raw frame")
            // A Tag 10 record that changes nothing: no offset, no tile moved, none dirty.
            var still = Data(count: 24)
            still[0] = RetinaMotion.v2Tag
            // Frame 1: strips 0 ..< 40 stashed into slots 257 ... 296 (the picture does not change).
            let used = (0..<40).map { 257 + $0 }
            let stash = (0..<40).map { strip -> Data in
                Data([RetinaStripCache.stashTag, UInt8(used[strip] >> 8), UInt8(used[strip] & 0xFF)]) + still
            }
            try rig.check(try RetinaFrame(number: 1, mask: (1 << 40) - 1, strips: stash), expected: expected, "stash frame")
            // Frames 2 and 3: every phase once; strip i from the tail of the slot of strip a and the head of the slot of
            // strip b, pairs that were never neighbours.
            var number: UInt64 = 2
            for half in 0..<2 {
                var strips = [Data](), mask: UInt64 = 0
                for i in 0..<F.count {
                    let rA = 1 + (half * F.count + i * 37 + 5) % 63, a = (i * 11 + 3 + half) % 40, b = (i * 17 + 29 + half * 5) % 40
                    guard half * F.count + i < 63 else { continue }
                    strips.append(RetinaStripCache.packPhaseReuse(rA: rA, slotA: used[a], slotB: used[b]))
                    mask |= 1 << UInt64(i)
                    memcpy(expected + i * F.rows * F.width, page + (a * F.rows + F.rows - rA) * F.width, rA * F.pitch)
                    memcpy(expected + (i * F.rows + rA) * F.width, page + b * F.rows * F.width, (F.rows - rA) * F.pitch)
                }
                try rig.check(try RetinaFrame(number: number, mask: mask, strips: strips), expected: expected, "phase frame \(half)")
                number += 1
            }
        }

        /// The frame as one contiguous DR20 slab (the bytes of `frame.packedWire`: 20-byte header, then per strip a
        /// big-endian length and its record), walked the way the viewer's socket reader does. The strips of the
        /// result are slices of the slab wherever they land (the slab starts at an odd address), not Data of their own.
        private func slab(_ frame: RetinaFrame) throws -> RetinaFrame {
            final class Lease {
                let memory: UnsafeMutableRawPointer
                init(_ bytes: Int) { memory = UnsafeMutableRawPointer.allocate(byteCount: bytes, alignment: 64) }
                deinit { memory.deallocate() }
            }
            let total = frame.strips.reduce(20) { $0 + 4 + $1.count }
            let lease = Lease(total + 1), base = lease.memory + 1
            base.storeBytes(of: UInt32(0x4452_3230).bigEndian, as: UInt32.self)
            base.storeBytes(of: frame.number.bigEndian, toByteOffset: 4, as: UInt64.self)
            base.storeBytes(of: frame.mask.bigEndian, toByteOffset: 12, as: UInt64.self)
            var at = 20
            for strip in frame.strips {
                base.storeBytes(of: UInt32(strip.count).bigEndian, toByteOffset: at, as: UInt32.self)
                strip.withUnsafeBytes { memcpy(base + at + 4, $0.baseAddress!, $0.count) }
                at += 4 + strip.count
            }
            XCTAssertEqual(base.loadUnaligned(as: UInt32.self), UInt32(bigEndian: 0x4452_3230))
            let number = UInt64(bigEndian: base.loadUnaligned(fromByteOffset: 4, as: UInt64.self))
            let mask = UInt64(bigEndian: base.loadUnaligned(fromByteOffset: 12, as: UInt64.self))
            var parsed = 20, strips = [Data]()
            for _ in 0..<mask.nonzeroBitCount {
                let n = Int(UInt32(bigEndian: base.loadUnaligned(fromByteOffset: parsed, as: UInt32.self)))
                guard (1...F.stripBytes).contains(n), parsed + 4 + n <= total else { throw VideoError.invalidFrame }
                strips.append(Data(bytesNoCopy: base + parsed + 4, count: n, deallocator: .custom { _, _ in withExtendedLifetime(lease) {} }))
                parsed += 4 + n
            }
            XCTAssertEqual(parsed, total)
            return try RetinaFrame(number: number, mask: mask, strips: strips)
        }

        /// What the decoders do with a record they cannot take: a tag they do not know, a Tag 10 or Tag 11 record
        /// that is cut short, inconsistent or points outside the picture or the stash. Each one is an error from every
        /// decoder and leaves it as it was: the frame it stood in for then decodes exactly.
        func testUnknownAndMalformedRecordsAreRefusedAndLeaveTheDecoderIntact() throws {
            let depth8 = false
            let stage = try Stage(depth8: depth8, seed: 14)
            let enc = encoder(cacheSlots: 32, depth8: depth8)
            let rig = try Rig(cacheSlots: 32, depth8: depth8, fast: true, alternate: true)
            let first = try XCTUnwrap(stage.encode(enc))
            // Tag 10 needs a frame before it.
            var still = Data(count: 24)
            still[0] = RetinaMotion.v2Tag
            rig.refuse(try RetinaFrame(number: 0, mask: F.fullMask, strips: [Data](repeating: still, count: F.count)), "Tag 10 in the first frame")
            try rig.check(first, expected: stage.screen.bytes, "first frame")

            // A frame of two Tag 10 records with residual tiles (text typed into strips 15 and 16, nothing moves).
            stage.type(x: 1000..<1500, y: 1000..<1060, seed: 7)
            let valid = try XCTUnwrap(stage.encode(enc)), good = valid.strips[0]
            XCTAssertEqual(records(valid).map { $0.tag }, [RetinaMotion.v2Tag, RetinaMotion.v2Tag])
            XCTAssertEqual(valid.mask, 1 << 15 | 1 << 16)
            XCTAssertGreaterThan(good.count, 24)
            func with(_ record: Data) throws -> RetinaFrame {
                try RetinaFrame(number: valid.number, mask: valid.mask, strips: [record, valid.strips[1]])
            }
            func patched(_ edits: [(Int, UInt8)]) -> Data {
                var record = Data(good)
                for (at, value) in edits { record[at] = value }
                return record
            }
            // Unknown tags, at the record's own size and alone.
            for tag: UInt8 in [0, 12, 13, 14, 31, 64, 127, 128, 200, 255] {
                rig.refuse(try with(patched([(0, tag)])), "tag \(tag)")
                rig.refuse(try with(Data([tag])), "tag \(tag) alone")
                rig.refuse(try with(Data([RetinaStripCache.stashTag, 0, 3, tag, 0, 0, 0])), "tag \(tag) inside STASH")
            }
            // Tag 10 cut short or with bytes left over.
            rig.refuse(try with(Data([RetinaMotion.v2Tag])), "Tag 10, one byte")
            rig.refuse(try with(good.prefix(23)), "Tag 10, 23 bytes")
            rig.refuse(try with(good.prefix(24)), "Tag 10, header without its blocks")
            rig.refuse(try with(good.dropLast(1)), "Tag 10, last byte missing")
            rig.refuse(try with(good.prefix(good.count / 2)), "Tag 10, half the blocks")
            rig.refuse(try with(good + Data([0])), "Tag 10, a byte too many")
            rig.refuse(try with(still + Data([0, 0, 0, 0, 0, 0, 0, 0])), "Tag 10 without dirty tiles but with a block")
            // Tag 10 headers that contradict themselves or leave the picture. This record has no offset and no tile moved.
            let dirtyLow = good[good.startIndex + 21]
            for (edits, label): ([(Int, UInt8)], String) in [
                ([(1, 0x40)], "splitInfo 0x40"), ([(1, 0x80)], "seam at row 0"), ([(1, 0xC0)], "seam at row 0, upper side"),
                ([(1, 0x96)], "a seam without motion"), ([(1, 0x16)], "splitInfo without its top bit"),
                ([(23, good[good.startIndex + 23] &+ 1)], "one block too many"), ([(23, 0), (22, 0)], "no blocks"),
                ([(21, dirtyLow ^ 0x80)], "dirty tiles that do not match the blocks"),
                ([(16, 1)], "dirty tile 40"), ([(8, 1), (5, 4)], "moved tile 40"),
                ([(5, 4)], "an offset without a moved tile"), ([(13, 2)], "a moved tile without an offset"),
                ([(13, 2), (4, 0), (5, 129)], "129 rows"), ([(13, 2), (4, 0xFF), (5, 0x7F)], "-129 rows"),
                ([(13, 2), (2, 0), (3, 129)], "129 columns"), ([(13, 2), (3, 5), (5, 5)], "both directions"),
                ([(13, 1), (2, 0xFF), (3, 0xFF)], "tile 0 from left of the picture"),
                ([(9, 0x80), (3, 1)], "tile 39 from right of the picture"),
            ] {
                rig.refuse(try with(patched(edits)), "Tag 10 with \(label)")
            }
            // A copy from above the picture, and one from below it (strips 0 and 44; the seam keeps the rows inside in
            // the second pair, so that one is taken).
            func alone(strip: Int, splitInfo: UInt8, dy: Int16) throws -> RetinaFrame {
                var record = still
                record[1] = splitInfo
                withUnsafeBytes(of: dy.bigEndian) { record.replaceSubrange(4..<6, with: $0) }
                record[13] = 0xFF  // tiles 0 ... 7 moved
                return try RetinaFrame(number: valid.number, mask: 1 << UInt64(strip), strips: [record])
            }
            rig.refuse(try alone(strip: 0, splitInfo: 0, dy: -1), "Tag 10 from above the picture")
            rig.refuse(try alone(strip: 44, splitInfo: 0, dy: 1), "Tag 10 from below the picture")
            rig.refuse(try alone(strip: 0, splitInfo: 0xC0 | 30, dy: -1), "Tag 10 with a seam, from above the picture")
            rig.refuse(try alone(strip: 44, splitInfo: 0x80 | 30, dy: 1), "Tag 10 with a seam, from below the picture")
            // Tag 11 against an empty stash, out of range, or the wrong size.
            for (bytes, label): ([UInt8], String) in [
                ([11, 13, 0, 0, 0, 1], "empty slots"), ([11, 0, 0, 0, 0, 1], "phase 0"), ([11, 64, 0, 0, 0, 1], "phase 64"),
                ([11, 13, 0, 32, 0, 1], "slot 32 of 32"), ([11, 13, 0, 0, 1, 0], "slot 256 of 32"),
                ([11, 13, 0, 0, 0], "5 bytes"), ([11, 13, 0, 0, 0, 1, 0], "7 bytes"), ([11], "1 byte"),
            ] {
                rig.refuse(try with(Data(bytes)), "Tag 11 with \(label)")
            }
            // After all of that the real frame, and the stream goes on.
            try rig.check(valid, expected: stage.screen.bytes, "the frame the bad ones stood in for")
            stage.y += 28
            stage.show()
            let scrolled = try XCTUnwrap(stage.encode(enc))
            XCTAssertGreaterThan(records(scrolled).filter { $0.tag == RetinaMotion.v2Tag }.count, 30)
            try rig.check(scrolled, expected: stage.screen.bytes, "the next frame")

            // With a stash: a slot may not be written and read by the same frame, in either order. (The fast decoder
            // has no stash and leaves here.)
            let cached = try Rig(cacheSlots: 32, depth8: depth8, alternate: true)
            let page = Self.page(rows: F.height, seed: 15, depth8: depth8)
            defer { page.deallocate() }
            let raw = (0..<F.count).map { Data(bytes: page + $0 * F.width * F.rows, count: F.stripBytes) }
            try cached.check(try RetinaFrame(number: 0, mask: F.fullMask, strips: raw), expected: page, "raw frame")
            let stash = (0..<4).map { Data([RetinaStripCache.stashTag, 0, UInt8($0)]) + still }
            try cached.check(try RetinaFrame(number: 1, mask: 0b1111, strips: stash), expected: page, "stash frame")
            let phase = Data([11, 13, 0, 1, 0, 2])
            for (strips, label): ([Data], String) in [
                ([Data([RetinaStripCache.stashTag, 0, 1]) + still, phase], "stashed, then read by Tag 11"),
                ([phase, Data([RetinaStripCache.stashTag, 0, 2]) + still], "read by Tag 11, then stashed"),
                ([Data([RetinaStripCache.stashTag, 0, 2]) + phase, still], "stashed by the Tag 11 record that reads it"),
                ([Data([11, 13, 0, 1, 0, 4]), still], "a slot never filled"),
            ] {
                cached.refuse(try RetinaFrame(number: 2, mask: 0b11 << 10, strips: strips), "Tag 11 and a slot \(label)")
            }
            // And the stash is as it was: the same Tag 11 record with nothing in its way.
            let expected = UnsafeMutablePointer<UInt32>.allocate(capacity: F.width * F.height)
            defer { expected.deallocate() }
            memcpy(expected, page, Self.frameBytes)
            memcpy(expected + 10 * F.rows * F.width, page + (1 * F.rows + F.rows - 13) * F.width, 13 * F.pitch)
            memcpy(expected + (10 * F.rows + 13) * F.width, page + 2 * F.rows * F.width, (F.rows - 13) * F.pitch)
            try cached.check(try RetinaFrame(number: 2, mask: 0b11 << 10, strips: [phase, still]), expected: expected, "Tag 11 after the refusals")
            // A decoder without a stash refuses Tag 11 (and REUSE) outright.
            let bare = try Rig(cacheSlots: 0, depth8: depth8)
            try bare.check(try RetinaFrame(number: 0, mask: F.fullMask, strips: raw), expected: page, "raw frame")
            bare.refuse(try RetinaFrame(number: 1, mask: 1, strips: [phase]), "Tag 11 without a stash")
        }

        private struct Random {
            var state: UInt64
            mutating func next() -> UInt64 {
                state &+= 0x9E37_79B9_7F4A_7C15
                var z = state
                z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
                z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
                return z ^ (z >> 31)
            }
            mutating func below(_ n: Int) -> Int { Int(next() % UInt64(n)) }
            mutating func pick<T>(_ values: [T]) -> T { values[below(values.count)] }
            mutating func sign() -> Int { next() & 1 == 0 ? 1 : -1 }
        }

        /// A long seeded walk through everything at once: scrolls of every size both ways and sideways under the
        /// header and above the bar, typing, pictures, noise, fades, a second desktop, rests (so strips are stashed)
        /// and returns to stashed content at other row phases. Three encoders see the same frames:
        /// - the v2 encoder with a stash; its frames, some of them with strips swapped for the records of
        ///   an encoder without motion v2 (Tag 4, chunked LZ4), go to `RetinaDecoder` and, read back from a packed
        ///   DR20 slab, to `RetinaGPUDecoder` (both of its paths). So Tag 10 and Tag 11 sit in one frame with every
        ///   older lossless record, and whole frames alternate between the two kinds;
        /// - a v2 encoder without a stash feeds `RetinaFastDecoder`, which has none.
        /// Every decoded frame must be the source frame: any drift between an encoder's reference and a decoder's
        /// shows on the frame it happens in.
        func testLongMixedSequenceStaysExactOnEveryDecoder() throws {
            try mixedSequence(depth8: false, frames: 300, seed: 0x5EED_0010)
            try mixedSequence(depth8: true, frames: 120, seed: 0x5EED_0008)
        }

        private func mixedSequence(depth8: Bool, frames: Int, seed: UInt64) throws {
            let stage = try Stage(depth8: depth8, seed: UInt32(truncatingIfNeeded: seed), pageRows: 14000, start: 6000)
            let other = Self.page(rows: F.height, seed: UInt32(truncatingIfNeeded: seed >> 8) ^ 0xD35C, depth8: depth8)
            defer { other.deallocate() }
            let v2 = encoder(cacheSlots: 32, depth8: depth8), v1 = encoder(cacheSlots: 0, depth8: depth8, v2: false, chunks: true)
            let lone = encoder(cacheSlots: 0, depth8: depth8)
            let rig = try Rig(cacheSlots: 32, depth8: depth8, chunks: true, alternate: true)
            let fast = RetinaFastDecoder(depth8: depth8)
            var random = Random(state: seed)
            let census = Census(), fastCensus = Census()
            /// Frames in which a v2 record (Tag 10 or 11) stands next to each other kind of record (6 = a STASH prefix).
            var together = [UInt8: Int](), kinds = [Int](repeating: 0, count: 3), sent = 0
            var rested: Int?, elsewhere = false
            let pane = Stage.pane, low = 300, high = stage.pageRows - F.height - 300

            func send(_ label: String, after: Double = 1.0 / 60) throws {
                stage.time += after
                let pixel = stage.screen.commit()
                let a = try v2.encode(pixel, time: stage.time), b = try v1.encode(pixel, time: stage.time)
                let c = try lone.encode(pixel, time: stage.time)
                XCTAssertFalse(v2.lastEncodedOnGPU || v1.lastEncodedOnGPU || lone.lastEncodedOnGPU)
                guard let a, let b, let c else {
                    XCTAssertTrue(a == nil && b == nil && c == nil, "\(label): the encoders disagree on whether the frame changed")
                    return
                }
                XCTAssertEqual(a.mask, b.mask, label)
                XCTAssertEqual(a.number, b.number, label)
                // 0: the v2 frame as it is. 1: every strip the old encoder's record (inside the v2 frame's STASH
                // prefix, which keeps the stash in step). 2: strip by strip, either.
                let kind = sent % 4 == 0 ? 0 : sent % 4 == 1 ? 1 : 2
                var strips = [Data]()
                for (k, (new, old)) in zip(records(a), records(b)).enumerated() {
                    let original = a.strips[k]
                    let swap = kind == 1 || (kind == 2 && random.next() & 1 == 0)
                    if !swap || (new.stashed && (old.tag == 0 || old.body.count > RetinaStripCache.maxStashInnerBytes)) {
                        strips.append(original)
                    } else {
                        strips.append(new.stashed ? original.prefix(3) + old.body : Data(old.body))
                    }
                }
                let frame = try RetinaFrame(number: a.number, mask: a.mask, strips: strips), all = records(frame)
                census.add(all)
                fastCensus.add(records(c))
                kinds[kind] += 1
                sent += 1
                let tags = Set(all.map { $0.tag })
                if tags.contains(RetinaMotion.v2Tag) || tags.contains(RetinaStripCache.phaseReuseTag) {
                    for tag in tags { together[tag, default: 0] += 1 }
                    if all.contains(where: { $0.stashed }) { together[RetinaStripCache.stashTag, default: 0] += 1 }
                }
                let name = "d8=\(depth8) frame \(frame.number) (\(label), kind \(kind))"
                try rig.check(frame, wire: try slab(frame), expected: stage.screen.bytes, name)
                XCTAssertFalse(rig.differs(try fast.decode(c), from: stage.screen.bytes), "\(name): RetinaFastDecoder differs")
            }

            try send("first")
            for _ in 1..<frames {
                if elsewhere {
                    // Back from the other desktop: usually to where the page was (REUSE), sometimes a few rows off.
                    elsewhere = false
                    if random.below(3) == 0, let y = rested { stage.y = min(high, max(low, y + random.sign() * (1 + random.below(63)))) }
                    stage.restore()
                    try send("back", after: random.below(2) == 0 ? 0.6 : 1.0 / 60)
                    continue
                }
                let roll = random.below(100)
                // Half of the pictures, noise and fades arrive while the page scrolls.
                if (84..<96).contains(roll), random.below(2) == 0 { stage.y = min(high, max(low, stage.y + random.sign() * 28)) }
                switch roll {
                case 0..<26:
                    stage.y = min(high, max(low, stage.y + random.sign() * random.pick([1, 2, 3, 7, 16, 28, 28, 28, 28, 48, 64, 100, 128])))
                    stage.show()
                    try send("scroll")
                case 26..<34:
                    stage.x += random.sign() * random.pick([4, 28, 28, 64, 128])
                    stage.show()
                    try send("sideways")
                case 34..<52:
                    stage.y = min(high, max(low, stage.y + random.sign() * random.pick([3, 28, 28, 48])))
                    stage.show()
                    fallthrough
                case 52..<62:
                    for _ in 0..<(1 + random.below(4)) {
                        let x = random.below(F.width - 40), y = pane.lowerBound + random.below(pane.count - 70)
                        stage.type(x: x..<min(F.width, x + 20 + random.below(900)), y: y..<(y + 6 + random.below(60)),
                                   seed: UInt32(truncatingIfNeeded: random.next()))
                    }
                    try send(roll < 52 ? "scroll + text" : "text")
                case 62..<69:
                    // A rest, then far away: what was on screen is stashed.
                    rested = stage.y
                    stage.y = min(high, max(low, stage.y + random.sign() * (2900 + random.below(1500))))
                    stage.show()
                    try send("away after a rest", after: 0.6)
                case 69..<79:
                    // Back to stashed content at another row phase (or the same: REUSE).
                    guard let y = rested else { continue }
                    stage.y = min(high, max(low, y + (random.below(5) == 0 ? 0 : random.sign() * (1 + random.below(63)))))
                    stage.show()
                    try send("return", after: random.below(3) == 0 ? 0.6 : 1.0 / 60)
                case 79..<84:
                    rested = stage.y
                    elsewhere = true
                    stage.screen.rows(0..<F.height, from: other, at: 0)
                    try send("other desktop", after: 0.6)
                case 84..<89:
                    let top = stage.y + pane.lowerBound + random.below(pane.count - 260)
                    Self.picture(into: stage.page, rows: top..<(top + 60 + random.below(200)), seed: UInt32(truncatingIfNeeded: random.next()), depth8: depth8)
                    stage.show()
                    try send("picture")
                case 89..<92:
                    let top = stage.y + pane.lowerBound + random.below(pane.count - 330)
                    Self.noise(into: stage.page, rows: top..<(top + 200 + random.below(130)), seed: UInt32(truncatingIfNeeded: random.next()), depth8: depth8)
                    stage.show()
                    try send("noise")
                case 92..<96:
                    // A one-step fade of a band: every pixel changes a little, nothing moves.
                    let top = stage.y + pane.lowerBound + random.below(pane.count - 400), count = 100 + random.below(300)
                    for i in (top * F.width)..<((top + count) * F.width) { stage.page[i] ^= 1 }
                    stage.show()
                    try send("fade")
                default:
                    try send("nothing changed")
                }
            }
            let t = rig.takeTimes()
            print("motion-v2 d8=\(depth8) mixed sequence: \(census.summary); frames as encoded \(kinds[0]), old records \(kinds[1]), strip by strip \(kinds[2])")
            print("motion-v2 d8=\(depth8) mixed sequence, RetinaFastDecoder's stream: \(fastCensus.summary)")
            print("motion-v2 d8=\(depth8) mixed sequence: beside a v2 record, by tag: \(together.keys.sorted().map { "\($0): \(together[$0]!)" }.joined(separator: ", ")); GPU decoder median \(String(format: "%.2f ms CPU, %.2f ms GPU", t.cpu, t.gpu)) over \(t.frames) frames")
            // The stream held what this test is about, and every older lossless record beside it.
            XCTAssertGreaterThan(census.tags[RetinaMotion.v2Tag] ?? 0, 20 * frames / 10, "Tag 10")
            XCTAssertGreaterThan(census.tags[RetinaStripCache.phaseReuseTag] ?? 0, 30, "Tag 11")
            XCTAssertGreaterThan(census.seams[0x80] ?? 0, 10)
            XCTAssertGreaterThan(census.seams[0xC0] ?? 0, 10)
            XCTAssertGreaterThan(census.seamsWithResiduals, 5)
            XCTAssertGreaterThan(census.residualTiles, 200)
            XCTAssertGreaterThan(fastCensus.tags[RetinaMotion.v2Tag] ?? 0, 20 * frames / 10)
            for (tag, name): (UInt8, String) in [(0, "raw"), (3, "temporal"), (RetinaMotion.tag, "Tag 4"), (RetinaStripCache.reuseTag, "REUSE"),
                                                 (RetinaStripCache.stashTag, "STASH"), (RetinaChunked.tag, "chunked"), (RetinaPhoto.tag, "photo")] {
                XCTAssertGreaterThan(together[tag] ?? 0, 0, "d8=\(depth8): no frame with \(name) beside a v2 record")
            }
            XCTAssertGreaterThan((together[1] ?? 0) + (together[2] ?? 0), 0, "d8=\(depth8): no frame with a plain or horizontal strip beside a v2 record")
            XCTAssertGreaterThan(kinds[1], frames / 6)
        }

        /// Tag 10 in one frame with Tag 9 (chroma, the one lossy record): a picture that changes every frame, as a
        /// video does, in a band of the screen while the page scrolls around it. The decoders must agree with each
        /// other on every byte, and with the source on every strip that is not a chroma strip of that frame.
        func testMotionV2BesideChromaStrips() throws {
            for (depth8, mode) in [(false, RetinaQualityMode.smart422), (true, RetinaQualityMode.smart420)] {
                let stage = try Stage(depth8: depth8, seed: depth8 ? 26 : 16)
                let enc = RetinaEncoder(motionCopies: true, photo: true, photoRank: !depth8, depth8: depth8, chroma: true,
                                        predict420: true, chromaTiles: true, motionV2: true, qualityMode: .lossless444)
                let rig = try Rig(cacheSlots: 0, depth8: depth8, alternate: true)
                let reference = UnsafeMutableRawPointer.allocate(byteCount: Self.frameBytes, alignment: 64)
                defer { reference.deallocate() }
                // The first frame lossless: a smart mode keeps text exact, but only picks out a picture once it moves.
                try rig.check(try XCTUnwrap(stage.encode(enc)), expected: stage.screen.bytes, "d8=\(depth8) first frame")
                enc.setQualityMode(mode)
                let band = 1216..<1536  // strips 19 ... 23
                let census = Census()
                var both = 0
                for n in 0..<8 {
                    stage.y += n < 4 ? 28 : -28
                    stage.show()
                    Self.picture(into: stage.screen.words, rows: band, seed: UInt32(40 + n), depth8: depth8)
                    let frame = try XCTUnwrap(stage.encode(enc)), all = records(frame)
                    census.add(all)
                    let chroma = all.filter { $0.tag == RetinaChroma.tag }.map { $0.strip }
                    XCTAssertTrue(!chroma.isEmpty && chroma.allSatisfy { (19...23).contains($0) },
                                  "d8=\(depth8) \(n): chroma strips \(chroma), expected some of the band's (19 ... 23) and no other")
                    if all.contains(where: { $0.tag == RetinaMotion.v2Tag }) { both += 1 }
                    // The reference decoder's picture is the measure; every strip that is not chroma is the source.
                    let decoded = try rig.reference.decode(frame)
                    CVPixelBufferLockBaseAddress(decoded, .readOnly)
                    let base = CVPixelBufferGetBaseAddress(decoded)!, pitch = CVPixelBufferGetBytesPerRow(decoded)
                    for y in 0..<F.height { memcpy(reference + y * F.pitch, base + y * pitch, F.pitch) }
                    CVPixelBufferUnlockBaseAddress(decoded, .readOnly)
                    for strip in 0..<F.count where !chroma.contains(strip) {
                        XCTAssertEqual(memcmp(reference + strip * F.stripBytes, stage.screen.bytes + strip * F.stripBytes, F.stripBytes), 0,
                                       "d8=\(depth8) \(n): strip \(strip) is not chroma and differs from the source")
                    }
                    XCTAssertFalse(rig.differs(try XCTUnwrap(rig.fast).decode(frame), from: reference), "d8=\(depth8) \(n): RetinaFastDecoder differs")
                    for decoder in [rig.gpu, try XCTUnwrap(rig.alternate)] {
                        try rig.decodeOnGPU(frame, with: decoder)
                        XCTAssertEqual(memcmp(rig.readback.contents(), reference, Self.frameBytes), 0,
                                       "d8=\(depth8) \(n): RetinaGPUDecoder differs, first at \(rig.firstGPUDifference(from: reference))")
                    }
                }
                print("motion-v2 d8=\(depth8) beside chroma: \(census.summary)")
                XCTAssertEqual(both, 8, "d8=\(depth8): Tag 9 and Tag 10 in every frame")
                XCTAssertGreaterThan(census.tags[RetinaMotion.v2Tag] ?? 0, 8 * 25)
            }
        }

        /// What a frame costs the GPU decoder, next to the records motion v2 replaces: the same scroll (with a
        /// little typing) as Tag 10 and as Tag 4, and whole frames of Tag 11 next to whole frames of REUSE. Times
        /// are of this Mac and of a machine other tests share: they are printed, not asserted.
        func testDecodeCostNextToTag4AndReuse() throws {
            let depth8 = false
            let stage = try Stage(depth8: depth8, seed: 17)
            let new = encoder(cacheSlots: 0, depth8: depth8), old = encoder(cacheSlots: 0, depth8: depth8, v2: false)
            let a = try Rig(cacheSlots: 0, depth8: depth8, fast: false), b = try Rig(cacheSlots: 0, depth8: depth8, fast: false)
            func both(_ label: String) throws -> (new: RetinaFrame, old: RetinaFrame) {
                stage.time += 1.0 / 60
                let pixel = stage.screen.commit()
                let n = try XCTUnwrap(new.encode(pixel, time: stage.time)), o = try XCTUnwrap(old.encode(pixel, time: stage.time))
                try a.decodeOnGPU(n)
                XCTAssertEqual(memcmp(a.readback.contents(), stage.screen.bytes, Self.frameBytes), 0, "\(label): Tag 10 stream")
                try b.decodeOnGPU(o)
                XCTAssertEqual(memcmp(b.readback.contents(), stage.screen.bytes, Self.frameBytes), 0, "\(label): Tag 4 stream")
                return (n, o)
            }
            _ = try both("first")
            for (label, typing) in [("scroll 28", 0), ("scroll 28 + 3 lines of text", 3), ("scroll 28 + 12 lines of text", 12)] {
                _ = a.takeTimes()
                _ = b.takeTimes()
                var bytes = (new: 0, old: 0), strips = (v2: 0, v1: 0, tiles: 0)
                for n in 0..<24 {
                    stage.y += n < 12 ? 28 : -28
                    stage.show()
                    for k in 0..<typing {
                        stage.type(x: (300 + 331 * k + 17 * n)..<(700 + 331 * k + 17 * n), y: (400 + 173 * k)..<(424 + 173 * k), seed: UInt32(n * 16 + k))
                    }
                    let frames = try both("\(label) \(n)")
                    bytes.new += frames.new.strips.reduce(0) { $0 + $1.count }
                    bytes.old += frames.old.strips.reduce(0) { $0 + $1.count }
                    let v2 = records(frames.new).filter { $0.tag == RetinaMotion.v2Tag }
                    strips.v2 += v2.count
                    strips.tiles += v2.reduce(0) { $0 + $1.dirtyTiles }
                    strips.v1 += records(frames.old).filter { $0.tag == RetinaMotion.tag }.count
                }
                let ta = a.takeTimes(), tb = b.takeTimes()
                print(String(format: "motion-v2 cost, \(label): Tag 10 stream %.2f ms CPU + %.2f ms GPU (%.1f Tag 10 strips, %.1f residual tiles, %d KB a frame); Tag 4 stream %.2f ms CPU + %.2f ms GPU (%.1f Tag 4 strips, %d KB a frame)",
                             ta.cpu, ta.gpu, Double(strips.v2) / 24, Double(strips.tiles) / 24, bytes.new / 24 / 1024,
                             tb.cpu, tb.gpu, Double(strips.v1) / 24, bytes.old / 24 / 1024))
            }

            // Whole frames of Tag 11 against whole frames of REUSE, from records made here.
            let page = Self.page(rows: F.height, seed: 18, depth8: depth8)
            defer { page.deallocate() }
            let rig = try Rig(cacheSlots: 64, depth8: depth8)
            let expected = UnsafeMutablePointer<UInt32>.allocate(capacity: F.width * F.height)
            defer { expected.deallocate() }
            memcpy(expected, page, Self.frameBytes)
            let raw = (0..<F.count).map { Data(bytes: page + $0 * F.width * F.rows, count: F.stripBytes) }
            try rig.check(try RetinaFrame(number: 0, mask: F.fullMask, strips: raw), expected: expected, "raw frame")
            var still = Data(count: 24)
            still[0] = RetinaMotion.v2Tag
            let stash = (0..<F.count).map { Data([RetinaStripCache.stashTag, 0, UInt8($0)]) + still }
            try rig.check(try RetinaFrame(number: 1, mask: F.fullMask, strips: stash), expected: expected, "stash frame")
            var number: UInt64 = 2, phaseTimes = (cpu: [Double](), gpu: [Double]()), reuseTimes = (cpu: [Double](), gpu: [Double]())
            for round in 0..<12 {
                _ = rig.takeTimes()
                var strips = [Data]()
                for i in 0..<F.count {
                    let rA = 1 + (round * 7 + i * 5) % 63, slotA = (i + round) % F.count, slotB = (i + round + 1) % F.count
                    strips.append(RetinaStripCache.packPhaseReuse(rA: rA, slotA: slotA, slotB: slotB))
                    memcpy(expected + i * F.rows * F.width, page + (slotA * F.rows + F.rows - rA) * F.width, rA * F.pitch)
                    memcpy(expected + (i * F.rows + rA) * F.width, page + slotB * F.rows * F.width, (F.rows - rA) * F.pitch)
                }
                try rig.check(try RetinaFrame(number: number, mask: F.fullMask, strips: strips), expected: expected, "Tag 11 frame \(round)")
                var t = rig.takeTimes()
                phaseTimes.cpu.append(t.cpu)
                phaseTimes.gpu.append(t.gpu)
                strips = (0..<F.count).map { Data([RetinaStripCache.reuseTag, 0, UInt8(($0 + round + 3) % F.count)]) }
                for i in 0..<F.count { memcpy(expected + i * F.rows * F.width, page + ((i + round + 3) % F.count) * F.rows * F.width, F.stripBytes) }
                try rig.check(try RetinaFrame(number: number + 1, mask: F.fullMask, strips: strips), expected: expected, "REUSE frame \(round)")
                t = rig.takeTimes()
                reuseTimes.cpu.append(t.cpu)
                reuseTimes.gpu.append(t.gpu)
                number += 2
            }
            print(String(format: "motion-v2 cost, 45 strips: Tag 11 frame %.3f ms CPU + %.2f ms GPU; REUSE frame %.3f ms CPU + %.2f ms GPU",
                         Rig.median(phaseTimes.cpu), Rig.median(phaseTimes.gpu), Rig.median(reuseTimes.cpu), Rig.median(reuseTimes.gpu)))
        }
    }
#endif
