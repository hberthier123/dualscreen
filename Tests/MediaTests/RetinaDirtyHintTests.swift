#if os(macOS)
    import CoreVideo
    import Foundation
    @testable import Media
    import Metal
    import XCTest

    /// The dirty-rectangle hint and the full scan that checks it: a change outside the rectangles is always sent by
    /// the frame that finds it; one of up to four steps is macOS dithering a glass material again and leaves the
    /// hints on, a larger one is a miss and turns them off for a while.
    final class RetinaDirtyHintTests: XCTestCase {
        private typealias F = RetinaFrame

        private func fill(_ pb: CVPixelBuffer, _ body: (UnsafeMutablePointer<UInt32>) -> Void) {
            CVPixelBufferLockBaseAddress(pb, [])
            defer { CVPixelBufferUnlockBaseAddress(pb, []) }
            let base = CVPixelBufferGetBaseAddress(pb)!
            let pitch = CVPixelBufferGetBytesPerRow(pb)
            if pitch == F.pitch {
                body(base.assumingMemoryBound(to: UInt32.self))
            } else {
                var tmp = [UInt32](repeating: 0, count: F.width * F.height)
                for y in 0..<F.height {
                    tmp.withUnsafeMutableBytes { memcpy($0.baseAddress! + y * F.pitch, base + y * pitch, F.pitch) }
                }
                tmp.withUnsafeMutableBufferPointer { body($0.baseAddress!) }
                tmp.withUnsafeBytes { src in
                    for y in 0..<F.height { memcpy(base + y * pitch, src.baseAddress! + y * F.pitch, F.pitch) }
                }
            }
        }
        private func same(_ a: CVPixelBuffer, _ b: CVPixelBuffer) -> Bool {
            CVPixelBufferLockBaseAddress(a, .readOnly)
            CVPixelBufferLockBaseAddress(b, .readOnly)
            defer {
                CVPixelBufferUnlockBaseAddress(a, .readOnly)
                CVPixelBufferUnlockBaseAddress(b, .readOnly)
            }
            let pa = CVPixelBufferGetBaseAddress(a)!, pb = CVPixelBufferGetBaseAddress(b)!
            let ra = CVPixelBufferGetBytesPerRow(a), rb = CVPixelBufferGetBytesPerRow(b)
            return (0..<F.height).allSatisfy { memcmp(pa + $0 * ra, pb + $0 * rb, F.pitch) == 0 }
        }

        private func checkHints(gpuMode: String, depth8: Bool) throws {
            let label = "\(gpuMode) \(depth8 ? "8-bit" : "10-bit")"
            setenv("RETINA_GPU_MODE", gpuMode, 1)
            let encoder = RetinaEncoder(motionCopies: true, photo: true, depth8: depth8, chroma: true, predict420: true,
                                        chromaTiles: true, qualityMode: .smart420LowBandwidth)
            unsetenv("RETINA_GPU_MODE")
            let decoder = RetinaDecoder(depth8: depth8)
            let screen = try F.buffer(depth8: depth8)
            // One step of blue is the lowest bit of the word in both formats; green starts 8 or 10 bits up.
            let green: UInt32 = depth8 ? 1 << 8 : 1 << 10
            let grey: UInt32 = depth8 ? 0xFF1E_2832 : 0xC000_0000 | (120 << 20) | (160 << 10) | 200
            let orange: UInt32 = depth8 ? 0xFFF0_501E : 0xC000_0000 | (960 << 20) | (320 << 10) | 120
            func at(_ strip: Int, _ row: Int, _ x: Int) -> Int { (strip * F.rows + row) * F.width + x }
            func send(_ time: Double, hint: UInt64 = F.fullMask, line: UInt = #line) throws -> RetinaFrame {
                let frame = try XCTUnwrap(encoder.encode(screen, time: time, dirtyHint: hint), label, line: line)
                XCTAssertTrue(same(try decoder.decode(frame), screen), "\(label): the display's picture", line: line)
                return frame
            }

            fill(screen) { p in for i in 0..<(F.width * F.height) { p[i] = grey } }
            _ = try send(0)

            // A change inside its rectangle.
            fill(screen) { p in for row in 0..<F.rows { for x in 0..<256 { p[at(10, row, x)] = orange } } }
            XCTAssertEqual(try send(0.016, hint: 1 << 10).mask, 1 << 10, label)
            XCTAssertEqual(encoder.dirtyHintNoise, 0, label)
            XCTAssertEqual(encoder.dirtyHintMisses, 0, label)

            // Dither: some pixels of strips 30 and 31 move by one step, one by four (`hintNoiseSteps`), and no
            // rectangle says so. The frame's rectangle is strip 12's, which also changes.
            fill(screen) { p in
                for k in 0..<400 { p[at(30, (k * 7) % F.rows, 552 + (k * 13) % 260)] = grey &+ 1 }
                p[at(31, 5, 700)] = grey &- 1
                p[at(31, 40, 2000)] = grey &+ UInt32(RetinaEncoder.hintNoiseSteps(depth8: depth8)) &* green
                for x in 0..<64 { p[at(12, 9, x)] = orange }
            }
            XCTAssertEqual(try send(0.032, hint: 1 << 12).mask, 1 << 12 | 1 << 30 | 1 << 31, label)
            XCTAssertEqual(encoder.dirtyHintNoise, 1, label)
            XCTAssertEqual(encoder.lastDirtyHintNoise, 1 << 30 | 1 << 31, label)
            XCTAssertEqual(encoder.dirtyHintMisses, 0, label)

            // The hints are still on: with the first five hinted frames and the first second behind it, a frame
            // scans the strips of its rectangles only. What changed outside them waits for the next full scan.
            for k in 0..<3 {
                fill(screen) { p in p[at(12, 20, 100 + k)] = orange }
                XCTAssertEqual(try send(0.048 + Double(k) * 0.016, hint: 1 << 12).mask, 1 << 12, label)
            }
            XCTAssertTrue(encoder.lastHintWasSmall, label)
            let hidden = try F.buffer(depth8: depth8)
            fill(hidden) { p in
                fill(screen) { s in
                    memcpy(p, s, F.pitch * F.height)
                    s[at(40, 3, 3000)] = grey &+ UInt32(RetinaEncoder.hintNoiseSteps(depth8: depth8) + 1) &* green
                    s[at(12, 21, 100)] = orange
                }
            }
            let narrow = try XCTUnwrap(encoder.encode(screen, time: 0.100, dirtyHint: 1 << 12), label)
            XCTAssertEqual(narrow.mask, 1 << 12, label)
            fill(hidden) { p in p[at(12, 21, 100)] = orange }
            XCTAssertTrue(same(try decoder.decode(narrow), hidden), "\(label): strip 40 is not on the display yet")

            // A full scan is due a second after the last one. It finds strip 40: one step more is a miss.
            fill(screen) { p in p[at(12, 22, 100)] = orange }
            XCTAssertEqual(try send(1.2, hint: 1 << 12).mask, 1 << 12 | 1 << 40, label)
            XCTAssertEqual(encoder.dirtyHintMisses, 1, label)
            XCTAssertEqual(encoder.lastDirtyHintMiss?.missed, 1 << 40, label)
            XCTAssertEqual(encoder.dirtyHintNoise, 1, label)

            // After a miss every frame is scanned in full for five seconds, whatever its rectangles say.
            fill(screen) { p in p[at(3, 3, 3)] = grey &+ 3 }
            XCTAssertEqual(try send(1.216, hint: 1 << 12).mask, 1 << 3, label)
            XCTAssertFalse(encoder.lastHintWasSmall, label)
            XCTAssertEqual(encoder.dirtyHintMisses, 1, label)

            // Then the hints are used again.
            fill(screen) { p in p[at(12, 23, 100)] = orange }
            XCTAssertEqual(try send(6.3, hint: 1 << 12).mask, 1 << 12, label)
            XCTAssertTrue(encoder.lastHintWasSmall, label)
        }

        func testDitherOutsideTheRectanglesLeavesTheHintsOnAndAMissTurnsThemOff() throws {
            try checkHints(gpuMode: "off", depth8: true)
            try checkHints(gpuMode: "off", depth8: false)
        }

        func testGPUHintsAtBothDepths() throws {
            guard MTLCreateSystemDefaultDevice()?.hasUnifiedMemory == true else { throw XCTSkip("GPU encoder needs unified memory") }
            try checkHints(gpuMode: "always", depth8: true)
            try checkHints(gpuMode: "always", depth8: false)
            try checkHints(gpuMode: "efficient", depth8: true)
        }
    }
#endif
