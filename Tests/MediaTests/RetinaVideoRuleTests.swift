#if os(macOS)
    import CoreVideo
    import Foundation
    @testable import Media
    import Metal
    import XCTest

    /// A video in a small window, and the picture at rest.
    /// For its first half second a strip of such a video is judged as any single frame is: an outline or two in it
    /// make it text, and it goes out lossless. Having changed like a video frame after frame, it is judged by how
    /// dense those edges are and goes out as chroma (4:2:0, luma at full resolution). Text that changes just as
    /// often stays lossless. When the picture stops, the settling scan sends what is still chroma once more, exact;
    /// when only the video stops, the first frame a quarter of a second later does.
    final class RetinaVideoRuleTests: XCTestCase {
        private typealias F = RetinaFrame
        /// Twelve tiles wide, on tile and strip boundaries: three strips of video, one of a flat colour, one of text.
        private static let videoStrips = 10...12, flatStrip = 20, textStrip = 25
        private static let left = 4 * 128, right = 16 * 128
        private static let grey: UInt32 = 0xFF1E_2832

        private func noise(_ x: Int, _ y: Int, _ f: Int) -> Int {
            var h = UInt32(truncatingIfNeeded: x &* 73_856_093 ^ y &* 19_349_663 ^ f &* 83_492_791)
            h ^= h >> 13
            h = h &* 0x5bd1_e995
            h ^= h >> 15
            return Int(h % 6)
        }
        private func rgb(_ r: Int, _ g: Int, _ b: Int) -> UInt32 { 0xFF00_0000 | UInt32(r) << 16 | UInt32(g) << 8 | UInt32(b) }

        /// Frame `f` of the screen. `video`: the video strips change too.
        private func draw(_ f: Int, into pb: CVPixelBuffer, everything: Bool = false, video: Bool = true) {
            CVPixelBufferLockBaseAddress(pb, [])
            defer { CVPixelBufferUnlockBaseAddress(pb, []) }
            let base = CVPixelBufferGetBaseAddress(pb)!, pitch = CVPixelBufferGetBytesPerRow(pb)
            func row(_ y: Int) -> UnsafeMutablePointer<UInt32> { (base + y * pitch).assumingMemoryBound(to: UInt32.self) }
            if everything {
                for y in 0..<F.height {
                    let p = row(y)
                    for x in 0..<F.width { p[x] = Self.grey }
                }
            }
            // The video: a soft gradient that drifts, grain on every pixel, and in each strip one bright bar four
            // pixels wide after two equal ones: 32 to 64 crisp edges in a strip (text by the rule for one frame),
            // five a tile (a video by density).
            if video {
                for s in Self.videoStrips {
                    let bar = Self.left + 300 + (s % 3) * 200, v = 60 + (f * 7) % 20
                    for y in (s * F.rows)..<((s + 1) * F.rows) {
                        let p = row(y)
                        for x in Self.left..<Self.right {
                            let t = ((x + 2 * y) / 8 + f * 3) % 200, g = 70 + (t < 100 ? t : 199 - t)
                            p[x] = rgb(g + noise(x, y, f), g + 20 + noise(x + 7, y, f), g + 40 + noise(x, y + 7, f))
                        }
                        p[bar - 2] = rgb(v, v, v)
                        p[bar - 1] = rgb(v, v, v)
                        for x in bar..<(bar + 4) { p[x] = rgb(v + 40, v + 40, v + 40) }
                    }
                }
            }
            // A flat colour that changes with every frame (a progress bar, a highlight).
            let flat = rgb(40 + (f * 5) % 60, 90 + (f * 3) % 50, 140 + f % 40)
            for y in (Self.flatStrip * F.rows)..<((Self.flatStrip + 1) * F.rows) {
                let p = row(y)
                for x in Self.left..<Self.right { p[x] = flat }
            }
            // Strokes three pixels wide whose two colours change with every frame: text, however often it changes.
            let dark = 20 + (f % 5) * 3, bright = 200 - (f % 7) * 4
            for y in (Self.textStrip * F.rows)..<((Self.textStrip + 1) * F.rows) {
                let p = row(y)
                for x in Self.left..<Self.right { p[x] = (x / 3) % 2 == 0 ? rgb(dark, dark, dark) : rgb(bright, bright, bright) }
            }
        }

        /// The largest difference between two pictures in the strips of `strips`: in one channel, and in luma.
        private func difference(_ a: CVPixelBuffer, _ b: CVPixelBuffer, strips: UInt64) -> (channel: Int, luma: Int) {
            CVPixelBufferLockBaseAddress(a, .readOnly)
            CVPixelBufferLockBaseAddress(b, .readOnly)
            defer {
                CVPixelBufferUnlockBaseAddress(a, .readOnly)
                CVPixelBufferUnlockBaseAddress(b, .readOnly)
            }
            let pa = CVPixelBufferGetBaseAddress(a)!, pb = CVPixelBufferGetBaseAddress(b)!
            let ra = CVPixelBufferGetBytesPerRow(a), rb = CVPixelBufferGetBytesPerRow(b)
            func luma(_ p: UInt32) -> Int { (Int((p >> 16) & 0xFF) + 2 * Int((p >> 8) & 0xFF) + Int(p & 0xFF) + 2) >> 2 }
            var channel = 0, light = 0
            for s in 0..<F.count where strips & (1 << UInt64(s)) != 0 {
                for y in (s * F.rows)..<((s + 1) * F.rows) where memcmp(pa + y * ra, pb + y * rb, F.pitch) != 0 {
                    let x0 = (pa + y * ra).assumingMemoryBound(to: UInt32.self), x1 = (pb + y * rb).assumingMemoryBound(to: UInt32.self)
                    for x in 0..<F.width where x0[x] != x1[x] {
                        for shift: UInt32 in [0, 8, 16] {
                            channel = max(channel, abs(Int((x0[x] >> shift) & 0xFF) - Int((x1[x] >> shift) & 0xFF)))
                        }
                        light = max(light, abs(luma(x0[x]) - luma(x1[x])))
                    }
                }
            }
            return (channel, light)
        }

        private func check(gpuMode: String) throws {
            setenv("RETINA_GPU_MODE", gpuMode, 1)
            let encoder = RetinaEncoder(motionCopies: true, photo: true, depth8: true, chroma: true, predict420: true,
                                        chromaTiles: true, qualityMode: .smart420LowBandwidth)
            unsetenv("RETINA_GPU_MODE")
            let decoder = RetinaDecoder(depth8: true)
            let screen = try F.buffer(depth8: true)
            var video: UInt64 = 0
            for s in Self.videoStrips { video |= 1 << UInt64(s) }
            let others: UInt64 = 1 << UInt64(Self.flatStrip) | 1 << UInt64(Self.textStrip)
            let all = F.fullMask
            var frames = 0, time = 0.0
            /// Encodes the next frame and returns what the display shows after it. `restored`: the frame also
            /// carries the video strips, which did not change.
            func play(video playing: Bool = true, restored: Bool = false, line: UInt = #line) throws -> CVPixelBuffer {
                frames += 1
                time += 1.0 / 60
                draw(frames, into: screen, video: playing)
                let hint = playing ? video | others : others
                let frame = try XCTUnwrap(encoder.encode(screen, time: time, dirtyHint: hint), gpuMode, line: line)
                XCTAssertEqual(frame.mask, restored ? hint | video : hint, "\(gpuMode) frame \(frames)", line: line)
                let shown = try decoder.decode(frame)
                // Text, the flat colour and everything that did not change: exact in every frame.
                XCTAssertEqual(difference(shown, screen, strips: all & ~video).channel, 0, "\(gpuMode) frame \(frames)", line: line)
                return shown
            }

            draw(0, into: screen, everything: true)
            let first = try decoder.decode(try XCTUnwrap(encoder.encode(screen, time: 0)))
            XCTAssertEqual(difference(first, screen, strips: all).channel, 0, gpuMode)

            // Half a second: the bars make every video strip text, and it goes out lossless.
            for _ in 0..<RetinaEncoder.videoFrames {
                let shown = try play()
                XCTAssertEqual(encoder.lastChromaStrips, 0, "\(gpuMode) frame \(frames)")
                XCTAssertEqual(difference(shown, screen, strips: video).channel, 0, "\(gpuMode) frame \(frames)")
            }
            // From then on it is a video: chroma, with the luma of every pixel within a rounding step.
            for _ in 0..<6 {
                let shown = try play()
                XCTAssertEqual(encoder.lastChromaStrips, Self.videoStrips.count, "\(gpuMode) frame \(frames)")
                let off = difference(shown, screen, strips: video)
                XCTAssertGreaterThan(off.channel, 0, "\(gpuMode) frame \(frames)")
                XCTAssertLessThanOrEqual(off.luma, 2, "\(gpuMode) frame \(frames)")
            }
            XCTAssertEqual(encoder.restRefreshes, 0, gpuMode)

            // It stops. A quarter of a second later the settling scan offers the capture again: the three strips
            // go out once more, and the display holds the capture itself.
            time += 0.25
            let rest = try XCTUnwrap(encoder.encode(screen, time: time, dirtyHint: all, atRest: true), gpuMode)
            XCTAssertEqual(rest.mask, video, gpuMode)
            XCTAssertEqual(encoder.lastChromaStrips, 0, gpuMode)
            XCTAssertEqual(encoder.restRefreshes, 1, gpuMode)
            XCTAssertEqual(difference(try decoder.decode(rest), screen, strips: all).channel, 0, gpuMode)
            // Nothing is left to send at rest.
            time += 0.25
            XCTAssertNil(try encoder.encode(screen, time: time, dirtyHint: all, atRest: true), gpuMode)
            XCTAssertEqual(encoder.restRefreshes, 1, gpuMode)

            // It plays again: a new half second of lossless strips, then chroma. Text beside it changes meanwhile.
            for _ in 0..<RetinaEncoder.videoFrames {
                let shown = try play()
                XCTAssertEqual(encoder.lastChromaStrips, 0, "\(gpuMode) frame \(frames)")
                XCTAssertEqual(difference(shown, screen, strips: video).channel, 0, "\(gpuMode) frame \(frames)")
            }
            _ = try play()
            XCTAssertEqual(encoder.lastChromaStrips, Self.videoStrips.count, gpuMode)
            // The video pauses while the text goes on changing, so no settling scan comes. For a quarter of a second
            // the paused frame stays chroma beside strips that are exact.
            for _ in 0..<13 {
                let shown = try play(video: false)
                XCTAssertEqual(encoder.lastChromaStrips, 0, "\(gpuMode) frame \(frames)")
                XCTAssertGreaterThan(difference(shown, screen, strips: video).channel, 0, "\(gpuMode) frame \(frames)")
            }
            XCTAssertEqual(encoder.restRefreshes, 1, gpuMode)
            time += 0.1
            // `retina.sharpenAtRest NO` leaves it so.
            UserDefaults.standard.set(false, forKey: "retina.sharpenAtRest")
            defer { UserDefaults.standard.removeObject(forKey: "retina.sharpenAtRest") }
            XCTAssertGreaterThan(difference(try play(video: false), screen, strips: video).channel, 0, gpuMode)
            XCTAssertNil(try encoder.encode(screen, time: time + 0.001, dirtyHint: all, atRest: true), gpuMode)
            XCTAssertEqual(encoder.restRefreshes, 1, gpuMode)
            UserDefaults.standard.removeObject(forKey: "retina.sharpenAtRest")
            // Without it, the next frame of the text brings the three video strips along, exact.
            let restored = try play(video: false, restored: true)
            XCTAssertEqual(encoder.lastChromaStrips, 0, gpuMode)
            XCTAssertEqual(encoder.restRefreshes, 2, gpuMode)
            XCTAssertEqual(difference(restored, screen, strips: all).channel, 0, gpuMode)
            XCTAssertEqual(difference(try play(video: false), screen, strips: all).channel, 0, gpuMode)
            time += 0.25
            XCTAssertNil(try encoder.encode(screen, time: time, dirtyHint: all, atRest: true), gpuMode)
            XCTAssertEqual(encoder.restRefreshes, 2, gpuMode)

            // `retina.videoRule NO`: the rule of 0.7.25, a video strip with an outline stays lossless however long.
            UserDefaults.standard.set(false, forKey: "retina.videoRule")
            defer { UserDefaults.standard.removeObject(forKey: "retina.videoRule") }
            for _ in 0..<(RetinaEncoder.videoFrames + 4) {
                let shown = try play()
                XCTAssertEqual(encoder.lastChromaStrips, 0, "\(gpuMode) frame \(frames)")
                XCTAssertEqual(difference(shown, screen, strips: video).channel, 0, "\(gpuMode) frame \(frames)")
            }
            UserDefaults.standard.removeObject(forKey: "retina.videoRule")
        }

        func testAVideoInAWindowTurnsToChromaAfterHalfASecondAndIsExactAtRest() throws {
            guard MTLCreateSystemDefaultDevice()?.hasUnifiedMemory == true else {
                throw XCTSkip("The video rule lives in the GPU encoder")
            }
            try check(gpuMode: "always")
            try check(gpuMode: "efficient")
        }

        /// The CPU encoder: a picture that went out as chroma on every strip is exact after the settling scan.
        func testTheSettlingScanRestoresAChromaPictureOnTheCPU() throws {
            setenv("RETINA_GPU_MODE", "off", 1)
            let encoder = RetinaEncoder(motionCopies: true, photo: true, depth8: true, chroma: true, predict420: true,
                                        chromaTiles: true, qualityMode: .smart420LowBandwidth)
            unsetenv("RETINA_GPU_MODE")
            let decoder = RetinaDecoder(depth8: true)
            let screen = try F.buffer(depth8: true)
            func paint(_ f: Int, rows: Range<Int> = 0..<F.height) {
                CVPixelBufferLockBaseAddress(screen, [])
                defer { CVPixelBufferUnlockBaseAddress(screen, []) }
                let base = CVPixelBufferGetBaseAddress(screen)!, pitch = CVPixelBufferGetBytesPerRow(screen)
                for y in rows {
                    let p = (base + y * pitch).assumingMemoryBound(to: UInt32.self)
                    for x in 0..<F.width {
                        let t = ((x + 2 * y) / 8 + f * 3) % 200, g = 70 + (t < 100 ? t : 199 - t)
                        p[x] = rgb(g + noise(x, y, f), g + 20 + noise(x + 7, y, f), g + 40 + noise(x, y + 7, f))
                    }
                }
            }
            var shown: CVPixelBuffer?
            for f in 0..<3 {
                paint(f)
                shown = try decoder.decode(try XCTUnwrap(encoder.encode(screen, time: Double(f) / 60)))
                XCTAssertEqual(encoder.lastChromaStrips, F.count, "frame \(f)")
            }
            XCTAssertGreaterThan(difference(try XCTUnwrap(shown), screen, strips: F.fullMask).channel, 0)
            let rest = try XCTUnwrap(encoder.encode(screen, time: 0.3, atRest: true))
            XCTAssertEqual(rest.mask, F.fullMask)
            XCTAssertEqual(encoder.lastChromaStrips, 0)
            XCTAssertEqual(difference(try decoder.decode(rest), screen, strips: F.fullMask).channel, 0)
            XCTAssertNil(try encoder.encode(screen, time: 0.6, atRest: true))
            // And it is a video again with the next frame.
            paint(3)
            let next = try decoder.decode(try XCTUnwrap(encoder.encode(screen, time: 0.62)))
            XCTAssertEqual(encoder.lastChromaStrips, F.count)
            XCTAssertLessThanOrEqual(difference(next, screen, strips: F.fullMask).luma, 2)
            // No settling scan this time. A frame that changes one strip within the quarter second leaves the rest
            // as it is; one that comes later brings the whole picture along, exact.
            paint(4, rows: (5 * F.rows)..<(6 * F.rows))
            let soon = try XCTUnwrap(encoder.encode(screen, time: 0.7, dirtyHint: 1 << 5))
            XCTAssertEqual(soon.mask, 1 << 5)
            XCTAssertGreaterThan(difference(try decoder.decode(soon), screen, strips: F.fullMask).channel, 0)
            XCTAssertEqual(encoder.restRefreshes, 1)
            paint(5, rows: (5 * F.rows)..<(6 * F.rows))
            let later = try XCTUnwrap(encoder.encode(screen, time: 0.9, dirtyHint: 1 << 5))
            // It takes `restBatch` strips at rest along: the first four.
            let batch: UInt64 = 0b1111
            XCTAssertEqual(RetinaEncoder.restBatch, 4)
            XCTAssertEqual(later.mask, batch | 1 << 5)
            XCTAssertEqual(encoder.restRefreshes, 2)
            let shownLater = try decoder.decode(later)
            XCTAssertEqual(difference(shownLater, screen, strips: batch).channel, 0)
            XCTAssertGreaterThan(difference(shownLater, screen, strips: F.fullMask & ~batch).channel, 0)
            // Strip 5 changed 0.2 s before: it is still a video.
            XCTAssertLessThanOrEqual(difference(shownLater, screen, strips: 1 << 5).luma, 2)
            // The next frame takes four more, and the settling scan all that are left.
            paint(6, rows: (5 * F.rows)..<(6 * F.rows))
            let more = try XCTUnwrap(encoder.encode(screen, time: 0.92, dirtyHint: 1 << 5))
            XCTAssertEqual(more.mask, 0b1_1111_0000)
            XCTAssertEqual(encoder.restRefreshes, 3)
            _ = try decoder.decode(more)
            let last = try XCTUnwrap(encoder.encode(screen, time: 1.2, atRest: true))
            XCTAssertEqual(last.mask, F.fullMask & ~0b1_1101_1111)
            XCTAssertEqual(difference(try decoder.decode(last), screen, strips: F.fullMask).channel, 0)
            XCTAssertEqual(encoder.restRefreshes, 4)
            XCTAssertNil(try encoder.encode(screen, time: 1.5, atRest: true))
        }
    }
#endif
