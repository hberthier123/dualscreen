#if os(macOS)
    import CoreText
    import CoreVideo
    import Foundation
    import IOSurface
    @testable import Media
    import Metal
    import XCTest

    final class RetinaGPUEncoderAndChromaTests: XCTestCase {
        private typealias F = RetinaFrame

        private func readGPUFrame(_ frame: RetinaGPUFrame, into out: UnsafeMutableRawPointer, device: MTLDevice,
                                  queue: MTLCommandQueue) throws {
            let staging = try XCTUnwrap(device.makeBuffer(length: F.pitch * F.height, options: .storageModeShared))
            let cb = try XCTUnwrap(queue.makeCommandBuffer())
            let blit = try XCTUnwrap(cb.makeBlitCommandEncoder())
            blit.copy(from: frame.buffer, sourceOffset: 0, to: staging, destinationOffset: 0, size: F.pitch * F.height)
            blit.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)
            memcpy(out, staging.contents(), F.pitch * F.height)
        }

        private func renderedPixels(_ frame: RetinaGPUFrame, with presenter: RetinaGPUPresenter,
                                    on queue: MTLCommandQueue) throws -> MTLBuffer {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: frame.depth8 ? .bgra8Unorm : .bgr10a2Unorm, width: F.width, height: F.height, mipmapped: false)
            descriptor.storageMode = .private
            descriptor.usage = .renderTarget
            let target = try XCTUnwrap(queue.device.makeTexture(descriptor: descriptor))
            let readback = try XCTUnwrap(queue.device.makeBuffer(length: F.pitch * F.height, options: .storageModeShared))
            let command = try XCTUnwrap(queue.makeCommandBuffer())
            XCTAssertTrue(presenter.encode(frame, to: target, in: command))
            let copy = try XCTUnwrap(command.makeBlitCommandEncoder())
            copy.copy(from: target, sourceSlice: 0, sourceLevel: 0, sourceOrigin: .init(x: 0, y: 0, z: 0),
                      sourceSize: .init(width: F.width, height: F.height, depth: 1), to: readback, destinationOffset: 0,
                      destinationBytesPerRow: F.pitch, destinationBytesPerImage: readback.length)
            copy.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)
            return readback
        }

        private func copyPixelBuffer(_ pb: CVPixelBuffer, into out: UnsafeMutableRawPointer) {
            CVPixelBufferLockBaseAddress(pb, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
            let base = CVPixelBufferGetBaseAddress(pb)!
            let pitch = CVPixelBufferGetBytesPerRow(pb)
            for y in 0..<F.height {
                memcpy(out + y * F.pitch, base + y * pitch, F.pitch)
            }
        }

        private func fillPixelBuffer(_ pb: CVPixelBuffer, _ body: (UnsafeMutablePointer<UInt32>) -> Void) {
            CVPixelBufferLockBaseAddress(pb, [])
            defer { CVPixelBufferUnlockBaseAddress(pb, []) }
            let base = CVPixelBufferGetBaseAddress(pb)!
            let pitch = CVPixelBufferGetBytesPerRow(pb)
            if pitch == F.pitch {
                body(base.assumingMemoryBound(to: UInt32.self))
            } else {
                var tmp = [UInt32](repeating: 0, count: F.width * F.height)
                tmp.withUnsafeMutableBufferPointer { body($0.baseAddress!) }
                tmp.withUnsafeBytes { src in
                    for y in 0..<F.height { memcpy(base + y * pitch, src.baseAddress! + y * F.pitch, F.pitch) }
                }
            }
        }

        private func packRGB(_ r8: Int, _ g8: Int, _ b8: Int, depth8: Bool) -> UInt32 {
            let r = UInt32(max(0, min(255, r8)))
            let g = UInt32(max(0, min(255, g8)))
            let b = UInt32(max(0, min(255, b8)))
            if depth8 { return 0xFF00_0000 | (r << 16) | (g << 8) | b }
            return 0xC000_0000 | (((r << 2) | (r >> 6)) << 20) | (((g << 2) | (g >> 6)) << 10) | ((b << 2) | (b >> 6))
        }

        func testQueuedWireFramesKeepTheirGPURecords() throws {
            guard MTLCreateSystemDefaultDevice()?.hasUnifiedMemory == true else {
                throw XCTSkip("Requires a unified-memory Metal encoder")
            }
            var queued = [(segments: DispatchData, expected: Data)]()
            do {
                let encoder = RetinaEncoder(chroma: true, qualityMode: .chroma422)
                let pixel = try F.buffer()
                fillPixelBuffer(pixel) { $0.initialize(repeating: 0xc000_0000, count: F.width * F.height) }
                // Retain several sends and release them out of order while the encoder reuses its pool.
                for step in 0..<6 {
                    fillPixelBuffer(pixel) { words in
                        for i in 0..<(F.width * F.rows) {
                            let sample = UInt32((i / 7 + step * 41) % 256)
                            words[i] = 0xc000_0000 | sample << 22 | sample << 12 | sample << 2
                        }
                        for strip in 1..<F.count {
                            memcpy(words + strip * F.width * F.rows, words, F.stripBytes)
                        }
                    }
                    let frame = try XCTUnwrap(encoder.encode(pixel))
                    XCTAssertTrue(encoder.lastEncodedOnGPU)
                    XCTAssertGreaterThan(frame.strips[0].count, 4096)
                    var expected = Data("DR20".utf8)
                    withUnsafeBytes(of: frame.number.bigEndian) { expected.append(contentsOf: $0) }
                    withUnsafeBytes(of: frame.mask.bigEndian) { expected.append(contentsOf: $0) }
                    for strip in frame.strips {
                        withUnsafeBytes(of: UInt32(strip.count).bigEndian) { expected.append(contentsOf: $0) }
                        expected.append(strip)
                    }
                    queued.append((try XCTUnwrap(frame.packedWire), expected))
                    // Release one completed send while an older one still uses its surface.
                    if step == 2 { queued.remove(at: 1) }
                }
            }
            for frame in queued { XCTAssertEqual(Data(frame.segments), frame.expected) }
        }

        /// Verifies GPU Tag 8 (layouts 1, 2, 3), Tag 4 motion, and strip cache match source & GPU decoder bit-for-bit.
        func testGPUEncoderLosslessPhotoAndMotionBitExact() throws {
            let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
            let queue = try XCTUnwrap(device.makeCommandQueue())
            let cpuOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            let gpuOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            let srcOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            defer { cpuOut.deallocate(); gpuOut.deallocate(); srcOut.deallocate() }

            for (depth8, photoRank) in [(false, true), (false, false), (true, false)] {
                let pb = try F.buffer(depth8: depth8)
                let enc = RetinaEncoder(motionCopies: true, stripCacheSlots: 32, photo: true,
                                        photoRank: photoRank, depth8: depth8, chroma: false, qualityMode: .lossless444)
                let cpuDec = RetinaDecoder(stripCacheSlots: 32, depth8: depth8)
                let gpuDec = try XCTUnwrap(RetinaGPUDecoder(device: device, queue: queue, cacheSlots: 32, depth8: depth8))

                // Frame 0: smooth natural-like gradient + true 10-bit fine ramp in top strip (tests layout 3 & layout 2).
                fillPixelBuffer(pb) { p in
                    for y in 0..<F.height {
                        for x in 0..<F.width {
                            if !depth8 && !photoRank && y < 64 {
                                p[y * F.width + x] = 0xC000_0000 | UInt32(x & 1023) << 20 | UInt32((x + y) & 1023) << 10 | UInt32(y & 1023)
                            } else {
                                let r = (x * 255 / F.width + y / 12) & 255
                                let g = (y * 255 / F.height + (x / 20)) & 255
                                let b = ((x ^ y) / 16) & 255
                                p[y * F.width + x] = packRGB(r, g, b, depth8: depth8)
                            }
                        }
                    }
                }
                copyPixelBuffer(pb, into: srcOut)
                let f0 = try XCTUnwrap(enc.encode(pb, time: 0))
                XCTAssertTrue(enc.lastEncodedOnGPU)
                XCTAssertGreaterThan(enc.lastPhotoStrips, 0)
                let c0 = try cpuDec.decode(f0)
                let g0 = try gpuDec.decode(f0)
                copyPixelBuffer(c0, into: cpuOut)
                try readGPUFrame(g0, into: gpuOut, device: device, queue: queue)
                g0.releasePin()
                XCTAssertEqual(memcmp(srcOut, cpuOut, F.pitch * F.height), 0, "depth8=\(depth8) rank=\(photoRank) f0 CPU mismatch")
                XCTAssertEqual(memcmp(srcOut, gpuOut, F.pitch * F.height), 0, "depth8=\(depth8) rank=\(photoRank) f0 GPU mismatch")

                // Frame 1: unchanged -> nil.
                XCTAssertNil(try enc.encode(pb, time: 0.02))

                // Frame 2: scroll vertically by 24 px.
                fillPixelBuffer(pb) { p in
                    let shift = 24
                    memmove(p, p + shift * F.width, (F.height - shift) * F.pitch)
                    for y in (F.height - shift)..<F.height {
                        for x in 0..<F.width {
                            p[y * F.width + x] = packRGB((x / 7 + y) & 255, (y * 3) & 255, (x / 11) & 255, depth8: depth8)
                        }
                    }
                }
                copyPixelBuffer(pb, into: srcOut)
                let f2 = try XCTUnwrap(enc.encode(pb, time: 0.5))
                XCTAssertTrue(f2.strips.contains { s in
                    let tag = s.first == RetinaStripCache.stashTag && s.count > 3 ? s[3] : s.first
                    return tag == RetinaMotion.tag
                }, "Expected GPU motion records on vertical scroll")
                let c2 = try cpuDec.decode(f2)
                let g2 = try gpuDec.decode(f2)
                copyPixelBuffer(c2, into: cpuOut)
                try readGPUFrame(g2, into: gpuOut, device: device, queue: queue)
                g2.releasePin()
                XCTAssertEqual(memcmp(srcOut, cpuOut, F.pitch * F.height), 0, "depth8=\(depth8) rank=\(photoRank) scroll CPU mismatch")
                XCTAssertEqual(memcmp(srcOut, gpuOut, F.pitch * F.height), 0, "depth8=\(depth8) rank=\(photoRank) scroll GPU mismatch")
            }
        }

        /// Verifies Tag 9 (4:2:2 & 4:2:0) GPU decode == CPU decode == FastDecoder bit-for-bit, zero grayscale error,
        /// zero infinite retransmit on pause, zero drift across motion/edits, and instant lossless upgrade on live switch.
        func testChromaBitExactAcrossGPUAndCPUAndZeroDrift() throws {
            let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
            let queue = try XCTUnwrap(device.makeCommandQueue())
            let presenter = try XCTUnwrap(RetinaGPUPresenter(device: device))
            let cpuOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            let fastOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            let gpuOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            let srcOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            defer { cpuOut.deallocate(); fastOut.deallocate(); gpuOut.deallocate(); srcOut.deallocate() }

            for depth8 in [false, true] {
                for mode in [RetinaQualityMode.chroma422, RetinaQualityMode.chroma420] {
                    let pb = try F.buffer(depth8: depth8)
                    let enc = RetinaEncoder(motionCopies: true, photo: true, photoRank: !depth8,
                                            depth8: depth8, chroma: true, predict420: true, qualityMode: mode)
                    let cpuDec = RetinaDecoder(depth8: depth8)
                    let fastDec = RetinaFastDecoder(depth8: depth8)
                    let gpuDec = try XCTUnwrap(RetinaGPUDecoder(device: device, queue: queue, depth8: depth8))

                    // Frame 0: rich continuous-tone colors + exact grayscale stripe in strip 0.
                    fillPixelBuffer(pb) { p in
                        for y in 0..<F.height {
                            for x in 0..<F.width {
                                if y < 64 {
                                    let gray = (x * 3 + y * 5) & 255
                                    p[y * F.width + x] = packRGB(gray, gray, gray, depth8: depth8)
                                } else {
                                    let r = Int(128.0 + 120.0 * sin(Double(x) * 0.007 + Double(y) * 0.004))
                                    let g = Int(128.0 + 120.0 * cos(Double(x) * 0.005 - Double(y) * 0.009))
                                    let b = Int(128.0 + 120.0 * sin(Double(x + y) * 0.006))
                                    p[y * F.width + x] = packRGB(r, g, b, depth8: depth8)
                                }
                            }
                        }
                    }
                    copyPixelBuffer(pb, into: srcOut)
                    let f0 = try XCTUnwrap(enc.encode(pb, time: 0))
                    XCTAssertEqual(enc.lastChromaStrips, F.count, "Expected all 45 strips to use Tag 9 in \(mode)")

                    let c0 = try cpuDec.decode(f0)
                    let fa0 = try fastDec.decode(f0)
                    let g0 = try gpuDec.decode(f0)
                    copyPixelBuffer(c0, into: cpuOut)
                    copyPixelBuffer(fa0, into: fastOut)
                    try readGPUFrame(g0, into: gpuOut, device: device, queue: queue)
                    let rendered = try renderedPixels(g0, with: presenter, on: queue)
                    XCTAssertEqual(memcmp(cpuOut, rendered.contents(), F.pitch * F.height), 0,
                                   "The native 5K draw changed decoded pixels in \(mode), depth8=\(depth8)")
                    g0.releasePin()

                    XCTAssertEqual(memcmp(cpuOut, gpuOut, F.pitch * F.height), 0, "\(mode) depth8=\(depth8) GPU != CPU decode!")
                    XCTAssertEqual(memcmp(cpuOut, fastOut, F.pitch * F.height), 0, "\(mode) depth8=\(depth8) Fast != CPU decode!")
                    if mode.is420 && enc.lastEncodedOnGPU {
                        let legacy = RetinaEncoder(depth8: depth8, chroma: true, qualityMode: mode)
                        let oldFrame = try XCTUnwrap(legacy.encode(pb, time: 0))
                        XCTAssertTrue(f0.strips.contains { $0.count >= 2 && $0.first == RetinaChroma.tag && ($0[$0.startIndex + 1] & 4) != 0 })
                        XCTAssertTrue(oldFrame.strips.allSatisfy { $0.first != RetinaChroma.tag || ($0[$0.startIndex + 1] & 4) == 0 })
                        let oldPixels = try RetinaDecoder(depth8: depth8).decode(oldFrame)
                        copyPixelBuffer(oldPixels, into: fastOut)
                        XCTAssertEqual(memcmp(cpuOut, fastOut, F.pitch * F.height), 0, "Prediction changed 4:2:0 pixels at depth8=\(depth8)")
                    }
                    // Strip 0 was pure grayscale: YCoCg must reconstruct it with ZERO pixel error!
                    XCTAssertEqual(memcmp(srcOut, gpuOut, F.stripBytes), 0, "\(mode) depth8=\(depth8) grayscale error != 0!")

                    // Frame 1 (paused video — identical input): MUST return nil (no infinite retransmit!).
                    XCTAssertNil(try enc.encode(pb, time: 0.02), "\(mode) retransmitted a paused Tag 9 frame!")

                    // Frame 2: edit 1 single tile inside a Tag 9 strip -> tests zero temporal drift!
                    fillPixelBuffer(pb) { p in
                        for y in 128..<192 {
                            for x in 256..<384 {
                                p[y * F.width + x] = packRGB(240, 30, 180, depth8: depth8)
                            }
                        }
                    }
                    let f2 = try XCTUnwrap(enc.encode(pb, time: 0.04))
                    let c2 = try cpuDec.decode(f2)
                    let fa2 = try fastDec.decode(f2)
                    let g2 = try gpuDec.decode(f2)
                    copyPixelBuffer(c2, into: cpuOut)
                    copyPixelBuffer(fa2, into: fastOut)
                    try readGPUFrame(g2, into: gpuOut, device: device, queue: queue)
                    g2.releasePin()
                    XCTAssertEqual(memcmp(cpuOut, gpuOut, F.pitch * F.height), 0, "\(mode) edit frame GPU != CPU!")
                    XCTAssertEqual(memcmp(cpuOut, fastOut, F.pitch * F.height), 0, "\(mode) edit frame Fast != CPU!")

                    // Frame 3: live-switch mode to Lossless 4:4:4 on the EXACT same paused buffer -> must refresh all chroma strips!
                    enc.setQualityMode(.lossless444)
                    copyPixelBuffer(pb, into: srcOut)
                    let f3 = try XCTUnwrap(enc.encode(pb, time: 0.06), "Live switch to lossless444 must force refresh!")
                    XCTAssertEqual(enc.lastChromaStrips, 0)
                    let c3 = try cpuDec.decode(f3)
                    let g3 = try gpuDec.decode(f3)
                    copyPixelBuffer(c3, into: cpuOut)
                    try readGPUFrame(g3, into: gpuOut, device: device, queue: queue)
                    g3.releasePin()
                    XCTAssertEqual(memcmp(srcOut, cpuOut, F.pitch * F.height), 0, "After live upgrade to lossless, CPU != source!")
                    XCTAssertEqual(memcmp(srcOut, gpuOut, F.pitch * F.height), 0, "After live upgrade to lossless, GPU != source!")
                }
            }
        }

        func testLowBandwidth420KeepsLumaAndRestoresChromaOnAPausedFrame() throws {
            func matches(_ pixel: CVPixelBuffer, repeatedStrip: [UInt32]) -> Bool {
                guard CVPixelBufferLockBaseAddress(pixel, .readOnly) == kCVReturnSuccess else { return false }
                defer { CVPixelBufferUnlockBaseAddress(pixel, .readOnly) }
                let base = CVPixelBufferGetBaseAddress(pixel)!, pitch = CVPixelBufferGetBytesPerRow(pixel)
                return repeatedStrip.withUnsafeBytes { strip in
                    (0..<F.height).allSatisfy { y in
                        memcmp(base + y * pitch, strip.baseAddress! + (y % F.rows) * F.pitch, F.pitch) == 0
                    }
                }
            }

            for (depth8, restoreMode) in [(false, RetinaQualityMode.smart420), (true, .chroma420)] {
                var original = [UInt32](repeating: 0, count: F.width * F.rows)
                var expected = original
                // Independent Co and Cg changes on either side of the two-code threshold.
                let coSteps = [2, 1, 3, 6], cgSteps = [4, 2, 1, 5]
                for y in 0..<F.rows {
                    for x in 0..<F.width {
                        let luma = 64 + (x + 3 * y) % 96
                        let group = (x / 4) % 4, right = x % 4 >= 2
                        let co = 10 + (right ? coSteps[group] : 0), cg = 4 + (right ? cgSteps[group] : 0)
                        let mergedCo = coSteps[group] <= 2 ? 10 + (coSteps[group] + 1) / 2 : co
                        let mergedCg = cgSteps[group] <= 2 ? 4 + (cgSteps[group] + 1) / 2 : cg
                        let i = y * F.width + x
                        original[i] = packRGB(luma - cg + co, luma + cg, luma - cg - co, depth8: depth8)
                        expected[i] = packRGB(luma - mergedCg + mergedCo, luma + mergedCg, luma - mergedCg - mergedCo, depth8: depth8)
                    }
                }

                var cpuReconstruction = original, record = Data(count: F.stripBytes)
                let bytes = original.withUnsafeBytes { src in
                    cpuReconstruction.withUnsafeMutableBytes { recon in
                        record.withUnsafeMutableBytes { out in
                            RetinaChroma.encode(src.baseAddress!, is420: true, depth8: depth8, mergeChroma: true,
                                                reconstructed: recon.baseAddress!, output: out.baseAddress!, capacity: out.count)
                        }
                    }
                }
                XCTAssertNotNil(bytes)
                XCTAssertTrue(cpuReconstruction == expected)

                let pixel = try F.buffer(depth8: depth8)
                fillPixelBuffer(pixel) { dst in
                    original.withUnsafeBytes { strip in
                        for s in 0..<F.count {
                            memcpy(UnsafeMutableRawPointer(dst) + s * F.stripBytes, strip.baseAddress!, F.stripBytes)
                        }
                    }
                }
                let encoder = RetinaEncoder(depth8: depth8, chroma: true, predict420: true, qualityMode: .smart420LowBandwidth)
                let decoder = RetinaDecoder(depth8: depth8)
                let low = try XCTUnwrap(encoder.encode(pixel, time: 0))
                XCTAssertEqual(encoder.lastChromaStrips, F.count)
                XCTAssertTrue(matches(try decoder.decode(low), repeatedStrip: expected))
                // Within `restSeconds`: later, a frame would bring the picture back by itself (RetinaVideoRuleTests).
                XCTAssertNil(try encoder.encode(pixel, time: 0.1))

                encoder.setQualityMode(restoreMode)
                let restored = try XCTUnwrap(encoder.encode(pixel, time: 0.15))
                XCTAssertTrue(matches(try decoder.decode(restored), repeatedStrip: original))
                XCTAssertNil(try encoder.encode(pixel, time: 0.2))
            }
        }

        func testSmallTextOverVideoStaysExactAcrossStripBoundary() throws {
            let width = 120, height = 38
            var mask = [UInt8](repeating: 0, count: width * height)
            try mask.withUnsafeMutableBytes { raw in
                let context = try XCTUnwrap(CGContext(data: raw.baseAddress, width: width, height: height,
                                                      bitsPerComponent: 8, bytesPerRow: width,
                                                      space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue))
                let attributes: [CFString: Any] = [
                    kCTFontAttributeName: CTFontCreateWithName("HelveticaNeue" as CFString, 22, nil),
                    kCTForegroundColorAttributeName: CGColor(gray: 1, alpha: 1)
                ]
                let text = try XCTUnwrap(CFAttributedStringCreate(nil, "0:42 pm" as CFString, attributes as CFDictionary))
                context.setAllowsFontSmoothing(false)
                context.textPosition = CGPoint(x: 2, y: 10)
                CTLineDraw(CTLineCreateWithAttributedString(text), context)
            }
            let lowerStrip = 18, boundary = lowerStrip * F.rows
            let lastInkRow = try XCTUnwrap(mask.lastIndex { $0 != 0 }) / width
            let top = boundary + 1 - lastInkRow  // The last two glyph rows fall into the next strip.
            let left = 913
            func wave(_ phase: Int) -> Int { let t = phase & 127; return min(t, 127 - t) }
            func picture(advanceLowerStrip: Bool) throws -> CVPixelBuffer {
                let buffer = try F.buffer(depth8: false)
                fillPixelBuffer(buffer) { pixels in
                    for y in 0..<F.height {
                        let phase = advanceLowerStrip && (y / F.rows == lowerStrip) ? 17 : 0
                        for x in 0..<F.width {
                            let dither = (x ^ y) & 1
                            var r = 55 + wave(x + 3 * y + phase) + dither
                            var g = 75 + wave(2 * x + y + phase) - dither
                            var b = 100 + wave(3 * x - y + phase) + dither
                            if (left..<left + width).contains(x), (top..<top + height).contains(y) {
                                let alpha = Int(mask[(y - top) * width + x - left])
                                r = (r * (255 - alpha) + 255 * alpha + 127) / 255
                                g = (g * (255 - alpha) + 155 * alpha + 127) / 255
                                b = (b * (255 - alpha) + 40 * alpha + 127) / 255
                            }
                            pixels[y * F.width + x] = packRGB(r, g, b, depth8: false)
                        }
                    }
                }
                return buffer
            }

            let encoder = RetinaEncoder(motionCopies: true, photo: true, photoRank: true, chroma: true,
                                        predict420: true, qualityMode: .smart420LowBandwidth)
            let decoder = RetinaDecoder()
            for index in 0..<2 {
                let pixel = try picture(advanceLowerStrip: index == 1)
                let frame = try XCTUnwrap(encoder.encode(pixel, time: Double(index) / 60))
                if index == 0 {
                    XCTAssertGreaterThanOrEqual(encoder.lastChromaStrips, F.count - 3)
                } else {
                    XCTAssertEqual(frame.mask, UInt64(1) << lowerStrip)
                }
                let decoded = try decoder.decode(frame)
                CVPixelBufferLockBaseAddress(pixel, .readOnly)
                CVPixelBufferLockBaseAddress(decoded, .readOnly)
                defer { CVPixelBufferUnlockBaseAddress(decoded, .readOnly); CVPixelBufferUnlockBaseAddress(pixel, .readOnly) }
                for row in boundary - F.rows..<boundary + F.rows {
                    let source = CVPixelBufferGetBaseAddress(pixel)! + row * CVPixelBufferGetBytesPerRow(pixel)
                    let result = CVPixelBufferGetBaseAddress(decoded)! + row * CVPixelBufferGetBytesPerRow(decoded)
                    XCTAssertEqual(memcmp(source, result, F.pitch), 0, "Source pixels differ on row \(row) of frame \(index)")
                }
            }
        }

        func testFullStripTextShortcutKeepsBothNeighborsTileStatistics() throws {
            let encoder = try XCTUnwrap(RetinaGPUEncoder())
            let pixel = try F.buffer(depth8: true)
            let frameBytes = F.height * F.pitch
            let previous = UnsafeMutableRawPointer.allocate(byteCount: frameBytes, alignment: 16384)
            let next = UnsafeMutableRawPointer.allocate(byteCount: frameBytes, alignment: 16384)
            defer { previous.deallocate(); next.deallocate() }

            // Each center changes 36 tiles; both neighbors change 35. Two-pixel strokes live
            // entirely in the center, at its top and bottom. One halo falls in a neighbor's
            // dirty tile and the other in a clean tile. The second triplet reverses the sides.
            let centers = [10, 25]
            let tile = 128
            fillPixelBuffer(pixel) { words in
                for x in 0..<F.width {
                    // One flat pair per 16 pixels lets the test count all required dirty samples.
                    let sample = (x & 15) == 1 ? x - 1 : x
                    let ramp = abs((sample & 127) - 64)
                    words[x] = packRGB(64, 64 + ramp, 160 - ramp, depth8: true)
                }
                for y in 1..<F.height { memcpy(words + y * F.width, words, F.pitch) }
                for center in centers {
                    for (row, column) in [(2, center == centers[0] ? 34 : 39),
                                          (F.rows - 2, center == centers[0] ? 39 : 34)] {
                        let start = (center * F.rows + row) * F.width + column * tile
                        for x in 0..<tile where (x & 7) < 2 {
                            words[start + x] = packRGB(255, 245, 250, depth8: true)
                        }
                    }
                }
                memcpy(previous, words, frameBytes)
                for center in centers {
                    for strip in (center - 1)...(center + 1) {
                        let width = (strip == center ? 36 : 35) * tile
                        for y in (strip * F.rows)..<((strip + 1) * F.rows) {
                            for x in 0..<width {
                                let i = y * F.width + x
                                if ((words[i] >> 16) & 255) == 64 { words[i] += 8 << 16 }
                            }
                        }
                    }
                }
            }
            let result = try XCTUnwrap(encoder.runFrame(
                pixel: pixel, diffSrc: previous, prevRef: previous, nextRef: next, rawPrev: nil,
                cache: nil, hasPrev: true, depth8: true, motionCopies: true, photoEnabled: true,
                photoRank: false, chromaEnabled: true, predict420: true, chromaTiles: true,
                qualityMode: .smart420, lastMask: 0, forcedChangedMask: 0, prevChromaMask: 0,
                eligibleStashMask: 0, frameNumber: 7, recentScrolls: [],
                skipMotion: [Bool](repeating: true, count: F.count), wireOutBuffer: nil
            ))
            CVPixelBufferLockBaseAddress(pixel, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(pixel, .readOnly) }
            let source = try XCTUnwrap(CVPixelBufferGetBaseAddress(pixel))
            for center in centers {
                let outside = center == centers[0] ? center + 1 : center - 1
                for strip in (center - 1)...(center + 1) {
                    XCTAssertEqual(result.plans[strip].dirtyCount, strip == center ? 36 : 35)
                    XCTAssertEqual(result.stripInfo[strip].hasNarrowStrokes, 1)
                    if strip != center {
                        // Each dirty 128-pixel tile contains eight flat pairs on every sampled row.
                        XCTAssertEqual(result.stripInfo[strip].dirtyFlatCount, UInt32(35 * 8 * (F.rows / 2)))
                    }
                    if strip == outside {
                        XCTAssertEqual(result.stripInfo[strip].dirtyHasNarrowStrokes, 0)
                    } else if strip != center {
                        XCTAssertGreaterThan(result.stripInfo[strip].dirtyHasNarrowStrokes, 0)
                    }
                    XCTAssertGreaterThan(result.compactSizes[strip], 0)
                    let offset = strip * F.stripBytes
                    let tag = result.compactOut.load(fromByteOffset: offset, as: UInt8.self)
                    XCTAssertEqual(tag, strip == outside ? 9 : 8)
                    if strip == outside {
                        XCTAssertEqual(result.plans[strip].route, 9, "The 35-tile update must remain masked")
                    } else {
                        XCTAssertEqual(memcmp(next + offset, source + offset, F.stripBytes), 0,
                                       "The text-protected strip must retain every source pixel")
                    }
                }
            }
        }

        /// Verifies the smart modes keep every text/UI strip bit-exact
        /// while encoding continuous-tone video strips with Tag 9 chroma subsampling.
        func testSmartModesPreserveNative5KTextSharpnessZeroError() throws {
            let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
            let queue = try XCTUnwrap(device.makeCommandQueue())
            let presenter = try XCTUnwrap(RetinaGPUPresenter(device: device))
            let srcOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            defer { srcOut.deallocate() }

            let pb = try F.buffer(depth8: false)
            // Strips 0..14: crisp 1px colored syntax-highlighted text on dark IDE background (must be 100% lossless!).
            // Strips 15..29: continuous-tone smooth 5K video gradient (should use Tag 9 chroma!).
            // Strips 30..44: noisy photo background WITH a single strip (strip 35) having crisp colored text overlay!
            fillPixelBuffer(pb) { p in
                let bg = packRGB(24, 26, 32, depth8: false)
                let colors = [
                    packRGB(255, 85, 85, depth8: false),   // red syntax keyword
                    packRGB(80, 250, 123, depth8: false),  // green string
                    packRGB(139, 233, 253, depth8: false), // cyan type
                    packRGB(255, 184, 108, depth8: false), // orange number
                    packRGB(248, 248, 242, depth8: false), // white identifier
                ]
                for y in 0..<F.height {
                    let s = y / F.rows
                    for x in 0..<F.width {
                        if s < 15 {
                            // 1px vertical & horizontal glyph strokes on flat dark background
                            let gx = x % 14, gy = y % 24
                            let isStroke = (gx == 2 && gy >= 4 && gy <= 18) || (gy == 4 && gx >= 2 && gx <= 9) || (gx == 9 && gy >= 10 && gy <= 18)
                            p[y * F.width + x] = isStroke ? colors[(x / 70 + y / 24) % colors.count] : bg
                        } else if s == 35 && x >= 400 && x < 1600 && (y % 64) >= 16 && (y % 64) < 48 {
                            // Crisp colored text badge overlaid on top of video strip 35 -> must stay 100% lossless!
                            let isStroke = (x % 6 == 0) || (y % 8 == 0)
                            p[y * F.width + x] = isStroke ? packRGB(255, 60, 60, depth8: false) : packRGB(20, 20, 20, depth8: false)
                        } else {
                            // Continuous-tone video content (realistic spatial texture, ~5-10% flat runs, no crisp UI edges)
                            let dither = ((x &* 73 ^ y &* 151) & 3) - 1
                            let r = Int(128.0 + 95.0 * sin(Double(x) * 0.022 + Double(y) * 0.017)) + dither
                            let g = Int(128.0 + 95.0 * cos(Double(x) * 0.019 - Double(y) * 0.024)) - dither
                            let b = Int(128.0 + 95.0 * sin(Double(x - y) * 0.021)) + dither
                            p[y * F.width + x] = packRGB(r, g, b, depth8: false)
                        }
                    }
                }
            }
            copyPixelBuffer(pb, into: srcOut)

            for mode in [RetinaQualityMode.smart422, .smart420, .smart420LowBandwidth] {
                let enc = RetinaEncoder(motionCopies: true, photo: true, photoRank: true,
                                        depth8: false, chroma: true, predict420: true, qualityMode: mode)
                let gpuDec = try XCTUnwrap(RetinaGPUDecoder(device: device, queue: queue, depth8: false))
                let frame = try XCTUnwrap(enc.encode(pb, time: 0))
                XCTAssertGreaterThanOrEqual(enc.lastChromaStrips, 28, "Expected video strips to use Tag 9 in \(mode)")
                let g = try gpuDec.decode(frame)
                defer { g.releasePin() }
                let rendered = try renderedPixels(g, with: presenter, on: queue)

                for s in (Array(0..<15) + [35]) {
                    let diff = memcmp(srcOut + s * F.stripBytes, rendered.contents() + s * F.stripBytes, F.stripBytes)
                    XCTAssertEqual(diff, 0, "Rendered text differs from the native 5K source in strip \(s), \(mode)")
                }
            }
        }

        /// Verifies Tile-Masked Tag 9 (`mode | 8`, `retina.chroma-tiles.v1`):
        ///   - Windowed 1080p video over crisp 5K desktop text uses tile-masked Tag 9 ONLY on dirty video tiles
        ///   - Surrounding 5K desktop text/UI tiles stay 100% bit-exact 4:4:4 (0 mismatched pixels!)
        ///   - Subtitle/text drawn inside dirty video tiles automatically reverts to lossless 4:4:4
        ///   - GPU decoder == CPU RetinaDecoder == RetinaFastDecoder bit-for-bit across RGB10 & BGRA8, 4:2:2 & 4:2:0
        ///   - Paused video emits nil; live upgrade to lossless444 restores 100% bit-exact 4:4:4 everywhere!
        func testTileMaskedChromaPreservesDesktopTextAndMatchesAllDecoders() throws {
            let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
            let queue = try XCTUnwrap(device.makeCommandQueue())
            let cpuOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            let fastOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            let gpuOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            let srcOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            defer { cpuOut.deallocate(); fastOut.deallocate(); gpuOut.deallocate(); srcOut.deallocate() }

            // Video rectangle: tiles 10..<25 (15 tiles = 1920 px wide), strips 8..<25 (17 strips = 1088 px tall).
            let vidX0 = 10 * 128, vidX1 = 25 * 128
            let vidY0 = 8 * F.rows, vidY1 = 25 * F.rows

            for depth8 in [false, true] {
                for mode in [RetinaQualityMode.smart422, .smart420, .smart420LowBandwidth] {
                    let pb = try F.buffer(depth8: depth8)
                    let enc = RetinaEncoder(motionCopies: true, stripCacheSlots: 32, photo: true, photoRank: !depth8,
                                            depth8: depth8, chroma: true, predict420: true, chromaTiles: true, qualityMode: mode)
                    let cpuDec = RetinaDecoder(stripCacheSlots: 32, depth8: depth8)
                    let fastDec = RetinaFastDecoder(depth8: depth8)
                    let gpuDec = try XCTUnwrap(RetinaGPUDecoder(device: device, queue: queue, cacheSlots: 32, depth8: depth8))

                    // Both kernel availability paths must retain clean tiles from the last frame.
                    gpuDec.useChromaKernels = !depth8
                    func drawFrame(phase: Int, subtitleInStrip16: Bool) {
                        fillPixelBuffer(pb) { p in
                            let bg = packRGB(22, 24, 30, depth8: depth8)
                            let fg = packRGB(255, 90, 90, depth8: depth8)
                            for y in 0..<F.height {
                                let inVidY = y >= vidY0 && y < vidY1
                                for x in 0..<F.width {
                                    if inVidY && x >= vidX0 && x < vidX1 {
                                        if subtitleInStrip16 && (y / F.rows) == 16 && x >= vidX0 + 200 && x < vidX0 + 700
                                            && (y % 64) >= 16 && (y % 64) < 48 {
                                            let stroke = (x % 5 == 0) || (y % 7 == 0)
                                            p[y * F.width + x] = stroke ? packRGB(255, 255, 80, depth8: depth8) : packRGB(16, 16, 16, depth8: depth8)
                                        } else {
                                            let d = ((x &* 37 ^ y &* 91 ^ phase &* 13) & 3) - 1
                                            let r = Int(128.0 + 92.0 * sin(Double(x + phase * 11) * 0.019 + Double(y) * 0.015)) + d
                                            let g = Int(128.0 + 92.0 * cos(Double(x - phase * 7) * 0.017 - Double(y) * 0.021)) - d
                                            let b = Int(128.0 + 92.0 * sin(Double(x + y + phase * 9) * 0.016)) + d
                                            p[y * F.width + x] = packRGB(r, g, b, depth8: depth8)
                                        }
                                    } else {
                                        // Crisp 1px colored text/UI across the entire surrounding desktop!
                                        let stroke = (x % 12 == 2 && (y % 20) >= 3 && (y % 20) <= 16) || ((y % 20) == 3 && (x % 12) >= 2 && (x % 12) <= 8)
                                        p[y * F.width + x] = stroke ? fg : bg
                                    }
                                }
                            }
                        }
                    }

                    // Frame 0: initial desktop + video frame 0.
                    drawFrame(phase: 0, subtitleInStrip16: false)
                    let f0 = try XCTUnwrap(enc.encode(pb, time: 0.0))
                    XCTAssertTrue(enc.lastEncodedOnGPU)
                    let _ = try cpuDec.decode(f0)
                    let _ = try fastDec.decode(f0)
                    let g0 = try gpuDec.decode(f0); g0.releasePin()

                    // Frame 1: video advances inside tiles 10..<25 -> MUST emit Tile-Masked Tag 9 (`mode | 8`)!
                    drawFrame(phase: 1, subtitleInStrip16: false)
                    copyPixelBuffer(pb, into: srcOut)
                    let f1 = try XCTUnwrap(enc.encode(pb, time: 0.016))
                    let maskedStrips = f1.strips.filter { s in
                        let innerIdx = (s.first == RetinaStripCache.stashTag && s.count > 3) ? s.startIndex + 3 : s.startIndex
                        return s.count > innerIdx + 1 && s[innerIdx] == RetinaChroma.tag && (s[innerIdx + 1] & RetinaChroma.tileMaskedBit) != 0
                    }
                    XCTAssertGreaterThanOrEqual(maskedStrips.count, 15, "Expected interior windowed video strips to use Tile-Masked Tag 9 in \(mode) depth8=\(depth8)")

                    let c1 = try cpuDec.decode(f1)
                    let fa1 = try fastDec.decode(f1)
                    let g1 = try gpuDec.decode(f1)
                    copyPixelBuffer(c1, into: cpuOut)
                    copyPixelBuffer(fa1, into: fastOut)
                    try readGPUFrame(g1, into: gpuOut, device: device, queue: queue)
                    g1.releasePin()
                    XCTAssertEqual(memcmp(cpuOut, gpuOut, F.pitch * F.height), 0, "Tile-masked \(mode) depth8=\(depth8): GPU != CPU")
                    XCTAssertEqual(memcmp(cpuOut, fastOut, F.pitch * F.height), 0, "Tile-masked \(mode) depth8=\(depth8): Fast != CPU")

                    // Every pixel OUTSIDE the video window must be 100% bit-exact 4:4:4!
                    for y in 0..<F.height {
                        let rowSrc = srcOut + y * F.pitch
                        let rowGpu = gpuOut + y * F.pitch
                        if y < vidY0 || y >= vidY1 {
                            XCTAssertEqual(memcmp(rowSrc, rowGpu, F.pitch), 0, "Desktop row \(y) differed in \(mode)")
                        } else {
                            XCTAssertEqual(memcmp(rowSrc, rowGpu, vidX0 * 4), 0, "Left desktop margin row \(y) differed in \(mode)")
                            XCTAssertEqual(memcmp(rowSrc + vidX1 * 4, rowGpu + vidX1 * 4, (F.width - vidX1) * 4), 0, "Right desktop margin row \(y) differed in \(mode)")
                        }
                    }

                    // Frame 2: crisp subtitle appears inside strip 16 of the video -> strip 16 must revert to lossless 4:4:4!
                    drawFrame(phase: 2, subtitleInStrip16: true)
                    copyPixelBuffer(pb, into: srcOut)
                    let f2 = try XCTUnwrap(enc.encode(pb, time: 0.033))
                    let c2 = try cpuDec.decode(f2)
                    let fa2 = try fastDec.decode(f2)
                    let g2 = try gpuDec.decode(f2)
                    copyPixelBuffer(c2, into: cpuOut)
                    copyPixelBuffer(fa2, into: fastOut)
                    try readGPUFrame(g2, into: gpuOut, device: device, queue: queue)
                    g2.releasePin()
                    XCTAssertEqual(memcmp(cpuOut, gpuOut, F.pitch * F.height), 0)
                    XCTAssertEqual(memcmp(cpuOut, fastOut, F.pitch * F.height), 0)
                    XCTAssertEqual(memcmp(srcOut + 16 * F.stripBytes, gpuOut + 16 * F.stripBytes, F.stripBytes), 0,
                                   "Subtitle in strip 16 was not kept lossless in \(mode)!")

                    // Frame 3: paused video -> nil.
                    XCTAssertNil(try enc.encode(pb, time: 0.050))

                    // Frame 4: live switch to lossless444 -> refreshes all masked chroma strips to 100% exact 4:4:4!
                    enc.setQualityMode(.lossless444)
                    let f4 = try XCTUnwrap(enc.encode(pb, time: 0.066))
                    let g4 = try gpuDec.decode(f4)
                    try readGPUFrame(g4, into: gpuOut, device: device, queue: queue)
                    g4.releasePin()
                    XCTAssertEqual(memcmp(srcOut, gpuOut, F.pitch * F.height), 0, "Upgrade to lossless444 left stale pixels in \(mode)")
                }
            }

            // Unaligned edge-tile protection: video starts mid-tile at x=1600 (tile 12 = 1536..1663).
            // Crisp monochrome/colored desktop text sitting in the unchanged sliver x=1540..1592 on strip 15
            // MUST keep strip 15 100% 0-error lossless while lower strips with flat margins still use Tile-Masked Tag 9!
            do {
                let pb = try F.buffer(depth8: false)
                let enc = RetinaEncoder(motionCopies: true, photo: true, photoRank: true,
                                        chroma: true, predict420: true, chromaTiles: true, qualityMode: .smart420LowBandwidth)
                let cpuDec = RetinaDecoder()
                let gpuDec = try XCTUnwrap(RetinaGPUDecoder(device: device, queue: queue))
                let uX0 = 1600, uX1 = 3520, uY0 = 14 * F.rows, uY1 = 30 * F.rows
                func drawUnaligned(phase: Int) {
                    fillPixelBuffer(pb) { p in
                        let bg = packRGB(32, 32, 35, depth8: false)
                        let whiteText = packRGB(240, 240, 240, depth8: false)
                        for y in 0..<F.height {
                            let inY = y >= uY0 && y < uY1
                            let s = y / F.rows
                            for x in 0..<F.width {
                                if inY && x >= uX0 && x < uX1 {
                                    let d = ((x &* 37 ^ y &* 91 ^ phase &* 13) & 3) - 1
                                    let r = Int(128.0 + 90.0 * sin(Double(x + phase * 11) * 0.019 + Double(y) * 0.015)) + d
                                    let g = Int(128.0 + 90.0 * cos(Double(x - phase * 7) * 0.017 - Double(y) * 0.021)) - d
                                    let b = Int(128.0 + 90.0 * sin(Double(x + y + phase * 9) * 0.016)) + d
                                    p[y * F.width + x] = packRGB(r, g, b, depth8: false)
                                } else if s == 15 && x >= 1540 && x < 1592 && (y % 64) >= 12 && (y % 64) < 52 {
                                    // Crisp monochrome/tinted desktop text inside unchanged half of edge tile 12.
                                    let stroke = (x % 8 == 2) || ((y % 12) == 2 && (x % 8) <= 5)
                                    p[y * F.width + x] = stroke ? whiteText : bg
                                } else {
                                    p[y * F.width + x] = bg
                                }
                            }
                        }
                    }
                }
                drawUnaligned(phase: 0)
                let u0 = try XCTUnwrap(enc.encode(pb, time: 0.0))
                _ = try cpuDec.decode(u0)
                let ug0 = try gpuDec.decode(u0); ug0.releasePin()

                drawUnaligned(phase: 1)
                copyPixelBuffer(pb, into: srcOut)
                let u1 = try XCTUnwrap(enc.encode(pb, time: 0.016))
                let uc1 = try cpuDec.decode(u1)
                let ug1 = try gpuDec.decode(u1)
                copyPixelBuffer(uc1, into: cpuOut)
                try readGPUFrame(ug1, into: gpuOut, device: device, queue: queue)
                ug1.releasePin()
                XCTAssertEqual(memcmp(cpuOut, gpuOut, F.pitch * F.height), 0, "Unaligned edge-tile GPU != CPU")
                // Strip 15 has crisp white text in unchanged half of edge tile 12 -> MUST be 0-error lossless!
                XCTAssertEqual(memcmp(srcOut + 15 * F.stripBytes, gpuOut + 15 * F.stripBytes, F.stripBytes), 0,
                               "Strip 15 with desktop text in unchanged half of edge tile 12 lost pixels!")
                // Interior strips with flat desktop margins MUST still use Tile-Masked Tag 9!
                let masked = u1.strips.filter { $0.count > 1 && $0[0] == RetinaChroma.tag && ($0[1] & RetinaChroma.tileMaskedBit) != 0 }
                XCTAssertGreaterThanOrEqual(masked.count, 12, "Expected flat-margin unaligned strips to use Tile-Masked Tag 9")
            }
        }

        /// Verifies scrolling over Tag 9 chroma strips emits 21-byte Tag 4 motion copies with zero temporal drift,
        /// AND GPU HostStripCache REUSE hits on desktop switch A -> B -> A remain 100% bit-exact.
        func testScrollOverChromaUsesMotionCopiesAndGPUCacheReuseBitExact() throws {
            let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
            let queue = try XCTUnwrap(device.makeCommandQueue())
            let cpuOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            let gpuOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            let srcOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            defer { cpuOut.deallocate(); gpuOut.deallocate(); srcOut.deallocate() }

            // Part 1: Scroll over chroma420 strips -> motion copies + zero drift + clean lossless upgrade.
            do {
                let pb = try F.buffer(depth8: false)
                let enc = RetinaEncoder(motionCopies: true, photo: true, photoRank: true,
                                        chroma: true, predict420: true, qualityMode: .chroma420)
                let cpuDec = RetinaDecoder()
                let gpuDec = try XCTUnwrap(RetinaGPUDecoder(device: device, queue: queue))

                fillPixelBuffer(pb) { p in
                    for y in 0..<F.height {
                        for x in 0..<F.width {
                            let r = Int(128.0 + 100.0 * sin(Double(x) * 0.011 + Double(y) * 0.008))
                            let g = Int(128.0 + 100.0 * cos(Double(x) * 0.009 - Double(y) * 0.013))
                            let b = Int(128.0 + 100.0 * sin(Double(x - y) * 0.007))
                            p[y * F.width + x] = packRGB(r, g, b, depth8: false)
                        }
                    }
                }
                let f0 = try XCTUnwrap(enc.encode(pb, time: 0.0))
                let _ = try cpuDec.decode(f0)
                let g0 = try gpuDec.decode(f0); g0.releasePin()

                // Scroll vertically by 16 px.
                fillPixelBuffer(pb) { p in
                    let shift = 16
                    memmove(p, p + shift * F.width, (F.height - shift) * F.pitch)
                    for y in (F.height - shift)..<F.height {
                        for x in 0..<F.width {
                            p[y * F.width + x] = packRGB((x / 5 + y) & 255, (y * 2) & 255, (x / 9) & 255, depth8: false)
                        }
                    }
                }
                copyPixelBuffer(pb, into: srcOut)
                let f1 = try XCTUnwrap(enc.encode(pb, time: 0.016))
                let motionStrips = f1.strips.filter { $0.first == RetinaMotion.tag }
                XCTAssertGreaterThanOrEqual(motionStrips.count, 40, "Scrolling over chroma420 should use motion copies!")
                let c1 = try cpuDec.decode(f1)
                let g1 = try gpuDec.decode(f1)
                copyPixelBuffer(c1, into: cpuOut)
                try readGPUFrame(g1, into: gpuOut, device: device, queue: queue)
                g1.releasePin()
                XCTAssertEqual(memcmp(cpuOut, gpuOut, F.pitch * F.height), 0, "Scroll-over-chroma GPU != CPU!")

                // Upgrade to lossless444 must refresh ALL scrolled strips cleanly!
                enc.setQualityMode(.lossless444)
                let f2 = try XCTUnwrap(enc.encode(pb, time: 0.033))
                let g2 = try gpuDec.decode(f2)
                try readGPUFrame(g2, into: gpuOut, device: device, queue: queue)
                g2.releasePin()
                XCTAssertEqual(memcmp(srcOut, gpuOut, F.pitch * F.height), 0, "Lossless upgrade after chroma scroll had drift!")
            }

            // Part 2: GPU HostStripCache REUSE on desktop switch A -> B -> A.
            do {
                let pbA = try F.buffer(depth8: false)
                let pbB = try F.buffer(depth8: false)
                fillPixelBuffer(pbA) { p in
                    for y in 0..<F.height {
                        for x in 0..<F.width {
                            p[y * F.width + x] = packRGB((x / 16) & 255, (y / 12) & 255, 60, depth8: false)
                        }
                    }
                }
                fillPixelBuffer(pbB) { p in
                    for y in 0..<F.height {
                        for x in 0..<F.width {
                            p[y * F.width + x] = packRGB(40, (x / 10) & 255, (y / 8) & 255, depth8: false)
                        }
                    }
                }
                copyPixelBuffer(pbA, into: srcOut)
                let enc = RetinaEncoder(motionCopies: true, stripCacheSlots: 64, stashMinAge: 0.2,
                                        photo: true, photoRank: true, qualityMode: .lossless444)
                let cpuDec = RetinaDecoder(stripCacheSlots: 64)
                let gpuDec = try XCTUnwrap(RetinaGPUDecoder(device: device, queue: queue, cacheSlots: 64))

                let fA1 = try XCTUnwrap(enc.encode(pbA, time: 0.0))
                let _ = try cpuDec.decode(fA1)
                let gA1 = try gpuDec.decode(fA1); gA1.releasePin()

                // Switch A -> B after > 0.2s so A's strips are stashed!
                let fB = try XCTUnwrap(enc.encode(pbB, time: 1.0))
                XCTAssertEqual(enc.lastCacheStats.stashed, F.count)
                let _ = try cpuDec.decode(fB)
                let gB = try gpuDec.decode(fB); gB.releasePin()

                // Switch B -> A: GPU enc_cache_match must hit REUSE on all 45 strips!
                let fA2 = try XCTUnwrap(enc.encode(pbA, time: 2.0))
                XCTAssertEqual(enc.lastCacheStats.reused, F.count, "Expected GPU strip cache REUSE on all 45 strips!")
                let cA2 = try cpuDec.decode(fA2)
                let gA2 = try gpuDec.decode(fA2)
                copyPixelBuffer(cA2, into: cpuOut)
                try readGPUFrame(gA2, into: gpuOut, device: device, queue: queue)
                gA2.releasePin()
                XCTAssertEqual(memcmp(srcOut, cpuOut, F.pitch * F.height), 0, "GPU cache REUSE CPU decode mismatch")
                XCTAssertEqual(memcmp(srcOut, gpuOut, F.pitch * F.height), 0, "GPU cache REUSE GPU decode mismatch")
            }
        }

        /// Verifies the raw POSIX `PlainSocketHost` ↔ `SocketReader` plain-TCP transport carries both GPU-packed
        /// `packedWire` chroma frames and small motion-scroll frames cleanly with bit-exact GPU decode over loopback.
        func testPlainSocketHostLoopbackWithPackedWireAndScroll() async throws {
            let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
            let queue = try XCTUnwrap(device.makeCommandQueue())
            let pb = try F.buffer(depth8: false)
            fillPixelBuffer(pb) { p in
                for y in 0..<F.height {
                    for x in 0..<F.width {
                        let r = Int(128.0 + 95.0 * sin(Double(x) * 0.017 + Double(y) * 0.013))
                        let g = Int(128.0 + 95.0 * cos(Double(x) * 0.013 - Double(y) * 0.019))
                        let b = Int(128.0 + 95.0 * sin(Double(x + y) * 0.011))
                        p[y * F.width + x] = packRGB(r, g, b, depth8: false)
                    }
                }
            }
            let ticketBox = AsyncStream<RetinaTicket>.makeStream()
            let connectedBox = AsyncStream<Void>.makeStream()
            let received = AsyncStream<UInt64>.makeStream()
            func fail(_ error: Error) {
                XCTFail(error.localizedDescription)
                ticketBox.continuation.finish()
                connectedBox.continuation.finish()
                received.continuation.finish()
            }
            let host = try RetinaVideoHost(
                motionCopies: true, stripCache: true, depth8: false, plainRoute: .loopback,
                photo: true, photoRank: true, chroma: true, predict420: true, chromaTiles: true,
                qualityMode: .smart420,
                connected: { connectedBox.continuation.yield(()) },
                offer: { ticketBox.continuation.yield($0) },
                failure: fail
            )
            defer { host.stop() }
            var tIter = ticketBox.stream.makeAsyncIterator()
            let rawTicket = await tIter.next()
            let ticket = try XCTUnwrap(rawTicket)
            XCTAssertTrue(ticket.plain)

            let capture = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 64)
            defer { capture.deallocate() }
            let viewer = RetinaVideoViewer(
                host: .ipv4(.loopback), ticket: ticket, plainRoute: .loopback, gpu: (device, queue), stripCache: true,
                presentGPU: { frame, _, _ in
                    let n = frame.timing?.number ?? .max
                    do {
                        try self.readGPUFrame(frame, into: capture, device: device, queue: queue)
                        CVPixelBufferLockBaseAddress(pb, .readOnly)
                        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
                        for (x, y) in [(78, 110), (1600, 750), (3200, 1400), (4050, 2130)] {
                            let actual = capture.load(fromByteOffset: y * F.pitch + x * 4, as: UInt32.self)
                            let source = CVPixelBufferGetBaseAddress(pb)!.load(fromByteOffset: y * CVPixelBufferGetBytesPerRow(pb) + x * 4, as: UInt32.self)
                            for shift in [0, 10, 20] {
                                XCTAssertLessThanOrEqual(abs(Int((actual >> shift) & 1023) - Int((source >> shift) & 1023)), 32)
                            }
                        }
                    } catch { fail(error) }
                    frame.releasePin()
                    received.continuation.yield(n)
                },
                present: { _, _, _ in XCTFail("Expected a GPU frame") },
                failure: fail
            )
            defer { viewer.stop() }

            var cIter = connectedBox.stream.makeAsyncIterator()
            _ = await cIter.next()

            // Frame 0: full 5K chroma frame (uses GPU packedWire!).
            host.offer(pb)
            var rIter = received.stream.makeAsyncIterator()
            let rawN0 = await rIter.next()
            let n0 = try XCTUnwrap(rawN0)
            XCTAssertEqual(n0, 0)

            // Frame 1: scrolled frame (uses small motion strips via persistent wireBuf!).
            fillPixelBuffer(pb) { p in
                let shift = 16
                memmove(p, p + shift * F.width, (F.height - shift) * F.pitch)
                for y in (F.height - shift)..<F.height {
                    for x in 0..<F.width { p[y * F.width + x] = packRGB((x / 5) & 255, y & 255, 80, depth8: false) }
                }
            }
            host.offer(pb)
            let rawN1 = await rIter.next()
            let n1 = try XCTUnwrap(rawN1)
            XCTAssertEqual(n1, 1)

            // Frame 2: full 5K chroma frame again (packedWire!).
            fillPixelBuffer(pb) { p in
                for y in 0..<F.height {
                    for x in 0..<F.width {
                        let r = Int(128.0 + 95.0 * cos(Double(x) * 0.015 + Double(y) * 0.017))
                        let g = Int(128.0 + 95.0 * sin(Double(x) * 0.019 - Double(y) * 0.011))
                        let b = Int(128.0 + 95.0 * cos(Double(x - y) * 0.013))
                        p[y * F.width + x] = packRGB(r, g, b, depth8: false)
                    }
                }
            }
            host.offer(pb)
            let rawN2 = await rIter.next()
            let n2 = try XCTUnwrap(rawN2)
            XCTAssertEqual(n2, 2)
        }

        /// The first two rows use a raw bitshuffled piece. Other rows mix a raw plane and sparse
        /// groups on either side of a 128-pixel boundary (and at the right edge of a block).
        func testGroupedPhotoPlanesAcrossLayoutsAndKernelPaths() throws {
            func word(_ value: UInt32) -> Data { withUnsafeBytes(of: value.littleEndian) { Data($0) } }
            func record(_ layout: UInt8, seed: UInt8) -> Data {
                var raw = Data(repeating: 0, count: RetinaPhoto.chunkBytes)
                for offset in [0, 15, 16, 31, 32, 255, 8191, raw.count - 1] { raw[offset] = seed }
                var block = word(0x8001) + word(1) // Plane 0 is raw, plane 15 is sparse.
                block += raw.prefix(256)
                block += word(0x8000_0007)
                for _ in 0..<4 { block += Data([0x81, seed, seed ^ 0x55]) }
                var piece = Data()
                for _ in 0..<RetinaPhoto.blocksPerPiece { piece += block }
                var strip = Data([8, layout, 2, UInt8(RetinaPhoto.count)])
                strip += word(UInt32(raw.count))
                for _ in 1..<RetinaPhoto.count { strip += word(UInt32(piece.count)) }
                // The ranked 10-bit palette includes codes 0, 4, ..., 1020 in each channel.
                if layout & 15 == 3 { strip += Data(repeating: 0x11, count: RetinaPhoto.tableBytes) }
                strip += raw
                for _ in 1..<RetinaPhoto.count { strip += piece }
                return strip
            }
            let device = try XCTUnwrap(MTLCreateSystemDefaultDevice()), queue = try XCTUnwrap(device.makeCommandQueue())
            let frameBytes = F.pitch * F.height
            let gpuBytes = UnsafeMutableRawPointer.allocate(byteCount: frameBytes, alignment: 4096)
            let cpuBytes = UnsafeMutableRawPointer.allocate(byteCount: frameBytes, alignment: 4096)
            defer { gpuBytes.deallocate(); cpuBytes.deallocate() }
            for depth8 in [true, false] {
                let layouts: [UInt8] = depth8 ? [0x31] : [0, 0x32, 0x33]
                let gpu = try XCTUnwrap(RetinaGPUDecoder(device: device, queue: queue, depth8: depth8))
                let cpu = RetinaDecoder(depth8: depth8)
                // All 45 strips use the one-pass photo kernel; the following 3 use rows + columns.
                for (sequence, mask) in [F.fullMask, UInt64(7)].enumerated() {
                    let records = layouts.map { record($0, seed: sequence == 0 ? 0x43 : 0x91) }
                    let strips = (0..<mask.nonzeroBitCount).map { records[$0 % records.count] }
                    let frame = try F(number: UInt64(sequence), mask: mask, strips: strips)
                    let decoded = try gpu.decode(frame)
                    defer { decoded.releasePin() }
                    try readGPUFrame(decoded, into: gpuBytes, device: device, queue: queue)
                    copyPixelBuffer(try cpu.decode(frame), into: cpuBytes)
                    XCTAssertEqual(memcmp(gpuBytes, cpuBytes, frameBytes), 0, "depth8=\(depth8) frame=\(sequence)")
                }
            }
        }

        /// Verifies GPU/CPU parity on 4x4 smooth chroma merge (including vertical chroma variation), dark continuous-tone
        /// video routing to Tag 9 while sparse text on flat desktop stays 0-error lossless, and Tag 8 GPU c==0 decode
        /// (`retina_photo_unpack0` + `retina_photo_row0`) on both 1-pass and 2-pass (`< 10` strips) paths across all layouts.
        func testPhotoGPURow0DarkVideoRoutingAndQuadChromaMerge() throws {
            let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
            let queue = try XCTUnwrap(device.makeCommandQueue())
            let cpuOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            let gpuOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            let srcOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            defer { cpuOut.deallocate(); gpuOut.deallocate(); srcOut.deallocate() }

            // 1. Tag 8 GPU c==0 on < 10 photo strips (exercises 2-pass retina_photo_rows + retina_photo_columns!)
            //    for layout 1 (depth8), layout 2 (10-bit unranked), and layout 3 (10-bit ranked).
            for (depth8, photoRank) in [(true, false), (false, false), (false, true)] {
                let pb = try F.buffer(depth8: depth8)
                let enc = RetinaEncoder(motionCopies: true, photo: true, photoRank: photoRank,
                                        depth8: depth8, chroma: false, qualityMode: .lossless444)
                let cpuDec = RetinaDecoder(depth8: depth8)
                let gpuDec = try XCTUnwrap(RetinaGPUDecoder(device: device, queue: queue, depth8: depth8))
                fillPixelBuffer(pb) { $0.initialize(repeating: packRGB(12, 14, 18, depth8: depth8), count: F.width * F.height) }
                let f0 = try XCTUnwrap(enc.encode(pb, time: 0))
                _ = try cpuDec.decode(f0)
                let g0 = try gpuDec.decode(f0); g0.releasePin()

                // Mutate ONLY 3 strips (< photoStripThreshold = 10) with rich photo pixels -> forces 2-pass Tag 8!
                fillPixelBuffer(pb) { p in
                    for y in 0..<(3 * F.rows) {
                        for x in 0..<F.width {
                            if !depth8 && !photoRank && y < 64 {
                                p[y * F.width + x] = 0xC000_0000 | UInt32((x * 3) & 1023) << 20
                                    | UInt32((x + y * 7) & 1023) << 10 | UInt32((y * 11 + x / 5) & 1023)
                            } else {
                                let r = Int(128.0 + 110.0 * sin(Double(x) * 0.013 + Double(y) * 0.017))
                                let g = Int(128.0 + 110.0 * cos(Double(x) * 0.011 - Double(y) * 0.023))
                                let b = Int(128.0 + 110.0 * sin(Double(x + 2 * y) * 0.019))
                                p[y * F.width + x] = packRGB(r, g, b, depth8: depth8)
                            }
                        }
                    }
                }
                copyPixelBuffer(pb, into: srcOut)
                let f1 = try XCTUnwrap(enc.encode(pb, time: 0.1))
                XCTAssertEqual(f1.mask, 0b111)
                XCTAssertEqual(enc.lastPhotoStrips, 3)
                let c1 = try cpuDec.decode(f1)
                let g1 = try gpuDec.decode(f1)
                copyPixelBuffer(c1, into: cpuOut)
                try readGPUFrame(g1, into: gpuOut, device: device, queue: queue)
                g1.releasePin()
                XCTAssertEqual(memcmp(srcOut, cpuOut, F.pitch * F.height), 0, "2-pass photo CPU mismatch")
                XCTAssertEqual(memcmp(srcOut, gpuOut, F.pitch * F.height), 0, "2-pass photo GPU c==0 mismatch (d8=\(depth8),rank=\(photoRank))")
            }

            // 2. 4x4 smooth chroma merge GPU vs CPU bit-exact parity (both <= 2 merge and > 2 preserve vertically).
            do {
                let pb = try F.buffer(depth8: false)
                var strip = [UInt32](repeating: 0, count: F.width * F.rows)
                for y in 0..<F.rows {
                    let cy = y / 2
                    let oddCy = (cy & 1) == 1
                    for x in 0..<F.width {
                        let luma = 80 + (x * 3 + y * 5) % 100
                        let quad = (x / 4) % 4
                        let right = (x % 4) >= 2
                        // quad 0: 2x2 span == 2 (must merge all 4); quad 1: vert jump == 4, horiz == 1 (horiz only);
                        // quad 2: vert jump == 1, horiz == 5 (no merge); quad 3: smooth diagonal span == 2 (merge all 4).
                        let co: Int
                        switch quad {
                        case 0: co = 12 + (right ? 1 : 0) + (oddCy ? 1 : 0)
                        case 1: co = 12 + (right ? 1 : 0) + (oddCy ? 4 : 0)
                        case 2: co = 12 + (right ? 5 : 0) + (oddCy ? 1 : 0)
                        default: co = 20 + (right ? 2 : 0) + (oddCy ? 0 : 1)
                        }
                        let cg = 8 + (oddCy ? 1 : 0) + (right ? 1 : 0)
                        strip[y * F.width + x] = packRGB(luma - cg + co, luma + cg, luma - cg - co, depth8: false)
                    }
                }
                var cpuRecon = strip
                var rec = Data(count: F.stripBytes)
                let n = strip.withUnsafeBytes { s in
                    cpuRecon.withUnsafeMutableBytes { r in
                        rec.withUnsafeMutableBytes { o in
                            RetinaChroma.encode(s.baseAddress!, is420: true, depth8: false, mergeChroma: true,
                                                reconstructed: r.baseAddress!, output: o.baseAddress!, capacity: o.count)
                        }
                    }
                }
                XCTAssertNotNil(n)
                fillPixelBuffer(pb) { dst in
                    strip.withUnsafeBytes { s in
                        for st in 0..<F.count { memcpy(UnsafeMutableRawPointer(dst) + st * F.stripBytes, s.baseAddress!, F.stripBytes) }
                    }
                }
                let enc = RetinaEncoder(depth8: false, chroma: true, predict420: true, qualityMode: .smart420LowBandwidth)
                let gpuDec = try XCTUnwrap(RetinaGPUDecoder(device: device, queue: queue, depth8: false))
                let f0 = try XCTUnwrap(enc.encode(pb, time: 0))
                XCTAssertTrue(enc.lastEncodedOnGPU)
                XCTAssertEqual(enc.lastChromaStrips, F.count)
                let g0 = try gpuDec.decode(f0)
                try readGPUFrame(g0, into: gpuOut, device: device, queue: queue)
                g0.releasePin()
                cpuRecon.withUnsafeBytes { expected in
                    for st in 0..<F.count {
                        XCTAssertEqual(memcmp(gpuOut + st * F.stripBytes, expected.baseAddress!, F.stripBytes), 0,
                                       "GPU vs CPU 4x4 chroma merge mismatch on strip \(st)")
                    }
                }
            }

            // 3. Dark continuous-tone video (~60% flat black + smooth gradient, zero crisp edges) routes to Tag 9,
            //    while a strip with flat background + crisp 1px edge stays 0-error lossless!
            do {
                let pb = try F.buffer(depth8: false)
                fillPixelBuffer(pb) { p in
                    for y in 0..<F.height {
                        let s = y / F.rows
                        for x in 0..<F.width {
                            if s == 0 {
                                // Flat dark background + sparse crisp white text bar (flat ~98%, crispY > 0 -> MUST be lossless!)
                                let ink = (x >= 100 && x < 160 && (y % 4 == 0))
                                p[y * F.width + x] = ink ? packRGB(240, 240, 240, depth8: false) : packRGB(18, 20, 24, depth8: false)
                            } else if x < 3000 {
                                // ~58% flat pure black ocean (like jelly_60fps)
                                p[y * F.width + x] = packRGB(0, 0, 0, depth8: false)
                            } else {
                                // Smooth continuous-tone glow (changes every pixel, no sharp edges or crisp steps)
                                let env = sin(Double(x - 3000) / 2120.0 * .pi)
                                let r = Int(env * (95.0 + 70.0 * sin(Double(x) * 0.021 + Double(y) * 0.017)))
                                let g = Int(env * (110.0 + 75.0 * cos(Double(x) * 0.019 - Double(y) * 0.023)))
                                let b = Int(env * (125.0 + 80.0 * sin(Double(x + y) * 0.016)))
                                p[y * F.width + x] = packRGB(r, g, b, depth8: false)
                            }
                        }
                    }
                }
                copyPixelBuffer(pb, into: srcOut)
                let enc = RetinaEncoder(photo: true, photoRank: true, depth8: false, chroma: true,
                                        predict420: true, qualityMode: .smart420)
                let dec = RetinaDecoder(depth8: false)
                let f0 = try XCTUnwrap(enc.encode(pb, time: 0))
                XCTAssertEqual(enc.lastChromaStrips, F.count - 1, "Dark continuous-tone strips should route to Tag 9")
                let c0 = try dec.decode(f0)
                copyPixelBuffer(c0, into: cpuOut)
                XCTAssertEqual(memcmp(srcOut, cpuOut, F.stripBytes), 0, "Strip 0 sparse text on flat bg must be 0-error lossless!")
            }
        }

        /// Verifies Hybrid Adaptive CPU↔GPU switching (cold-wake demotion, CPU low-latency scroll/typing,
        /// automatic promotion on windowed video to GPU Tile-Masked Tag 9, demotion back to CPU after 8 light frames,
        /// unaligned horizontal scroll dx % 4 != 0 on vectorized GPU reconstruct, and zero drift across all decoders).
        func testHybridAdaptiveCPUAndGPUZeroDriftAndModeTransitions() throws {
            guard MTLCreateSystemDefaultDevice()?.hasUnifiedMemory == true else {
                throw XCTSkip("Requires unified-memory Apple Silicon Metal encoder")
            }
            let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
            let queue = try XCTUnwrap(device.makeCommandQueue())
            let cpuOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            let fastOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            let gpuOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            let srcOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            defer { cpuOut.deallocate(); fastOut.deallocate(); gpuOut.deallocate(); srcOut.deallocate() }

            for (depth8, cacheSlots) in [(true, 0), (false, 32)] {
                let pb = try F.buffer(depth8: depth8)
                let enc = RetinaEncoder(motionCopies: true, stripCacheSlots: cacheSlots, photo: true, photoRank: !depth8,
                                        depth8: depth8, chroma: true, predict420: true, chromaTiles: true,
                                        qualityMode: .smart420LowBandwidth)
                let cpuDec = RetinaDecoder(stripCacheSlots: cacheSlots, depth8: depth8)
                let fastDec: RetinaFastDecoder? = cacheSlots == 0 ? RetinaFastDecoder(depth8: depth8) : nil
                let gpuDec = try XCTUnwrap(RetinaGPUDecoder(device: device, queue: queue, cacheSlots: cacheSlots, depth8: depth8))

                func verifyAllDecoders(_ frame: RetinaFrame, label: String, mustMatchSource: Bool = false) throws {
                    let c = try cpuDec.decode(frame)
                    let g = try gpuDec.decode(frame)
                    copyPixelBuffer(c, into: cpuOut)
                    try readGPUFrame(g, into: gpuOut, device: device, queue: queue)
                    g.releasePin()
                    XCTAssertEqual(memcmp(cpuOut, gpuOut, F.pitch * F.height), 0, "\(label) d8=\(depth8): GPU != CPU")
                    if let fastDec {
                        let fa = try fastDec.decode(frame)
                        copyPixelBuffer(fa, into: fastOut)
                        XCTAssertEqual(memcmp(cpuOut, fastOut, F.pitch * F.height), 0, "\(label) d8=\(depth8): Fast != CPU")
                    }
                    if mustMatchSource {
                        copyPixelBuffer(pb, into: srcOut)
                        XCTAssertEqual(memcmp(srcOut, gpuOut, F.pitch * F.height), 0, "\(label) d8=\(depth8): decoded != source")
                    }
                }

                // Frame 0 (t=0): non-periodic crisp desktop text & UI cards so vscroll/hscroll motion search hits cleanly.
                fillPixelBuffer(pb) { p in
                    let bg = packRGB(26, 28, 34, depth8: depth8)
                    for y in 0..<F.height {
                        let lineId = y / 18
                        let gy = y % 18
                        for x in 0..<F.width {
                            let colId = x / 10
                            let gx = x % 10
                            let h = ((lineId &* 131) ^ (colId &* 37)) & 7
                            let stroke = (gx >= 1 && gx <= 8 && (gy == 2 + h || gy == 14 - h))
                                || (gy >= 2 && gy <= 14 && (gx == 1 + (h & 3) || gx == 8 - (h & 3)))
                            let fg = packRGB(180 + (h * 9), 140 + ((lineId * 11) & 111), 90 + ((colId * 7) & 127), depth8: depth8)
                            p[y * F.width + x] = stroke ? fg : bg
                        }
                    }
                }
                let f0 = try XCTUnwrap(enc.encode(pb, time: 0.0))
                XCTAssertTrue(enc.lastEncodedOnGPU)
                try verifyAllDecoders(f0, label: "f0", mustMatchSource: true)

                // Frame 1 (t=0.5, >120 ms idle pause): single-strip typing edit -> cold-wake guard demotes to CPU!
                fillPixelBuffer(pb) { p in
                    for y in 64..<128 {
                        for x in 200..<320 { p[y * F.width + x] = packRGB(255, 80, 120, depth8: depth8) }
                    }
                }
                let f1 = try XCTUnwrap(enc.encode(pb, time: 0.500))
                XCTAssertFalse(enc.lastEncodedOnGPU, "Cold-wake guard should run post-idle light frame on CPU")
                try verifyAllDecoders(f1, label: "f1-cold-wake", mustMatchSource: true)

                // Frame 2 (t=0.516): vertical scroll by 16 px -> stays on CPU!
                fillPixelBuffer(pb) { p in
                    memmove(p, p + 16 * F.width, (F.height - 16) * F.pitch)
                    for y in (F.height - 16)..<F.height {
                        for x in 0..<F.width { p[y * F.width + x] = packRGB((x / 8) & 255, 40, 60, depth8: depth8) }
                    }
                }
                let f2 = try XCTUnwrap(enc.encode(pb, time: 0.516))
                XCTAssertFalse(enc.lastEncodedOnGPU, "Vertical scroll should stay on low-latency CPU path")
                try verifyAllDecoders(f2, label: "f2-vscroll", mustMatchSource: true)

                // Frame 3 (t=0.532): horizontal scroll by +3 px (unaligned dx % 4 != 0!) -> tests vectorized GPU reconstruct!
                fillPixelBuffer(pb) { p in
                    for y in 0..<F.height {
                        let row = p + y * F.width
                        memmove(row, row + 3, (F.width - 3) * 4)
                        for x in (F.width - 3)..<F.width { row[x] = packRGB(90, (y * 3) & 255, 200, depth8: depth8) }
                    }
                }
                let f3 = try XCTUnwrap(enc.encode(pb, time: 0.532))
                XCTAssertFalse(enc.lastEncodedOnGPU)
                XCTAssertTrue(f3.strips.contains { s in
                    let b = (s.first == RetinaStripCache.stashTag && s.count > 3) ? 3 : 0
                    return s.count >= b + 21 && s[s.startIndex + b] == RetinaMotion.tag
                        && s.withUnsafeBytes { Int16(bigEndian: $0.loadUnaligned(fromByteOffset: b + 1, as: Int16.self)) } == 3
                }, "Expected horizontal motion records with dx=+3")
                try verifyAllDecoders(f3, label: "f3-hscroll+3", mustMatchSource: true)

                // Frame 4 (t=0.548): horizontal scroll by -7 px (negative unaligned dx!) -> tests vectorized GPU reconstruct!
                fillPixelBuffer(pb) { p in
                    for y in 0..<F.height {
                        let row = p + y * F.width
                        memmove(row + 7, row, (F.width - 7) * 4)
                        for x in 0..<7 { row[x] = packRGB((y * 5) & 255, 170, 50, depth8: depth8) }
                    }
                }
                let f4 = try XCTUnwrap(enc.encode(pb, time: 0.548))
                XCTAssertFalse(enc.lastEncodedOnGPU)
                XCTAssertTrue(f4.strips.contains { s in
                    let b = (s.first == RetinaStripCache.stashTag && s.count > 3) ? 3 : 0
                    return s.count >= b + 21 && s[s.startIndex + b] == RetinaMotion.tag
                        && s.withUnsafeBytes { Int16(bigEndian: $0.loadUnaligned(fromByteOffset: b + 1, as: Int16.self)) } == -7
                }, "Expected horizontal motion records with dx=-7")
                try verifyAllDecoders(f4, label: "f4-hscroll-7", mustMatchSource: true)

                // Frame 5 & 6 (t=0.564, 0.580): windowed 1080p video starts (17 strips x 15 tiles) -> promotes to GPU!
                let vidX0 = 10 * 128, vidX1 = 25 * 128, vidY0 = 8 * F.rows, vidY1 = 25 * F.rows
                func drawWindowedVideo(phase: Int) {
                    fillPixelBuffer(pb) { p in
                        for y in vidY0..<vidY1 {
                            for x in vidX0..<vidX1 {
                                let d = ((x &* 37 ^ y &* 91 ^ phase &* 13) & 3) - 1
                                let r = Int(128.0 + 92.0 * sin(Double(x + phase * 11) * 0.019 + Double(y) * 0.015)) + d
                                let g = Int(128.0 + 92.0 * cos(Double(x - phase * 7) * 0.017 - Double(y) * 0.021)) - d
                                let b = Int(128.0 + 92.0 * sin(Double(x + y + phase * 9) * 0.016)) + d
                                p[y * F.width + x] = packRGB(r, g, b, depth8: depth8)
                            }
                        }
                    }
                }
                drawWindowedVideo(phase: 1)
                let f5 = try XCTUnwrap(enc.encode(pb, time: 0.564))
                XCTAssertTrue(enc.lastEncodedOnGPU, "First heavy non-scroll video burst promotes same-frame to GPU without 40 ms CPU stall")
                try verifyAllDecoders(f5, label: "f5-video-promote")

                drawWindowedVideo(phase: 2)
                let f6 = try XCTUnwrap(enc.encode(pb, time: 0.580))
                XCTAssertTrue(enc.lastEncodedOnGPU, "Second video frame must stay on GPU after same-frame promotion")
                XCTAssertGreaterThanOrEqual(enc.lastChromaStrips, 15, "Promoted GPU frame must emit Tile-Masked Tag 9")
                try verifyAllDecoders(f6, label: "f6-gpu-video")

                // Frames 7..15 (9 light 1-strip typing frames at 60 Hz): demotes back to CPU after 8 light GPU frames!
                var t = 0.596
                for k in 0..<9 {
                    fillPixelBuffer(pb) { p in
                        let c = packRGB((k * 29 + 40) & 255, 220, 120, depth8: depth8)
                        for y in 64..<128 {
                            for x in (400 + k * 8)..<(440 + k * 8) { p[y * F.width + x] = c }
                        }
                    }
                    let fk = try XCTUnwrap(enc.encode(pb, time: t))
                    try verifyAllDecoders(fk, label: "f-light-\(k)")
                    if k == 8 {
                        XCTAssertFalse(enc.lastEncodedOnGPU, "Should demote back to CPU after 8 light GPU frames")
                    }
                    t += 0.016
                }

                // Final frame: live upgrade to lossless444 -> refreshes all chroma strips cleanly to exact source!
                enc.setQualityMode(.lossless444)
                let fFinal = try XCTUnwrap(enc.encode(pb, time: t))
                try verifyAllDecoders(fFinal, label: "f-lossless-upgrade", mustMatchSource: true)
            }
        }

        func testGPUEncodePolicyContentionBackoffAndRecovery() {
            var policy = RetinaGPUEncodePolicy()
            XCTAssertTrue(policy.useGPU())
            XCTAssertFalse(policy.isContended(vsCPU: 4.0))

            // Active healthy frames (~3.5 ms) are never contended.
            var t = 1.0
            for _ in 0..<5 {
                policy.record(ms: 3.5, failed: false, now: t)
                t += 0.016
            }
            XCTAssertTrue(policy.usingGPU)
            XCTAssertFalse(policy.isContended(vsCPU: 4.0))

            // Elevated GPU contention (~8.0 ms vs 4.5 ms CPU) triggers soft contention hint before hard fallback.
            for _ in 0..<12 {
                policy.record(ms: 8.5, failed: false, now: t)
                t += 0.016
            }
            XCTAssertTrue(policy.usingGPU)
            XCTAssertTrue(policy.isContended(vsCPU: 4.5, now: t))
            XCTAssertFalse(policy.isContended(vsCPU: 7.0, now: t))
            // Soft contention auto-expires after 750 ms of GPU inactivity so GPU can never freeze permanently.
            XCTAssertFalse(policy.isContended(vsCPU: 4.5, now: t + 0.80))

            // High gpuMs (> 9.5 ms) also triggers soft contention immediately, and auto-expires after > 750 ms.
            for _ in 0..<12 {
                policy.record(ms: 10.5, failed: false, now: t)
                t += 0.016
            }
            XCTAssertTrue(policy.isContended(vsCPU: 9.0, now: t))
            XCTAssertFalse(policy.isContended(vsCPU: 9.0, now: t + 0.80))

            // 5 consecutive active frames > 14 ms trigger hard CPU fallback.
            for _ in 0..<5 {
                policy.record(ms: 15.5, failed: false, now: t)
                t += 0.016
            }
            XCTAssertFalse(policy.usingGPU)

            // Backoff skips 59 frames, then probes with 2 consecutive frames (wake + warm measure <= 9 ms).
            for _ in 0..<59 { XCTAssertFalse(policy.useGPU()) }
            XCTAssertTrue(policy.useGPU())
            policy.record(ms: 25.0, failed: false, now: t + 1.0) // idle wake: ignored, not penalized
            XCTAssertTrue(policy.useGPU())
            policy.record(ms: 4.0, failed: false, now: t + 1.016) // warm probe <= 9 ms -> recovers!
            XCTAssertTrue(policy.usingGPU)
        }

        /// Verifies native Metal 4 (`MTL4CommandQueue` + concurrent waves + explicit residency) matches Metal 3
        /// bit-for-bit across lossless photo/rank, Smart 4:2:0 Low-BW, tile-masked chroma, scroll motion, strip cache,
        /// `syncRawPrev` unified blit, and direct DR20 wire packing.
        func testMetal4BitExactWithMetal3AcrossAllModes() throws {
            let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
            guard #available(macOS 26.0, *), device.supportsFamily(.metal4) else {
                throw XCTSkip("Requires macOS 26+ and a Metal 4 GPU")
            }
            let m4 = try XCTUnwrap(RetinaGPUEncoder(preferMetal4: true))
            let m3 = try XCTUnwrap(RetinaGPUEncoder(preferMetal4: false))
            XCTAssertTrue(m4.usesMetal4, "Expected native Metal 4 backend")
            XCTAssertFalse(m3.usesMetal4, "Expected Metal 3 fallback backend")

            let frameBytes = F.stripBytes * F.count
            func allocAligned() -> UnsafeMutableRawPointer {
                var p: UnsafeMutableRawPointer?
                XCTAssertEqual(posix_memalign(&p, 16384, frameBytes), 0)
                return p!
            }
            let prev4 = allocAligned(), next4 = allocAligned(), raw4 = allocAligned()
            let prev3 = allocAligned(), next3 = allocAligned(), raw3 = allocAligned()
            defer {
                free(prev4); free(next4); free(raw4)
                free(prev3); free(next3); free(raw3)
            }
            let wire4 = try XCTUnwrap(device.makeBuffer(length: 16 << 20, options: .storageModeShared))
            let wire3 = try XCTUnwrap(device.makeBuffer(length: 16 << 20, options: .storageModeShared))

            func assertIdentical(
                pixel: CVPixelBuffer, hasPrev: Bool, depth8: Bool, photoRank: Bool,
                chroma: Bool, mode: RetinaQualityMode, syncRawPrev: Bool,
                cache4: HostStripCache?, cache3: HostStripCache?, label: String
            ) throws {
                let skip = [Bool](repeating: false, count: F.count)
                let r4 = try XCTUnwrap(m4.runFrame(
                    pixel: pixel, diffSrc: prev4, prevRef: prev4, nextRef: next4, rawPrev: raw4,
                    cache: cache4, hasPrev: hasPrev, depth8: depth8, motionCopies: true,
                    photoEnabled: true, photoRank: photoRank, chromaEnabled: chroma,
                    predict420: true, chromaTiles: true, qualityMode: mode,
                    lastMask: hasPrev ? F.fullMask : 0, forcedChangedMask: 0,
                    prevChromaMask: 0, eligibleStashMask: 0, frameNumber: 42,
                    recentScrolls: [], skipMotion: skip, wireOutBuffer: wire4, syncRawPrev: syncRawPrev
                ), "\(label): M4 runFrame returned nil")
                let r3 = try XCTUnwrap(m3.runFrame(
                    pixel: pixel, diffSrc: prev3, prevRef: prev3, nextRef: next3, rawPrev: raw3,
                    cache: cache3, hasPrev: hasPrev, depth8: depth8, motionCopies: true,
                    photoEnabled: true, photoRank: photoRank, chromaEnabled: chroma,
                    predict420: true, chromaTiles: true, qualityMode: mode,
                    lastMask: hasPrev ? F.fullMask : 0, forcedChangedMask: 0,
                    prevChromaMask: 0, eligibleStashMask: 0, frameNumber: 42,
                    recentScrolls: [], skipMotion: skip, wireOutBuffer: wire3, syncRawPrev: syncRawPrev
                ), "\(label): M3 runFrame returned nil")

                XCTAssertEqual(r4.wirePacked, r3.wirePacked, "\(label): wirePacked mismatch")
                XCTAssertEqual(r4.wireTotalBytes, r3.wireTotalBytes, "\(label): wireTotalBytes mismatch")
                XCTAssertEqual(r4.hint.hintX, r3.hint.hintX, "\(label): hintX mismatch")
                XCTAssertEqual(r4.hint.hintY, r3.hint.hintY, "\(label): hintY mismatch")
                for s in 0..<F.count {
                    XCTAssertEqual(r4.stripInfo[s].changed, r3.stripInfo[s].changed, "\(label) s=\(s) changed")
                    XCTAssertEqual(r4.stripInfo[s].fpLo, r3.stripInfo[s].fpLo, "\(label) s=\(s) fpLo")
                    XCTAssertEqual(r4.stripInfo[s].fpHi, r3.stripInfo[s].fpHi, "\(label) s=\(s) fpHi")
                    XCTAssertEqual(r4.reuseSlots[s], r3.reuseSlots[s], "\(label) s=\(s) reuseSlot")
                    XCTAssertEqual(r4.plans[s].route, r3.plans[s].route, "\(label) s=\(s) route")
                    XCTAssertEqual(r4.plans[s].dx, r3.plans[s].dx, "\(label) s=\(s) dx")
                    XCTAssertEqual(r4.plans[s].dy, r3.plans[s].dy, "\(label) s=\(s) dy")
                    XCTAssertEqual(r4.plans[s].dirtyLo, r3.plans[s].dirtyLo, "\(label) s=\(s) dirtyLo")
                    XCTAssertEqual(r4.plans[s].dirtyHi, r3.plans[s].dirtyHi, "\(label) s=\(s) dirtyHi")
                    XCTAssertEqual(r4.compactSizes[s], r3.compactSizes[s], "\(label) s=\(s) compactSize")
                    let sz = Int(r4.compactSizes[s])
                    if sz > 0 {
                        XCTAssertEqual(memcmp(r4.compactOut + s * F.stripBytes, r3.compactOut + s * F.stripBytes, sz), 0,
                                       "\(label) s=\(s) compactOut bytes differ")
                    }
                }
                if r4.wirePacked && r4.wireTotalBytes > 0 {
                    XCTAssertEqual(memcmp(wire4.contents(), wire3.contents(), r4.wireTotalBytes), 0,
                                   "\(label): packed DR20 wire bytes differ")
                }
                XCTAssertEqual(memcmp(next4, next3, frameBytes), 0, "\(label): nextRef differs")
                XCTAssertEqual(memcmp(raw4, raw3, frameBytes), 0, "\(label): rawPrev differs")
            }

            // Test both RGB10 (rank + photo + chroma) and RGB8 (Smart 4:2:0 Low-BW + tile-masked chroma + motion + syncRawPrev).
            for depth8 in [false, true] {
                let pb = try F.buffer(depth8: depth8)
                // Frame A: mixed desktop strips (0..14) + smooth video strips (15..44)
                fillPixelBuffer(pb) { p in
                    for y in 0..<F.height {
                        let s = y / F.rows
                        for x in 0..<F.width {
                            if s < 15 {
                                let stroke = (x % 23 == 0 && (y % 16) < 10)
                                p[y * F.width + x] = stroke ? packRGB(20, 20, 20, depth8: depth8) : packRGB(245, 245, 248, depth8: depth8)
                            } else {
                                let r = Int(128.0 + 100.0 * sin(Double(x) * 0.011 + Double(y) * 0.008))
                                let g = Int(128.0 + 100.0 * cos(Double(x) * 0.009 - Double(y) * 0.013))
                                let b = Int(128.0 + 100.0 * sin(Double(x + y) * 0.007))
                                p[y * F.width + x] = packRGB(r, g, b, depth8: depth8)
                            }
                        }
                    }
                }
                let cache4 = try XCTUnwrap(HostStripCache(slots: 16)), cache3 = try XCTUnwrap(HostStripCache(slots: 16))
                memset(prev4, 0, frameBytes); memset(next4, 0, frameBytes); memset(raw4, 0, frameBytes)
                memset(prev3, 0, frameBytes); memset(next3, 0, frameBytes); memset(raw3, 0, frameBytes)

                // 1) Initial full-frame encode with mixed text/photo + Smart 4:2:0 Low-BW (exercises Wave A + Wave B + rankHist + ycocgPrep + chroma + photo + compact + packWire!)
                try assertIdentical(pixel: pb, hasPrev: false, depth8: depth8, photoRank: !depth8,
                                    chroma: true, mode: .smart420LowBandwidth, syncRawPrev: false,
                                    cache4: cache4, cache3: cache3, label: "d8=\(depth8)-mixed-f0")

                // Commit strip 2 into both caches and promote next -> prev
                let fp2 = RetinaStripCache.fingerprint(UnsafeRawPointer(next4 + 2 * F.stripBytes), pitch: F.pitch)
                cache4.commit(slot: 0, from: next4 + 2 * F.stripBytes, fingerprint: fp2, originStrip: 2)
                cache3.commit(slot: 0, from: next3 + 2 * F.stripBytes, fingerprint: fp2, originStrip: 2)
                memcpy(prev4, next4, frameBytes); memcpy(prev3, next3, frameBytes)
                memset(raw4, 0x55, frameBytes); memset(raw3, 0x55, frameBytes)

                // 2) Windowed tile-masked video + syncRawPrev unified blit + scroll-motion strips
                fillPixelBuffer(pb) { p in
                    // Mutate a 10-tile window in strips 20..35 (triggers route 9 tile-masked chroma)
                    for y in (20 * F.rows)..<(35 * F.rows) {
                        for x in (8 * 128)..<(18 * 128) {
                            let r = Int(128.0 + 95.0 * sin(Double(x + 37) * 0.017 + Double(y) * 0.014))
                            let g = Int(128.0 + 95.0 * cos(Double(x - 19) * 0.013 - Double(y) * 0.019))
                            let b = Int(128.0 + 95.0 * sin(Double(x + y + 51) * 0.015))
                            p[y * F.width + x] = packRGB(r, g, b, depth8: depth8)
                        }
                    }
                    // Mutate 2 tiles in strip 5 (triggers route 1 motionPack)
                    for y in (5 * F.rows)..<(6 * F.rows) {
                        for x in 0..<256 { p[y * F.width + x] = packRGB(230, 50, 120, depth8: depth8) }
                    }
                }
                try assertIdentical(pixel: pb, hasPrev: true, depth8: depth8, photoRank: !depth8,
                                    chroma: true, mode: .smart420LowBandwidth, syncRawPrev: true,
                                    cache4: cache4, cache3: cache3, label: "d8=\(depth8)-windowed-syncRawPrev")

                // 3) Smart 4:2:2 + Lossless 4:4:4 photoRank check
                try assertIdentical(pixel: pb, hasPrev: false, depth8: depth8, photoRank: !depth8,
                                    chroma: true, mode: .smart422, syncRawPrev: false,
                                    cache4: nil, cache3: nil, label: "d8=\(depth8)-smart422")
                try assertIdentical(pixel: pb, hasPrev: false, depth8: depth8, photoRank: !depth8,
                                    chroma: false, mode: .lossless444, syncRawPrev: false,
                                    cache4: nil, cache3: nil, label: "d8=\(depth8)-lossless-photo")
            }

            // Quick warm benchmark: 15 full-5K RGB8 smart420LowBandwidth frames on Metal 4 vs Metal 3.
            let benchPB = try F.buffer(depth8: true)
            fillPixelBuffer(benchPB) { p in
                for y in 0..<F.height {
                    for x in 0..<F.width {
                        let r = Int(128.0 + 100.0 * sin(Double(x) * 0.013 + Double(y) * 0.009))
                        let g = Int(128.0 + 100.0 * cos(Double(x) * 0.011 - Double(y) * 0.015))
                        let b = Int(128.0 + 100.0 * sin(Double(x + y) * 0.008))
                        p[y * F.width + x] = packRGB(r, g, b, depth8: true)
                    }
                }
            }
            let skip = [Bool](repeating: false, count: F.count)
            var t4 = [Double](), t3 = [Double]()
            for iter in 0..<15 {
                let s4 = DispatchTime.now().uptimeNanoseconds
                _ = m4.runFrame(pixel: benchPB, diffSrc: prev4, prevRef: prev4, nextRef: next4, rawPrev: raw4,
                                cache: nil, hasPrev: false, depth8: true, motionCopies: true,
                                photoEnabled: true, photoRank: false, chromaEnabled: true,
                                predict420: true, chromaTiles: true, qualityMode: .smart420LowBandwidth,
                                lastMask: 0, forcedChangedMask: 0, prevChromaMask: 0, eligibleStashMask: 0,
                                frameNumber: UInt64(iter), recentScrolls: [], skipMotion: skip, wireOutBuffer: wire4)
                let e4 = Double(DispatchTime.now().uptimeNanoseconds - s4) / 1e6

                let s3 = DispatchTime.now().uptimeNanoseconds
                _ = m3.runFrame(pixel: benchPB, diffSrc: prev3, prevRef: prev3, nextRef: next3, rawPrev: raw3,
                                cache: nil, hasPrev: false, depth8: true, motionCopies: true,
                                photoEnabled: true, photoRank: false, chromaEnabled: true,
                                predict420: true, chromaTiles: true, qualityMode: .smart420LowBandwidth,
                                lastMask: 0, forcedChangedMask: 0, prevChromaMask: 0, eligibleStashMask: 0,
                                frameNumber: UInt64(iter), recentScrolls: [], skipMotion: skip, wireOutBuffer: wire3)
                let e3 = Double(DispatchTime.now().uptimeNanoseconds - s3) / 1e6
                if iter >= 3 { t4.append(e4); t3.append(e3) }
            }
            t4.sort(); t3.sort()
            print(String(format: "[Metal4Bench] full-5K smart420LowBW RGB8: M4 med=%.2f ms (min=%.2f) vs M3+Residency med=%.2f ms (min=%.2f)",
                         t4[t4.count / 2], t4.first ?? 0, t3[t3.count / 2], t3.first ?? 0))

            // Verify dirtyHintMask narrows GPU diff cleanly and matches full scan on touched strips.
            let smallPB = try F.buffer(depth8: true)
            fillPixelBuffer(smallPB) { p in
                for i in 0..<(F.width * F.height) { p[i] = packRGB(30, 40, 50, depth8: true) }
            }
            let encHint = RetinaEncoder(motionCopies: true, photo: true, depth8: true, chroma: true,
                                        predict420: true, chromaTiles: true, qualityMode: .smart420LowBandwidth)
            let decHint = RetinaDecoder(depth8: true)
            let initFrame = try XCTUnwrap(encHint.encode(smallPB, time: 0.0))
            _ = try decHint.decode(initFrame)
            // Mutate only strip 10 and pass exact dirtyHint = 1 << 10.
            fillPixelBuffer(smallPB) { p in
                for y in (10 * F.rows)..<(11 * F.rows) {
                    for x in 0..<256 { p[y * F.width + x] = packRGB(240, 80, 30, depth8: true) }
                }
            }
            let fHint = try XCTUnwrap(encHint.encode(smallPB, time: 0.016, dirtyHint: UInt64(1) << 10))
            XCTAssertEqual(fHint.mask, UInt64(1) << 10)
            let decOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            let expOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            defer { decOut.deallocate(); expOut.deallocate() }
            copyPixelBuffer(try decHint.decode(fHint), into: decOut)
            copyPixelBuffer(smallPB, into: expOut)
            XCTAssertEqual(memcmp(decOut, expOut, F.pitch * F.height), 0, "dirtyHint strip-10 decode mismatch")

            // Now mutate strip 20 while intentionally passing a WRONG dirtyHint (1 << 5) during initial 5-frame
            // verification window -> encoder MUST detect missed strip, still emit strip 20, and auto-disable dirty hints!
            fillPixelBuffer(smallPB) { p in
                for y in (20 * F.rows)..<(21 * F.rows) {
                    for x in 0..<256 { p[y * F.width + x] = packRGB(50, 240, 90, depth8: true) }
                }
            }
            let fRecover = try XCTUnwrap(encHint.encode(smallPB, time: 0.032, dirtyHint: UInt64(1) << 5))
            XCTAssertEqual(fRecover.mask, UInt64(1) << 20, "Verification scan must catch missed strip 20")
            copyPixelBuffer(try decHint.decode(fRecover), into: decOut)
            copyPixelBuffer(smallPB, into: expOut)
            XCTAssertEqual(memcmp(decOut, expOut, F.pitch * F.height), 0, "Post-recovery decode mismatch")
        }

        /// Verifies Dirty-Strip Blit `RetinaGPUPresenter` across two recycled IOSurface drawables (ping-pong),
        /// covering partial strip updates, HUD strip invalidation/erasure, frame skips, and both RGB8 & RGB10.
        func testDirtyStripBlitPresenterBitExactAcrossPingPongDrawablesAndHUD() throws {
            let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
            let queue = try XCTUnwrap(device.makeCommandQueue())
            let refOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            let texOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            defer { refOut.deallocate(); texOut.deallocate() }

            func makeIOSurfaceDrawable(depth8: Bool) throws -> (surface: IOSurfaceRef, texture: MTLTexture) {
                let props: [CFString: Any] = [
                    kIOSurfaceWidth: F.width,
                    kIOSurfaceHeight: F.height,
                    kIOSurfaceBytesPerElement: 4,
                    kIOSurfaceBytesPerRow: F.pitch,
                    kIOSurfacePixelFormat: F.pixelFormat(depth8: depth8),
                    kIOSurfaceIsGlobal: true,
                ]
                let surface = try XCTUnwrap(IOSurfaceCreate(props as CFDictionary))
                XCTAssertNotEqual(IOSurfaceGetID(surface), 0)
                let desc = MTLTextureDescriptor.texture2DDescriptor(
                    pixelFormat: depth8 ? .bgra8Unorm : .bgr10a2Unorm,
                    width: F.width, height: F.height, mipmapped: false)
                desc.usage = [.renderTarget, .shaderRead]
                desc.storageMode = .shared
                let tex = try XCTUnwrap(device.makeTexture(descriptor: desc, iosurface: surface, plane: 0))
                return (surface, tex)
            }

            func presentAndRead(_ presenter: RetinaGPUPresenter, frame: RetinaGPUFrame, to tex: MTLTexture,
                                hudMask: UInt64 = 0, paintHUDStrip0: Bool = false) throws {
                let staging = try XCTUnwrap(device.makeBuffer(length: F.pitch * F.height, options: .storageModeShared))
                let cb = try XCTUnwrap(queue.makeCommandBuffer())
                XCTAssertTrue(presenter.encode(frame, to: tex, in: cb, hudStripMask: hudMask))
                if paintHUDStrip0 {
                    // Simulate HUD blitting pixels into strip 0 after presentation.
                    let marker = try XCTUnwrap(device.makeBuffer(length: 256 * 4, options: .storageModeShared))
                    memset(marker.contents(), 0xAA, 256 * 4)
                    let b = try XCTUnwrap(cb.makeBlitCommandEncoder())
                    b.copy(from: marker, sourceOffset: 0, sourceBytesPerRow: 256 * 4, sourceBytesPerImage: 256 * 4,
                           sourceSize: MTLSize(width: 256, height: 1, depth: 1),
                           to: tex, destinationSlice: 0, destinationLevel: 0, destinationOrigin: MTLOrigin(x: 24, y: 12, z: 0))
                    b.endEncoding()
                }
                let rb = try XCTUnwrap(cb.makeBlitCommandEncoder())
                rb.copy(from: tex, sourceSlice: 0, sourceLevel: 0, sourceOrigin: .init(x: 0, y: 0, z: 0),
                        sourceSize: .init(width: F.width, height: F.height, depth: 1),
                        to: staging, destinationOffset: 0, destinationBytesPerRow: F.pitch, destinationBytesPerImage: staging.length)
                rb.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                XCTAssertEqual(cb.status, .completed)
                memcpy(texOut, staging.contents(), F.pitch * F.height)
            }

            let savedDirtyBlit = RetinaGPUPresenter.dirtyBlitEnabled
            RetinaGPUPresenter.dirtyBlitEnabled = true
            defer { RetinaGPUPresenter.dirtyBlitEnabled = savedDirtyBlit }

            for depth8 in [true, false] {
                let presenter = try XCTUnwrap(RetinaGPUPresenter(device: device))
                let drawA = try makeIOSurfaceDrawable(depth8: depth8)
                let drawB = try makeIOSurfaceDrawable(depth8: depth8)
                let pb = try F.buffer(depth8: depth8)
                let enc = RetinaEncoder(motionCopies: true, photo: true, photoRank: !depth8, depth8: depth8)
                let gpuDec = try XCTUnwrap(RetinaGPUDecoder(device: device, queue: queue, depth8: depth8))

                // Frame 0: full 45 strips -> drawA (45 strips).
                fillPixelBuffer(pb) { p in
                    for y in 0..<F.height {
                        let s = y / F.rows
                        let v = packRGB((s * 5 + 10) & 255, (s * 3 + 40) & 255, 100, depth8: depth8)
                        for x in 0..<F.width { p[y * F.width + x] = v }
                    }
                }
                let g0 = try gpuDec.decode(try XCTUnwrap(enc.encode(pb, time: 0.0)))
                try readGPUFrame(g0, into: refOut, device: device, queue: queue)
                try presentAndRead(presenter, frame: g0, to: drawA.texture)
                XCTAssertTrue(presenter.lastUsedDirtyBlit)
                XCTAssertEqual(presenter.lastBlitStrips, F.count)
                XCTAssertEqual(memcmp(refOut, texOut, F.pitch * F.height), 0, "d8=\(depth8) f0 mismatch")
                g0.releasePin()

                // Frame 1: mutate strips 3 and 20 -> drawB (unseen drawable -> 45 strips).
                fillPixelBuffer(pb) { p in
                    for s in [3, 20] {
                        for y in (s * F.rows)..<((s + 1) * F.rows) {
                            for x in 0..<F.width { p[y * F.width + x] = packRGB(200, (x + y) & 255, 50, depth8: depth8) }
                        }
                    }
                }
                let g1 = try gpuDec.decode(try XCTUnwrap(enc.encode(pb, time: 0.2)))
                try readGPUFrame(g1, into: refOut, device: device, queue: queue)
                try presentAndRead(presenter, frame: g1, to: drawB.texture)
                XCTAssertEqual(presenter.lastBlitStrips, F.count)
                XCTAssertEqual(memcmp(refOut, texOut, F.pitch * F.height), 0, "d8=\(depth8) f1 mismatch")
                g1.releasePin()

                // Frame 2: mutate strip 10 -> drawA (at f0, needs f1{3,20} | f2{10} = 3 strips!).
                fillPixelBuffer(pb) { p in
                    for y in (10 * F.rows)..<(11 * F.rows) {
                        for x in 0..<F.width { p[y * F.width + x] = packRGB(40, 230, (x / 4) & 255, depth8: depth8) }
                    }
                }
                let g2 = try gpuDec.decode(try XCTUnwrap(enc.encode(pb, time: 0.216)))
                try readGPUFrame(g2, into: refOut, device: device, queue: queue)
                try presentAndRead(presenter, frame: g2, to: drawA.texture)
                XCTAssertEqual(presenter.lastBlitStrips, 3, "drawA should blit only union of strips {3, 10, 20}")
                XCTAssertEqual(memcmp(refOut, texOut, F.pitch * F.height), 0, "d8=\(depth8) f2 dirty-blit mismatch")
                g2.releasePin()

                // Frame 3: mutate strip 30 -> drawB WITH HUD covering strips 0..2 (paint synthetic HUD marker into strip 0).
                fillPixelBuffer(pb) { p in
                    for y in (30 * F.rows)..<(31 * F.rows) {
                        for x in 0..<F.width { p[y * F.width + x] = packRGB(180, 90, 240, depth8: depth8) }
                    }
                }
                let g3 = try gpuDec.decode(try XCTUnwrap(enc.encode(pb, time: 0.232)))
                try presentAndRead(presenter, frame: g3, to: drawB.texture, hudMask: 0b111, paintHUDStrip0: true)
                XCTAssertEqual(presenter.lastBlitStrips, 2, "drawB should blit strips {10, 30}")
                g3.releasePin()

                // Frame 4: mutate strip 40 -> drawA (HUD off).
                fillPixelBuffer(pb) { p in
                    for y in (40 * F.rows)..<(41 * F.rows) {
                        for x in 0..<F.width { p[y * F.width + x] = packRGB(10, 120, 250, depth8: depth8) }
                    }
                }
                let g4 = try gpuDec.decode(try XCTUnwrap(enc.encode(pb, time: 0.248)))
                try readGPUFrame(g4, into: refOut, device: device, queue: queue)
                try presentAndRead(presenter, frame: g4, to: drawA.texture, hudMask: 0)
                XCTAssertEqual(presenter.lastBlitStrips, 2, "drawA should blit strips {30, 40}")
                XCTAssertEqual(memcmp(refOut, texOut, F.pitch * F.height), 0, "d8=\(depth8) f4 mismatch")
                g4.releasePin()

                // Frame 5: mutate strip 41 -> drawB (HUD off; MUST also refresh old HUD strips 0..2 so marker is erased!).
                fillPixelBuffer(pb) { p in
                    for y in (41 * F.rows)..<(42 * F.rows) {
                        for x in 0..<F.width { p[y * F.width + x] = packRGB(250, 250, 20, depth8: depth8) }
                    }
                }
                let g5 = try gpuDec.decode(try XCTUnwrap(enc.encode(pb, time: 0.264)))
                try readGPUFrame(g5, into: refOut, device: device, queue: queue)
                try presentAndRead(presenter, frame: g5, to: drawB.texture, hudMask: 0)
                XCTAssertEqual(presenter.lastBlitStrips, 5, "drawB must blit old HUD {0,1,2} + changed {40,41}")
                XCTAssertEqual(memcmp(refOut, texOut, F.pitch * F.height), 0, "d8=\(depth8) f5 HUD erase mismatch")
                g5.releasePin()

                // Frame 6 & 7: skip presenting f6 (gap!) -> presenting f7 on drawA MUST conservatively blit all 45 strips!
                fillPixelBuffer(pb) { p in
                    for y in (5 * F.rows)..<(6 * F.rows) {
                        for x in 0..<F.width { p[y * F.width + x] = packRGB(99, 199, 49, depth8: depth8) }
                    }
                }
                let g6 = try gpuDec.decode(try XCTUnwrap(enc.encode(pb, time: 0.280)))
                g6.releasePin()
                fillPixelBuffer(pb) { p in
                    for y in (6 * F.rows)..<(7 * F.rows) {
                        for x in 0..<F.width { p[y * F.width + x] = packRGB(199, 49, 99, depth8: depth8) }
                    }
                }
                let g7 = try gpuDec.decode(try XCTUnwrap(enc.encode(pb, time: 0.296)))
                try readGPUFrame(g7, into: refOut, device: device, queue: queue)
                try presentAndRead(presenter, frame: g7, to: drawA.texture, hudMask: 0)
                XCTAssertEqual(presenter.lastBlitStrips, F.count, "Skipped frame must trigger conservative full blit")
                XCTAssertEqual(memcmp(refOut, texOut, F.pitch * F.height), 0, "d8=\(depth8) f7 gap catch-up mismatch")
                g7.releasePin()

                // Verify RetinaHUD.stripMask(for:) reports 0 when empty and non-zero strips when shown.
                let hud = RetinaHUD(device: device)
                XCTAssertEqual(hud.stripMask(for: drawA.texture), 0)
                let exp = expectation(description: "hud-ready-\(depth8)")
                hud.onChange = { exp.fulfill() }
                hud.show([RetinaHUD.Line([RetinaHUD.Span("60 fps   8.2 ms", .good)], large: true)],
                         format: drawA.texture.pixelFormat, scale: 2)
                wait(for: [exp], timeout: 5)
                let m = hud.stripMask(for: drawA.texture)
                XCTAssertNotEqual(m, 0)
                XCTAssertEqual(m & ~F.fullMask, 0)
            }
        }

        /// Verifies the 3-buffer VRAM reference ring in `RetinaGPUDecoder` stays bit-exact across 15 partial-strip
        /// frames while 2 decoded frames remain pinned simultaneously, and verifies `RetinaEncoder.keepGPUWarm()`.
        func testThreeBufferGPUDecoderRingAndMetal4KeepWarm() throws {
            let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
            let queue = try XCTUnwrap(device.makeCommandQueue())
            let cpuOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            let gpuOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            defer { cpuOut.deallocate(); gpuOut.deallocate() }

            let pb = try F.buffer(depth8: true)
            let enc = RetinaEncoder(motionCopies: true, stripCacheSlots: 32, photo: true, photoRank: false,
                                    depth8: true, chroma: true, predict420: true, chromaTiles: true,
                                    qualityMode: .smart420LowBandwidth)
            let cpuDec = RetinaDecoder(stripCacheSlots: 32, depth8: true)
            let gpuDec = try XCTUnwrap(RetinaGPUDecoder(device: device, queue: queue, cacheSlots: 32, depth8: true))

            fillPixelBuffer(pb) { p in
                for y in 0..<F.height {
                    for x in 0..<F.width {
                        p[y * F.width + x] = packRGB((x / 10) & 255, (y / 12) & 255, ((x ^ y) / 16) & 255, depth8: true)
                    }
                }
            }

            var pinned = [RetinaGPUFrame]()
            var expectedCPU = [Data]()
            var t = 0.0
            for step in 0..<15 {
                if step > 0 {
                    // Mutate 2 disjoint strips per frame so staleMasks carry spans 2+ frames across the 3-buffer ring.
                    let sA = (step * 3) % F.count
                    let sB = (step * 7 + 1) % F.count
                    fillPixelBuffer(pb) { p in
                        for s in [sA, sB] {
                            for y in (s * F.rows)..<((s + 1) * F.rows) {
                                for x in 0..<F.width {
                                    p[y * F.width + x] = packRGB((x / 5 + step * 17) & 255, (y + step * 29) & 255, (step * 43) & 255, depth8: true)
                                }
                            }
                        }
                    }
                }
                if step == 5 {
                    t += 1.0
                    enc.keepGPUWarm(time: t)
                }
                t += 0.016
                let wire = try XCTUnwrap(enc.encode(pb, time: t))
                let c = try cpuDec.decode(wire)
                copyPixelBuffer(c, into: cpuOut)
                expectedCPU.append(Data(bytes: cpuOut, count: F.pitch * F.height))

                // Decode while up to 2 prior frames are STILL pinned (impossible with a 2-buffer ring -> would deadlock!).
                let g = try gpuDec.decode(wire)
                pinned.append(g)
                if pinned.count == 3 {
                    let oldest = pinned.removeFirst()
                    let exp = expectedCPU.removeFirst()
                    try readGPUFrame(oldest, into: gpuOut, device: device, queue: queue)
                    exp.withUnsafeBytes { raw in
                        XCTAssertEqual(memcmp(raw.baseAddress!, gpuOut, F.pitch * F.height), 0, "3-buffer ring mismatch at step \(step)")
                    }
                    oldest.releasePin()
                }
            }
            while !pinned.isEmpty {
                let f = pinned.removeFirst()
                let exp = expectedCPU.removeFirst()
                try readGPUFrame(f, into: gpuOut, device: device, queue: queue)
                exp.withUnsafeBytes { raw in
                    XCTAssertEqual(memcmp(raw.baseAddress!, gpuOut, F.pitch * F.height), 0, "3-buffer ring tail mismatch")
                }
                f.releasePin()
            }
        }

        func testPureScrollDoesNotTrapOnGPUAndKeepWarmMinGapIsBitExact() throws {
            guard MTLCreateSystemDefaultDevice()?.hasUnifiedMemory == true else {
                throw XCTSkip("Requires unified-memory Apple Silicon Metal encoder")
            }
            let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
            let queue = try XCTUnwrap(device.makeCommandQueue())
            let cpuOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            let gpuOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            let srcOut = UnsafeMutableRawPointer.allocate(byteCount: F.pitch * F.height, alignment: 16384)
            defer { cpuOut.deallocate(); gpuOut.deallocate(); srcOut.deallocate() }

            let pb = try F.buffer(depth8: true)
            let enc = RetinaEncoder(motionCopies: true, stripCacheSlots: 32, photo: true, photoRank: false,
                                    depth8: true, chroma: true, predict420: true, chromaTiles: true,
                                    qualityMode: .smart420LowBandwidth)
            let cpuDec = RetinaDecoder(stripCacheSlots: 32, depth8: true)
            let gpuDec = try XCTUnwrap(RetinaGPUDecoder(device: device, queue: queue, cacheSlots: 32, depth8: true))

            enc.cpuTimingSample = { _, _ in (1.5, 2.0) }

            // Crisp desktop text/UI pattern.
            fillPixelBuffer(pb) { p in
                let bg = packRGB(28, 30, 36, depth8: true)
                for y in 0..<F.height {
                    let lineId = y / 18, gy = y % 18
                    for x in 0..<F.width {
                        let colId = x / 10, gx = x % 10
                        let h = ((lineId &* 131) ^ (colId &* 37)) & 7
                        let stroke = (gx >= 1 && gx <= 8 && (gy == 2 + h || gy == 14 - h))
                        p[y * F.width + x] = stroke ? packRGB(210, 215, 225, depth8: true) : bg
                    }
                }
            }

            let f0 = try XCTUnwrap(enc.encode(pb, time: 0.0))
            _ = try cpuDec.decode(f0)
            try gpuDec.decode(f0).releasePin()

            // Post-idle 1-strip edit demotes cleanly to CPU.
            fillPixelBuffer(pb) { p in
                for y in 64..<128 {
                    for x in 100..<240 { p[y * F.width + x] = packRGB(240, 200, 90, depth8: true) }
                }
            }
            let f1 = try XCTUnwrap(enc.encode(pb, time: 0.500))
            XCTAssertFalse(enc.lastEncodedOnGPU)
            _ = try cpuDec.decode(f1)
            try gpuDec.decode(f1).releasePin()

            // Continuous pure vertical scrolls with keepGPUWarm(minGap: 0.9) stay on CPU and remain byte-exact.
            let scrollBg = packRGB(28, 30, 36, depth8: true)
            let scrollFg = packRGB(210, 215, 225, depth8: true)
            var t = 0.516
            for step in 0..<10 {
                fillPixelBuffer(pb) { p in
                    memmove(p, p + 16 * F.width, (F.height - 16) * F.pitch)
                    for y in (F.height - 16)..<F.height {
                        let vy = y + (step + 1) * 16
                        let lineId = vy / 18, gy = vy % 18
                        for x in 0..<F.width {
                            let colId = x / 10, gx = x % 10
                            let h = ((lineId &* 131) ^ (colId &* 37)) & 7
                            let stroke = (gx >= 1 && gx <= 8 && (gy == 2 + h || gy == 14 - h))
                            p[y * F.width + x] = stroke ? scrollFg : scrollBg
                        }
                    }
                }
                let f = try XCTUnwrap(enc.encode(pb, time: t))
                XCTAssertFalse(enc.lastEncodedOnGPU, "Pure scroll step \(step) should stay on fast CPU path")
                XCTAssertEqual(enc.lastPhotoStrips, 0)
                XCTAssertEqual(enc.lastChromaStrips, 0)
                enc.keepGPUWarm(time: t, minGap: 0.9)

                let c = try cpuDec.decode(f)
                let g = try gpuDec.decode(f)
                copyPixelBuffer(c, into: cpuOut)
                try readGPUFrame(g, into: gpuOut, device: device, queue: queue)
                g.releasePin()
                copyPixelBuffer(pb, into: srcOut)
                XCTAssertEqual(memcmp(cpuOut, gpuOut, F.pitch * F.height), 0, "GPU != CPU at scroll step \(step)")
                XCTAssertEqual(memcmp(srcOut, gpuOut, F.pitch * F.height), 0, "Decoded != source at scroll step \(step)")
                t += 0.016
            }
        }
    }
#endif
