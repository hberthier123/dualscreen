#if os(macOS)
    import Foundation
    @testable import Media
    import Metal
    import XCTest

    final class RetinaIncomingPhotoPlaneTests: XCTestCase {
        private typealias F = RetinaFrame

        /// Independently varying low bits make large Tag 8 records. Each strip has its own identity
        /// so an incorrect ordinal or a stale staging region produces observable pixel differences.
        private struct PhotoStrip {
            let raw: Data
            let photo: Data

            init(seed: Int) throws {
                var pixels = Data(count: F.stripBytes)
                pixels.withUnsafeMutableBytes { (dst: UnsafeMutableRawBufferPointer) in
                    let words = dst.bindMemory(to: UInt32.self)
                    var rng = UInt32(seed + 1) &* 0x9e37_79b9
                    let tint = UInt32((seed * 5) % 192)
                    for i in words.indices {
                        rng ^= rng << 13
                        rng ^= rng >> 17
                        rng ^= rng << 5
                        let r = tint + (rng & 15)
                        let g = tint + ((rng >> 8) & 15)
                        let b = tint + ((rng >> 16) & 15)
                        words[i] = 0xff00_0000 | (r << 16) | (g << 8) | b
                    }
                }
                var record = Data(count: F.stripBytes)
                let count = try pixels.withUnsafeBytes { input in
                    try record.withUnsafeMutableBytes { output in
                        try XCTUnwrap(RetinaPhoto.encode(input.baseAddress!, layout: 1,
                                                         output: output.baseAddress!, capacity: output.count))
                    }
                }
                XCTAssertGreaterThanOrEqual(count, 32 << 10)
                record.removeSubrange(count..<record.endIndex)
                XCTAssertEqual(record.first, RetinaPhoto.tag)
                self.raw = pixels
                self.photo = record
            }
        }

        /// Read back the actual 5K BGRA presentation target, including strips carried from earlier frames.
        private final class Display {
            let decoder: RetinaGPUDecoder
            let queue: MTLCommandQueue
            let presenter: RetinaGPUPresenter
            let target: MTLTexture
            let readback: MTLBuffer

            init() throws {
                guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
                let q = try XCTUnwrap(device.makeCommandQueue())
                decoder = try XCTUnwrap(RetinaGPUDecoder(device: device, queue: q, depth8: true))
                presenter = try XCTUnwrap(RetinaGPUPresenter(device: device))
                let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: F.width,
                                                                   height: F.height, mipmapped: false)
                desc.storageMode = .private
                desc.usage = .renderTarget
                target = try XCTUnwrap(device.makeTexture(descriptor: desc))
                readback = try XCTUnwrap(device.makeBuffer(length: F.height * F.pitch, options: .storageModeShared))
                queue = q
            }

            func check(_ decoded: RetinaGPUFrame, against expected: [Data]) throws {
                defer { decoded.releasePin() }
                let command = try XCTUnwrap(queue.makeCommandBuffer())
                XCTAssertTrue(presenter.encode(decoded, to: target, in: command))
                let blit = try XCTUnwrap(command.makeBlitCommandEncoder())
                blit.copy(from: target, sourceSlice: 0, sourceLevel: 0, sourceOrigin: .init(x: 0, y: 0, z: 0),
                          sourceSize: .init(width: F.width, height: F.height, depth: 1), to: readback,
                          destinationOffset: 0, destinationBytesPerRow: F.pitch, destinationBytesPerImage: readback.length)
                blit.endEncoding()
                command.commit()
                command.waitUntilCompleted()
                XCTAssertEqual(command.status, .completed)
                for (strip, data) in expected.enumerated() {
                    let matches = data.withUnsafeBytes { memcmp($0.baseAddress!, readback.contents() + strip * F.stripBytes, F.stripBytes) == 0 }
                    XCTAssertTrue(matches, "Frame \(decoded.number), displayed strip \(strip)")
                }
            }
        }

        func testFullAndDensePartialFramesMatchSourceAcrossStagingReuse() throws {
            let display = try Display()
            let bank = try (0..<F.count).map { try PhotoStrip(seed: $0) }
            var expected = bank.map(\.raw)
            let partialA = (0..<F.count).filter { $0 % 3 != 0 }
            let partialB = (0..<F.count).filter { $0 % 2 == 0 }
            XCTAssertNil(display.decoder.incomingPhotoPlanes(for: bank[0].photo, mask: 1))
            XCTAssertNil(display.decoder.incomingPhotoPlanes(for: bank[0].raw, mask: F.fullMask))

            for number in 0..<6 {
                let changed = number == 0 ? Array(0..<F.count) : (number.isMultiple(of: 2) ? partialB : partialA)
                let mask = changed.reduce(UInt64(0)) { $0 | (UInt64(1) << $1) }
                let payloads = changed.enumerated().map { ordinal, strip -> Data in
                    let source = bank[(strip + number * 7) % bank.count]
                    expected[strip] = source.raw
                    // Ordinary inflation of raw strips after another payload opened early preparation.
                    if number == 3 && ordinal.isMultiple(of: 4) && ordinal > 0 { return source.raw }
                    if number == 1 {
                        var chunk = Data(repeating: 0, count: 13)
                        chunk.append(source.photo)
                        return chunk.dropFirst(13) // Whole strip sliced out of a TLS receive.
                    }
                    return source.photo
                }
                let frame = try F(number: UInt64(number), mask: mask, strips: payloads)
                let decoded: RetinaGPUFrame
                if number == 2 || number == 4 {
                    decoded = try display.decoder.decode(frame)
                } else {
                    let incoming = try XCTUnwrap(display.decoder.incomingPhotoPlanes(for: payloads[0], mask: mask))
                    for (ordinal, strip) in payloads.enumerated() { incoming.append(strip, at: ordinal) }
                    decoded = try display.decoder.decode(frame, incoming: incoming)
                }
                try display.check(decoded, against: expected)
            }
        }

        func testUnfinishedFrameReturnsItsSpareAfterQueuedWorkDrains() throws {
            let display = try Display()
            let strip = try PhotoStrip(seed: 7).photo
            var incoming: RetinaGPUDecoder.IncomingPhotoPlanes? = try XCTUnwrap(display.decoder.incomingPhotoPlanes(for: strip, mask: F.fullMask))
            for ordinal in 0..<(F.count - 1) { incoming?.append(strip, at: ordinal) }
            XCTAssertNil(display.decoder.incomingPhotoPlanes(for: strip, mask: F.fullMask))
            incoming = nil
            let deadline = Date().addingTimeInterval(2)
            while Date() < deadline {
                if let next = display.decoder.incomingPhotoPlanes(for: strip, mask: F.fullMask) {
                    let replacement = try PhotoStrip(seed: 11)
                    let records = Array(repeating: replacement.photo, count: F.count)
                    let frame = try F(number: 0, mask: F.fullMask, strips: records)
                    for (ordinal, record) in records.enumerated() { next.append(record, at: ordinal) }
                    let decoded = try display.decoder.decode(frame, incoming: next)
                    try display.check(decoded, against: Array(repeating: replacement.raw, count: F.count))
                    return
                }
                Thread.sleep(forTimeInterval: 0.005)
            }
            XCTFail("The abandoned frame did not return its Metal buffer")
        }

        func testMalformedLargePhotoIsRejectedAfterPreparation() throws {
            let display = try Display()
            let photo = try PhotoStrip(seed: 6).photo
            var strips = Array(repeating: photo, count: F.count)
            strips[F.count - 1][3] = 0 // Invalid piece count, with an eligible length and Tag 8 marker.
            let frame = try F(number: 0, mask: F.fullMask, strips: strips)
            let incoming = try XCTUnwrap(display.decoder.incomingPhotoPlanes(for: photo, mask: frame.mask))
            for (ordinal, strip) in strips.enumerated() { incoming.append(strip, at: ordinal) }
            XCTAssertThrowsError(try display.decoder.decode(frame, incoming: incoming))
        }
    }
#endif
