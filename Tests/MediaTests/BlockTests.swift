import CoreMedia
import CoreVideo
import Media
import Metal
import Wire
import XCTest

final class BlockTests: XCTestCase {
    func testOpposingColoursAndOutOfOrderBands() throws {
        guard MTLCreateSystemDefaultDevice()?.supportsBCTextureCompression == true else {
            throw XCTSkip("BC7 unavailable")
        }
        let codec = try BlockVideo()
        var pixel: CVPixelBuffer?
        XCTAssertEqual(
            CVPixelBufferCreate(
                nil, 16, 16, kCVPixelFormatType_32BGRA, [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary,
                &pixel), 0)
        let source = try XCTUnwrap(pixel)
        func paint(_ inverted: Bool) {
            CVPixelBufferLockBaseAddress(source, [])
            let ptr = CVPixelBufferGetBaseAddress(source)!.assumingMemoryBound(to: UInt8.self)
            for y in 0..<16 {
                for x in 0..<16 {
                    let index = y * CVPixelBufferGetBytesPerRow(source) + x * 4
                    let red = (x % 2 == 0) != inverted
                    ptr[index] = 0
                    ptr[index + 1] = red ? 0 : 255
                    ptr[index + 2] = red ? 255 : 0
                    ptr[index + 3] = 255
                }
            }
            CVPixelBufferUnlockBaseAddress(source, [])
        }
        paint(false)
        let copy = try codec.decode(XCTUnwrap(codec.encode(source, reset: true)))
        CVPixelBufferLockBaseAddress(copy, .readOnly)
        let bytes = CVPixelBufferGetBaseAddress(copy)!.assumingMemoryBound(to: UInt8.self)
        XCTAssertGreaterThan(bytes[2], 250)
        XCTAssertLessThan(bytes[1], 5)
        XCTAssertGreaterThan(bytes[5], 250)
        XCTAssertLessThan(bytes[6], 5)
        CVPixelBufferUnlockBaseAddress(copy, .readOnly)
        paint(true)
        let delta = try XCTUnwrap(codec.encode(source, reset: false))
        guard case .tileUpdate(let seq, let w, let h, false, let payload) = delta else {
            return XCTFail("missing delta")
        }
        XCTAssertThrowsError(
            try codec.decode(.tileUpdate(frame: seq + 1, width: w, height: h, reset: false, blocks: payload)))
        XCTAssertNoThrow(try codec.decode(delta))
    }
    func testNegotiatedSparseDeltaPreservesUnchangedPixels() throws {
        guard MTLCreateSystemDefaultDevice()?.supportsBCTextureCompression == true else {
            throw XCTSkip("BC7 unavailable")
        }
        var allocated: CVPixelBuffer?
        XCTAssertEqual(
            CVPixelBufferCreate(
                nil, 64, 32, kCVPixelFormatType_32BGRA, [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary,
                &allocated), 0)
        let src = try XCTUnwrap(allocated)
        let codec = try BlockVideo()
        CVPixelBufferLockBaseAddress(src, [])
        memset(CVPixelBufferGetBaseAddress(src), 30, CVPixelBufferGetBytesPerRow(src) * 32)
        CVPixelBufferUnlockBaseAddress(src, [])
        _ = try codec.decode(XCTUnwrap(codec.encode(src, reset: true, blockRuns: true)))
        CVPixelBufferLockBaseAddress(src, [])
        for y in 4..<8 {
            memset(
                CVPixelBufferGetBaseAddress(src)!.advanced(by: y * CVPixelBufferGetBytesPerRow(src) + 16 * 4), 240, 16)
        }
        CVPixelBufferUnlockBaseAddress(src, [])
        let delta = try XCTUnwrap(codec.encode(src, reset: false, blockRuns: true))
        guard case .tileUpdate(_, _, _, false, let pack) = delta else { return XCTFail("expected a delta") }
        XCTAssertTrue([2, 3].contains(pack.first))
        let out = try codec.decode(delta)
        CVPixelBufferLockBaseAddress(out, .readOnly)
        let pixels = CVPixelBufferGetBaseAddress(out)!.assumingMemoryBound(to: UInt8.self)
        XCTAssertLessThan(abs(Int(pixels[0]) - 30), 3)
        XCTAssertLessThan(abs(Int(pixels[4 * CVPixelBufferGetBytesPerRow(out) + 16 * 4]) - 240), 3)
        CVPixelBufferUnlockBaseAddress(out, .readOnly)
        XCTAssertThrowsError(try codec.decode(delta))
        let reference = try BlockVideo()
        let bands = try XCTUnwrap(reference.encode(src, reset: true))
        let expected = try reference.decode(bands)
        CVPixelBufferLockBaseAddress(expected, .readOnly)
        CVPixelBufferLockBaseAddress(out, .readOnly)
        for y in 0..<32 {
            XCTAssertEqual(
                memcmp(
                    CVPixelBufferGetBaseAddress(out)!.advanced(by: y * CVPixelBufferGetBytesPerRow(out)),
                    CVPixelBufferGetBaseAddress(expected)!.advanced(by: y * CVPixelBufferGetBytesPerRow(expected)),
                    64 * 4), 0)
        }
        CVPixelBufferUnlockBaseAddress(out, .readOnly)
        CVPixelBufferUnlockBaseAddress(expected, .readOnly)
        func rawRun(_ first: UInt32, _ count: UInt16) -> Data {
            var data = withUnsafeBytes(of: first.bigEndian) { Data($0) }
            data += withUnsafeBytes(of: count.bigEndian) { Data($0) }
            data += Data(count: Int(count) * 16)
            return data
        }
        let one = rawRun(0, 1)
        for (raw, reset) in [
            (one + one, false), (rawRun(15, 2), false), (rawRun(0, 0), false), (one, true),
            (Data(one.dropLast()), false),
        ] {
            let header = Data([2]) + withUnsafeBytes(of: UInt32(raw.count).bigEndian) { Data($0) }
            XCTAssertThrowsError(
                try codec.decode(.tileUpdate(frame: 2, width: 64, height: 32, reset: reset, blocks: header + raw)))
        }

    }
    func testGPUProbeAndUnchangedBands() throws {
        guard MTLCreateSystemDefaultDevice()?.supportsBCTextureCompression == true else {
            throw XCTSkip("BC7 unavailable")
        }
        let codec = try XCTUnwrap(BlockVideo.probed())
        var out: CVPixelBuffer?
        XCTAssertEqual(
            CVPixelBufferCreate(
                nil, 64, 32, kCVPixelFormatType_32BGRA, [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary,
                &out), 0)
        let pixel = try XCTUnwrap(out)
        CVPixelBufferLockBaseAddress(pixel, [])
        memset(CVPixelBufferGetBaseAddress(pixel), 200, CVPixelBufferGetBytesPerRow(pixel) * 32)
        CVPixelBufferUnlockBaseAddress(pixel, [])
        let frame = try XCTUnwrap(codec.encode(pixel, reset: true))
        _ = try codec.decode(frame)
        XCTAssertNil(try codec.encode(pixel, reset: false))
        XCTAssertThrowsError(
            try codec.decode(.tileUpdate(frame: 99, width: 64, height: 32, reset: false, blocks: Data([255, 255]))))
    }
}

#if os(macOS)
    import CoreGraphics
    import CoreText

    extension BlockTests {
        func test4KDesktopTextAndColourFixture() throws {
            guard MTLCreateSystemDefaultDevice()?.supportsBCTextureCompression == true else {
                throw XCTSkip("BC7 unavailable")
            }
            let codec = try BlockVideo()
            let w = 3840
            let h = 2160
            var allocated: CVPixelBuffer?
            XCTAssertEqual(
                CVPixelBufferCreate(
                    nil, w, h, kCVPixelFormatType_32BGRA,
                    [kCVPixelBufferIOSurfacePropertiesKey: [:], kCVPixelBufferMetalCompatibilityKey: true]
                        as CFDictionary, &allocated), 0)
            let source = try XCTUnwrap(allocated)
            CVPixelBufferLockBaseAddress(source, [])
            do {
                let ctx = try XCTUnwrap(
                    CGContext(
                        data: CVPixelBufferGetBaseAddress(source), width: w, height: h, bitsPerComponent: 8,
                        bytesPerRow: CVPixelBufferGetBytesPerRow(source), space: CGColorSpaceCreateDeviceRGB(),
                        bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue
                            | CGBitmapInfo.byteOrder32Little.rawValue))
                ctx.setFillColor(gray: 0.94, alpha: 1)
                ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
                for row in 0..<72 {
                    let bg = CGFloat(row % 4) / 8
                    for col in 0..<6 {
                        ctx.setFillColor(red: bg, green: 0.12 + CGFloat(col) / 12, blue: 0.31, alpha: 1)
                        let x = col * 640
                        let y = row * 30
                        ctx.fill(CGRect(x: x, y: y, width: 624, height: 27))
                        let attrs =
                            [
                                kCTFontAttributeName: CTFontCreateWithName("Menlo" as CFString, 16, nil),
                                kCTForegroundColorAttributeName: CGColor(gray: 0.96, alpha: 1),
                            ] as CFDictionary
                        let line = CTLineCreateWithAttributedString(
                            CFAttributedStringCreate(nil, "Display 42  AaBb 0123456789   4K / 60 Hz" as CFString, attrs)
                        )
                        ctx.textPosition = CGPoint(x: x + 5, y: y + 6)
                        CTLineDraw(line, ctx)
                    }
                }
            }
            CVPixelBufferUnlockBaseAddress(source, [])
            if ProcessInfo.processInfo.environment["DUALSCREEN_CABLE_BENCH"] == "1" { try benchmarkMotion(on: source) }
            let frame = try XCTUnwrap(codec.encode(source, reset: true))
            let reconstructed = try codec.decode(frame)
            CVPixelBufferLockBaseAddress(source, .readOnly)
            CVPixelBufferLockBaseAddress(reconstructed, .readOnly)
            defer {
                CVPixelBufferUnlockBaseAddress(source, .readOnly)
                CVPixelBufferUnlockBaseAddress(reconstructed, .readOnly)
            }
            func luma(_ ptr: UnsafePointer<UInt8>) -> Double {
                (Double(ptr[2]) * 0.2126 + Double(ptr[1]) * 0.7152 + Double(ptr[0]) * 0.0722)
            }
            let a = CVPixelBufferGetBaseAddress(source)!.assumingMemoryBound(to: UInt8.self)
            let b = CVPixelBufferGetBaseAddress(reconstructed)!.assumingMemoryBound(to: UInt8.self)
            let asize = CVPixelBufferGetBytesPerRow(source)
            let bsize = CVPixelBufferGetBytesPerRow(reconstructed)
            var sum = 0.0
            var windows = 0
            for y in stride(from: 0, to: h, by: 8) {
                for x in stride(from: 0, to: w, by: 8) {
                    var sx = 0.0
                    var sy = 0.0
                    var xx = 0.0
                    var yy = 0.0
                    var xy = 0.0
                    for dy in 0..<8 {
                        for dx in 0..<8 {
                            let i = (x + dx) * 4
                            let u = luma(a + (y + dy) * asize + i)
                            let v = luma(b + (y + dy) * bsize + i)
                            sx += u
                            sy += v
                            xx += u * u
                            yy += v * v
                            xy += u * v
                        }
                    }
                    let mx = sx / 64
                    let my = sy / 64
                    let cov = xy / 64 - mx * my
                    let vx = xx / 64 - mx * mx
                    let vy = yy / 64 - my * my
                    sum +=
                        (2 * mx * my + 6.5025) * (2 * cov + 58.5225)
                        / ((mx * mx + my * my + 6.5025) * (vx + vy + 58.5225))
                    windows += 1
                }
            }
            let ssim = sum / Double(windows)
            print(String(format: "4K generated desktop text fixture, mean 8x8 luminance SSIM %.6f", ssim))
            XCTAssertGreaterThanOrEqual(ssim, 0.995)
        }
        private func benchmarkMotion(on source: CVPixelBuffer) throws {
            let w = CVPixelBufferGetWidth(source)
            let h = CVPixelBufferGetHeight(source)
            let stride = CVPixelBufferGetBytesPerRow(source)
            let tile = try BlockVideo()
            let h264 = try VideoEncoder(width: w, height: h, codec: .h264)
            var bcBytes = 0
            var videoBytes = 0
            var videoFrames = 0
            var times = [Double]()
            let lock = NSLock()
            let count = 120
            CVPixelBufferLockBaseAddress(source, .readOnly)
            let baseline = Data(
                bytes: CVPixelBufferGetBaseAddress(source)!.advanced(by: (h - 20) * stride), count: 20 * stride)
            CVPixelBufferUnlockBaseAddress(source, .readOnly)
            for frame in 0..<count {
                CVPixelBufferLockBaseAddress(source, [])
                let area = CVPixelBufferGetBaseAddress(source)!.advanced(by: (h - 20) * stride)
                _ = baseline.withUnsafeBytes { memcpy(area, $0.baseAddress!, baseline.count) }
                for y in 0..<16 { memset(area.advanced(by: y * stride + frame * 24 * 4), 255, 16 * 4) }
                CVPixelBufferUnlockBaseAddress(source, [])
                let t = ProcessInfo.processInfo.systemUptime
                let update = try XCTUnwrap(tile.encode(source, reset: frame == 0, blockRuns: true))
                _ = try tile.decode(update)
                times.append(1000 * (ProcessInfo.processInfo.systemUptime - t))
                bcBytes += try MessageEnvelope(sequence: UInt64(frame), timestamp: 0, message: update).encoded().count
                XCTAssertTrue(
                    h264.encode(source, at: CMTime(value: Int64(frame), timescale: 60), forceKey: frame == 0) {
                        record in
                        lock.lock()
                        defer { lock.unlock() }
                        videoFrames += 1
                        videoBytes +=
                            (try? MessageEnvelope(sequence: UInt64(frame), timestamp: 0, message: record).encoded()
                                .count) ?? 0
                    })
                h264.finish()
            }
            CVPixelBufferLockBaseAddress(source, [])
            _ = baseline.withUnsafeBytes {
                memcpy(
                    CVPixelBufferGetBaseAddress(source)!.advanced(by: (h - 20) * stride), $0.baseAddress!,
                    baseline.count)
            }
            CVPixelBufferUnlockBaseAddress(source, [])
            XCTAssertEqual(videoFrames, count)
            times.sort()
            print(
                String(
                    format:
                        "4K moving marker, 120 frames, BC7/H.264 payload %d/%d bytes (%.1f%%), BC7 encode+decode ms p50 %.2f p95 %.2f worst %.2f",
                    bcBytes, videoBytes, 100 * Double(bcBytes) / Double(videoBytes), times[59], times[113], times[119]))
        }
    }
#endif
