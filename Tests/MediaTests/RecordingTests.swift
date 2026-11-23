#if os(macOS)
    import AVFoundation
    import DesktopCapture
    import ImageIO
    import XCTest

    final class RecordingTests: XCTestCase {
        func testBothRecordingFormats() async throws {
            let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: root) }
            var pixel: CVPixelBuffer?
            XCTAssertEqual(
                CVPixelBufferCreate(
                    nil, 1920, 1080, kCVPixelFormatType_32BGRA,
                    [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &pixel), 0)
            let p = try XCTUnwrap(pixel)
            for gif in [false, true] {
                let url = root.appendingPathComponent(gif ? "sample.gif" : "sample.mp4")
                let writer = try MovieWriter(url: url, gif: gif)
                for i in 0..<5 {
                    CVPixelBufferLockBaseAddress(p, [])
                    memset(CVPixelBufferGetBaseAddress(p), Int32(30 * i), CVPixelBufferGetBytesPerRow(p) * 1080)
                    CVPixelBufferUnlockBaseAddress(p, [])
                    writer.append(p, time: CMTime(value: Int64(i == 4 ? 14 : i), timescale: 10))
                    try await Task.sleep(nanoseconds: 20_000_000)
                }
                try await writer.finish(at: CMTime(value: 20, timescale: 10))
                if gif {
                    let source = try XCTUnwrap(CGImageSourceCreateWithURL(url as CFURL, nil))
                    XCTAssertEqual(CGImageSourceGetCount(source), 5)
                    for (frame, delay) in [(3, 1.1), (4, 0.6)] {
                        let properties = try XCTUnwrap(
                            CGImageSourceCopyPropertiesAtIndex(source, frame, nil) as? [CFString: Any])
                        let gif = try XCTUnwrap(properties[kCGImagePropertyGIFDictionary] as? [CFString: Any])
                        XCTAssertEqual(
                            try XCTUnwrap(gif[kCGImagePropertyGIFDelayTime] as? Double), delay, accuracy: 0.02)
                    }
                } else {
                    let asset = AVURLAsset(url: url)
                    let tracks = try await asset.loadTracks(withMediaType: .video)
                    XCTAssertEqual(tracks.count, 1)
                    let duration = try await asset.load(.duration)
                    XCTAssertEqual(duration.seconds, 2, accuracy: 0.05)
                }
            }
        }
    }
#endif
