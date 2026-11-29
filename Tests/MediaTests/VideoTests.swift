import CoreMedia
import CoreVideo
import Wire
import XCTest

@testable import Media

final class VideoTests: XCTestCase {
    func testEncoderRateRespondsToQueuePressureAndRecovers() {
        var rate = AdaptiveBitrate(ceiling: 6_000_000)
        for i in 0..<10 { _ = rate.observe(accepted: i > 1, at: Double(i) / 10) }
        XCTAssertEqual(rate.observe(accepted: true, at: 1), 4_500_000)
        for i in 1..<10 { _ = rate.observe(accepted: true, at: 1 + Double(i) / 10) }
        XCTAssertGreaterThan(rate.observe(accepted: true, at: 2) ?? 0, 4_500_000)
    }
    func testLiveCodecRoundTrip() throws {
        for codec in [VideoCodec.h264, .hevc] where codec == .h264 || codec.hardwareDecoder {
            var pixel: CVPixelBuffer?
            XCTAssertEqual(
                CVPixelBufferCreate(
                    nil, 320, 240, kCVPixelFormatType_32BGRA,
                    [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &pixel), 0)
            let image = try XCTUnwrap(pixel)
            CVPixelBufferLockBaseAddress(image, [])
            let samples = [SIMD4<UInt8>(40, 60, 190, 255), SIMD4<UInt8>(190, 60, 40, 255),
                           SIMD4<UInt8>(70, 170, 70, 255), SIMD4<UInt8>(145, 145, 145, 255)]
            for y in 0..<240 {
                let row = CVPixelBufferGetBaseAddress(image)!.advanced(by: y * CVPixelBufferGetBytesPerRow(image))
                    .assumingMemoryBound(to: SIMD4<UInt8>.self)
                for x in 0..<320 { row[x] = samples[(y / 120) * 2 + x / 160] }
            }
            CVPixelBufferUnlockBaseAddress(image, [])
            let encoder = try VideoEncoder(width: 320, height: 240, codec: codec)
            let decoded = expectation(description: "decoded frame")
            let decoder = VideoDecoder()
            XCTAssertTrue(
                encoder.encode(image, at: .zero, forceKey: true) { msg in
                    do {
                        let copy = try MessageEnvelope(
                            decoding: MessageEnvelope(sequence: 0, timestamp: 0, message: msg).encoded())
                        try decoder.decode(copy.message) { output in
                            XCTAssertEqual(CVPixelBufferGetWidth(output), 320)
                            CVPixelBufferLockBaseAddress(output, .readOnly)
                            defer { CVPixelBufferUnlockBaseAddress(output, .readOnly) }
                            for (i, sample) in samples.enumerated() {
                                let offset = (60 + (i / 2) * 120) * CVPixelBufferGetBytesPerRow(output) + (80 + (i % 2) * 160) * 4
                                let actual = CVPixelBufferGetBaseAddress(output)!.load(fromByteOffset: offset, as: SIMD4<UInt8>.self)
                                // Allow video-range conversion and lossy quantization. The coloured patches are 100+ codes apart.
                                for c in 0..<3 { XCTAssertLessThanOrEqual(abs(Int(actual[c]) - Int(sample[c])), 24) }
                            }
                            decoded.fulfill()
                        }
                    } catch { XCTFail(String(describing: error)) }
                })
            encoder.finish()
            wait(for: [decoded], timeout: 3)
        }
    }
}
