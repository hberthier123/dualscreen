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
            memset(CVPixelBufferGetBaseAddress(image), 145, CVPixelBufferGetBytesPerRow(image) * 240)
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
                            let actual = CVPixelBufferGetBaseAddress(output)!.load(as: UInt8.self)
                            CVPixelBufferUnlockBaseAddress(output, .readOnly)
                            XCTAssertLessThan(abs(Int(actual) - 145), 12)
                            decoded.fulfill()
                        }
                    } catch { XCTFail(String(describing: error)) }
                })
            encoder.finish()
            wait(for: [decoded], timeout: 3)
        }
    }
}
