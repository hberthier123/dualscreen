import AVFAudio
import Media
import XCTest

final class AudioTests: XCTestCase {
    func testMono44100ResamplesIntoStereoPackets() throws {
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 44100, channels: 1))
        let input = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 4410))
        input.frameLength = 4410
        for i in 0..<4410 { input.floatChannelData![0][i] = Float(sin(Double(i) * 2 * Double.pi * 440 / 44100)) }
        var packets = [Data]()
        let packetizer = AudioPacketizer()
        packetizer.ingest(input) { packets.append($0) }
        let warmup = packets.count
        for _ in 0..<4 { packetizer.ingest(input) { packets.append($0) } }
        XCTAssertGreaterThanOrEqual(warmup, 8)
        // The resampler primes its filter, and the packetizer retains a partial 10 ms packet.
        XCTAssertTrue((48...50).contains(packets.count))
        let steady = packets.count
        for _ in 0..<5 { packetizer.ingest(input) { packets.append($0) } }
        XCTAssertEqual(packets.count - steady, 50)
        let packet = try XCTUnwrap(packets.last)
        var power = 0.0
        packet.withUnsafeBytes { raw in
            for i in 0..<480 {
                let l = raw.loadUnaligned(fromByteOffset: 8 * i, as: Float.self)
                let r = raw.loadUnaligned(fromByteOffset: 8 * i + 4, as: Float.self)
                XCTAssertEqual(l, r, accuracy: 0.005)
                power += Double(l * l)
            }
        }
        XCTAssertGreaterThan(power, 50)
    }
    func testStereoToneIsExactlyTenMillisecondsPerPacket() throws {
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 2))
        let input = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 960))
        input.frameLength = 960
        for i in 0..<960 {
            let value = Float(sin(Double(i) * 2 * .pi / 48))
            input.floatChannelData![0][i] = value
            input.floatChannelData![1][i] = -value
        }
        var packets = [Data]()
        AudioPacketizer().ingest(input) { packets.append($0) }
        XCTAssertEqual(packets.count, 2)
        for packet in packets {
            XCTAssertEqual(packet.count, 3840)
            packet.withUnsafeBytes {
                XCTAssertEqual($0.loadUnaligned(fromByteOffset: 12 * 8, as: Float.self), 1, accuracy: 0.0001)
                XCTAssertEqual($0.loadUnaligned(fromByteOffset: 12 * 8 + 4, as: Float.self), -1, accuracy: 0.0001)
            }
        }
    }
}
