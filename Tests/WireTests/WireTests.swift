import XCTest

@testable import Wire

final class WireTests: XCTestCase {
    func testCatalogue() throws {
        XCTAssertEqual(samples.map(\.kind), MessageKind.allCases)
        for message in samples {
            let envelope = MessageEnvelope(sequence: .max, timestamp: 128, message: message)
            let bytes = try envelope.encoded()
            XCTAssertEqual(try MessageEnvelope(decoding: bytes), envelope)
            for end in 0..<bytes.count {
                XCTAssertThrowsError(try MessageEnvelope(decoding: bytes.prefix(end)))
            }
            XCTAssertThrowsError(try MessageEnvelope(decoding: bytes + [0]))
        }
    }

    func testGoldenPreambleAndHealthBeat() throws {
        let preamble = MessageEnvelope(
            sequence: 0, timestamp: 128,
            message: .connectionPreamble(
                identity: Data([0xaa]), nonce: Data([0xbb]), ephemeralKey: Data([0xcc]), flags: 1))
        let bytes = Data([1, 1, 0, 128, 1, 1, 170, 1, 187, 1, 204, 1])
        XCTAssertEqual(try preamble.encoded(), bytes)
        XCTAssertEqual(try MessageEnvelope(decoding: bytes), preamble)
        let beat = MessageEnvelope(sequence: 300, timestamp: 0, message: .healthBeat(echo: 1, sent: 128))
        XCTAssertEqual(try beat.encoded(), Data([1, 5, 172, 2, 0, 1, 128, 1]))
    }

    func testFrozenCatalogueBytes() throws {
        let url = try XCTUnwrap(Bundle.module.url(forResource: "v1", withExtension: "hex", subdirectory: "Fixtures"))
        let rows = try String(contentsOf: url).split(separator: "\n")
        XCTAssertEqual(rows.count, samples.count)
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
        let schema = try String(contentsOf: root.appendingPathComponent("Tools/wire-v1.txt")).split(separator: "\n")
            .filter { !$0.hasPrefix("#") }
        XCTAssertEqual(schema.count, rows.count)
        for (i, entry) in schema.enumerated() {
            let fields = entry.split(separator: " ")
            let fixture = rows[i].split(separator: " ")
            XCTAssertEqual(UInt64(fields[0]), samples[i].kind.rawValue)
            XCTAssertEqual(fields[1], fixture[0])
            XCTAssertEqual(
                fields.dropFirst(2).map { $0.split(separator: ":")[0] }.joined(separator: ","), String(fixture[2]))
        }
        for (row, message) in zip(rows, samples) {
            let pair = row.split(separator: " ")
            XCTAssertEqual(String(pair[0]), String(describing: message.kind))
            let tuple = try XCTUnwrap(Mirror(reflecting: message).children.first?.value)
            XCTAssertEqual(
                Mirror(reflecting: tuple).children.compactMap(\.label).joined(separator: ","), String(pair[2]))
            let expected = stride(from: 0, to: pair[1].count, by: 2).map { i in
                UInt8(pair[1].dropFirst(i).prefix(2), radix: 16)!
            }
            let frame = MessageEnvelope(sequence: .max, timestamp: 128, message: message)
            XCTAssertEqual(try frame.encoded(), Data(expected))
            XCTAssertEqual(try MessageEnvelope(decoding: Data(expected)), frame)
        }
    }

    func testUTF8LimitAndLeadingBOM() throws {
        for text in [String(repeating: "x", count: 65536), "\u{FEFF}hello"] {
            let original = MessageEnvelope(sequence: 0, timestamp: 0, message: .controlMessage(action: text))
            XCTAssertEqual(try MessageEnvelope(decoding: original.encoded()), original)
        }
        XCTAssertThrowsError(try MessageEnvelope(decoding: Data([1, 6, 0, 0, 129, 128, 4]))) {
            XCTAssertEqual($0 as? WireFailure, .oversized)
        }
    }
    func testEnvelopeLimitsAndRejection() throws {
        XCTAssertThrowsError(try MessageEnvelope(decoding: Data([2]))) {
            XCTAssertEqual($0 as? WireFailure, .unsupportedVersion)
        }
        XCTAssertThrowsError(try MessageEnvelope(decoding: Data([1, 99]))) {
            XCTAssertEqual($0 as? WireFailure, .unknownKind)
        }
        var state: UInt64 = 42
        for length in 0..<256 {
            let data = Data(
                (0..<length).map { _ -> UInt8 in
                    state = state &* 6_364_136_223_846_793_005 &+ 1
                    return UInt8(truncatingIfNeeded: state >> 32)
                })
            if let frame = try? MessageEnvelope(decoding: data) {
                XCTAssertEqual(try frame.encoded(), data)
            }
        }
    }

    func testMalformed() {
        for bytes: [UInt8] in [
            [2], [1, 99], [129, 0], [1, 8, 0, 0, 2], [1, 6, 0, 0, 1, 255],
            [1, 6, 0, 0, 128, 128, 4], Array(repeating: 255, count: 10),
        ] {
            XCTAssertThrowsError(try MessageEnvelope(decoding: Data(bytes)))
        }
        XCTAssertThrowsError(
            try MessageEnvelope(sequence: 0, timestamp: 0, message: .brightnessRequest(level: .nan)).encoded())
        XCTAssertThrowsError(try MessageEnvelope(decoding: Data(count: MessageEnvelope.maximumBytes + 1))) {
            XCTAssertEqual($0 as? WireFailure, .oversized)
        }
    }
}
