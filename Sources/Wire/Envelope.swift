import Foundation

public enum WireFailure: Error, Equatable {
    case truncated, malformed, oversized, unknownKind, unsupportedVersion
}

/// V1 encodes integers as canonical unsigned LEB128. Strings are UTF-8 byte counted.
/// Binary64 is little endian. Unknown versions and trailing bytes fail closed.
public struct MessageEnvelope: Equatable, Sendable {

    public static let version: UInt64 = 1
    public static let maximumBytes = 8 * 1024 * 1024
    public let sequence: UInt64
    public let timestamp: UInt64
    public let message: Message

    public init(sequence: UInt64, timestamp: UInt64, message: Message) {
        self.sequence = sequence
        self.timestamp = timestamp
        self.message = message
    }

    public func encoded() throws -> Data {
        var writer = Writer()
        writer.uint(Self.version)
        writer.uint(message.kind.rawValue)
        writer.uint(sequence)
        writer.uint(timestamp)
        try message.write(to: &writer)
        guard writer.data.count <= Self.maximumBytes else { throw WireFailure.oversized }
        return writer.data
    }

    public init(decoding data: Data) throws {
        guard data.count <= Self.maximumBytes else { throw WireFailure.oversized }
        var reader = Reader(data: data)
        guard try reader.uint() == Self.version else { throw WireFailure.unsupportedVersion }
        guard let kind = MessageKind(rawValue: try reader.uint()) else { throw WireFailure.unknownKind }
        sequence = try reader.uint()
        timestamp = try reader.uint()
        message = try Message(kind: kind, reader: &reader)
        guard reader.remaining == 0 else { throw WireFailure.malformed }
    }
}

struct Writer {
    var data = Data()

    mutating func uint(_ value: UInt64) {
        var rest = value
        while rest >= 128 {
            data.append(UInt8(rest & 127) | 128)
            rest >>= 7
        }
        data.append(UInt8(rest))
    }

    mutating func bytes(_ value: Data) throws {
        guard value.count <= MessageEnvelope.maximumBytes else { throw WireFailure.oversized }
        uint(UInt64(value.count))
        guard value.count <= MessageEnvelope.maximumBytes - data.count else { throw WireFailure.oversized }
        data.append(value)
    }

    mutating func string(_ value: String) throws {
        guard value.utf8.count <= 65536 else { throw WireFailure.oversized }
        try bytes(Data(value.utf8))
    }

    mutating func flag(_ value: Bool) { data.append(value ? 1 : 0) }

    mutating func real(_ value: Double) throws {
        guard value.isFinite else { throw WireFailure.malformed }
        withUnsafeBytes(of: value.bitPattern.littleEndian) { data.append(contentsOf: $0) }
    }
}

struct Reader {
    let data: Data
    var offset: Data.Index
    init(data: Data) {
        self.data = data
        self.offset = data.startIndex
    }
    var remaining: Int { data.endIndex - offset }

    mutating func byte() throws -> UInt8 {
        guard remaining > 0 else { throw WireFailure.truncated }
        defer { offset += 1 }
        return data[offset]
    }

    mutating func uint() throws -> UInt64 {
        var value: UInt64 = 0
        for index in 0..<10 {
            let b = try byte()
            if index == 9 && b > 1 { throw WireFailure.malformed }
            value |= UInt64(b & 127) << (index * 7)
            if b < 128 {
                guard index == 0 || b != 0 else { throw WireFailure.malformed }
                return value
            }
        }
        throw WireFailure.malformed
    }

    mutating func bytes(limit: Int = MessageEnvelope.maximumBytes) throws -> Data {
        let length = try uint()
        guard length <= UInt64(limit) else { throw WireFailure.oversized }
        guard length <= UInt64(remaining) else { throw WireFailure.truncated }
        let end = offset + Int(length)
        defer { offset = end }
        return data.subdata(in: offset..<end)
    }

    mutating func string() throws -> String {
        let raw = try bytes(limit: 65536)
        let value = String(decoding: raw, as: UTF8.self)
        guard value.utf8.elementsEqual(raw) else { throw WireFailure.malformed }
        return value
    }

    mutating func flag() throws -> Bool {
        let b = try byte()
        guard b <= 1 else { throw WireFailure.malformed }
        return b == 1
    }

    mutating func real() throws -> Double {
        var bits: UInt64 = 0
        for i in 0..<8 { bits |= UInt64(try byte()) << (i * 8) }
        let value = Double(bitPattern: bits)
        guard value.isFinite else { throw WireFailure.malformed }
        return value
    }
}
