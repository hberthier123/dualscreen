import CryptoKit
import Wire
import XCTest

@testable import Transport

final class TransportTests: XCTestCase {
    func testOneConcurrentSlotAndProofOfReturnAddress() {
        let admission = AdmissionGate()
        let release = admission.acquire()
        XCTAssertNotNil(release)
        XCTAssertNil(admission.acquire())
        release?()
        let second = admission.acquire()
        release?()
        XCTAssertNil(admission.acquire())
        second?()
        var gate = CommitmentGate()
        let known = Data(repeating: 7, count: 32)
        XCTAssertFalse(gate.accept(.joinHandshake(nonceEcho: Data(count: 32), signature: Data(), admission: known)))
        XCTAssertNil(gate.commitment)
        XCTAssertTrue(gate.accept(.joinHandshake(nonceEcho: gate.challenge, signature: Data(), admission: known)))
        XCTAssertFalse(
            gate.accept(.joinHandshake(nonceEcho: gate.challenge, signature: Data(), admission: Data(count: 32))))
        XCTAssertEqual(gate.commitment, known)
    }

    func testLegacyAndModernEpochKeysMatch() {
        let key = SymmetricKey(size: .bits256)
        let info = Data([0, 0, 0, 0, 0, 0, 0, 27])
        let modern = HKDF<SHA256>.deriveKey(inputKeyMaterial: key, info: info, outputByteCount: 32)
        XCTAssertEqual(PacketProtection.catalinaEpochKey(key, info: info), modern)
    }
    func testAuthenticationAndReplayProtection() throws {
        let c = Handshake(role: .computer, identity: .init())
        let d = Handshake(role: .display, identity: .init())
        let (send, a, peer, transcript) = try c.accept(d.hello, commitment: d.commitment)
        let (receive, b, _, other) = try d.accept(c.hello, commitment: c.commitment)
        XCTAssertEqual(a, b)
        XCTAssertEqual(transcript, other)
        try c.verify(d.sign(other), peer: peer, transcript: transcript)
        XCTAssertThrowsError(try c.accept(d.hello, commitment: c.commitment))
        XCTAssertThrowsError(try c.verify(c.sign(transcript), peer: peer, transcript: transcript))
        let data = Data([4, 2])
        let first = try send.seal(data)
        let next = try send.seal(data)
        var damaged = next
        damaged[0] ^= 1
        XCTAssertThrowsError(try receive.open(damaged))
        XCTAssertEqual(try receive.open(next), data)
        XCTAssertEqual(try receive.open(first), data)
        XCTAssertThrowsError(try receive.open(first))
        XCTAssertThrowsError(try send.open(first))
    }

    func testUnknownRecordDoesNotPoisonFollowingMessage() throws {
        var packets = [Data]()
        let tx = ReliableChannel { packets.append($0) }
        let rx = ReliableChannel { _ in }
        let valid = MessageEnvelope(sequence: 2, timestamp: 0, message: .healthBeat(echo: 1, sent: 2))
        try tx.send(Data([1, 99]))
        try tx.send(Data([2]))
        try tx.send(valid.encoded())
        tx.tick(0)
        var decoded = [MessageEnvelope]()
        for packet in packets { try rx.input(packet) { if let v = PeerLink.decodeRecord($0) { decoded.append(v) } } }
        XCTAssertEqual(decoded, [valid])
    }

    func testReliableTransferWithLoss() throws {
        var forward = [Data]()
        var reverse = [Data]()
        let a = ReliableChannel { forward.append($0) }
        let b = ReliableChannel { reverse.append($0) }
        let record = Data((0..<180_000).map { UInt8(truncatingIfNeeded: $0) })
        try a.send(record)
        var received = [Data]()
        var packets = 0
        for time in stride(from: 0, to: 20_000, by: 10) {
            a.tick(UInt32(time))
            b.tick(UInt32(time))
            for packet in forward {
                packets += 1
                if packets % 20 != 0 { try b.input(packet) { received.append($0) } }
            }
            forward.removeAll()
            for packet in reverse { try a.input(packet) { _ in XCTFail() } }
            reverse.removeAll()
            if !received.isEmpty { break }
        }
        XCTAssertGreaterThan(packets, 20)
        XCTAssertEqual(received, [record])
    }
}
