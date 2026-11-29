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

    func testDiscoveryReturnAddressChallenge() throws {
        let start = DispatchTime.now()
        var challenge = ReturnAddressChallenge(now: start)
        let nonce = try MessageEnvelope(sequence: 0, timestamp: 0, message: .joinNonce(nonce: Data(repeating: 9, count: 32))).encoded()
        let request = Data([4]) + nonce
        XCTAssertEqual(challenge.evaluate(Data([0]), now: start), .reject)
        guard case .reply(let reply) = challenge.evaluate(request, now: start) else { return XCTFail("Expected challenge") }
        XCTAssertLessThan(reply.count, request.count)
        let proof = Data([6]) + reply.dropFirst()
        XCTAssertEqual(challenge.evaluate(proof, now: start), .admit)
        XCTAssertEqual(challenge.evaluate(proof, now: start + 2), .reject)
        var another = ReturnAddressChallenge(now: start)
        for _ in 0..<4 {
            guard case .reply = another.evaluate(request, now: start) else { return XCTFail("Retry failed") }
        }
        XCTAssertEqual(another.evaluate(proof, now: start), .reject)
        XCTAssertEqual(another.evaluate(request, now: start), .reject)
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

        // sealPacket packs [outerType][seq][ciphertext][tag] with innerType prepended to plaintext.
        let payload = Data([10, 20, 30, 40])
        let packed = try send.sealPacket(outerType: 3, innerType: 9, body: payload)
        XCTAssertEqual(packed.first, 3)
        XCTAssertEqual(try receive.open(Data(packed.dropFirst())), Data([9]) + payload)
        let emptyPacked = try send.sealPacket(outerType: 3, innerType: 7, body: Data())
        XCTAssertEqual(emptyPacked.first, 3)
        XCTAssertEqual(try receive.open(Data(emptyPacked.dropFirst())), Data([7]))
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

    func testTheLinkTimerIsFastOnlyWhileSomethingMoves() {
        var pace = LinkPace()
        XCTAssertEqual(pace.interval, LinkPace.busy, "fast until the link is established")
        XCTAssertNil(pace.next(now: 0, established: false, waiting: 0))
        // Established with nothing moving: 60 Hz.
        XCTAssertEqual(pace.next(now: 1, established: true, waiting: 0), LinkPace.idle)
        XCTAssertNil(pace.next(now: 1.01, established: true, waiting: 0), "no rescheduling while the rate is right")
        // The pointer moves: 240 Hz at once, and for a quarter of a second after it last moved.
        pace.moved(at: 2)
        XCTAssertEqual(pace.next(now: 2, established: true, waiting: 0), LinkPace.busy)
        pace.moved(at: 2.5)
        XCTAssertNil(pace.next(now: 2.5 + LinkPace.hold - 0.001, established: true, waiting: 0))
        XCTAssertEqual(pace.next(now: 2.5 + LinkPace.hold, established: true, waiting: 0), LinkPace.idle)
        // Reliable data waiting for its acknowledgement: fast, so that a retransmission is on time.
        XCTAssertEqual(pace.next(now: 5, established: true, waiting: 1), LinkPace.busy)
        XCTAssertNil(pace.next(now: 5.1, established: true, waiting: 3))
        XCTAssertEqual(pace.next(now: 5.2, established: true, waiting: 0), LinkPace.idle)
        // Both rates are multiples of the display's 60 Hz: the pointer shown at each refresh has one age.
        XCTAssertEqual((1 / LinkPace.busy / 60).rounded(), 1 / LinkPace.busy / 60, accuracy: 1e-9)
        XCTAssertEqual((1 / LinkPace.idle / 60).rounded(), 1 / LinkPace.idle / 60, accuracy: 1e-9)
    }
}
