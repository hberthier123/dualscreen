import Foundation
import Network
import Wire

public enum LinkEvent {
    case compare(code: String, publicKey: Data)
    case connected(publicKey: Data)
    case message(MessageEnvelope)
    case ended(String)
}

public final class PeerLink {
    public static let service = "_dualscreen._udp"
    private let queue = DispatchQueue(label: "net.dualscreen.peer", qos: .userInteractive)
    private let path: DatagramPath
    private var ready = false
    private let rendezvous: Bool
    private let handshake: Handshake
    private let event: (LinkEvent) -> Void
    private var gate = CommitmentGate()
    private var remoteChallenge: Data?
    private var remoteID = Data(), transcript = Data(), signature = Data()
    private var code = ""
    private var protection: PacketProtection?
    private var verified = false, approved = false, remoteApproved = false
    private var established = false, closed = false
    private var timer: DispatchSourceTimer?
    private var started = 0.0, lastAuth = 0.0, lastSignal = 0.0
    private var sequence: UInt64 = 0
    private var now: Double { ProcessInfo.processInfo.systemUptime }
    private lazy var channel = ReliableChannel { [weak self] data in self?.protectedSend(type: 2, body: data) }

    public init(connection: NWConnection, role: Role, identity: MachineIdentity, event: @escaping (LinkEvent) -> Void) {
        self.path = UDPPath(connection)
        self.rendezvous = false
        handshake = Handshake(role: role, identity: identity)
        self.event = event
    }

    public init(relay: RelayAddress, role: Role, identity: MachineIdentity, event: @escaping (LinkEvent) -> Void) {
        path = RelayPath(relay)
        rendezvous = true
        handshake = Handshake(role: role, identity: identity)
        self.event = event
    }
    private var cursorSequence: UInt64 = 0
    private var lastCursor: UInt64?
    private var pace = LinkPace()
    private var pointer: (@Sendable () -> PointerSample?)?
    // Read from other threads (`takeCounts`). NSLock: this file is also built for the viewer's macOS 10.15.
    private let countLock = NSLock()
    private var tickCount = 0, pointerCount = 0
    public var directLocalHost: NWEndpoint.Host? {
        guard let udp = path as? UDPPath, case .hostPort(let host, _)? = udp.connection.currentPath?.localEndpoint else { return nil }
        return host
    }
    public var directHost: NWEndpoint.Host? {
        guard let udp = path as? UDPPath else { return nil }
        if case .hostPort(let host, _)? = udp.connection.currentPath?.remoteEndpoint { return host }
        if case .hostPort(let host, _) = udp.connection.endpoint { return host }
        return nil
    }

    /// Negotiated separately. A later pointer sample supersedes every earlier sample.
    public func sendCursor(x: Double, y: Double, visible: Bool) {
        queue.async { self.cursorSend(x: x, y: y, visible: visible) }
    }
    private func cursorSend(x: Double, y: Double, visible: Bool) {
        guard established, !closed else { return }
        let message = Message.cursorPosition(x: x, y: y, visible: visible)
        let envelope = MessageEnvelope(sequence: cursorSequence, timestamp: 0, message: message)
        guard let data = try? envelope.encoded() else { return }
        cursorSequence &+= 1
        countLock.lock()
        pointerCount += 1
        countLock.unlock()
        protectedSend(type: 3, body: data)
    }

    /// Reads the pointer on every tick of the link's timer, on the link's queue, and sends what `sample` returns:
    /// no thread and no wake-up of its own (see `LinkPace`). nil stops it.
    public func trackPointer(_ sample: (@Sendable () -> PointerSample?)?) {
        queue.async { self.pointer = self.closed ? nil : sample }
    }

    /// Timer ticks and pointer datagrams since the last call (any thread).
    public func takeCounts() -> (ticks: Int, pointers: Int) {
        countLock.lock()
        defer {
            tickCount = 0
            pointerCount = 0
            countLock.unlock()
        }
        return (tickCount, pointerCount)
    }

    public var isWired: Bool { path.wired }

    public func start() {
        queue.async {
            guard self.timer == nil, !self.closed else { return }
            self.started = self.now
            self.lastAuth = self.started
            let timer = DispatchSource.makeTimerSource(queue: self.queue)
            timer.schedule(deadline: .now(), repeating: Self.nanoseconds(self.pace.interval), leeway: Self.leeway)
            timer.setEventHandler { [weak self] in self?.tick() }
            self.timer = timer
            timer.resume()
            self.path.start(
                on: self.queue,
                ready: { [weak self] in
                    guard let self, !self.closed else { return }
                    self.started = self.now
                    self.ready = true
                    self.signal()
                }, packet: { [weak self] in self?.handle($0) }, ended: { [weak self] in self?.finish($0) })
        }
    }

    public func confirm() {
        queue.async {
            guard self.verified, !self.closed, self.now - self.started < 90 else { return }
            self.approved = true
            self.signal()
            self.admit()
        }
    }

    public func stop() { queue.async { self.finish("closed") } }

    public func hasVideoBudget(_ result: @escaping (Bool) -> Void) {
        queue.async { result(self.established && !self.closed && self.channel.waiting < 120) }
    }

    /// Lossy send admission applies only before a whole video frame is enqueued.
    public func send(
        _ message: Message, disposable: Bool = false, timestamp: UInt64? = nil, completion: ((Bool) -> Void)? = nil
    ) {
        queue.async {
            guard self.established, !self.closed, !disposable || self.channel.waiting < 120 else {
                completion?(false)
                return
            }
            do {
                let envelope = MessageEnvelope(
                    sequence: self.sequence, timestamp: timestamp ?? DispatchTime.now().uptimeNanoseconds / 1000,
                    message: message)
                try self.channel.send(envelope.encoded())
                self.sequence &+= 1
                self.channel.flush()
                completion?(true)
            } catch {
                completion?(false)
                // Callers may retry reliable work after the congestion window drains.
            }
        }
    }

    private func signal() {
        guard !closed, ready else { return }
        lastSignal = now
        if !established {
            handshakeSend(4, .joinNonce(nonce: gate.challenge))
            if let remoteChallenge {
                handshakeSend(
                    0, .joinHandshake(nonceEcho: remoteChallenge, signature: Data(), admission: handshake.commitment))
            }
            if gate.commitment != nil {
                handshakeSend(
                    1,
                    .connectionPreamble(
                        identity: handshake.identity.publicKey, nonce: Data(handshake.hello.suffix(32)),
                        ephemeralKey: handshake.ephemeral.publicKey.rawRepresentation,
                        flags: UInt64(handshake.role.rawValue)))
            }
            if !signature.isEmpty {
                handshakeSend(2, .joinHandshake(nonceEcho: transcript, signature: signature, admission: Data()))
            }
        }
        if approved { protectedSend(type: 1, body: Data()) }
    }

    private func handshakeSend(_ type: UInt8, _ msg: Message) {
        if let record = try? MessageEnvelope(sequence: 0, timestamp: 0, message: msg).encoded() { raw(type, record) }
    }
    private func raw(_ type: UInt8, _ body: Data) {
        path.send(Data([type]) + body)
    }

    private func protectedSend(type: UInt8, body: Data) {
        guard let protection else { return }
        do { path.send(try protection.sealPacket(outerType: 3, innerType: type, body: body)) } catch { finish("encryption failed") }
    }

    private func tick() {
        guard !closed else { return }
        countLock.lock()
        tickCount += 1
        countLock.unlock()
        if rendezvous && !ready {
            if now - started > 600 { finish("timed out") }
            return
        }
        if !established && now - started > (verified ? 90 : 10)
            || established && now - lastAuth > (rendezvous ? 2.0 : 1.4)
        {
            finish("timed out")
            return
        }
        if now - lastSignal >= (established ? 0.25 : 0.15) { signal() }
        if established {
            channel.tick(UInt32(truncatingIfNeeded: UInt64(now * 1000)))
            if let sample = pointer?() {
                if sample.moved { pace.moved(at: now) }
                cursorSend(x: sample.x, y: sample.y, visible: sample.visible)
            }
        }
        // Fast while something moves, slow at rest: the timer is this queue's only reason to wake up on its own.
        if let timer, !closed,
            let interval = pace.next(now: now, established: established, waiting: established ? channel.waiting : 0)
        {
            timer.schedule(deadline: .now() + interval, repeating: Self.nanoseconds(interval), leeway: Self.leeway)
        }
    }
    private static let leeway = DispatchTimeInterval.microseconds(250)
    private static func nanoseconds(_ seconds: Double) -> DispatchTimeInterval { .nanoseconds(Int(seconds * 1e9)) }

    private func handle(_ packet: Data) {
        guard let type = packet.first else { return }
        let body = Data(packet.dropFirst())
        do {
            switch type {
            case 5 where !established && !rendezvous && handshake.role == .display && body.count == 32:
                raw(6, body)
            case 4 where !established:
                guard case .joinNonce(let challenge)? = (try? MessageEnvelope(decoding: body))?.message,
                    challenge.count == 32, challenge != gate.challenge
                else { return }
                // A forged challenge may solicit a commitment but cannot fix the peer's commitment.
                if remoteChallenge != challenge {
                    remoteChallenge = challenge
                    signal()
                }
            case 0 where !established:
                guard let msg = try? MessageEnvelope(decoding: body).message,
                    case .joinHandshake(_, _, let commitment) = msg, commitment != handshake.commitment,
                    gate.accept(msg)
                else { return }
                signal()
            case 1 where protection == nil:
                guard let commitment = gate.commitment else { return }
                guard
                    case .connectionPreamble(let identity, let nonce, let key, let flags)? =
                        (try? MessageEnvelope(decoding: body))?.message,
                    identity.count == 32, nonce.count == 32, key.count == 32, flags < 256
                else { return }
                let hello = Data([UInt8(flags)]) + identity + key + nonce
                (protection, code, remoteID, transcript) = try handshake.accept(hello, commitment: commitment)
                signature = try handshake.sign(transcript)
                signal()
            case 2 where !verified && protection != nil:
                guard case .joinHandshake(let echo, let proof, _)? = (try? MessageEnvelope(decoding: body))?.message,
                    echo == transcript, proof.count == 64
                else { return }
                try handshake.verify(proof, peer: remoteID, transcript: transcript)
                verified = true
                event(.compare(code: code, publicKey: remoteID))
                admit()
            case 3:
                guard let protection, let clear = try? protection.open(body), let tag = clear.first else { return }
                lastAuth = now
                if tag == 1 && clear.count == 1 {
                    remoteApproved = true
                    admit()
                } else if tag == 3 && established && clear.count <= 80,
                    let envelope = Self.decodeRecord(Data(clear.dropFirst())),
                    case .cursorPosition(let x, let y, _) = envelope.message, (0...1).contains(x), (0...1).contains(y),
                    lastCursor.map({ envelope.sequence > $0 }) ?? true {
                    lastCursor = envelope.sequence
                    event(.message(envelope))
                } else if tag == 2 && established {
                    try channel.input(Data(clear.dropFirst())) { bytes in
                        if let message = Self.decodeRecord(bytes) { self.event(.message(message)) }
                    }
                }
            default: break
            }
        } catch { if established && type == 3 { finish("invalid peer message") } }
    }

    static func decodeRecord(_ record: Data) -> MessageEnvelope? { try? MessageEnvelope(decoding: record) }

    private func admit() {
        guard verified, approved, remoteApproved, !established, !closed else { return }
        established = true
        lastAuth = now
        channel.tick(UInt32(truncatingIfNeeded: UInt64(now * 1000)))
        signal()
        event(.connected(publicKey: remoteID))
    }

    private func finish(_ reason: String) {
        guard !closed else { return }
        closed = true
        timer?.cancel()
        timer = nil
        pointer = nil
        path.cancel()
        event(.ended(reason))
    }
}
