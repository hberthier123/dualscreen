#if os(macOS)
    import CRetinaPhoto
    import CoreVideo
    import CryptoKit
    import Foundation
    import Metal
    import Network
    import QuartzCore
    import Wire

    /// Per-frame receive timings carried on the decoded buffer (CACurrentMediaTime seconds).
    public struct RetinaTiming {
        public let header: Double, read: Double, decoded: Double, strips: Int
        /// Probe code read from the decoded pixels (`defaults write … probe -bool YES`), or -1.
        public let code: Int
        /// The frame's number on the channel (the first is 0). The host reports its own timings by number
        /// (`RetinaHostReport`), which is how the two halves of a frame's delay are added up.
        public let number: UInt64
        private static let key = "net.dualscreen.retina.timing" as CFString
        static func stamp(_ pixel: CVPixelBuffer, header: Double, read: Double, decoded: Double, strips: Int,
                          number: UInt64 = 0) {
            let code = RetinaProbe.enabled ? RetinaProbe.read(pixel) : -1
            let values = [header, read, decoded, Double(strips), Double(code)].map { NSNumber(value: $0) }
            CVBufferSetAttachment(pixel, key, (values + [NSNumber(value: number)]) as NSArray, .shouldNotPropagate)
        }
        public init(header: Double, read: Double, decoded: Double, strips: Int, code: Int = -1, number: UInt64 = 0) {
            self.header = header
            self.read = read
            self.decoded = decoded
            self.strips = strips
            self.code = code
            self.number = number
        }
        public func with(code: Int) -> RetinaTiming {
            RetinaTiming(header: header, read: read, decoded: decoded, strips: strips, code: code, number: number)
        }
        public static func from(_ pixel: CVPixelBuffer) -> RetinaTiming? {
            guard let a = CVBufferGetAttachment(pixel, key, nil)?.takeUnretainedValue() as? [NSNumber], a.count == 6
            else { return nil }
            return RetinaTiming(header: a[0].doubleValue, read: a[1].doubleValue, decoded: a[2].doubleValue,
                                strips: a[3].intValue, code: a[4].intValue, number: a[5].uint64Value)
        }
    }

    /// Reads a 24-bit counter + 8-bit check drawn by the test pattern as 32 blocks of 16×16 px at (400, 400) px.
    /// The first error from work running off the read loop (pipelined GPU decode).
    final class FailureBox: @unchecked Sendable {
        private let lock = NSLock()
        private var error: Error?
        func set(_ value: Error) {
            lock.lock()
            if error == nil { error = value }
            lock.unlock()
        }
        func take() -> Error? {
            lock.lock()
            defer { lock.unlock() }
            return error
        }
    }

    public enum RetinaProbe {
        public static let enabled = UserDefaults.standard.bool(forKey: "probe")
        public static let x0 = 400, y0 = 400, block = 16
        public static func read(_ pixel: CVPixelBuffer) -> Int {
            guard CVPixelBufferLockBaseAddress(pixel, .readOnly) == kCVReturnSuccess else { return -1 }
            defer { CVPixelBufferUnlockBaseAddress(pixel, .readOnly) }
            guard let base = CVPixelBufferGetBaseAddress(pixel) else { return -1 }
            let pitch = CVPixelBufferGetBytesPerRow(pixel)
            return decode(UnsafeRawPointer(base.advanced(by: (y0 + block / 2) * pitch)), origin: x0,
                          depth8: CVPixelBufferGetPixelFormatType(pixel) == kCVPixelFormatType_32BGRA)
        }
        /// Decode the code from the probe row (y0 + block / 2); `origin` is the pixel index of x0 within `row`.
        public static func decode(_ row: UnsafeRawPointer, origin: Int, depth8: Bool = false) -> Int {
            var word: UInt32 = 0
            for i in 0..<32 {
                let v = row.loadUnaligned(fromByteOffset: (origin + i * block + block / 2) * 4, as: UInt32.self)
                let bright = depth8 ? (v >> 8) & 0xFF > 128 : (v >> 10) & 0x3FF > 512
                if bright { word |= 1 << UInt32(i) }
            }
            let counter = Int(word & 0xFFFFFF), check = Int(word >> 24)
            return check == ((counter * 7 + 0x5A) & 0xFF) ? counter : -1
        }
    }

    public struct RetinaTicket {
        public static let motionCopies = "retina.motion-copy.v1"
        /// The viewer keeps a `RetinaStripCache.defaultSlots` strip stash (GPU decode path only).
        public static let stripCache = "retina.strip-cache.v1"
        /// The viewer decodes chunked LZ4 raw records (`RetinaChunked`) on the GPU.
        public static let gpuLZ4 = "retina.gpu-lz4.v1"
        /// The viewer can show 8-bit BGRA sessions; the host then sends 8 bits per channel when its setting asks for it.
        public static let depth8 = "retina.bgra8.v1"
        /// The viewer accepts the pixel stream over plain TCP (no TLS); it then opens the stream with the ticket's
        /// 32-byte secret, so only the paired viewer is adopted.
        public static let plain = "retina.direct-thunderbolt-plain.v2"
        /// The viewer decodes photo records (`RetinaPhoto`, tag 8), with green bits and rank words.
        public static let photo = "retina.photo-filter.v3"
        /// The viewer wants rank words (photo layout 3) wherever a strip allows them: fewer bytes on the wire for
        /// table lookups at its end.
        public static let photoRank = "retina.photo-rank.v1"
        /// The viewer decodes chroma-subsampled strips (`RetinaChroma`, tag 9: YCoCg 4:2:2 & 4:2:0 with full 5K luma).
        public static let chroma = "retina.chroma.v1"
        /// The viewer can undo within-word horizontal prediction for 4:2:0 strips.
        public static let chroma420Prediction = "retina.chroma420-prediction.v1"
        /// The viewer decodes tile-masked Tag 9 chroma strips (`mode | 8`: dirty video tiles only, clean desktop tiles untouched 4:4:4).
        public static let chromaTiles = "retina.chroma-tiles.v1"
        /// The viewer decodes Tag 10 bit-plane / split-seam motion strips and Tag 11 row-phase strip cache hits.
        public static let motionV2 = "retina.motion-v2.v1"
        /// The viewer supports 2-credit sliding-window plain-TCP acknowledgements with VBlank phase margin.
        public static let pipeWindow = "retina.pipe-window.v1"
        public static let request = "retina.rgb10.v2.request"
        public static let prefix = "retina.rgb10.v2.port."
        public let port: UInt16
        /// 8 bits per channel (BGRA) instead of 10 (only offered to viewers that announced `depth8`).
        public let depth8: Bool
        /// Plain TCP instead of TLS (only offered to viewers that announced `plain`).
        public let plain: Bool
        /// The host runs the sliding send window on this channel (only offered to viewers that announced
        /// `pipeWindow`): the viewer then acknowledges with the windowed word (`retinaAckWord`).
        public let pipeWindow: Bool
        fileprivate let secret: Data
        fileprivate init(port: UInt16, secret: Data, depth8: Bool = false, plain: Bool = false, pipeWindow: Bool = false) {
            self.port = port
            self.secret = secret
            self.depth8 = depth8
            self.plain = plain
            self.pipeWindow = pipeWindow
        }
        public var action: String {
            Self.prefix + String(port) + "." + secret.base64EncodedString() + (depth8 ? ".8" : "") + (plain ? ".p" : "")
                + (pipeWindow ? ".w" : "")
        }
        public init?(action: String) {
            guard action.hasPrefix(Self.prefix), action.utf8.count < 96 else { return nil }
            let fields = action.dropFirst(Self.prefix.count).split(separator: ".")
            let options = fields.dropFirst(2)
            guard fields.count >= 2, fields.count <= 5, options.allSatisfy({ $0 == "8" || $0 == "p" || $0 == "w" }),
                Set(options).count == options.count, let port = UInt16(fields[0]), port > 0,
                let secret = Data(base64Encoded: String(fields[1])), secret.count == 32
            else { return nil }
            self.init(port: port, secret: secret, depth8: options.contains("8"), plain: options.contains("p"),
                      pipeWindow: options.contains("w"))
        }
    }

    private func word<T: FixedWidthInteger>(_ n: T) -> Data { withUnsafeBytes(of: n.bigEndian) { Data($0) } }
    /// The frame number's share of a windowed acknowledgement word (`RetinaTicket.pipeWindow`).
    private let retinaAckSequenceMask: UInt64 = 0x0000_FFFF_FFFF_FFFF
    /// The 8-byte acknowledgement, before byte order. Without the window it is the frame number; with it the low 48
    /// bits are the frame number and the top 16 the viewer's VBlank phase in microseconds (reserved: 0 today).
    private func retinaAckWord(_ sequence: UInt64, phaseMicros: UInt16, windowed: Bool) -> UInt64 {
        windowed ? (UInt64(phaseMicros) << 48) | (sequence & retinaAckSequenceMask) : sequence
    }
    /// The largest kernel buffer the system grants this socket (`kern.ipc.maxsockbuf` bounds it; 8 MB is refused
    /// at the default limit, 6 MB is not).
    private func setBestSocketBuf(_ fd: Int32, _ optName: Int32) {
        for size in [8 << 20, 6 << 20, 4 << 20, 2 << 20] {
            var value = Int32(size)
            if setsockopt(fd, SOL_SOCKET, optName, &value, socklen_t(MemoryLayout<Int32>.size)) == 0 { return }
        }
    }
    private func number<T: FixedWidthInteger>(_ d: Data, at i: Int = 0) -> T {
        d.withUnsafeBytes { T(bigEndian: $0.loadUnaligned(fromByteOffset: i, as: T.self)) }
    }
    private func write<Bytes: DataProtocol>(_ data: Bytes, _ socket: NWConnection) async throws {
        try await withCheckedThrowingContinuation { (c: CheckedContinuation<Void, Error>) in
            socket.send(
                content: data,
                completion: .contentProcessed { if let e = $0 { c.resume(throwing: e) } else { c.resume() } })
        }
    }
    private func read(_ n: Int, _ socket: NWConnection) async throws -> Data {
        try await withCheckedThrowingContinuation { c in
            socket.receive(minimumIncompleteLength: n, maximumLength: n) { data, _, _, error in
                if let data, data.count == n {
                    c.resume(returning: data)
                } else {
                    c.resume(throwing: error ?? NWError.posix(.ECONNRESET))
                }
            }
        }
    }
    /// Exact-length reads served from large receives: a 45-strip frame took 91 NWConnection hops (header, then
    /// length + payload per strip), each a dispatch + continuation resume; now it is one per ~4 MB of input.
    private final class BufferedReader {
        private let socket: NWConnection
        private var buffer = Data(), offset = 0
        /// Chunk-queue mode (`retina.chunkReader`, default on): received chunks are kept as they arrive and each read
        /// copies its bytes out once. The old mode appended every chunk to one growing buffer, copied each read out of
        /// it and shifted the leftover down: up to three copies of a 5K frame on the iMac's CPU.
        static let chunked = UserDefaults.standard.object(forKey: "retina.chunkReader") as? Bool ?? true
        private var chunks = [Data](), head = 0, headOffset = 0, available = 0
        init(_ socket: NWConnection) { self.socket = socket }
        /// Waits for at least the bytes this read still needs (up to 512 KB) instead of any byte: a 6 MB frame
        /// arrived as hundreds of small receives, each a queue hop and continuation resume on the iMac.
        private func receive(_ wanted: Int) async throws -> Data {
            let minimum = Self.chunked ? max(1, min(wanted, 512 << 10)) : 1
            return try await withCheckedThrowingContinuation { c in
                socket.receive(minimumIncompleteLength: minimum, maximumLength: max(wanted, 4 << 20)) { data, _, _, error in
                    if let data, !data.isEmpty { c.resume(returning: data) }
                    else { c.resume(throwing: error ?? NWError.posix(.ECONNRESET)) }
                }
            }
        }
        func read(_ n: Int) async throws -> Data {
            guard Self.chunked else { return try await readBuffered(n) }
            while available < n {
                let chunk = try await receive(n - available)
                chunks.append(chunk)
                available += chunk.count
            }
            // One zero-based copy (the decoders index strips from 0), gathered across chunk boundaries.
            var out = Data(count: n)
            var filled = 0
            out.withUnsafeMutableBytes { (dst: UnsafeMutableRawBufferPointer) in
                while filled < n {
                    let chunk = chunks[head]
                    let take = min(chunk.count - headOffset, n - filled)
                    chunk.withUnsafeBytes { src in
                        (dst.baseAddress! + filled).copyMemory(from: src.baseAddress! + headOffset, byteCount: take)
                    }
                    filled += take
                    headOffset += take
                    if headOffset == chunk.count {
                        chunks[head] = Data()  // release the consumed chunk now, not when 33 have piled up
                        head += 1
                        headOffset = 0
                    }
                }
            }
            available -= n
            if head == chunks.count {
                chunks.removeAll(keepingCapacity: true)
                head = 0
            } else if head > 32 {
                chunks.removeFirst(head)
                head = 0
            }
            return out
        }
        private func readBuffered(_ n: Int) async throws -> Data {
            while buffer.count - offset < n {
                if offset > 0 {
                    buffer.removeSubrange(0..<offset)
                    offset = 0
                }
                buffer.append(try await receive(n - buffer.count))
            }
            let out = buffer.subdata(in: offset..<(offset + n))
            offset += n
            if offset == buffer.count {
                buffer.removeAll(keepingCapacity: true)
                offset = 0
            }
            return out
        }
    }

    /// Capture can replace the one pending image even while the previous frame is awaiting acknowledgement.
    /// Per-interval counters of the 5K sender (read and reset with `RetinaVideoHost.takeStats()`).
    public struct RetinaPipelineStats {
        /// Captures handed to the channel / replaced by a newer capture before encoding started (dropped).
        public var offered = 0, superseded = 0
        /// Encodes that produced a frame / found nothing changed.
        public var encoded = 0, unchanged = 0
        public var sent = 0, bytes = 0
        /// Encode time, and write + acknowledgement time per sent frame (ms).
        public var encodeMs = [Double](), transmitMs = [Double]()
        /// Frames whose change scan ran on the GPU, and the encoder's scan policy state at the time of the snapshot.
        public var gpuScans = 0, scan = ""
        /// Strips sent as photo records (`RetinaPhoto`).
        public var photoStrips = 0
        /// Strips sent as chroma records (`RetinaChroma`, tag 9).
        public var chromaStrips = 0
        /// Frames encoded on the Metal GPU encoder.
        public var gpuEncodes = 0
        /// Per frame: how long the capture waited for the encoder, and the encoded frame for the socket (ms).
        public var waitMs = [Double](), queuedMs = [Double]()
        /// Per sent frame: its number, the time it spent on this Mac from the capture being delivered to its first
        /// byte being written (ms), and the delivery time minus the capture's display time (ms; .nan when the capture
        /// carries none). The display adds its own half by number (`RetinaDelayMeter`).
        public var frameNumbers = [UInt64](), hostMs = [Double](), leadMs = [Double]()
        /// The most frames written and not yet acknowledged at once (sliding window; stays 0 without it).
        public var windowPeak = 0
        /// The encoder's dirty-rectangle state at the snapshot (`RetinaEncoder.dirtyHintSummary`), and the frames
        /// whose change scan a small hint bounded.
        public var hints = "", smallHints = 0
        /// Settling scans (`RetinaFrame.settleKey`) and how many of them found a strip to send.
        public var settles = 0, settleFinds = 0
        /// Frames that sent chroma strips at rest once more, lossless (`RetinaEncoder.restRefreshes`).
        public var rests = 0
        /// Per acknowledged frame: the viewer's next VBlank (the acknowledgement's arrival plus the phase it
        /// carries) minus the frame's display time on this Mac, in seconds. Modulo the refresh period it is the
        /// phase between the two displays' clocks; it stays put only while both refresh at the same rate.
        public var vblankOffsets = [Double]()
        public init() {}
    }

    /// Raw POSIX TCP server for plain-TCP 5K host sessions (`retina.socketHost`, default ON).
    /// Bypasses Network.framework's userspace framing and per-frame Data chunking on the 445 MB/s 5K60 path:
    /// sends GPU-packed `packedWire` slabs directly via `send()` with a 4 MB kernel send buffer, and packs
    /// smaller scroll/motion frames into a single persistent reusable buffer (zero per-frame malloc/madvise).
    private final class PlainSocketHost: @unchecked Sendable {
        let port: UInt16
        private let fdLock = NSLock()
        private var clientFd: Int32 = -1
        private var wakeWrite: Int32 = -1
        private var stopped = false
        private var ready = false
        private var wireBuf: UnsafeMutableRawPointer?
        private var wireCap = 0
        /// Real-time burst hint for large frame writes (`retina.sendInterval -bool NO` disables). Keeping the
        /// E-core cluster boosted during `send + ack` cuts 5K60 Thunderbolt TX CPU from ~27% to ~6–9% and shaves
        /// ~0.5–1.0 ms off p95 wire time.
        private let sendInterval: UnsafeMutableRawPointer? = {
            guard UserDefaults.standard.object(forKey: "retina.sendInterval") as? Bool ?? true else { return nil }
            return retina_interval_create("net.dualscreen.retina.send")
        }()
        private static let sendIntervalDeadline: UInt64 = 6_000_000  // 6 ms burst window
        private static let sendIntervalMinBytes = 65_536

        var isReady: Bool {
            fdLock.lock()
            defer { fdLock.unlock() }
            return ready && !stopped && clientFd >= 0
        }

        private static func setOpt(_ fd: Int32, _ level: Int32, _ name: Int32, _ value: Int32) {
            var v = value
            setsockopt(fd, level, name, &v, socklen_t(MemoryLayout<Int32>.size))
        }

        private static func setTimeout(_ fd: Int32, _ name: Int32, seconds: Int) {
            var tv = timeval(tv_sec: seconds, tv_usec: 0)
            setsockopt(fd, SOL_SOCKET, name, &tv, socklen_t(MemoryLayout<timeval>.size))
        }

        private var listenFd: Int32
        private var wakeRead: Int32
        private let secret: Data
        /// Sliding send window (`RetinaTicket.pipeWindow`): frames are written with `sendOnly` and a thread of its
        /// own reads their acknowledgements.
        let pipeWindow: Bool
        // Guarded by `fdLock`: frames written (or being written) and not yet acknowledged, when the last write or
        // acknowledgement happened, and who closes the descriptor (the acknowledgement thread while it runs).
        private var awaiting = 0, ackProgressAt = 0.0
        private var ackActive = false, closeAfterAcks = false
        /// A viewer that reads a frame and never acknowledges it ends the session after this long, like the
        /// receive timeout of the stop-and-wait path.
        private static let ackTimeout = 12.0

        private let expectedPeer: Data

        init?(secret: Data, route: RetinaCableRoute, pipeWindow: Bool = false) {
            guard var local = SocketReader.address(route.local, port: 0, interfaceIndex: route.index),
                  let peer = RetinaCableRoute.literal(route.peer) else { return nil }
            expectedPeer = peer
            self.secret = secret
            self.pipeWindow = pipeWindow
            let lfd = socket(local.family, SOCK_STREAM, 0)
            guard lfd >= 0 else { return nil }
            let bound = withUnsafePointer(to: &local.storage) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(lfd, $0, local.length) }
            }
            var actual = sockaddr_storage(), length = socklen_t(MemoryLayout<sockaddr_storage>.size)
            guard bound == 0, route.bindInterface(lfd, family: local.family), listen(lfd, 8) == 0,
                  withUnsafeMutablePointer(to: &actual, { pointer in
                      pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { getsockname(lfd, $0, &length) }
                  }) == 0 else { close(lfd); return nil }
            let boundPort = withUnsafePointer(to: &actual) { ptr in
                local.family == AF_INET
                    ? ptr.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { UInt16(bigEndian: $0.pointee.sin_port) }
                    : ptr.withMemoryRebound(to: sockaddr_in6.self, capacity: 1) { UInt16(bigEndian: $0.pointee.sin6_port) }
            }
            var fds: [Int32] = [-1, -1]
            guard pipe(&fds) == 0 else {
                close(lfd)
                return nil
            }
            _ = fcntl(fds[0], F_SETFL, O_NONBLOCK)
            _ = fcntl(fds[1], F_SETFL, O_NONBLOCK)
            self.listenFd = lfd
            self.wakeRead = fds[0]
            self.wakeWrite = fds[1]
            self.port = boundPort
        }

        /// `onAck` (sliding window only): each acknowledgement's frame number, phase and arrival time, in order,
        /// on the acknowledgement thread.
        func start(onAccepted: @escaping @Sendable () -> Void, onFailed: @escaping @Sendable (Error) -> Void,
                   onAck: (@Sendable (UInt64, UInt16, Double) -> Void)? = nil) {
            let lfd = listenFd
            let wr = wakeRead
            listenFd = -1
            wakeRead = -1
            let secret = self.secret
            let thread = Thread { [self] in
                acceptLoop(listenFd: lfd, wakeRead: wr, secret: secret,
                           onAccepted: onAccepted, onFailed: onFailed, onAck: onAck)
            }
            thread.name = "net.dualscreen.retina.host.accept"
            thread.qualityOfService = .userInteractive
            thread.start()
        }

        deinit {
            if let sendInterval { retina_interval_destroy(sendInterval) }
            if let wireBuf { free(wireBuf) }
            if listenFd >= 0 { close(listenFd) }
            if wakeRead >= 0 { close(wakeRead) }
            fdLock.lock()
            let cfd = clientFd
            clientFd = -1
            let ww = wakeWrite
            wakeWrite = -1
            fdLock.unlock()
            if cfd >= 0 { close(cfd) }
            if ww >= 0 { close(ww) }
        }

        private func isStoppedFlag() -> Bool {
            fdLock.lock()
            defer { fdLock.unlock() }
            return stopped
        }

        private func acceptLoop(listenFd: Int32, wakeRead: Int32, secret: Data,
                                onAccepted: @escaping @Sendable () -> Void,
                                onFailed: @escaping @Sendable (Error) -> Void,
                                onAck: (@Sendable (UInt64, UInt16, Double) -> Void)?) {
            defer {
                close(listenFd)
                close(wakeRead)
                fdLock.lock()
                let ww = wakeWrite
                wakeWrite = -1
                fdLock.unlock()
                if ww >= 0 { close(ww) }
            }
            let deadline = CACurrentMediaTime() + 12.0
            while !isStoppedFlag() {
                let remMs = Int32(max(0, (deadline - CACurrentMediaTime()) * 1000))
                if remMs == 0 { break }
                var pfds = [pollfd(fd: listenFd, events: Int16(POLLIN), revents: 0),
                            pollfd(fd: wakeRead, events: Int16(POLLIN), revents: 0)]
                let rc = poll(&pfds, 2, remMs)
                if rc < 0 {
                    if errno == EINTR { continue }
                    if !isStoppedFlag() { onFailed(NWError.posix(POSIXErrorCode(rawValue: errno) ?? .EIO)) }
                    return
                }
                if rc == 0 || (pfds[1].revents & Int16(POLLIN | POLLHUP | POLLERR)) != 0 || isStoppedFlag() { break }
                if (pfds[0].revents & Int16(POLLIN)) == 0 { continue }

                var addr = sockaddr_storage()
                var len = socklen_t(MemoryLayout<sockaddr_storage>.size)
                let cfd = withUnsafeMutablePointer(to: &addr) {
                    $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.accept(listenFd, $0, &len) }
                }
                if cfd < 0 {
                    if errno == EINTR || errno == EAGAIN { continue }
                    continue
                }
                let peer = withUnsafePointer(to: &addr) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { RetinaCableRoute.bytes($0) } }
                guard peer == expectedPeer else { close(cfd); continue }
                Self.setOpt(cfd, SOL_SOCKET, SO_NOSIGPIPE, 1)
                Self.setOpt(cfd, IPPROTO_TCP, TCP_NODELAY, 1)
                setBestSocketBuf(cfd, SO_SNDBUF)
                Self.setOpt(cfd, SOL_SOCKET, SO_RCVBUF, 256 << 10)
                Self.setOpt(cfd, SOL_SOCKET, SO_KEEPALIVE, 1)
                Self.setOpt(cfd, IPPROTO_TCP, TCP_KEEPALIVE, 2)
                Self.setOpt(cfd, IPPROTO_TCP, TCP_KEEPINTVL, 1)
                Self.setOpt(cfd, IPPROTO_TCP, TCP_KEEPCNT, 3)
                Self.setTimeout(cfd, SO_SNDTIMEO, seconds: 12)
                Self.setTimeout(cfd, SO_RCVTIMEO, seconds: 12)

                // Authenticate: viewer sends the 32-byte ticket secret first (6 s timeout).
                var got = [UInt8](repeating: 0, count: secret.count)
                var filled = 0
                let authDeadline = min(deadline, CACurrentMediaTime() + 6.0)
                var ok = false
                while filled < secret.count && !isStoppedFlag() {
                    let leftMs = Int32(max(0, (authDeadline - CACurrentMediaTime()) * 1000))
                    if leftMs == 0 { break }
                    var cp = [pollfd(fd: cfd, events: Int16(POLLIN), revents: 0),
                              pollfd(fd: wakeRead, events: Int16(POLLIN), revents: 0)]
                    let pr = poll(&cp, 2, leftMs)
                    if pr < 0 && errno == EINTR { continue }
                    if pr <= 0 || (cp[1].revents & Int16(POLLIN | POLLHUP | POLLERR)) != 0 { break }
                    let n = got.withUnsafeMutableBytes { buf in
                        Darwin.recv(cfd, buf.baseAddress! + filled, secret.count - filled, 0)
                    }
                    if n > 0 {
                        filled += n
                        if filled == secret.count {
                            ok = secret.withUnsafeBytes { expected in
                                got.withUnsafeBytes { received in timingsafe_bcmp(expected.baseAddress!, received.baseAddress!, secret.count) == 0 }
                            }
                            break
                        }
                    } else if n < 0 && errno == EINTR {
                        continue
                    } else {
                        break
                    }
                }
                if ok {
                    fdLock.lock()
                    if stopped {
                        fdLock.unlock()
                        close(cfd)
                        return
                    }
                    clientFd = cfd
                    ready = true
                    let acks = pipeWindow ? onAck : nil
                    ackActive = acks != nil
                    fdLock.unlock()
                    if let acks { startAckThread(fd: cfd, onAck: acks, onFailed: onFailed) }
                    onAccepted()
                    return
                }
                close(cfd)
            }
            if !isStoppedFlag() {
                onFailed(NWError.posix(.ETIMEDOUT))
            }
        }

        private func sendAll(_ fd: Int32, _ ptr: UnsafeRawPointer, _ count: Int) throws {
            var sent = 0
            while sent < count {
                let n = Darwin.send(fd, ptr + sent, count - sent, 0)
                if n > 0 {
                    sent += n
                } else if n < 0 && errno == EINTR {
                    continue
                } else {
                    let e = errno == EAGAIN || errno == EWOULDBLOCK ? POSIXErrorCode.ETIMEDOUT
                        : (POSIXErrorCode(rawValue: errno) ?? .EIO)
                    throw NWError.posix(e)
                }
            }
        }

        private func recvAll(_ fd: Int32, _ ptr: UnsafeMutableRawPointer, _ count: Int) throws {
            var got = 0
            while got < count {
                let n = Darwin.recv(fd, ptr + got, count - got, 0)
                if n > 0 {
                    got += n
                } else if n == 0 {
                    throw NWError.posix(.ECONNRESET)
                } else if errno == EINTR {
                    continue
                } else {
                    let e = errno == EAGAIN || errno == EWOULDBLOCK ? POSIXErrorCode.ETIMEDOUT
                        : (POSIXErrorCode(rawValue: errno) ?? .EIO)
                    throw NWError.posix(e)
                }
            }
        }

        /// The acknowledgement reader of the sliding window. It holds this object only while it waits (a second at
        /// most), so a host that is dropped without `stop()` still closes its socket.
        private func startAckThread(fd: Int32, onAck: @escaping @Sendable (UInt64, UInt16, Double) -> Void,
                                    onFailed: @escaping @Sendable (Error) -> Void) {
            let thread = Thread { [weak self] in
                var word: UInt64 = 0, got = 0
                while let host = self, host.ackStep(fd, &word, &got, onAck: onAck, onFailed: onFailed) {}
            }
            thread.name = "net.dualscreen.retina.host.ack"
            thread.qualityOfService = .userInteractive
            thread.start()
        }

        /// Waits up to a second for acknowledgement bytes and reports a complete word. False when the thread is
        /// done: the channel stopped, or the stream failed (`onFailed`, unless stopped).
        private func ackStep(_ fd: Int32, _ word: inout UInt64, _ got: inout Int,
                             onAck: @Sendable (UInt64, UInt16, Double) -> Void,
                             onFailed: @Sendable (Error) -> Void) -> Bool {
            var failure: Error?
            var item = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
            let status = poll(&item, 1, 1000)
            if status < 0 {
                let code = errno
                if code != EINTR { failure = NWError.posix(POSIXErrorCode(rawValue: code) ?? .EIO) }
            } else if status == 0 {
                // A quiet second is normal while nothing is on the wire; it is a failure only once a frame has
                // waited `ackTimeout` for its acknowledgement.
                fdLock.lock()
                let overdue = awaiting > 0 && CACurrentMediaTime() - ackProgressAt >= Self.ackTimeout
                fdLock.unlock()
                if overdue { failure = NWError.posix(.ETIMEDOUT) }
            } else {
                let filled = got
                let n = withUnsafeMutableBytes(of: &word) { Darwin.recv(fd, $0.baseAddress! + filled, 8 - filled, 0) }
                let code = errno
                if n > 0 {
                    got += n
                    if got == 8 {
                        got = 0
                        let raw = UInt64(bigEndian: word), at = CACurrentMediaTime()
                        fdLock.lock()
                        awaiting = max(0, awaiting - 1)
                        ackProgressAt = at
                        fdLock.unlock()
                        onAck(raw & retinaAckSequenceMask, UInt16(raw >> 48), at)
                    }
                } else if n == 0 {
                    failure = NWError.posix(.ECONNRESET)
                } else if code != EINTR && code != EAGAIN && code != EWOULDBLOCK {
                    failure = NWError.posix(POSIXErrorCode(rawValue: code) ?? .EIO)
                }
            }
            fdLock.lock()
            if failure == nil && !stopped {
                fdLock.unlock()
                return true
            }
            let quiet = stopped
            ackActive = false
            // `closeClient()` ran while this thread still used the descriptor: close it here.
            let cfd = closeAfterAcks ? clientFd : -1
            if cfd >= 0 { clientFd = -1 }
            fdLock.unlock()
            if cfd >= 0 { close(cfd) }
            if !quiet, let failure { onFailed(failure) }
            return false
        }

        /// Called serially on `RetinaVideoHost.sendQueue`.
        func sendAndAck(_ frame: RetinaFrame) throws { try transmit(frame, awaitAck: true) }

        /// Sliding window: the same wire write as `sendAndAck` without waiting for the acknowledgement, which the
        /// acknowledgement thread reads. Called serially on `RetinaVideoHost.sendQueue`.
        func sendOnly(_ frame: RetinaFrame) throws {
            // Counted before the first byte: the acknowledgement can arrive before the write returns.
            fdLock.lock()
            awaiting += 1
            ackProgressAt = CACurrentMediaTime()
            fdLock.unlock()
            try transmit(frame, awaitAck: false)
            fdLock.lock()
            ackProgressAt = CACurrentMediaTime()
            fdLock.unlock()
        }

        private func transmit(_ frame: RetinaFrame, awaitAck: Bool) throws {
            fdLock.lock()
            let fd = stopped ? -1 : clientFd
            fdLock.unlock()
            guard fd >= 0 else { throw NWError.posix(.ECANCELED) }

            let totalBytes: Int
            if let bytes = frame.packedWire {
                totalBytes = bytes.count
            } else {
                var sum = 20
                for s in frame.strips { sum += 4 + s.count }
                totalBytes = sum
            }
            var burst = retina_interval_token()
            let inBurst = totalBytes >= Self.sendIntervalMinBytes && sendInterval != nil
                && retina_interval_begin(sendInterval, Self.sendIntervalDeadline, &burst) == 0
            defer { if inBurst { retina_interval_end(sendInterval, &burst) } }

            if let bytes = frame.packedWire {
                let total = bytes.count
                if total > 0 {
                    try bytes.withUnsafeBytes { (ptr: UnsafePointer<UInt8>) in
                        try sendAll(fd, UnsafeRawPointer(ptr), total)
                    }
                }
            } else {
                let total = totalBytes
                if wireCap < total {
                    let nextCap = max(total, max(wireCap * 2, RetinaFrame.stripBytes + 65536))
                    let grown = wireBuf == nil ? malloc(nextCap) : realloc(wireBuf, nextCap)
                    guard let grown else { throw NWError.posix(.ENOMEM) }
                    wireBuf = grown
                    wireCap = nextCap
                }
                let dst = wireBuf!
                dst.storeBytes(of: UInt32(bigEndian: 0x4452_3230), toByteOffset: 0, as: UInt32.self)  // "DR20"
                dst.storeBytes(of: frame.number.bigEndian, toByteOffset: 4, as: UInt64.self)
                dst.storeBytes(of: frame.mask.bigEndian, toByteOffset: 12, as: UInt64.self)
                var off = 20
                for s in frame.strips {
                    dst.storeBytes(of: UInt32(s.count).bigEndian, toByteOffset: off, as: UInt32.self)
                    off += 4
                    if !s.isEmpty {
                        s.withUnsafeBytes { buf in
                            if let src = buf.baseAddress { memcpy(dst + off, src, buf.count) }
                        }
                        off += s.count
                    }
                }
                try sendAll(fd, dst, total)
            }
            guard awaitAck else { return }

            var ackBE: UInt64 = 0
            try withUnsafeMutableBytes(of: &ackBE) { buf in
                try recvAll(fd, buf.baseAddress!, 8)
            }
            guard UInt64(bigEndian: ackBE) == frame.number else { throw VideoError.invalidFrame }
        }

        func stop() {
            fdLock.lock()
            if stopped {
                fdLock.unlock()
                return
            }
            stopped = true
            let cfd = clientFd
            let ww = wakeWrite
            fdLock.unlock()
            if ww >= 0 {
                var byte: UInt8 = 1
                _ = Darwin.write(ww, &byte, 1)
            }
            if cfd >= 0 { _ = shutdown(cfd, SHUT_RDWR) }
        }

        /// Called on `RetinaVideoHost.sendQueue` after `stop()` has unwound any in-flight send/recv.
        func closeClient() {
            fdLock.lock()
            if ackActive {
                // The acknowledgement thread may be inside poll/recv on it: it closes the descriptor as it ends.
                closeAfterAcks = true
                fdLock.unlock()
                return
            }
            let cfd = clientFd
            clientFd = -1
            fdLock.unlock()
            if cfd >= 0 { close(cfd) }
        }
    }

    /// A TLS send includes the viewer’s acknowledgement. If it repeatedly takes longer than a refresh and
    /// encoded frames are already waiting, reserve the encoder for a fresher capture near the next send.
    struct RetinaTLSPacing {
        private let configuredDepth: Int
        private var pressure = 0, secondsPerByte = 0.0, encodeSeconds = 0.006
        private var lastAck: Double?

        init(configuredDepth: Int) { self.configuredDepth = min(max(configuredDepth, 0), 3) }

        var depth: Int { configuredDepth > 0 ? configuredDepth : (pressure >= 3 ? 1 : 2) }

        mutating func encoded(seconds: Double) {
            guard configuredDepth == 0 else { return }
            encodeSeconds = 0.75 * encodeSeconds + 0.25 * min(seconds, 0.050)
        }

        mutating func acknowledged(bytes: Int, seconds: Double, waiting: Bool, at now: Double) {
            guard configuredDepth == 0, bytes > 0 else { return }
            lastAck = now
            if seconds > 1.0 / 60 && waiting {
                pressure = min(6, pressure + 1)
            } else {
                pressure = max(0, pressure - 2)
            }
            if bytes >= 256 << 10 {
                let rate = seconds / Double(bytes)
                secondsPerByte = secondsPerByte == 0 ? rate : 0.75 * secondsPerByte + 0.25 * rate
            }
        }

        mutating func delayForWrite(bytes: Int, at now: Double) -> Double? {
            guard configuredDepth == 0, let lastAck else { return nil }
            if now - lastAck > 0.2 {
                self = RetinaTLSPacing(configuredDepth: 0)
                return nil
            }
            guard pressure >= 3 else { return nil }
            // Under sustained pressure, leave the estimated encode time plus a small lead before the ACK.
            let delay = 0.98 * secondsPerByte * Double(bytes) - encodeSeconds - 0.00075
            return delay > 0.002 ? min(delay, 0.050) : nil
        }
    }

    public final class RetinaVideoHost: @unchecked Sendable {
        private let queue = DispatchQueue(label: "net.dualscreen.retina.host", qos: .userInteractive)
        private let encodeQueue = DispatchQueue(label: "net.dualscreen.retina.host.encode", qos: .userInteractive)
        /// Runs socket writes at `.userInteractive` by default so CPU saturation (video renders, builds) never
        /// starves frame transmission on Apple Silicon E-cores (`retina.sendQoS` = "utility" restores E-core placement).
        private static let sendQueueQoS: DispatchQoS = {
            switch UserDefaults.standard.string(forKey: "retina.sendQoS")?.lowercased() {
            case "utility": return .utility
            case "default": return .default
            case "userinitiated": return .userInitiated
            case "userinteractive", "ui": return .userInteractive
            default: return .userInteractive
            }
        }()
        private let sendQueue = DispatchQueue(label: "net.dualscreen.retina.host.send", qos: RetinaVideoHost.sendQueueQoS)
        private let lock = NSLock()
        private let codec: RetinaEncoder
        private let listener: NWListener?
        private var socket: NWConnection?, candidates = [ObjectIdentifier: NWConnection]()
        private let plainSocket: PlainSocketHost?
        private var nwSendBatch = Data(capacity: RetinaFrame.stripBytes + 64)
        /// Raw POSIX TCP socket for plain-TCP sessions (`retina.socketHost -bool NO` requires TLS).
        static let socketHost = UserDefaults.standard.object(forKey: "retina.socketHost") as? Bool ?? true
        private var latest: CVPixelBuffer?, stopped = false
        private var latestAt = 0.0
        /// Union of `SCStreamFrameInfo.dirtyRects` strip masks across all offered/superseded captures since last encode.
        private var pendingDirtyMask: UInt64 = 0
        /// When the pending capture was delivered and its display time.
        private var latestShown = Double.nan
        /// The pending capture is a settling scan (`RetinaFrame.settleKey`) and nothing newer.
        private var latestSettling = false
        /// `codec.restRefreshes` as of the last encoded frame.
        private var restsSeen = 0
        private var encoding = false, sending = false
        private var keepaliveTimer: DispatchSourceTimer?
        private var stashTotals = (reused: 0, stashed: 0)
        private var pipeline = RetinaPipelineStats()
        public func takeStats() -> RetinaPipelineStats {
            lock.lock()
            defer { lock.unlock() }
            let taken = pipeline
            pipeline = RetinaPipelineStats()
            return taken
        }
        /// Strip-stash records sent so far (REUSE, STASH).
        public var stashCounts: (reused: Int, stashed: Int) { lock.lock(); defer { lock.unlock() }; return stashTotals }
        private func addStash(_ stats: (reused: Int, stashed: Int)) {
            lock.lock()
            stashTotals.reused += stats.reused
            stashTotals.stashed += stats.stashed
            lock.unlock()
        }
        private struct PreparedFrame {
            let frame: RetinaFrame
            let at: Double
            let capture: (at: Double, shown: Double)
        }
        /// An explicit queue depth keeps fixed buffering on every transport. Raw TCP uses two by default.
        private static let configuredDepth = UserDefaults.standard.integer(forKey: "retina.preparedDepth")
        private var tlsPacing = RetinaTLSPacing(configuredDepth: RetinaVideoHost.configuredDepth)
        private var tlsWake: (number: UInt64, work: DispatchWorkItem)?
        private var prepared = [PreparedFrame]()
        /// The sliding send window is on (`RetinaTicket.pipeWindow`, on the raw plain-TCP socket only): up to
        /// `windowFrames` frames are written before the first of them is acknowledged, so the cable carries frame
        /// N+1 while the viewer still decodes N-1 and holds N. Off, every frame waits for the previous one's
        /// acknowledgement (stop-and-wait).
        public let pipeWindow: Bool
        /// Frames allowed on the wire at once with the window (`retina.windowFrames`, default 2, range 1...3), and
        /// the bytes in flight above which a second frame waits (so the kernel buffers hold what is written).
        public static let windowFrames: Int = {
            let v = UserDefaults.standard.integer(forKey: "retina.windowFrames")
            return v > 0 ? min(max(v, 1), 3) : 2
        }()
        private static let maxWindowBytes = 12 << 20
        /// A frame written (or being written) and not yet acknowledged.
        private final class WindowFrame {
            let number: UInt64, size: Int
            let capture: (at: Double, shown: Double)
            /// When its write began and how long it waited after encode (including `sendQueue` dispatch):
            /// set on `sendQueue` before the first byte, read on `queue`, both under `lock`.
            var t0 = 0.0, queued = 0.0
            init(number: UInt64, size: Int, queued: Double, capture: (at: Double, shown: Double)) {
                self.number = number
                self.size = size
                self.queued = queued
                self.capture = capture
            }
        }
        /// In wire order; touched only on `queue`.
        private var inFlight = [WindowFrame](), inFlightBytes = 0
        private var viewerPhase: UInt16 = 0
        private var phaseHandler: ((UInt16) -> Void)?
        /// The top 16 bits of the viewer's latest windowed acknowledgement: reserved for its VBlank phase in
        /// microseconds (viewers send 0 today).
        public var lastViewerPhaseMicros: UInt16 { lock.lock(); defer { lock.unlock() }; return viewerPhase }
        /// Called on the channel queue with the phase of each windowed acknowledgement.
        public var onViewerPhase: ((UInt16) -> Void)? {
            get { lock.lock(); defer { lock.unlock() }; return phaseHandler }
            set { lock.lock(); phaseHandler = newValue; lock.unlock() }
        }
        private var changedHandler: (() -> Void)?
        /// Called on the encode queue for each frame that differed from the one before it.
        public var onChangedFrame: (() -> Void)? {
            get { lock.lock(); defer { lock.unlock() }; return changedHandler }
            set { lock.lock(); changedHandler = newValue; lock.unlock() }
        }
        /// The encoder may send Tag 10 / Tag 11 strips (`RetinaTicket.motionV2`).
        public let motionV2: Bool
        private let failure: (Error) -> Void
        /// 8-bit BGRA session: only buffers of `pixelFormat` are encoded (frames captured before a depth switch are
        /// dropped).
        public let depth8: Bool
        private let pixelFormat: OSType
        /// Called once, on the channel queue, when the viewer's socket is up (a depth switch then closes the old
        /// channel, so the viewer never sees its socket drop before it has moved to the new one). Set at init only:
        /// the listener can be ready before the caller's next line runs.
        private var connected: (() -> Void)?

        /// The pixel stream runs over plain TCP (no TLS).
        public var plain: Bool { plainSocket != nil }
        /// Active quality/chroma mode on the encoder (live-switchable without restarting the channel).
        public var qualityMode: RetinaQualityMode { codec.qualityMode }
        public func setQualityMode(_ mode: RetinaQualityMode) { codec.setQualityMode(mode) }
        public init(motionCopies: Bool = false, stripCache: Bool = false, gpuLZ4: Bool = false, depth8: Bool = false,
                    plainRoute: RetinaCableRoute? = nil, photo: Bool = false, photoRank: Bool = false, chroma: Bool = false,
                    predict420: Bool = false, chromaTiles: Bool = false,
                    motionV2: Bool = false, pipeWindow: Bool = false,
                    qualityMode: RetinaQualityMode = .lossless444, connected: (() -> Void)? = nil,
                    offer: @escaping (RetinaTicket) -> Void, failure: @escaping (Error) -> Void) throws {
            self.depth8 = depth8
            self.connected = connected
            self.motionV2 = motionV2
            pixelFormat = RetinaFrame.pixelFormat(depth8: depth8)
            codec = RetinaEncoder(motionCopies: motionCopies,
                                  stripCacheSlots: stripCache ? RetinaStripCache.defaultSlots : 0, gpuChunks: gpuLZ4,
                                  photo: photo, photoRank: photo && photoRank, depth8: depth8,
                                  chroma: chroma, predict420: predict420, chromaTiles: chromaTiles,
                                  motionV2: motionV2, qualityMode: qualityMode)
            codec.keepGPUWarm()
            self.failure = failure
            let secret = SymmetricKey(size: .bits256).withUnsafeBytes { Data($0) }
            if let plainRoute, Self.socketHost, let rawHost = PlainSocketHost(secret: secret, route: plainRoute, pipeWindow: pipeWindow) {
                plainSocket = rawHost
                listener = nil
                self.pipeWindow = pipeWindow
                rawHost.start(
                    onAccepted: { [weak self] in
                        self?.queue.async {
                            guard let self, !self.isStopped else { return }
                            if let connected = self.connected {
                                self.connected = nil
                                connected()
                            }
                            self.startKeepalive()
                            self.pump()
                        }
                    },
                    onFailed: { [weak self] e in
                        self?.queue.async { self?.failed(e) }
                    },
                    onAck: { [weak self] sequence, phase, at in
                        self?.queue.async { self?.acknowledged(sequence, phase: phase, at: at) }
                    }
                )
                let port = rawHost.port
                queue.async {
                    offer(.init(port: port, secret: secret, depth8: depth8, plain: true, pipeWindow: pipeWindow))
                }
                return
            }
            plainSocket = nil
            self.pipeWindow = false
            let nwListener = try NWListener(using: SessionTLS.parameters(identity: "DualScreen-RGB10-v2", secret: secret, keepalive: true))
            listener = nwListener
            nwListener.stateUpdateHandler = { [weak self] state in
                guard let self else { return }
                if case .ready = state, let port = nwListener.port {
                    offer(.init(port: port.rawValue, secret: secret, depth8: depth8))
                }
                if case .failed(let e) = state { self.failed(e) }
            }
            nwListener.newConnectionHandler = { [weak self] conn in self?.accept(conn) ?? conn.cancel() }
            nwListener.start(queue: queue)
            queue.asyncAfter(deadline: .now() + 12) { [weak self] in
                if let self, self.socket == nil { self.failed(NWError.posix(.ETIMEDOUT)) }
            }
        }
        private func accept(_ conn: NWConnection) {
            guard socket == nil, candidates.count < 4, !isStopped else {
                conn.cancel()
                return
            }
            let id = ObjectIdentifier(conn)
            candidates[id] = conn
            queue.asyncAfter(deadline: .now() + 6) { [weak self, weak conn] in
                guard let self, let conn, self.candidates[id] === conn else { return }
                self.candidates.removeValue(forKey: id)
                conn.cancel()
            }
            conn.stateUpdateHandler = { [weak self, weak conn] state in
                guard let self, let conn else { return }
                switch state {
                case .ready:
                    guard self.candidates.removeValue(forKey: id) != nil, self.socket == nil, !self.isStopped else {
                        conn.cancel()
                        return
                    }
                    self.socket = conn
                    self.listener?.cancel()
                    for other in self.candidates.values { other.cancel() }
                    self.candidates.removeAll()
                    let connected = self.connected
                    self.connected = nil
                    connected?()
                    self.startKeepalive()
                    self.pump()
                case .cancelled:
                    self.candidates.removeValue(forKey: id)
                case .failed(let e):
                    self.candidates.removeValue(forKey: id)
                    if self.socket === conn { self.failed(e) }
                default: break
                }
            }
            conn.start(queue: queue)
        }
        private var isStopped: Bool {
            lock.lock()
            defer { lock.unlock() }
            return stopped
        }
        /// `shown`: the capture's display time on the CACurrentMediaTime clock (ScreenCaptureKit's presentation
        /// timestamp), when there is one.
        public func offer(_ pixel: CVPixelBuffer, shown: Double = .nan) {
            guard CVPixelBufferGetPixelFormatType(pixel) == pixelFormat else { return }
            let frameDirty: UInt64 = {
                let raw: AnyObject?
                if #available(macOS 12.0, *) {
                    raw = CVBufferCopyAttachment(pixel, RetinaFrame.dirtyMaskKey, nil)
                } else {
                    raw = CVBufferGetAttachment(pixel, RetinaFrame.dirtyMaskKey, nil)?.takeUnretainedValue()
                }
                if let n = raw as? NSNumber {
                    let m = n.uint64Value & RetinaFrame.fullMask
                    return m == 0 ? RetinaFrame.fullMask : m
                }
                return RetinaFrame.fullMask
            }()
            let settling: Bool
            if #available(macOS 12.0, *) {
                settling = CVBufferCopyAttachment(pixel, RetinaFrame.settleKey, nil) != nil
            } else {
                settling = CVBufferGetAttachment(pixel, RetinaFrame.settleKey, nil) != nil
            }
            lock.lock()
            guard !stopped else {
                lock.unlock()
                return
            }
            pipeline.offered += 1
            if latest != nil { pipeline.superseded += 1 }
            let wake = latest == nil
            // Offered on top of a capture that is still waiting, the settling scan is that capture's own scan.
            latestSettling = settling && (latest == nil || latestSettling)
            latest = pixel
            latestAt = CACurrentMediaTime()
            latestShown = shown
            pendingDirtyMask |= frameDirty
            lock.unlock()
            if wake {
                queue.async {
                    if self.socket != nil || self.plainSocket?.isReady == true { self.startKeepalive() }
                    self.pump()
                }
            }
        }
        private func startKeepalive() {
            guard keepaliveTimer == nil, !isStopped else { return }
            let timer = DispatchSource.makeTimerSource(queue: queue)
            timer.schedule(deadline: .now() + .milliseconds(400), repeating: .milliseconds(400), leeway: .milliseconds(50))
            timer.setEventHandler { [weak self] in
                guard let self, !self.isStopped, !self.encoding else { return }
                self.lock.lock()
                let hasLatest = self.latest != nil
                let recent = self.latestAt > 0 && (CACurrentMediaTime() - self.latestAt) < 30.0
                self.lock.unlock()
                guard recent else {
                    self.keepaliveTimer?.cancel()
                    self.keepaliveTimer = nil
                    return
                }
                guard !hasLatest else { return }
                self.encoding = true
                self.encodeQueue.async {
                    self.codec.keepGPUWarm()
                    self.queue.async {
                        self.encoding = false
                        if !self.isStopped { self.pump() }
                    }
                }
            }
            keepaliveTimer = timer
            timer.resume()
        }
        private func cancelTLSWake() {
            tlsWake?.work.cancel()
            tlsWake = nil
        }
        /// Called once per TLS send, on the host queue. The ACK always releases the hold first if it arrives early.
        private func scheduleTLSEncode(for number: UInt64, bytes: Int) {
            guard let delay = tlsPacing.delayForWrite(bytes: bytes, at: CACurrentMediaTime()) else { return }
            let work = DispatchWorkItem { [weak self] in
                guard let self, self.tlsWake?.number == number else { return }
                self.tlsWake = nil
                self.pump()
            }
            tlsWake = (number, work)
            queue.asyncAfter(deadline: .now() + delay, execute: work)
        }

        private func pump() {
            let ready = socket != nil || (plainSocket?.isReady == true)
            guard ready, !isStopped else { return }
            // Sliding window: the next frame may be written while earlier ones await their acknowledgement, up to
            // at most `windowFrames` frames. Another frame may start while fewer than `maxWindowBytes` are outstanding.
            let windowOpen = !pipeWindow || inFlight.isEmpty
                || (inFlight.count < Self.windowFrames && inFlightBytes < Self.maxWindowBytes)
            if !sending, !prepared.isEmpty, windowOpen {
                let next = prepared.removeFirst()
                let frame = next.frame
                sending = true
                let queued = (CACurrentMediaTime() - next.at) * 1000
                let capture = next.capture
                if let plainSocket, pipeWindow {
                    // On the list before its first byte is written: the acknowledgement may overtake the write's
                    // return. Its statistics are recorded when it is acknowledged (`acknowledged`).
                    let entry = WindowFrame(number: frame.number, size: frame.strips.reduce(0) { $0 + $1.count },
                                            queued: queued, capture: capture)
                    inFlight.append(entry)
                    inFlightBytes += entry.size
                    lock.lock()
                    pipeline.windowPeak = max(pipeline.windowPeak, inFlight.count)
                    lock.unlock()
                    sendQueue.async {
                        do {
                            let t0 = CACurrentMediaTime()
                            self.lock.lock()
                            entry.t0 = t0
                            entry.queued = (t0 - next.at) * 1000
                            self.lock.unlock()
                            try plainSocket.sendOnly(frame)
                            self.queue.async {
                                self.sending = false
                                self.pump()
                            }
                        } catch { self.queue.async { self.failed(error) } }
                    }
                } else if let plainSocket {
                    sendQueue.async {
                        do {
                            let t0 = CACurrentMediaTime()
                            let actualQueued = (t0 - next.at) * 1000
                            try plainSocket.sendAndAck(frame)
                            let ms = (CACurrentMediaTime() - t0) * 1000
                            let size = frame.strips.reduce(0) { $0 + $1.count }
                            self.lock.lock()
                            self.pipeline.sent += 1
                            self.pipeline.bytes += size
                            self.pipeline.transmitMs.append(ms)
                            self.pipeline.queuedMs.append(actualQueued)
                            self.pipeline.frameNumbers.append(frame.number)
                            self.pipeline.hostMs.append((t0 - capture.at) * 1000)
                            self.pipeline.leadMs.append((capture.at - capture.shown) * 1000)
                            self.lock.unlock()
                            self.queue.async {
                                self.sending = false
                                self.pump()
                            }
                        } catch { self.queue.async { self.failed(error) } }
                    }
                } else if let socket {
                    let size = frame.strips.reduce(0) { $0 + $1.count }
                    scheduleTLSEncode(for: frame.number, bytes: size)
                    Task {
                        do {
                            let t0 = CACurrentMediaTime()
                            try await transmit(frame, on: socket)
                            let ackAt = CACurrentMediaTime()
                            let ms = (ackAt - t0) * 1000
                            lock.lock()
                            pipeline.sent += 1
                            pipeline.bytes += size
                            pipeline.transmitMs.append(ms)
                            pipeline.queuedMs.append(queued)
                            pipeline.frameNumbers.append(frame.number)
                            pipeline.hostMs.append((t0 - capture.at) * 1000)
                            pipeline.leadMs.append((capture.at - capture.shown) * 1000)
                            lock.unlock()
                            queue.async {
                                self.cancelTLSWake()
                                self.tlsPacing.acknowledged(bytes: size, seconds: ms / 1000,
                                                           waiting: !self.prepared.isEmpty, at: ackAt)
                                self.sending = false
                                self.pump()
                            }
                        } catch { queue.async { self.failed(error) } }
                    }
                }
            }
            // Only unencoded captures are replaceable. A second raw frame on the wire occupies one queue place.
            // Keep the newest capture and the union of its dirty strips until the encoder can actually start.
            guard !encoding, tlsWake == nil, prepared.count + max(0, inFlight.count - 1) < tlsPacing.depth else { return }
            lock.lock()
            let image = latest
            latest = nil
            let dirtyMask = pendingDirtyMask == 0 ? RetinaFrame.fullMask : pendingDirtyMask
            pendingDirtyMask = 0
            let capture = (at: latestAt, shown: latestShown)
            let settling = latestSettling
            latestSettling = false
            if image != nil { pipeline.waitMs.append((CACurrentMediaTime() - latestAt) * 1000) }
            lock.unlock()
            guard let image else { return }
            encoding = true
            encodeQueue.async {
                do {
                    let t0 = CACurrentMediaTime()
                    let frame = try self.codec.encode(image, dirtyHint: dirtyMask, atRest: settling)
                    let ms = (CACurrentMediaTime() - t0) * 1000
                    let scannedOnGPU = self.codec.lastScan.gpu, scan = self.codec.scanSummary
                    let hints = self.codec.dirtyHintSummary + self.codec.captureCheckSummary, smallHint = self.codec.lastHintWasSmall
                    let photoStrips = self.codec.lastPhotoStrips, chromaStrips = self.codec.lastChromaStrips
                    let encodedOnGPU = self.codec.lastEncodedOnGPU, rests = self.codec.restRefreshes
                    self.lock.lock()
                    self.pipeline.rests += rests - self.restsSeen
                    self.restsSeen = rests
                    if frame != nil { self.pipeline.encoded += 1 } else { self.pipeline.unchanged += 1 }
                    let changed = frame != nil && !settling ? self.changedHandler : nil
                    if settling {
                        self.pipeline.settles += 1
                        if frame != nil { self.pipeline.settleFinds += 1 }
                    }
                    self.pipeline.encodeMs.append(ms)
                    if scannedOnGPU { self.pipeline.gpuScans += 1 }
                    if encodedOnGPU { self.pipeline.gpuEncodes += 1 }
                    self.pipeline.scan = scan
                    self.pipeline.hints = hints
                    if smallHint { self.pipeline.smallHints += 1 }
                    if frame != nil {
                        self.pipeline.photoStrips += photoStrips
                        self.pipeline.chromaStrips += chromaStrips
                    }
                    self.lock.unlock()
                    changed?()
                    if frame != nil {
                        let stats = self.codec.lastCacheStats
                        self.addStash(stats)
                    }
                    if !encodedOnGPU {
                        self.codec.keepGPUWarm(minGap: 0.9)
                    }
                    self.queue.async {
                        self.encoding = false
                        guard !self.isStopped else { return }
                        if let frame {
                            if self.socket != nil { self.tlsPacing.encoded(seconds: ms / 1000) }
                            self.prepared.append(PreparedFrame(frame: frame, at: CACurrentMediaTime(), capture: capture))
                        }
                        self.pump()
                    }
                } catch { self.queue.async { self.failed(error) } }
            }
        }
        /// Sliding window, on `queue`: the viewer acknowledged a frame. Acknowledgements come in frame order, one per
        /// frame; anything else ends the session (the frames are deltas, so none may be lost or reordered).
        private func acknowledged(_ sequence: UInt64, phase: UInt16, at: Double) {
            guard !isStopped else { return }
            guard let head = inFlight.first, head.number & retinaAckSequenceMask == sequence else {
                failed(VideoError.invalidFrame)
                return
            }
            inFlight.removeFirst()
            inFlightBytes -= head.size
            lock.lock()
            let t0 = head.t0
            pipeline.sent += 1
            pipeline.bytes += head.size
            pipeline.transmitMs.append((at - t0) * 1000)
            pipeline.queuedMs.append(head.queued)
            pipeline.frameNumbers.append(head.number)
            pipeline.hostMs.append((t0 - head.capture.at) * 1000)
            pipeline.leadMs.append((head.capture.at - head.capture.shown) * 1000)
            if phase != 0, head.capture.shown.isFinite { pipeline.vblankOffsets.append(at + Double(phase) / 1e6 - head.capture.shown) }
            viewerPhase = phase
            let report = phaseHandler
            lock.unlock()
            report?(phase)
            pump()
        }
        private func transmit(_ frame: RetinaFrame, on socket: NWConnection) async throws {
            let watchdog = DispatchSource.makeTimerSource(queue: queue)
            watchdog.setEventHandler { socket.cancel() }
            func progress() { watchdog.schedule(deadline: .now() + 12) }
            progress()
            watchdog.resume()
            defer { watchdog.cancel() }
            if let bytes = frame.packedWire, plain && !Self.singleSend {
                try await write(bytes, socket)
            } else if Self.singleSend {
                // Pipelined batches: each 4 MB batch is queued on the connection as soon as it is built, without
                // waiting for the previous one to be processed (the old path waited after every 1.3 MB batch,
                // leaving the wire idle while the next one was assembled). NWConnection keeps sends in order; only
                // the last is awaited, and a failed earlier send cancels the socket so that await throws.
                let limit = 4 << 20
                var batch = Data(capacity: limit + RetinaFrame.stripBytes)
                batch.append(contentsOf: "DR20".utf8)
                batch.append(word(frame.number))
                batch.append(word(frame.mask))
                for strip in frame.strips {
                    if batch.count + 4 + strip.count > limit {
                        socket.send(content: batch, completion: .contentProcessed { if $0 != nil { socket.cancel() } })
                        batch = Data(capacity: limit + RetinaFrame.stripBytes)
                    }
                    batch.append(word(UInt32(strip.count)))
                    batch.append(strip)
                }
                try await write(batch, socket)
            } else {
                nwSendBatch.removeAll(keepingCapacity: true)
                nwSendBatch.append(contentsOf: "DR20".utf8)
                nwSendBatch.append(word(frame.number))
                nwSendBatch.append(word(frame.mask))
                for strip in frame.strips {
                    if nwSendBatch.count + 4 + strip.count > RetinaFrame.stripBytes {
                        try await write(nwSendBatch, socket)
                        progress()
                        nwSendBatch.removeAll(keepingCapacity: true)
                    }
                    nwSendBatch.append(word(UInt32(strip.count)))
                    nwSendBatch.append(strip)
                }
                try await write(nwSendBatch, socket)
            }
            progress()
            let ack = try await read(8, socket)
            guard frame.number == number(ack) else { throw VideoError.invalidFrame }
        }
        private var retired = false
        /// Off by default: a cable A/B (bench/sendab, 80 frames x 3 rounds) showed the batched path already fills the
        /// Thunderbolt bridge (~13 Gbit/s); 4 MB pipelined batches were equal on 18.7 MB frames and 1.2 ms slower on 6 MB.
        static let singleSend = UserDefaults.standard.object(forKey: "retina.singleSend") as? Bool ?? false
        /// Being replaced by a new channel (depth switch): a later socket error closes it quietly instead of
        /// ending the session, since the viewer drops this socket as it moves to the new one.
        public func retire() {
            lock.lock()
            retired = true
            lock.unlock()
        }
        private func failed(_ error: Error) {
            guard !isStopped else { return }
            lock.lock()
            let quiet = retired
            lock.unlock()
            stop()
            if !quiet { failure(error) }
        }
        public func stop() {
            lock.lock()
            stopped = true
            latest = nil
            lock.unlock()
            plainSocket?.stop()
            sendQueue.async { [plainSocket] in plainSocket?.closeClient() }
            queue.async {
                self.keepaliveTimer?.cancel()
                self.keepaliveTimer = nil
                self.cancelTLSWake()
                self.prepared.removeAll()
                self.inFlight.removeAll()
                self.inFlightBytes = 0
                self.listener?.cancel()
                self.socket?.cancel()
                self.socket = nil
                for conn in self.candidates.values { conn.cancel() }
                self.candidates.removeAll()
            }
        }
    }

    /// Whole frames from a callback state machine on the connection's queue (`retina.frameReader`, default on).
    /// The exact-length reads above copy every strip out of the chunks, and Network.framework reads the socket on
    /// the same queue that runs the receive handler: while the copy runs nobody reads, the kernel's buffer fills and
    /// the host stalls. Measured over the cable with the real viewer code on the iMac, a 17 MB frame took 21 ms from
    /// header to last byte (6.5 Gbit/s) on a link that carries the same frame in 10.5 ms into a receiver that only
    /// counts its bytes. Chunks arrive as contiguous buffers of about a megabyte, so here a strip that lies inside
    /// one chunk (two thirds of them) becomes a view of the chunk's own bytes; only strips that straddle two chunks
    /// are copied. The handler parses, issues the next receive itself, and resumes the read loop once per frame:
    /// the same frame reads in 15.5 ms, and full-screen video of 17 MB a frame goes from 41 to 57 fps.
    private struct ReceivedFrame {
        let number: UInt64, mask: UInt64, strips: [Data]
        /// When the 20-byte header and the last byte arrived (CACurrentMediaTime).
        let header: Double, read: Double
        var incoming: RetinaGPUDecoder.IncomingPhotoPlanes? = nil
    }
    private final class FrameReader: @unchecked Sendable {
        typealias Frame = ReceivedFrame
        private let socket: NWConnection, queue: DispatchQueue
        // Everything below is touched only on `queue`, the connection's queue.
        private var waiter: CheckedContinuation<Frame, Error>?
        private var failure: Error?
        /// The header (20 bytes) or a strip's length word (4) being collected.
        private var small = [UInt8](), smallNeed = 20, inHeader = true
        private var number: UInt64 = 0, mask: UInt64 = 0, left = 0, strips = [Data](), headerAt = 0.0
        private var strip: UnsafeMutableRawPointer?, stripSize = 0, stripFilled = 0
        /// Bytes that arrived after the end of a frame (a host that sends ahead of the acknowledgement).
        private var backlog = Data()
        private let decoder: RetinaGPUDecoder?
        private var incoming: RetinaGPUDecoder.IncomingPhotoPlanes?
        private func appendStrip(_ data: Data) {
            if strips.isEmpty {
                incoming = decoder?.incomingPhotoPlanes(for: data, mask: mask)
            }
            incoming?.append(data, at: strips.count)
            strips.append(data)
        }
        init(_ socket: NWConnection, queue: DispatchQueue, decoder: RetinaGPUDecoder?) {
            self.decoder = decoder?.device.hasUnifiedMemory == false ? decoder : nil
            self.socket = socket
            self.queue = queue
        }
        deinit { free(strip) }

        func next() async throws -> Frame {
            try await withCheckedThrowingContinuation { (c: CheckedContinuation<Frame, Error>) in
                queue.async {
                    if let failure = self.failure {
                        c.resume(throwing: failure)
                        return
                    }
                    self.waiter = c
                    if !self.backlog.isEmpty {
                        let kept = self.backlog
                        self.backlog = Data()
                        if self.consume(kept) { return }
                    }
                    self.receive()
                }
            }
        }
        private func receive() {
            // At least what the current item still needs (up to 512 KB), so a strip does not arrive as hundreds of
            // small receives; never more than it needs, because the host sends nothing after a frame until the ack.
            let need = strip != nil ? stripSize - stripFilled : smallNeed - small.count
            socket.receive(minimumIncompleteLength: max(1, min(need, 512 << 10)), maximumLength: 4 << 20) { data, _, _, error in
                guard let data, !data.isEmpty else {
                    self.fail(error ?? NWError.posix(.ECONNRESET))
                    return
                }
                if !self.consume(data) { self.receive() }
            }
        }
        private func fail(_ error: Error) {
            if failure == nil { failure = error }
            waiter?.resume(throwing: error)
            waiter = nil
        }
        /// Parses `data`. True when the read loop was resumed (a frame is complete, or the stream is invalid): no
        /// further receive is issued until `next()` is called again.
        private func consume(_ data: Data) -> Bool {
            var complete = false, invalid = false
            data.withUnsafeBytes { (buffer: UnsafeRawBufferPointer) in
                guard let base = buffer.baseAddress else { return }
                var at = 0
                while at < buffer.count {
                    if complete {
                        backlog.append(base.assumingMemoryBound(to: UInt8.self) + at, count: buffer.count - at)
                        return
                    }
                    if let strip {
                        let take = min(buffer.count - at, stripSize - stripFilled)
                        // Copied here, on the connection's queue: moving these copies to another queue did not
                        // shorten the read (15.2 to 15.6 ms either way) and slowed the decode running beside it.
                        memcpy(strip + stripFilled, base + at, take)
                        stripFilled += take
                        at += take
                        if stripFilled == stripSize {
                            appendStrip(Data(bytesNoCopy: strip, count: stripSize, deallocator: .free))
                            self.strip = nil
                            left -= 1
                            complete = left == 0
                        }
                        continue
                    }
                    let take = min(buffer.count - at, smallNeed - small.count)
                    small.append(contentsOf: UnsafeRawBufferPointer(start: base + at, count: take))
                    at += take
                    guard small.count == smallNeed else { continue }
                    if inHeader {
                        number = small.withUnsafeBytes { UInt64(bigEndian: $0.loadUnaligned(fromByteOffset: 4, as: UInt64.self)) }
                        mask = small.withUnsafeBytes { UInt64(bigEndian: $0.loadUnaligned(fromByteOffset: 12, as: UInt64.self)) }
                        guard small.prefix(4).elementsEqual("DR20".utf8), mask != 0, mask & ~RetinaFrame.fullMask == 0 else {
                            invalid = true
                            return
                        }
                        headerAt = CACurrentMediaTime()
                        left = mask.nonzeroBitCount
                        strips.removeAll(keepingCapacity: true)
                        strips.reserveCapacity(left)
                        inHeader = false
                        smallNeed = 4
                    } else {
                        let n = Int(small.withUnsafeBytes { UInt32(bigEndian: $0.loadUnaligned(as: UInt32.self)) })
                        guard (1...RetinaFrame.stripBytes).contains(n) else {
                            invalid = true
                            return
                        }
                        if buffer.count - at >= n {
                            // Retain the Data slice itself so its storage outlives this receive callback.
                            let start = data.startIndex + at
                            appendStrip(data[start..<(start + n)])
                            at += n
                            left -= 1
                            complete = left == 0
                        } else {
                            guard let memory = malloc(n) else {
                                invalid = true
                                return
                            }
                            strip = memory
                            stripSize = n
                            stripFilled = 0
                        }
                    }
                    small.removeAll(keepingCapacity: true)
                }
            }
            if invalid {
                fail(VideoError.invalidFrame)
                return true
            }
            guard complete else { return false }
            let frame = Frame(number: number, mask: mask, strips: strips, header: headerAt, read: CACurrentMediaTime(), incoming: incoming)
            incoming = nil
            strips = []
            inHeader = true
            smallNeed = 20
            waiter?.resume(returning: frame)
            waiter = nil
            return true
        }
    }

    /// The direct-cable pixel stream on a BSD socket (TLS sessions stay on
    /// NWConnection). One thread receives straight into a frame-sized buffer and parses it in place, so every strip
    /// is contiguous where the kernel put it: no copy in user space at all, and the buffers are reused, so the
    /// kernel writes into pages that are already mapped. `FrameReader` on NWConnection still copies the strips that
    /// straddle two chunks (a third of the bytes at full rate) on the queue that reads the socket.
    private final class SocketReader: @unchecked Sendable {
        struct Address {
            var storage = sockaddr_storage()
            var length: socklen_t = 0
            var family: Int32 = 0
            var loopback = false
        }
        /// One frame's bytes. Strips are views of it; it returns to the pool when the last of them is released.
        private final class Arena {
            /// The largest frame: header, then length word + raw strip for every strip.
            static let capacity: Int = {
                let bytes = 20 + RetinaFrame.count * (4 + RetinaFrame.stripBytes)
                return (bytes + 16383) / 16384 * 16384
            }()
            static let keep = 32 << 20
            let base: UnsafeMutableRawPointer
            var touched = 0
            init?() {
                guard let memory = mmap(nil, Self.capacity, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0),
                      memory != MAP_FAILED else { return nil }
                base = memory
            }
            deinit { munmap(base, Self.capacity) }
        }
        private final class Pool: @unchecked Sendable {
            private let lock = NSLock()
            private var free = [Arena]()
            func take() -> Arena? {
                lock.lock()
                defer { lock.unlock() }
                return free.popLast() ?? Arena()
            }
            func give(_ arena: Arena, used: Int) {
                arena.touched = max(arena.touched, used)
                // A session's first frame can be 59 MB; do not keep that much resident in every buffer.
                if arena.touched > Arena.keep {
                    madvise(arena.base + Arena.keep, (arena.touched - Arena.keep + 16383) / 16384 * 16384, MADV_FREE)
                    arena.touched = Arena.keep
                }
                lock.lock()
                // Four with the sliding window: one frame decoding, two read and waiting, one being filled.
                if free.count < 4 { free.append(arena) }
                lock.unlock()
            }
        }
        private final class Lease {
            let arena: Arena, pool: Pool, used: Int
            init(_ arena: Arena, pool: Pool, used: Int) {
                self.arena = arena
                self.pool = pool
                self.used = used
            }
            deinit { pool.give(arena, used: used) }
        }

        private let fd: Int32
        private let pool = Pool()
        private let lock = NSLock()
        private var waiter: CheckedContinuation<ReceivedFrame, Error>?
        private var ready = [Result<ReceivedFrame, Error>]()
        private var failure: Error?
        /// Guards `closed` and the descriptor against a send after close.
        private let sendLock = NSLock()
        private var closed = false
        let loopback: Bool
        /// The host runs the sliding window: acknowledgements carry the windowed word.
        private let pipeWindow: Bool

        /// An unusable endpoint refuses the clear-video ticket.
        init?(host: NWEndpoint.Host, port: UInt16, localHost: NWEndpoint.Host?, route: RetinaCableRoute, secret: Data, pipeWindow: Bool = false) {
            guard let remote = Self.address(host, port: port, interfaceIndex: route.index) else { return nil }
            var local: Address?
            if let localHost {
                guard let bound = Self.address(localHost, port: 0, interfaceIndex: route.index), bound.family == remote.family else { return nil }
                local = bound
            }
            let fd = socket(remote.family, SOCK_STREAM, 0)
            guard fd >= 0 else { return nil }
            guard route.bindInterface(fd, family: remote.family) else { close(fd); return nil }
            self.fd = fd
            loopback = remote.loopback
            self.pipeWindow = pipeWindow
            func set(_ level: Int32, _ name: Int32, _ value: Int32) {
                var v = value
                setsockopt(fd, level, name, &v, socklen_t(MemoryLayout<Int32>.size))
            }
            set(SOL_SOCKET, SO_NOSIGPIPE, 1)
            setBestSocketBuf(fd, SO_RCVBUF)
            set(IPPROTO_TCP, TCP_NODELAY, 1)
            // The same keepalive as `SessionTLS.plainParameters`: a dead peer ends the read within 5 s.
            set(SOL_SOCKET, SO_KEEPALIVE, 1)
            set(IPPROTO_TCP, TCP_KEEPALIVE, 2)
            set(IPPROTO_TCP, TCP_KEEPINTVL, 1)
            set(IPPROTO_TCP, TCP_KEEPCNT, 3)
            let thread = Thread { [self] in run(remote: remote, local: local, secret: secret) }
            thread.name = "net.dualscreen.retina.socket"
            thread.qualityOfService = .userInteractive
            thread.start()
        }

        static func address(_ host: NWEndpoint.Host, port: UInt16, interfaceIndex: UInt32) -> Address? {
            var out = Address()
            switch host {
            case .ipv4(let a):
                var sin = sockaddr_in()
                sin.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
                sin.sin_family = sa_family_t(AF_INET)
                sin.sin_port = port.bigEndian
                guard a.rawValue.count == 4 else { return nil }
                a.rawValue.withUnsafeBytes { memcpy(&sin.sin_addr, $0.baseAddress!, 4) }
                memcpy(&out.storage, &sin, MemoryLayout<sockaddr_in>.size)
                out.length = socklen_t(MemoryLayout<sockaddr_in>.size)
                out.family = AF_INET
                out.loopback = a.isLoopback
            case .ipv6(let a):
                var sin = sockaddr_in6()
                sin.sin6_len = UInt8(MemoryLayout<sockaddr_in6>.size)
                sin.sin6_family = sa_family_t(AF_INET6)
                sin.sin6_port = port.bigEndian
                guard let raw = RetinaCableRoute.literal(host), raw.count == 16 else { return nil }
                raw.withUnsafeBytes { memcpy(&sin.sin6_addr, $0.baseAddress!, 16) }
                sin.sin6_scope_id = a.isLinkLocal ? interfaceIndex : 0
                // A link-local address means nothing without its interface.
                if a.isLinkLocal, sin.sin6_scope_id == 0 { return nil }
                memcpy(&out.storage, &sin, MemoryLayout<sockaddr_in6>.size)
                out.length = socklen_t(MemoryLayout<sockaddr_in6>.size)
                out.family = AF_INET6
                out.loopback = a.isLoopback
            case .name(let name, _):
                if let a = IPv4Address(name) { return address(.ipv4(a), port: port, interfaceIndex: interfaceIndex) }
                if let a = IPv6Address(name) { return address(.ipv6(a), port: port, interfaceIndex: interfaceIndex) }
                return nil
            @unknown default:
                return nil
            }
            return out
        }

        func next() async throws -> ReceivedFrame {
            try await withCheckedThrowingContinuation { (c: CheckedContinuation<ReceivedFrame, Error>) in
                lock.lock()
                if !ready.isEmpty {
                    let result = ready.removeFirst()
                    lock.unlock()
                    c.resume(with: result)
                } else if let failure {
                    lock.unlock()
                    c.resume(throwing: failure)
                } else {
                    waiter = c
                    lock.unlock()
                }
            }
        }
        private func deliver(_ result: Result<ReceivedFrame, Error>) {
            lock.lock()
            if case .failure(let error) = result, failure == nil { failure = error }
            if let c = waiter {
                waiter = nil
                lock.unlock()
                c.resume(with: result)
            } else {
                ready.append(result)
                lock.unlock()
            }
        }
        /// The 8-byte acknowledgement (`retinaAckWord`). Returns the error, if any.
        func acknowledge(_ sequence: UInt64, phaseMicros: UInt16 = 0) -> Error? {
            var word = retinaAckWord(sequence, phaseMicros: phaseMicros, windowed: pipeWindow).bigEndian
            return withUnsafeBytes(of: &word) { send($0) }
        }
        private func send(_ bytes: UnsafeRawBufferPointer) -> Error? {
            sendLock.lock()
            defer { sendLock.unlock() }
            guard !closed else { return NWError.posix(.ECANCELED) }
            var sent = 0
            while sent < bytes.count {
                let n = Darwin.send(fd, bytes.baseAddress! + sent, bytes.count - sent, 0)
                if n > 0 { sent += n } else if errno != EINTR { return NWError.posix(POSIXErrorCode(rawValue: errno) ?? .EIO) }
            }
            return nil
        }
        /// Ends the read (and a connect in progress); the thread then closes the descriptor.
        func cancel() {
            sendLock.lock()
            if !closed { shutdown(fd, SHUT_RDWR) }
            sendLock.unlock()
        }

        private func posix() -> Error { NWError.posix(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        private func connect(_ remote: Address, _ local: Address?) throws {
            if var local {
                let status = withUnsafePointer(to: &local.storage) {
                    $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(fd, $0, local.length) }
                }
                if status != 0 { throw posix() }
            }
            // Non-blocking connect with the 10 s limit the NWConnection path has.
            let flags = fcntl(fd, F_GETFL, 0)
            _ = fcntl(fd, F_SETFL, flags | O_NONBLOCK)
            var remote = remote
            let status = withUnsafePointer(to: &remote.storage) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.connect(fd, $0, remote.length) }
            }
            if status != 0 {
                guard errno == EINPROGRESS else { throw posix() }
                var item = pollfd(fd: fd, events: Int16(POLLOUT), revents: 0)
                var waited: Int32 = 0
                repeat { waited = poll(&item, 1, 10_000) } while waited < 0 && errno == EINTR
                guard waited > 0 else { throw NWError.posix(waited == 0 ? .ETIMEDOUT : (POSIXErrorCode(rawValue: errno) ?? .EIO)) }
                var failure: Int32 = 0, size = socklen_t(MemoryLayout<Int32>.size)
                getsockopt(fd, SOL_SOCKET, SO_ERROR, &failure, &size)
                guard failure == 0 else { throw NWError.posix(POSIXErrorCode(rawValue: failure) ?? .EIO) }
            }
            _ = fcntl(fd, F_SETFL, flags & ~O_NONBLOCK)
        }

        private func run(remote: Address, local: Address?, secret: Data) {
            do {
                try connect(remote, local)
                // The ticket's secret first: the host adopts only the paired viewer.
                if let error = secret.withUnsafeBytes({ send($0) }) { throw error }
                guard var arena = pool.take() else { throw NWError.posix(.ENOMEM) }
                var filled = 0
                while true {
                    var parsed = 0, left = -1, number: UInt64 = 0, mask: UInt64 = 0, headerAt = 0.0
                    var spans = [(offset: Int, count: Int)]()
                    while true {
                        if left < 0, filled >= 20 {
                            let magic = arena.base.loadUnaligned(as: UInt32.self)
                            number = UInt64(bigEndian: arena.base.loadUnaligned(fromByteOffset: 4, as: UInt64.self))
                            mask = UInt64(bigEndian: arena.base.loadUnaligned(fromByteOffset: 12, as: UInt64.self))
                            guard magic == UInt32(bigEndian: 0x4452_3230), mask != 0, mask & ~RetinaFrame.fullMask == 0
                            else { throw VideoError.invalidFrame }  // "DR20"
                            headerAt = CACurrentMediaTime()
                            left = mask.nonzeroBitCount
                            parsed = 20
                            spans.reserveCapacity(left)
                        }
                        while left > 0, filled - parsed >= 4 {
                            let n = Int(UInt32(bigEndian: arena.base.loadUnaligned(fromByteOffset: parsed, as: UInt32.self)))
                            guard (1...RetinaFrame.stripBytes).contains(n) else { throw VideoError.invalidFrame }
                            if filled - parsed - 4 < n { break }
                            spans.append((parsed + 4, n))
                            parsed += 4 + n
                            left -= 1
                        }
                        if left == 0 { break }
                        // Whatever has arrived, up to the end of the buffer: the host sends nothing past this
                        // frame before its acknowledgement, and a strip that is still arriving stays contiguous.
                        guard filled < Arena.capacity else { throw VideoError.invalidFrame }
                        let n = recv(fd, arena.base + filled, Arena.capacity - filled, 0)
                        if n > 0 { filled += n } else if n == 0 { throw NWError.posix(.ECONNRESET) } else if errno != EINTR { throw posix() }
                    }
                    let readAt = CACurrentMediaTime()
                    // Bytes past the frame (a host that sends ahead of the acknowledgement) open the next buffer.
                    guard let following = pool.take() else { throw NWError.posix(.ENOMEM) }
                    let extra = filled - parsed
                    if extra > 0 { memcpy(following.base, arena.base + parsed, extra) }
                    let lease = Lease(arena, pool: pool, used: filled)
                    let base = arena.base
                    let strips = spans.map { span in
                        Data(bytesNoCopy: base + span.offset, count: span.count,
                             deallocator: .custom { _, _ in withExtendedLifetime(lease) {} })
                    }
                    deliver(.success(ReceivedFrame(number: number, mask: mask, strips: strips, header: headerAt, read: readAt)))
                    arena = following
                    filled = extra
                }
            } catch {
                deliver(.failure(error))
            }
            sendLock.lock()
            closed = true
            close(fd)
            sendLock.unlock()
        }
    }

    public final class RetinaVideoViewer {
        /// Acknowledge each frame once decoded instead of after its present (`defaults write <app>
        /// retina.earlyAck -bool NO` restores the old stop-and-wait).
        public static var earlyAck = UserDefaults.standard.object(forKey: "retina.earlyAck") as? Bool ?? true
        /// GPU path: acknowledge a frame as soon as it is read and decode it while the next one arrives (at most one
        /// frame decoding). Stop-and-wait after decode left read + decode + GPU in series, about 18 ms per frame for a
        /// full-screen change on the iMac (a 55 fps ceiling). `defaults write net.dualscreen.legacydisplay
        /// retina.pipelinedAck -bool NO` restores acknowledge-after-decode.
        public static var pipelinedAck = UserDefaults.standard.object(forKey: "retina.pipelinedAck") as? Bool ?? true
        /// Announce `RetinaTicket.pipeWindow` (`retina.pipeWindow -bool NO` keeps stop-and-wait). Only with the
        /// pipelined acknowledgement of the GPU path: there a frame is acknowledged before its own decode, so two
        /// frames ahead of the decoder are all a host with the window can make this viewer hold.
        public static var announcesPipeWindow: Bool {
            pipelinedAck && gpuDecode && !gpuUnavailable
                && (UserDefaults.standard.object(forKey: "retina.pipeWindow") as? Bool ?? true)
        }
        /// Announce `RetinaTicket.motionV2` (`retina.motionV2 -bool NO` turns it off).
        public static var announcesMotionV2: Bool { supportsPhotoCPU && (UserDefaults.standard.object(forKey: "retina.motionV2") as? Bool ?? true) }
        /// Opt in to clear pixel data only after verifying the paired direct Thunderbolt route.
        public static let allowPlainKey = "retina.allowDirectThunderbolt"
        public static var announcesPlain: Bool { UserDefaults.standard.bool(forKey: allowPlainKey) }
        /// Ask for rank words (`retina.photoRank -bool NO` turns them off). On since 0.9.8: over the cable with the
        /// real viewer on the iMac, the read is what bounds heavy video, and rank words are a fifth fewer bytes with
        /// far fewer planes to unpack. Full-screen video of 17 MB a frame: 13.4 MB, read 15.2 -> 10.2 ms, the CPU
        /// part of the decode 10.3 -> 3.8 ms, header to drawn 29 -> 18 ms, 57 -> 60 fps. (Timed alone, one frame at a
        /// time, the rank decode had looked 0.8 ms slower, which kept them off before.)
        public static var announcesPhotoRank: Bool {
            announcesPhoto && (UserDefaults.standard.object(forKey: "retina.photoRank") as? Bool ?? true)
        }
        /// Announce Tag 9 chroma records (`retina.chroma -bool NO` turns them off). Uses the same plane coder as photo.
        public static var announcesChroma: Bool {
            announcesPhoto && (UserDefaults.standard.object(forKey: "retina.chroma") as? Bool ?? true)
        }
        /// Announce tile-masked Tag 9 chroma (`retina.chroma-tiles.v1`). Requires GPU chroma kernels (or CPU decoder).
        public static var announcesChromaTiles: Bool {
            announcesChroma && RetinaGPUDecoder.photoKernel
                && (UserDefaults.standard.object(forKey: "retina.chromaTiles") as? Bool ?? true)
        }
        /// Announce photo records (`retina.photoFilter -bool NO` turns them off).
        /// Keep the expensive photo modes opt-in by CPU capability on older Intel displays.
        public static var announcesPhoto: Bool {
            (UserDefaults.standard.object(forKey: "retina.photoFilter") as? Bool ?? true) && supportsPhotoCPU
        }
        private static var supportsPhotoCPU: Bool {
            #if arch(x86_64)
            func has(_ name: String) -> Bool {
                var flag: Int32 = 0, size = MemoryLayout<Int32>.size
                return sysctlbyname(name, &flag, &size, nil, 0) == 0 && flag == 1
            }
            return has("hw.optional.avx2_0") && has("hw.optional.bmi2")
            #else
            return true
            #endif
        }
        /// The stream: an NWConnection, or for a plain-TCP session a BSD socket (`SocketReader`).
        private let conn: NWConnection?
        private let plainSocket: SocketReader?
        private let queue = DispatchQueue(label: "net.dualscreen.retina.viewer", qos: .userInteractive)
        private let state = ViewerState()
        private final class ViewerState: @unchecked Sendable {
            let lock = NSLock()
            var stopped = false
            var isStopped: Bool {
                lock.lock()
                defer { lock.unlock() }
                return stopped
            }
            func finish() -> Bool {
                lock.lock()
                defer { lock.unlock() }
                if stopped { return false }
                stopped = true
                return true
            }
        }
        /// Decode on the GPU when the viewer passes its Metal device and queue (`defaults write <app>
        /// retina.gpuDecode -bool NO` keeps the CPU decoder).
        public static var gpuDecode = UserDefaults.standard.object(forKey: "retina.gpuDecode") == nil
            || UserDefaults.standard.bool(forKey: "retina.gpuDecode")
        private static let gpuRetryLock = NSLock()
        private static var retryGPUAfter = 0.0
        private static var gpuUnavailable: Bool {
            gpuRetryLock.lock()
            defer { gpuRetryLock.unlock() }
            return CACurrentMediaTime() < retryGPUAfter
        }
        private static func deferGPURetry() {
            gpuRetryLock.lock()
            retryGPUAfter = CACurrentMediaTime() + 30
            gpuRetryLock.unlock()
        }
        /// Announce `RetinaTicket.stripCache` (`defaults write <app> retina.stripCache -bool NO` turns it off).
        /// Announce `RetinaTicket.gpuLZ4` (opt-in: `defaults write <app> retina.gpuLZ4 -bool YES`). Measured on a
        /// 2017 iMac it trades ~25-35% more wire bytes for less iMac CPU; the decode gain depends on GPU clocks.
        public static var announcesGPULZ4: Bool {
            gpuDecode && !gpuUnavailable && UserDefaults.standard.bool(forKey: "retina.gpuLZ4")
        }
        public static var announcesStripCache: Bool {
            gpuDecode && !gpuUnavailable && (UserDefaults.standard.object(forKey: "retina.stripCache") == nil
                || UserDefaults.standard.bool(forKey: "retina.stripCache"))
        }
        private var gpuCodec: RetinaGPUDecoder?
        /// GPU decodes block on pins and staging slots: run them on their own thread, not Swift's cooperative pool.
        /// Its QoS is a balance, measured on the 4-core iMac with real full-screen video and with four busy
        /// default-priority processes on the iMac.
        /// TLS session (the receive path decrypts on the CPU), 26 MB LZ4 frames:
        ///   user-initiated: 19 fps, because the decode workers starve the receive path (raising only the read
        ///     loop's own priority does not help); under load decode p95 stays at 4 ms. With photo records over TLS
        ///     it is the same trade: 51 against 57 fps on heavy video.
        ///   utility (viewers 0.9.0 to 0.9.3): 23 fps, but under load decode p95 went from 4 to 115 ms on any content.
        ///   default: 22.5 fps and decode p95 6 to 18 ms under load. This is the setting for TLS.
        /// Plain TCP session (the cable): the receive path needs almost no CPU, so user-initiated costs nothing idle
        /// (60 fps either way on 13 MB frames) and under load holds decode p95 at 6 ms where default lets it reach
        /// 22 to 27 ms (header to drawn p95 19 against 37 to 40 ms). This is the setting for plain TCP.
        private let decodeQueue: DispatchQueue
        /// `retina.decodeQoS` = utility | default | initiated | interactive overrides the choice above (for measuring).
        static func decodeQoS(plain: Bool) -> DispatchQoS {
            switch UserDefaults.standard.string(forKey: "retina.decodeQoS") {
            case "utility": return .utility
            case "default": return .default
            case "initiated": return .userInitiated
            case "interactive": return .userInteractive
            default: return plain ? .userInitiated : .default
            }
        }
        /// Read whole frames with `FrameReader` (`retina.frameReader -bool NO` restores the per-strip reads).
        static let frameReader = UserDefaults.standard.object(forKey: "retina.frameReader") as? Bool ?? true
        /// The read loop's task priority (`retina.readPriority`, a QoS raw value): user-interactive (0x21) unless set.
        private static let readPriority = TaskPriority(
            rawValue: UInt8(clamping: UserDefaults.standard.object(forKey: "retina.readPriority") as? Int ?? 0x21))
        public var decodesOnGPU: Bool { gpuCodec != nil }
        /// The channel runs the sliding window: this viewer announced it and the host's ticket carries it.
        public let pipeWindow: Bool
        /// `pipeWindow`: this viewer announced `RetinaTicket.pipeWindow` (it takes effect when the ticket carries it
        /// too). `ackPhase`: the VBlank phase in microseconds for the windowed acknowledgement of the frame being
        /// acknowledged (reserved; 0 without it).
        public init(
            host: NWEndpoint.Host, localHost: NWEndpoint.Host? = nil, ticket: RetinaTicket, plainRoute: RetinaCableRoute? = nil,
            gpu: (device: MTLDevice, queue: MTLCommandQueue)? = nil, stripCache: Bool = false, gpuLZ4: Bool = false,
            pipeWindow: Bool = false, ackPhase: (@Sendable () -> UInt16)? = nil,
            presentGPU: (@MainActor (RetinaGPUFrame, Int, String) -> Void)? = nil,
            present: @escaping @MainActor (CVPixelBuffer, Int, String) -> Void, failure: @escaping (Error) -> Void
        ) {
            decodeQueue = DispatchQueue(label: "net.dualscreen.retina.decode", qos: Self.decodeQoS(plain: ticket.plain))
            let state = self.state
            let windowed = pipeWindow && ticket.pipeWindow
            self.pipeWindow = windowed
            let plainSocket = ticket.plain ? plainRoute.flatMap { route in
                guard RetinaCableRoute.literal(route.peer) == RetinaCableRoute.literal(host) else { return nil as SocketReader? }
                return SocketReader(host: route.peer, port: ticket.port, localHost: route.local, route: route,
                                    secret: ticket.secret, pipeWindow: windowed)
            } : nil
            self.plainSocket = plainSocket
            if ticket.plain && plainSocket == nil {
                conn = nil
                failure(NWError.posix(.EACCES))
                return
            }
            var socket: NWConnection?
            if plainSocket == nil {
                let parameters = SessionTLS.parameters(identity: "DualScreen-RGB10-v2", secret: ticket.secret, keepalive: true)
                if let localHost { parameters.requiredLocalEndpoint = .hostPort(host: localHost, port: .any) }
                let conn = NWConnection(host: host, port: NWEndpoint.Port(rawValue: ticket.port)!, using: parameters)
                socket = conn
                let deadline = DispatchWorkItem { [weak conn] in conn?.cancel() }
                queue.asyncAfter(deadline: .now() + 10, execute: deadline)
                conn.stateUpdateHandler = { status in
                    switch status {
                    case .ready, .failed, .cancelled: deadline.cancel()
                    default: break
                    }
                }
                conn.start(queue: queue)
            }
            conn = socket
            // What the read loop needs from either stream.
            let cancelStream: @Sendable () -> Void = { [socket] in
                socket?.cancel()
                plainSocket?.cancel()
            }
            let acknowledge: @Sendable (UInt64, @escaping @Sendable (Error?) -> Void) -> Void = { [socket] sequence, done in
                let phase = windowed ? ackPhase?() ?? 0 : 0
                if let plainSocket {
                    done(plainSocket.acknowledge(sequence, phaseMicros: phase))
                } else {
                    socket?.send(content: word(retinaAckWord(sequence, phaseMicros: phase, windowed: windowed)),
                                 completion: .contentProcessed { done($0) })
                }
            }
            @Sendable func acknowledged(_ sequence: UInt64) async throws {
                try await withCheckedThrowingContinuation { (c: CheckedContinuation<Void, Error>) in
                    acknowledge(sequence) { if let error = $0 { c.resume(throwing: error) } else { c.resume() } }
                }
            }
            let gpuCodec = RetinaVideoViewer.gpuDecode && !Self.gpuUnavailable && presentGPU != nil
                ? gpu.flatMap {
                    RetinaGPUDecoder(device: $0.device, queue: $0.queue,
                                     cacheSlots: stripCache ? RetinaStripCache.defaultSlots : 0, chunks: gpuLZ4,
                                     depth8: ticket.depth8)
                } : nil
            self.gpuCodec = gpuCodec
            // The host was told this viewer reads stash records, which only the GPU decoder does: without it, fail
            // this session; the next one connects without the stash on the CPU decoder.
            let unusable = (stripCache || gpuLZ4) && gpuCodec == nil
            if presentGPU != nil && RetinaVideoViewer.gpuDecode && !Self.gpuUnavailable && gpuCodec == nil {
                RetinaVideoViewer.deferGPURetry()
            }
            let decodeQueue = self.decodeQueue
            let decodeFailure = FailureBox()
            let frames = Self.frameReader ? socket.map { FrameReader($0, queue: queue, decoder: gpuCodec) } : nil
            Task(priority: Self.readPriority) { [socket] in
                let codec = RetinaFastDecoder(depth8: ticket.depth8)
                let input = socket.map { BufferedReader($0) }
                do {
                    if unusable { throw VideoError.invalidFrame }
                    while true {
                        let received: ReceivedFrame
                        if let plainSocket {
                            received = try await plainSocket.next()
                        } else if let frames {
                            received = try await frames.next()
                        } else {
                            guard let input else { throw VideoError.invalidFrame }
                            let header = try await input.read(20)
                            let tHeader = CACurrentMediaTime()
                            let seq: UInt64 = number(header, at: 4)
                            let mask: UInt64 = number(header, at: 12)
                            guard header.prefix(4) == Data("DR20".utf8), mask != 0, mask & ~RetinaFrame.fullMask == 0 else {
                                throw VideoError.invalidFrame
                            }
                            var strips = [Data]()
                            for _ in 0..<mask.nonzeroBitCount {
                                let n = Int(number(try await input.read(4)) as UInt32)
                                guard (1...RetinaFrame.stripBytes).contains(n) else { throw VideoError.invalidFrame }
                                strips.append(try await input.read(n))
                            }
                            received = ReceivedFrame(number: seq, mask: mask, strips: strips, header: tHeader, read: CACurrentMediaTime())
                        }
                        let (seq, mask, strips) = (received.number, received.mask, received.strips)
                        let (tHeader, tRead) = (received.header, received.read)
                        let frame = try RetinaFrame(number: seq, mask: mask, strips: strips)
                        let path = socket?.currentPath
                        // A plain-TCP session is only offered on a wired link (the viewer announces it there), so
                        // the socket path, which has no NWPath to ask, is the cable unless it is a loopback test.
                        let interfaceLabel =
                            plainSocket != nil
                            ? (plainSocket?.loopback == true ? "Loopback" : "Ethernet / Thunderbolt")
                            : path?.usesInterfaceType(.loopback) == true
                            ? "Loopback"
                            : (path?.usesInterfaceType(.wiredEthernet) == true
                                ? "Ethernet / Thunderbolt" : (path?.usesInterfaceType(.wifi) == true ? "Wi-Fi" : "IP"))
                        let route0 = interfaceLabel + (ticket.plain ? " · TCP (" + NSLocalizedString("retina.unencrypted", comment: "") + ")" : " · TLS")
                        if let gpuCodec, let presentGPU, RetinaVideoViewer.pipelinedAck {
                            // Wait for the previous frame's decode (the serial decode queue drains up to here), queue
                            // this one and acknowledge at once: the host sends the next frame while this one decodes.
                            // A decode error cancels the socket, which ends this read loop.
                            await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
                                decodeQueue.async { done.resume() }
                            }
                            if let error = decodeFailure.take() { throw error }
                            // Acknowledge before queueing the decode, so the host starts the next frame now rather
                            // than whenever this loop gets a core back from the LZ4 workers. TCP keeps it in order
                            // and a failed send cancels the socket, which ends this loop.
                            acknowledge(seq) { error in
                                guard let error else { return }
                                decodeFailure.set(error)  // keep the real cause; the cancel surfaces as ECANCELED
                                cancelStream()
                            }
                            let bytes = strips.reduce(20) { $0 + 4 + $1.count }
                            let route = route0 + " · GPU"
                            let count = mask.nonzeroBitCount
                            decodeQueue.async {
                                do {
                                    let decoded = try gpuCodec.decode(frame, incoming: received.incoming)
                                    decoded.timing = RetinaTiming(header: tHeader, read: tRead, decoded: CACurrentMediaTime(),
                                                                  strips: count, number: seq)
                                    DispatchQueue.main.async {
                                        guard !state.isStopped else { return }
                                        MainActor.assumeIsolated { presentGPU(decoded, bytes, route) }
                                    }
                                } catch {
                                    decodeFailure.set(error)
                                    cancelStream()
                                }
                            }
                            continue
                        }
                        if let gpuCodec, let presentGPU {
                            // GPU path: the frame is rebuilt in VRAM; the decoder blocks only on the pin of frame n-2
                            // (released once that frame has been replaced on screen and its draw has completed).
                            let decoded = try await withCheckedThrowingContinuation { done in
                                decodeQueue.async { done.resume(with: Result { try gpuCodec.decode(frame, incoming: received.incoming) }) }
                            }
                            decoded.timing = RetinaTiming(header: tHeader, read: tRead, decoded: CACurrentMediaTime(),
                                                          strips: mask.nonzeroBitCount, number: seq)
                            let bytes = strips.reduce(20) { $0 + 4 + $1.count }
                            let route = route0 + " · GPU"
                            if !RetinaVideoViewer.earlyAck {
                                await presentGPU(decoded, bytes, route)
                                try await acknowledged(seq)
                                continue
                            }
                            DispatchQueue.main.async {
                                guard !state.isStopped else { return }
                                MainActor.assumeIsolated { presentGPU(decoded, bytes, route) }
                            }
                            try await acknowledged(seq)
                            continue
                        }
                        let pixel = try codec.decode(frame)
                        let tDecoded = CACurrentMediaTime()
                        RetinaTiming.stamp(pixel, header: tHeader, read: tRead, decoded: tDecoded,
                                           strips: mask.nonzeroBitCount, number: seq)
                        let route = route0
                        let bytes = strips.reduce(20) { $0 + 4 + $1.count }
                        if !RetinaVideoViewer.earlyAck {
                            await present(pixel, bytes, route)
                            try await acknowledged(seq)
                            continue
                        }
                        // Acknowledge as soon as the frame is decoded, so the host sends the next one while this one
                        // is drawn. The buffer stays pinned until its present has run: the decoder writes into it
                        // again two frames later and waits for the pin (and the GPU copy) to clear first. Main-queue
                        // FIFO keeps presents in frame order, which the surface's dirty-strip upload relies on.
                        let token = CVBufferGetAttachment(pixel, RetinaFastDecoder.tokenKey, nil)?
                            .takeUnretainedValue() as? RetinaFrameToken
                        token?.begin()
                        DispatchQueue.main.async {
                            defer { token?.end() }
                            guard !state.isStopped else { return }
                            MainActor.assumeIsolated { present(pixel, bytes, route) }
                        }
                        try await acknowledged(seq)
                    }
                } catch {
                    cancelStream()
                    if state.finish() { failure(error) }
                }
            }
        }
        public func stop() {
            _ = state.finish()
            gpuCodec?.cancel()
            conn?.cancel()
            plainSocket?.cancel()
        }
        deinit { stop() }
    }
#endif
