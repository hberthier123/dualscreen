#if os(macOS)
    import CoreVideo
    import Foundation
    @testable import Media
    import Metal
    import XCTest

    /// The sliding send window of the plain-TCP 5K channel (`RetinaTicket.pipeWindow`): host and viewer over
    /// loopback, with the real `PlainSocketHost`, `SocketReader` and GPU decode path.
    final class RetinaPipeWindowTests: XCTestCase {
        private typealias F = RetinaFrame

        func testTLSPacingNeedsSustainedBackpressureAndReleasesAfterFastAcknowledgments() {
            var pacing = RetinaTLSPacing(configuredDepth: 0)
            let bytes = 8 << 20
            var now = 1.0
            func finish(waiting: Bool, seconds: Double) {
                now += seconds
                pacing.acknowledged(bytes: bytes, seconds: seconds, waiting: waiting, at: now)
            }
            for _ in 0..<6 { finish(waiting: false, seconds: 0.035) }
            XCTAssertEqual(pacing.depth, 2, "A slow frame alone does not mean the encoder is running ahead")
            XCTAssertNil(pacing.delayForWrite(bytes: bytes, at: now))
            for _ in 0..<2 { finish(waiting: true, seconds: 0.035) }
            XCTAssertEqual(pacing.depth, 2)
            finish(waiting: true, seconds: 0.035)
            XCTAssertEqual(pacing.depth, 1)
            XCTAssertEqual(pacing.delayForWrite(bytes: bytes, at: now) ?? 0,
                           0.035 * 0.98 - 0.006 - 0.00075, accuracy: 0.00001)
            XCTAssertNil(pacing.delayForWrite(bytes: 1024, at: now), "A small frame needs no lead time")
            XCTAssertEqual(pacing.delayForWrite(bytes: bytes * 8, at: now), 0.050)
            finish(waiting: true, seconds: 0.004)
            XCTAssertEqual(pacing.depth, 2)
            XCTAssertNil(pacing.delayForWrite(bytes: bytes, at: now))
        }

        func testTLSPacingForgetsIdleHistoryAndRespectsManualDepth() {
            let bytes = 8 << 20
            for configured in [0, 1, 2, 3] {
                var pacing = RetinaTLSPacing(configuredDepth: configured)
                for i in 1...8 {
                    pacing.encoded(seconds: 0.008)
                    pacing.acknowledged(bytes: bytes, seconds: 0.040, waiting: true, at: Double(i) * 0.040)
                }
                if configured == 0 {
                    XCTAssertEqual(pacing.depth, 1)
                    XCTAssertNotNil(pacing.delayForWrite(bytes: bytes, at: 0.321))
                } else {
                    XCTAssertEqual(pacing.depth, configured)
                    XCTAssertNil(pacing.delayForWrite(bytes: bytes, at: 0.321))
                }
                XCTAssertNil(pacing.delayForWrite(bytes: bytes, at: 1))
                XCTAssertEqual(pacing.depth, configured == 0 ? 2 : configured)
                pacing.acknowledged(bytes: bytes, seconds: 0.040, waiting: true, at: 1.040)
                XCTAssertNil(pacing.delayForWrite(bytes: bytes, at: 1.041))
            }
        }

        func testClearTicketRequiresVerifiedCableRoute() throws {
            XCTAssertNil(RetinaCableRoute.verified(local: "127.0.0.1", peer: "127.0.0.2"))
            XCTAssertNil(RetinaCableRoute.verified(local: "192.168.1.5", peer: "192.168.1.6"))
            XCTAssertNil(RetinaCableRoute.verified(local: nil, peer: nil))
            let secret = Data(repeating: 0, count: 32).base64EncodedString()
            let ticket = try XCTUnwrap(RetinaTicket(action: RetinaTicket.prefix + "1." + secret + ".p"))
            let denied = expectation(description: "Unauthorised clear video refused")
            let viewer = RetinaVideoViewer(host: "127.0.0.1", ticket: ticket,
                present: { _, _, _ in XCTFail("Unexpected frame") }, failure: { _ in denied.fulfill() })
            defer { viewer.stop() }
            wait(for: [denied], timeout: 1)
        }

        /// A deterministic sequence of 5K pictures: step 0 paints the whole frame, then two heavy frames (four strips
        /// of noise, 5.2 MB that no coder shrinks) follow every scroll. The sender and the checker each run their
        /// own copy, so nothing but the step number has to travel beside the channel.
        private final class Scene {
            let pixels: UnsafeMutablePointer<UInt32>
            init() { pixels = .allocate(capacity: F.width * F.height) }
            deinit { pixels.deallocate() }
            static func isHeavy(_ step: Int) -> Bool { step > 0 && step % 3 != 2 }
            func apply(_ step: Int) {
                if step == 0 {
                    for y in 0..<F.height {
                        let row = pixels + y * F.width
                        for x in 0..<F.width { row[x] = Self.pack(x / 16, y / 12, 60) }
                    }
                } else if !Self.isHeavy(step) {
                    let shift = 16
                    memmove(pixels, pixels + shift * F.width, (F.height - shift) * F.pitch)
                    for y in (F.height - shift)..<F.height {
                        let row = pixels + y * F.width
                        for x in 0..<F.width { row[x] = Self.pack(x / 5 + step * 7, y, 80) }
                    }
                } else {
                    var state = UInt64(step) &* 0x9E37_79B9_7F4A_7C15 | 1
                    let first = (step * 5) % (F.count - 4)
                    let band = pixels + first * F.rows * F.width
                    for i in 0..<(4 * F.rows * F.width) {
                        state ^= state << 13
                        state ^= state >> 7
                        state ^= state << 17
                        band[i] = 0xC000_0000 | UInt32(truncatingIfNeeded: state >> 20) & 0x3FFF_FFFF
                    }
                }
            }
            private static func pack(_ r: Int, _ g: Int, _ b: Int) -> UInt32 {
                let r = UInt32(r & 255), g = UInt32(g & 255), b = UInt32(b & 255)
                return 0xC000_0000 | (((r << 2) | (r >> 6)) << 20) | (((g << 2) | (g >> 6)) << 10) | ((b << 2) | (b >> 6))
            }
            func copy(into pixel: CVPixelBuffer) {
                CVPixelBufferLockBaseAddress(pixel, [])
                defer { CVPixelBufferUnlockBaseAddress(pixel, []) }
                let base = CVPixelBufferGetBaseAddress(pixel)!
                let pitch = CVPixelBufferGetBytesPerRow(pixel)
                if pitch == F.pitch {
                    memcpy(base, pixels, F.pitch * F.height)
                } else {
                    for y in 0..<F.height { memcpy(base + y * pitch, pixels + y * F.width, F.pitch) }
                }
            }
        }

        /// What both ends report, from whatever thread they report it on.
        private final class Log: @unchecked Sendable {
            private let lock = NSLock()
            private var numbers = [UInt64](), mismatches = [UInt64](), failures = [String: Error]()
            private var held = [RetinaGPUFrame](), holding = false
            func presented(_ number: UInt64, exact: Bool) {
                lock.lock()
                numbers.append(number)
                if !exact { mismatches.append(number) }
                lock.unlock()
            }
            func hold(_ frame: RetinaGPUFrame) {
                lock.lock()
                held.append(frame)
                lock.unlock()
            }
            /// While holding, checked frames keep their pins (the decoder stops at the third); `release()` lets
            /// them all go and ends it.
            func startHolding() {
                lock.lock()
                holding = true
                lock.unlock()
            }
            func finish(_ frame: RetinaGPUFrame) {
                lock.lock()
                let keep = holding
                if keep { held.append(frame) }
                lock.unlock()
                if !keep { frame.releasePin() }
            }
            func release() {
                lock.lock()
                let frames = held
                held = []
                holding = false
                lock.unlock()
                for frame in frames { frame.releasePin() }
            }
            func failed(_ side: String, _ error: Error) {
                lock.lock()
                if failures[side] == nil { failures[side] = error }
                lock.unlock()
            }
            var presentedNumbers: [UInt64] { lock.lock(); defer { lock.unlock() }; return numbers }
            var inexact: [UInt64] { lock.lock(); defer { lock.unlock() }; return mismatches }
            func failure(_ side: String) -> Error? { lock.lock(); defer { lock.unlock() }; return failures[side] }
        }

        /// The host's per-interval counters, added up (`takeStats()` resets them).
        private struct Totals {
            var encoded = 0, sent = 0, windowPeak = 0, bytes = 0
            var frameNumbers = [UInt64](), transmitMs = [Double](), hostMs = [Double](), queuedMs = [Double]()
            mutating func add(_ s: RetinaPipelineStats) {
                encoded += s.encoded
                sent += s.sent
                bytes += s.bytes
                windowPeak = max(windowPeak, s.windowPeak)
                frameNumbers += s.frameNumbers
                transmitMs += s.transmitMs
                hostMs += s.hostMs
                queuedMs += s.queuedMs
            }
        }

        private func wait(_ seconds: Double, _ what: String, until done: () -> Bool) async throws {
            let deadline = Date().addingTimeInterval(seconds)
            while !done() {
                if Date() > deadline {
                    XCTFail("timed out waiting for " + what)
                    throw CancellationError()
                }
                try await Task.sleep(nanoseconds: 1_000_000)
            }
        }

        /// Runs `frames` steps of the scene through a host and a viewer over loopback and checks every decoded frame
        /// against the scene on the GPU buffer it was decoded into. Each frame is offered as soon as the encoder has
        /// taken the previous one. With the window on, the viewer first keeps its pins, so its decoder stops at the
        /// third frame and its acknowledgements one frame later, until the host has had two frames on the wire at
        /// once (frames 3 and 4, both heavy); then it lets go and the rest flows.
        private func run(frames: Int, hostWindow: Bool, viewerWindow: Bool, phase: UInt16) async throws
            -> (totals: Totals, ticket: RetinaTicket, hostPhase: UInt16, hostWindowOn: Bool, viewerWindowOn: Bool) {
            let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
            let queue = try XCTUnwrap(device.makeCommandQueue())
            let log = Log()
            let ticketBox = AsyncStream<RetinaTicket>.makeStream()
            let connectedBox = AsyncStream<Void>.makeStream()
            let host = try RetinaVideoHost(
                motionCopies: true, stripCache: true, plainRoute: .loopback, photo: true, photoRank: true,
                pipeWindow: hostWindow, qualityMode: .lossless444,
                connected: { connectedBox.continuation.yield(()) },
                offer: { ticketBox.continuation.yield($0) },
                failure: { log.failed("host", $0) })
            defer { host.stop() }
            var tickets = ticketBox.stream.makeAsyncIterator()
            let offered = await tickets.next()
            let ticket = try XCTUnwrap(offered)
            XCTAssertTrue(ticket.plain)

            if hostWindow && viewerWindow { log.startHolding() }
            let expected = Scene()
            let staging = try XCTUnwrap(device.makeBuffer(length: F.pitch * F.height, options: .storageModeShared))
            let viewer = RetinaVideoViewer(
                host: .ipv4(.loopback), ticket: ticket, plainRoute: .loopback, gpu: (device, queue), stripCache: true,
                pipeWindow: viewerWindow, ackPhase: { phase },
                presentGPU: { frame, _, _ in
                    let number = frame.timing?.number ?? .max
                    // Frames are deltas: the scene only follows when they arrive in order, each exactly once.
                    expected.apply(Int(truncatingIfNeeded: number))
                    var exact = false
                    if let command = queue.makeCommandBuffer(), let blit = command.makeBlitCommandEncoder() {
                        blit.copy(from: frame.buffer, sourceOffset: 0, to: staging, destinationOffset: 0,
                                  size: F.pitch * F.height)
                        blit.endEncoding()
                        command.commit()
                        command.waitUntilCompleted()
                        exact = command.status == .completed
                            && memcmp(staging.contents(), expected.pixels, F.pitch * F.height) == 0
                    }
                    log.finish(frame)
                    log.presented(number, exact: exact)
                },
                present: { _, _, _ in },
                failure: { log.failed("viewer", $0) })
            defer { viewer.stop() }
            var connections = connectedBox.stream.makeAsyncIterator()
            _ = await connections.next()

            let scene = Scene()
            let ring = try (0..<3).map { _ in try F.buffer(depth8: false) }
            var totals = Totals()
            for step in 0..<frames {
                scene.apply(step)
                scene.copy(into: ring[step % ring.count])
                host.offer(ring[step % ring.count])
                try await wait(60, "the encode of frame \(step)") {
                    totals.add(host.takeStats())
                    if totals.windowPeak == RetinaVideoHost.windowFrames { log.release() }
                    return totals.encoded > step || log.failure("host") != nil || log.failure("viewer") != nil
                }
            }
            try await wait(60, "\(frames) presented frames") {
                totals.add(host.takeStats())
                return log.presentedNumbers.count >= frames || log.failure("host") != nil || log.failure("viewer") != nil
            }
            try await wait(10, "the last acknowledgement") {
                totals.add(host.takeStats())
                return totals.sent >= frames || log.failure("host") != nil
            }
            XCTAssertNil(log.failure("host"))
            XCTAssertNil(log.failure("viewer"))
            XCTAssertEqual(log.presentedNumbers, (0..<frames).map { UInt64($0) }, "every frame, once, in order")
            XCTAssertEqual(log.inexact, [], "frames that did not decode bit-exactly")
            return (totals, ticket, host.lastViewerPhaseMicros, host.pipeWindow, viewer.pipeWindow)
        }

        /// 24 frames with the window on at both ends: all arrive in order and decode bit-exactly, two frames really
        /// were on the wire at once, and the acknowledgement's top 16 bits reach the host without disturbing the
        /// frame number in the low 48.
        func testPipelinedWindowChannelLoopback() async throws {
            let frames = 24
            let heavy = (0..<frames).filter { Scene.isHeavy($0) }.count
            XCTAssertGreaterThanOrEqual(heavy, 12)
            let result = try await run(frames: frames, hostWindow: true, viewerWindow: true, phase: 0x1234)
            XCTAssertTrue(result.hostWindowOn)
            XCTAssertTrue(result.viewerWindowOn)
            XCTAssertTrue(result.ticket.pipeWindow)
            XCTAssertTrue(result.ticket.action.hasSuffix(".p.w"))
            XCTAssertEqual(RetinaTicket(action: result.ticket.action)?.pipeWindow, true)
            XCTAssertEqual(result.totals.windowPeak, RetinaVideoHost.windowFrames, "two frames in flight at once")
            // The statistics of the stop-and-wait path, one entry per frame in frame order.
            XCTAssertEqual(result.totals.sent, frames)
            // Four strips of noise do not shrink: every heavy frame is 5 MB on the wire.
            XCTAssertGreaterThan(result.totals.bytes, heavy * 5 << 20)
            XCTAssertEqual(result.totals.frameNumbers, (0..<frames).map { UInt64($0) })
            XCTAssertEqual(result.totals.transmitMs.count, frames)
            XCTAssertEqual(result.totals.hostMs.count, frames)
            XCTAssertEqual(result.totals.queuedMs.count, frames)
            XCTAssertTrue(result.totals.transmitMs.allSatisfy { $0 > 0 && $0 < 60_000 })
            XCTAssertTrue(result.totals.hostMs.allSatisfy { $0 >= 0 && $0 < 60_000 })
            XCTAssertEqual(result.hostPhase, 0x1234)
        }

        /// The window off at the host is today's stop-and-wait at both ends: the ticket does not carry it, so a
        /// viewer that announced it keeps the plain acknowledgement word (its phase never reaches the wire) and the
        /// host never has two frames on the wire.
        func testWindowOffOnOneSideIsStopAndWait() async throws {
            let hostOff = try await run(frames: 9, hostWindow: false, viewerWindow: true, phase: 0x1234)
            XCTAssertFalse(hostOff.hostWindowOn)
            XCTAssertFalse(hostOff.viewerWindowOn)
            XCTAssertFalse(hostOff.ticket.pipeWindow)
            XCTAssertTrue(hostOff.ticket.action.hasSuffix(".p"))
            XCTAssertEqual(hostOff.totals.windowPeak, 0)
            XCTAssertEqual(hostOff.totals.sent, 9)
            XCTAssertEqual(hostOff.totals.frameNumbers, (0..<9).map { UInt64($0) })
            XCTAssertEqual(hostOff.hostPhase, 0)
        }

        /// The viewer goes away while two frames are on the wire and unacknowledged: the host's failure callback
        /// runs (no hang on an acknowledgement that will never come), and `stop()` returns.
        func testViewerClosingMidWindowFailsTheHost() async throws {
            let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
            let queue = try XCTUnwrap(device.makeCommandQueue())
            let log = Log()
            let ticketBox = AsyncStream<RetinaTicket>.makeStream()
            let connectedBox = AsyncStream<Void>.makeStream()
            let host = try RetinaVideoHost(
                motionCopies: true, stripCache: true, plainRoute: .loopback, photo: true, photoRank: true,
                pipeWindow: true, qualityMode: .lossless444,
                connected: { connectedBox.continuation.yield(()) },
                offer: { ticketBox.continuation.yield($0) },
                failure: { log.failed("host", $0) })
            defer { host.stop() }
            var tickets = ticketBox.stream.makeAsyncIterator()
            let offered = await tickets.next()
            let ticket = try XCTUnwrap(offered)
            XCTAssertTrue(ticket.pipeWindow)
            // The viewer never releases a pin: its decoder stops at the third frame, the acknowledgements stop one
            // frame later, and the host's window fills and stays full.
            let viewer = RetinaVideoViewer(
                host: .ipv4(.loopback), ticket: ticket, plainRoute: .loopback, gpu: (device, queue), stripCache: true, pipeWindow: true,
                presentGPU: { frame, _, _ in
                    log.hold(frame)
                    log.presented(frame.timing?.number ?? .max, exact: true)
                },
                present: { _, _, _ in },
                failure: { log.failed("viewer", $0) })
            var connections = connectedBox.stream.makeAsyncIterator()
            _ = await connections.next()

            let scene = Scene()
            let ring = try (0..<3).map { _ in try F.buffer(depth8: false) }
            var totals = Totals()
            var step = 0
            // Feed frames until two are on the wire and no acknowledgement has come for a while.
            var fullSince: Date?
            let deadline = Date().addingTimeInterval(60)
            while fullSince.map({ Date().timeIntervalSince($0) < 0.5 }) ?? true {
                XCTAssertNil(log.failure("host"))
                if Date() > deadline {
                    XCTFail("the window never stayed full")
                    break
                }
                let before = totals.sent
                totals.add(host.takeStats())
                if totals.encoded >= step {
                    scene.apply(step)
                    scene.copy(into: ring[step % ring.count])
                    host.offer(ring[step % ring.count])
                    step += 1
                }
                if totals.windowPeak == RetinaVideoHost.windowFrames, totals.sent == before {
                    if fullSince == nil { fullSince = Date() }
                } else {
                    fullSince = nil
                }
                try await Task.sleep(nanoseconds: 2_000_000)
            }
            XCTAssertNil(log.failure("host"), "the host must still be waiting, not failed")
            XCTAssertEqual(totals.windowPeak, RetinaVideoHost.windowFrames)

            viewer.stop()
            try await wait(10, "the host's failure") { log.failure("host") != nil }
            XCTAssertNotNil(log.failure("host"))
        }

        /// The ticket's window flag on the wire: ".w" after the other options, and tickets without it parse as
        /// before.
        func testTicketCarriesTheWindowFlag() throws {
            let secret = Data(repeating: 7, count: 32).base64EncodedString()
            let plain = try XCTUnwrap(RetinaTicket(action: RetinaTicket.prefix + "5000." + secret + ".p"))
            XCTAssertTrue(plain.plain)
            XCTAssertFalse(plain.pipeWindow)
            let windowed = try XCTUnwrap(RetinaTicket(action: RetinaTicket.prefix + "5000." + secret + ".8.p.w"))
            XCTAssertTrue(windowed.plain)
            XCTAssertTrue(windowed.depth8)
            XCTAssertTrue(windowed.pipeWindow)
            XCTAssertEqual(windowed.action, RetinaTicket.prefix + "5000." + secret + ".8.p.w")
            XCTAssertNil(RetinaTicket(action: RetinaTicket.prefix + "5000." + secret + ".p.w.w"))
            XCTAssertNil(RetinaTicket(action: RetinaTicket.prefix + "5000." + secret + ".x"))
        }
    }
#endif
