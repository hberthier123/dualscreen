#if os(macOS)
    import AppKit
    import ApplicationServices
    import CoreGraphics
    import Darwin
    import Foundation
    import ImageIO
    import Media
    import os

    /// Sends the pointer position the moment the mouse moves: a listen-only CGEventTap on its own thread (no main
    /// run loop, no beat against a timer), coalesced to at most `maxHz` datagrams/s (default 1000) with a trailing
    /// flush so the resting position is never dropped, plus a 0.25 s keepalive. Needs Accessibility or Input
    /// Monitoring; while the tap is missing or disabled, falls back to adaptive polling (full rate while moving,
    /// 60 Hz when still) and probes once per second to recover live without relaunch.
    /// Design and code: Gemini 4 Neon High (reviewed and adapted).
    public final class EventCursorTracker: @unchecked Sendable {
        private struct Geometry {
            var displayID: CGDirectDisplayID
            var bounds: CGRect
            var canvas: CGSize
        }

        private struct Lifecycle {
            var started = false
            var stopped = false
            var runLoop: CFRunLoop?
            var eventDriven = false
        }

        private struct TapStateKey: Equatable {
            var live: Bool
            var hasTap: Bool
            var listenAccess: Bool
            var axTrusted: Bool
        }

        private static let eventMask: CGEventMask =
            (1 << CGEventType.mouseMoved.rawValue)
            | (1 << CGEventType.leftMouseDragged.rawValue)
            | (1 << CGEventType.rightMouseDragged.rawValue)
            | (1 << CGEventType.otherMouseDragged.rawValue)

        private let geometry: OSAllocatedUnfairLock<Geometry>
        private let lifecycle = OSAllocatedUnfairLock(initialState: Lifecycle())
        private let send: @Sendable (Double, Double, Bool) -> Void
        private let onStateChange: (@Sendable (String) -> Void)?
        private let maxHz: Int
        private let minInterval: TimeInterval
        private let keepaliveInterval: TimeInterval = 0.25
        private let activePollWindow: TimeInterval = 0.25
        private let idlePollInterval: TimeInterval = 1.0 / 60.0
        private let tapProbeInterval: TimeInterval = 1.0
        private let done = DispatchSemaphore(value: 0)

        // Tracker thread only, once started:
        private var runLoop: CFRunLoop?
        private var tap: CFMachPort?
        private var tapSource: CFRunLoopSource?
        private var flushTimer: CFRunLoopTimer?
        private var tickTimer: CFRunLoopTimer?
        private var lastPoint: CGPoint?
        private var lastVisible = false
        private var pending: (point: CGPoint, visible: Bool)?
        private var lastSend: TimeInterval = 0
        private var lastMotion: TimeInterval = -.infinity
        private var lastTapProbe: TimeInterval = -.infinity
        private var lastStateKey: TapStateKey?
        private var flushArmed = false

        /// True when the event tap is live (false: adaptive polling fallback).
        public var eventDriven: Bool { lifecycle.withLock { $0.eventDriven } }

        public init(
            displayID: CGDirectDisplayID,
            canvas: CGSize,
            maxHz: Int = 1000,
            onStateChange: (@Sendable (String) -> Void)? = nil,
            send: @escaping @Sendable (Double, Double, Bool) -> Void
        ) {
            let clamped = min(max(maxHz, 60), 8000)
            self.maxHz = clamped
            self.minInterval = 1.0 / Double(clamped)
            self.onStateChange = onStateChange
            self.send = send
            geometry = OSAllocatedUnfairLock(
                initialState: Geometry(displayID: displayID, bounds: CGDisplayBounds(displayID), canvas: canvas))
        }

        deinit { stop() }

        public func start() {
            let shouldStart = lifecycle.withLock { state -> Bool in
                guard !state.started, !state.stopped else { return false }
                state.started = true
                return true
            }
            guard shouldStart else { return }
            CGDisplayRegisterReconfigurationCallback(Self.reconfigCallback, Unmanaged.passUnretained(self).toOpaque())
            let thread = Thread { [self] in self.runThread() }
            thread.name = "DualScreen.CursorTap"
            thread.qualityOfService = .userInteractive
            thread.start()
        }

        public func stop() {
            let action = lifecycle.withLock { state -> (wait: Bool, runLoop: CFRunLoop?) in
                guard state.started, !state.stopped else { return (false, nil) }
                state.stopped = true
                return (true, state.runLoop)
            }
            guard action.wait else { return }
            CGDisplayRemoveReconfigurationCallback(Self.reconfigCallback, Unmanaged.passUnretained(self).toOpaque())
            if let rl = action.runLoop {
                // Perform-block handles the race where stop() arrives just before CFRunLoopRun() begins.
                CFRunLoopPerformBlock(rl, CFRunLoopMode.commonModes.rawValue) {
                    CFRunLoopStop(rl)
                }
                CFRunLoopWakeUp(rl)
                CFRunLoopStop(rl)
            }
            done.wait()
        }

        private func runThread() {
            defer { done.signal() }
            let rl = CFRunLoopGetCurrent()!
            let alreadyStopped = lifecycle.withLock { state -> Bool in
                state.runLoop = rl
                return state.stopped
            }
            guard !alreadyStopped else {
                lifecycle.withLock { $0.runLoop = nil }
                return
            }
            runLoop = rl
            installTap(on: rl)
            lastTapProbe = ProcessInfo.processInfo.systemUptime
            let tapLive = updateTapState(context: "startup")
            // Trailing-edge coalescing timer, re-armed in place (no per-event allocation).
            let flush = CFRunLoopTimerCreateWithHandler(
                kCFAllocatorDefault, CFAbsoluteTimeGetCurrent() + 1e9, 1e9, 0, 0
            ) { [weak self] _ in self?.flushPending() }
            flushTimer = flush
            CFRunLoopAddTimer(rl, flush, .commonModes)
            // Keepalive while the tap is live, adaptive polling while it is not (rescheduled on every tick).
            let tick = CFRunLoopTimerCreateWithHandler(
                kCFAllocatorDefault, CFAbsoluteTimeGetCurrent() + 1e9, 1e9, 0, 0
            ) { [weak self] _ in self?.housekeepingTick() }
            tickTimer = tick
            CFRunLoopAddTimer(rl, tick, .commonModes)
            if let p = CGEvent(source: nil)?.location { handleLocation(p, force: true) }
            scheduleNextTick(now: ProcessInfo.processInfo.systemUptime, tapLive: tapLive)
            if !lifecycle.withLock({ $0.stopped }) { CFRunLoopRun() }
            CFRunLoopTimerInvalidate(flush)
            CFRunLoopTimerInvalidate(tick)
            teardownTap(from: rl)
            tickTimer = nil
            flushTimer = nil
            runLoop = nil
            lifecycle.withLock { state in
                state.runLoop = nil
                state.eventDriven = false
            }
        }

        private func installTap(on rl: CFRunLoop) {
            teardownTap(from: rl)
            guard let port = CGEvent.tapCreate(
                tap: .cgSessionEventTap, place: .tailAppendEventTap, options: .listenOnly,
                eventsOfInterest: Self.eventMask, callback: Self.tapCallback,
                userInfo: Unmanaged.passUnretained(self).toOpaque()
            ) else { return }
            let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, port, 0)
            CFRunLoopAddSource(rl, source, .commonModes)
            CGEvent.tapEnable(tap: port, enable: true)
            tap = port
            tapSource = source
        }

        private func teardownTap(from rl: CFRunLoop) {
            if let port = tap {
                CGEvent.tapEnable(tap: port, enable: false)
                CFMachPortInvalidate(port)
                tap = nil
            }
            if let source = tapSource {
                CFRunLoopRemoveSource(rl, source, .commonModes)
                tapSource = nil
            }
        }

        @discardableResult
        private func updateTapState(context: String) -> Bool {
            let hasTap = tap != nil
            let live = tap.map { CGEvent.tapIsEnabled(tap: $0) } ?? false
            lifecycle.withLock { $0.eventDriven = live }
            let key: TapStateKey
            let message: String
            if live {
                key = TapStateKey(live: true, hasTap: true, listenAccess: true, axTrusted: true)
                message = "tap live (\(maxHz) Hz cap, \(context))"
            } else {
                let listen = CGPreflightListenEventAccess()
                let ax = AXIsProcessTrusted()
                key = TapStateKey(live: false, hasTap: hasTap, listenAccess: listen, axTrusted: ax)
                let tapText = hasTap ? "disabled" : "nil"
                let listenText = listen ? "trusted" : "untrusted"
                let axText = ax ? "trusted" : "untrusted"
                message = "polling fallback (tap=\(tapText), listenAccess=\(listenText), ax=\(axText), \(context))"
            }
            if key != lastStateKey {
                lastStateKey = key
                onStateChange?(message)
            }
            return live
        }

        private func scheduleNextTick(now: TimeInterval, tapLive: Bool) {
            guard let tickTimer else { return }
            let delay: TimeInterval
            if tapLive {
                delay = keepaliveInterval
            } else {
                let moving = now - lastMotion < activePollWindow
                delay = moving ? minInterval : idlePollInterval
            }
            CFRunLoopTimerSetNextFireDate(tickTimer, CFAbsoluteTimeGetCurrent() + delay)
        }

        private func handleLocation(_ desktop: CGPoint, force: Bool = false) {
            let g = geometry.withLock { $0 }
            let n = PictureGeometry.normalized(desktop: desktop, bounds: g.bounds, canvas: g.canvas)
            let p = CGPoint(x: min(1, max(0, n.x)), y: min(1, max(0, n.y)))
            let visible = g.bounds.contains(desktop)
            let now = ProcessInfo.processInfo.systemUptime
            let refPoint = pending?.point ?? lastPoint
            let refVisible = pending?.visible ?? lastVisible
            let changed = refPoint != p || refVisible != visible
            if changed && lastPoint != nil { lastMotion = now }
            guard force || changed || now - lastSend >= keepaliveInterval else { return }
            pending = (p, visible)
            let elapsed = now - lastSend
            if force || elapsed >= minInterval {
                flushPending()
            } else if !flushArmed, let flushTimer {
                flushArmed = true
                CFRunLoopTimerSetNextFireDate(flushTimer, CFAbsoluteTimeGetCurrent() + (minInterval - elapsed))
            }
        }

        private func flushPending() {
            flushArmed = false
            guard let next = pending else { return }
            pending = nil
            lastPoint = next.point
            lastVisible = next.visible
            lastSend = ProcessInfo.processInfo.systemUptime
            send(next.point.x, next.point.y, next.visible)
        }

        private func housekeepingTick() {
            let now = ProcessInfo.processInfo.systemUptime
            var tapLive = tap.map { CGEvent.tapIsEnabled(tap: $0) } ?? false
            if !tapLive {
                if now - lastTapProbe >= tapProbeInterval {
                    lastTapProbe = now
                    if let port = tap {
                        CGEvent.tapEnable(tap: port, enable: true)
                        tapLive = CGEvent.tapIsEnabled(tap: port)
                    }
                    // A TCC grant given while running may require a fresh tap port to become live.
                    if !tapLive, CGPreflightListenEventAccess() || AXIsProcessTrusted(), let rl = runLoop {
                        installTap(on: rl)
                        tapLive = tap.map { CGEvent.tapIsEnabled(tap: $0) } ?? false
                    }
                    tapLive = updateTapState(context: "probe")
                } else if lastStateKey?.live != false {
                    tapLive = updateTapState(context: "tick")
                }
            } else if lastStateKey?.live != true {
                tapLive = updateTapState(context: "tick")
            }
            if !tapLive {
                if let p = CGEvent(source: nil)?.location { handleLocation(p) }
                scheduleNextTick(now: ProcessInfo.processInfo.systemUptime, tapLive: false)
                return
            }
            if now - lastSend >= keepaliveInterval {
                if let lastPoint {
                    lastSend = now
                    send(lastPoint.x, lastPoint.y, lastVisible)
                } else if let p = CGEvent(source: nil)?.location {
                    handleLocation(p, force: true)
                }
            }
            scheduleNextTick(now: ProcessInfo.processInfo.systemUptime, tapLive: true)
        }

        private static let tapCallback: CGEventTapCallBack = { _, type, event, userInfo in
            guard let userInfo else { return Unmanaged.passUnretained(event) }
            let tracker = Unmanaged<EventCursorTracker>.fromOpaque(userInfo).takeUnretainedValue()
            if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
                let reason = type == .tapDisabledByTimeout ? "timeout" : "user-input"
                if let port = tracker.tap { CGEvent.tapEnable(tap: port, enable: true) }
                let live = tracker.updateTapState(context: reason)
                if !live {
                    tracker.scheduleNextTick(now: ProcessInfo.processInfo.systemUptime, tapLive: false)
                }
                return Unmanaged.passUnretained(event)
            }
            tracker.handleLocation(event.location)
            return Unmanaged.passUnretained(event)
        }

        private static let reconfigCallback: CGDisplayReconfigurationCallBack = { display, flags, userInfo in
            guard let userInfo, !flags.contains(.beginConfigurationFlag) else { return }
            let tracker = Unmanaged<EventCursorTracker>.fromOpaque(userInfo).takeUnretainedValue()
            tracker.geometry.withLock { g in
                if g.displayID == display { g.bounds = CGDisplayBounds(display) }
            }
        }
    }

    /// The pointer position, read when asked instead of delivered by an event tap. The link asks on its own timer
    /// (`PeerLink.trackPointer`): 240 times a second while the pointer moves, 60 at rest.
    ///
    /// Measured on the host in real use (M4 Pro, 1000 Hz mouse): the tap's thread was the busiest thread of the
    /// process, 2.0% of a core out of 14.7%, because a tap costs about 100 µs of CPU for every mouse event (76 to
    /// 121 µs measured, tap alone or with this tracker's handler) and each event then woke the link's queue to send
    /// one datagram: up to 1000 a second for a display that shows 60. Reading the position costs under 10 µs on a
    /// timer that fires anyway, matches what the tap reports (210 of 232 samples identical, the rest one event
    /// apart), and needs neither Accessibility nor Input Monitoring.
    ///
    /// `sample()` is called from one queue only. While the pointer is off this display nothing but the keepalive is
    /// sent: the viewer hides it and has no use for where it is.
    public final class PointerSampler: @unchecked Sendable {
        private struct Geometry {
            var displayID: CGDirectDisplayID
            var bounds: CGRect
            var canvas: CGSize
        }
        /// An unchanged position is sent again this often: pointer datagrams are not retransmitted.
        public static let keepalive: TimeInterval = 0.25
        private let geometry: OSAllocatedUnfairLock<Geometry>
        // The asking queue only:
        private var lastPoint: CGPoint?
        private var lastVisible = false
        private var lastSend: TimeInterval = -.infinity
        private var lastMotion: TimeInterval = -.infinity
        /// A movement this long after the last one is a movement after a rest.
        static let rest: TimeInterval = 0.5
        private let woke: (@Sendable () -> Void)?

        private var screens: NSObjectProtocol?

        /// `woke` is called on the asking queue when the pointer moves after a rest (the shape watcher's cue).
        public init(displayID: CGDirectDisplayID, canvas: CGSize, woke: (@Sendable () -> Void)? = nil) {
            self.woke = woke
            geometry = OSAllocatedUnfairLock(
                initialState: Geometry(displayID: displayID, bounds: CGDisplayBounds(displayID), canvas: canvas))
            // The display's place on the desktop changes when another display comes or goes (the lid). A
            // notification with a weak reference, not a C callback with a bare pointer: the last reference to this
            // object is dropped on the link's queue, where a callback on the main thread could still be using it.
            screens = NotificationCenter.default.addObserver(
                forName: NSApplication.didChangeScreenParametersNotification, object: nil, queue: .main
            ) { [weak self] _ in
                self?.geometry.withLock { $0.bounds = CGDisplayBounds($0.displayID) }
            }
        }

        deinit {
            if let screens { NotificationCenter.default.removeObserver(screens) }
        }

        /// The pointer if it has to be sent now: it moved, it came onto or left the display, or the keepalive is due.
        public func sample() -> (x: Double, y: Double, visible: Bool, moved: Bool)? {
            guard let desktop = CGEvent(source: nil)?.location else { return nil }
            return sample(desktop: desktop, now: ProcessInfo.processInfo.systemUptime)
        }

        /// The decision apart from the reading (tests).
        func sample(desktop: CGPoint, now: TimeInterval) -> (x: Double, y: Double, visible: Bool, moved: Bool)? {
            let g = geometry.withLock { $0 }
            let n = PictureGeometry.normalized(desktop: desktop, bounds: g.bounds, canvas: g.canvas)
            let p = CGPoint(x: min(1, max(0, n.x)), y: min(1, max(0, n.y)))
            let visible = g.bounds.contains(desktop)
            let moved = visible != lastVisible || (visible && p != lastPoint)
            guard moved || lastPoint == nil || now - lastSend >= Self.keepalive || now < lastSend else { return nil }
            if moved {
                if now - lastMotion >= Self.rest || now < lastMotion { woke?() }
                lastMotion = now
            }
            lastPoint = p
            lastVisible = visible
            lastSend = now
            return (p.x, p.y, visible, moved)
        }

        /// Tests: the display's place on the desktop without a display.
        func setBounds(_ bounds: CGRect) { geometry.withLock { $0.bounds = bounds } }

    }

    /// Pointer-shape changes within ~16 ms: checks the window server's cursor seed at 60 Hz on the main thread and
    /// skips reading and fingerprinting `NSCursor.currentSystem` while the seed is unchanged, with a 1 s safety-net
    /// recheck (or a full check every tick if the seed symbol is unavailable). When the fingerprint changes (hot spot,
    /// sizes, 16x16 downscale into a preallocated buffer, FNV-1a), PNG encoding runs off the main thread.
    ///
    /// With `slowsAtRest`, 10 Hz once neither the pointer nor its shape has changed for a second: 50 fewer
    /// wake-ups of the main thread a second (0.3% of a core) for a shape that changes because the pointer went
    /// somewhere. Whoever sees the pointer move after a rest calls `wake()`, so the first shape of a movement is not
    /// late; one that changes under a pointer at rest (a page that finishes loading) is at most 0.1 s late.
    @MainActor public final class CursorShapeWatcher {
        private typealias CursorSeedFunction = @convention(c) () -> Int32
        private static let currentCursorSeed: CursorSeedFunction? = {
            guard let symbol = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "CGSCurrentCursorSeed") else { return nil }
            return unsafeBitCast(symbol, to: CursorSeedFunction.self)
        }()
        private static let dim = 16
        private static let byteCount = dim * dim * 4
        private static let safetyNetInterval: TimeInterval = 1.0
        private let scratch: UnsafeMutableRawPointer
        private let context: CGContext
        private let encodeQueue = DispatchQueue(label: "DualScreen.CursorEncode", qos: .userInteractive)
        private let send: @Sendable (Double, Double, Data) -> Void
        private var lastHash: UInt64 = 0
        private var lastSeed: Int32?
        private var lastFullCheck: TimeInterval = -.infinity
        private var timer: Timer?
        public var slowsAtRest = false
        private static let activeInterval: TimeInterval = 1.0 / 60, restInterval: TimeInterval = 0.1
        private static let activeSeconds: TimeInterval = 1
        private var lastPointer = CGPoint(x: -1, y: -1)
        private var lastActive: TimeInterval = -.infinity
        /// Ticks since `start()`, and the two readings a tick takes (tests replace them).
        private(set) var polls = 0
        var readPointer: () -> CGPoint? = { CGEvent(source: nil)?.location }
        var readSeed: () -> Int32? = { CursorShapeWatcher.currentCursorSeed?() }

        public init(send: @escaping @Sendable (Double, Double, Data) -> Void) {
            self.send = send
            scratch = UnsafeMutableRawPointer.allocate(byteCount: Self.byteCount, alignment: 8)
            context = CGContext(
                data: scratch, width: Self.dim, height: Self.dim, bitsPerComponent: 8, bytesPerRow: Self.dim * 4,
                space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
            context.interpolationQuality = .low
        }

        deinit { scratch.deallocate() }

        public func start() {
            guard timer == nil else { return }
            let t = Timer(timeInterval: Self.activeInterval, repeats: true) { [weak self] _ in
                MainActor.assumeIsolated { self?.poll() }
            }
            t.tolerance = 0.002
            RunLoop.main.add(t, forMode: .common)
            timer = t
            lastActive = ProcessInfo.processInfo.systemUptime
            poll()
        }

        /// The pointer moved after a rest: look now, and at 60 Hz again.
        public func wake() {
            guard let timer else { return }
            lastActive = ProcessInfo.processInfo.systemUptime
            timer.fireDate = Date(timeIntervalSinceNow: Self.activeInterval)
            poll()
        }

        public func stop() {
            timer?.invalidate()
            timer = nil
        }

        /// Forget the last shape so the next poll sends it again (a new viewer connected).
        public func reset() {
            lastHash = 0
            lastSeed = nil
            lastFullCheck = -.infinity
        }

        private func poll() {
            let now = ProcessInfo.processInfo.systemUptime
            polls += 1
            if slowsAtRest {
                if let p = readPointer(), p != lastPointer {
                    lastPointer = p
                    lastActive = now
                }
                if let seed = readSeed(), seed != lastSeed { lastActive = now }
                // A repeating timer fires one interval after this tick unless it is put off.
                if now - lastActive >= Self.activeSeconds {
                    timer?.fireDate = Date(timeIntervalSinceNow: Self.restInterval)
                }
            }
            check(now: now)
        }

        private func check(now: TimeInterval) {
            let seed = readSeed()
            if let seed, seed == lastSeed, now - lastFullCheck < Self.safetyNetInterval { return }
            lastSeed = seed
            lastFullCheck = now
            let cursor = NSCursor.currentSystem ?? .arrow
            let size = cursor.image.size
            guard size.width >= 1, size.height >= 1, size.width <= 128, size.height <= 128 else { return }
            var rect = CGRect(origin: .zero, size: size)
            guard let source = cursor.image.cgImage(forProposedRect: &rect, context: nil, hints: nil) else { return }
            memset(scratch, 0, Self.byteCount)
            context.draw(source, in: CGRect(x: 0, y: 0, width: Self.dim, height: Self.dim))
            var h: UInt64 = 14_695_981_039_346_656_037
            func mix(_ v: UInt64) { h ^= v; h &*= 1_099_511_628_211 }
            mix(UInt64(size.width.bitPattern))
            mix(UInt64(size.height.bitPattern))
            mix(UInt64(cursor.hotSpot.x.bitPattern))
            mix(UInt64(cursor.hotSpot.y.bitPattern))
            mix(UInt64(source.width) << 32 | UInt64(source.height))
            let words = scratch.bindMemory(to: UInt64.self, capacity: Self.byteCount / 8)
            for i in 0..<(Self.byteCount / 8) { mix(words[i]) }
            guard h != lastHash else { return }
            lastHash = h
            let hotX = cursor.hotSpot.x / size.width, hotY = cursor.hotSpot.y / size.height
            let send = self.send
            encodeQueue.async {
                let w = Int(size.width * 2), ht = Int(size.height * 2)
                guard let ctx = CGContext(
                        data: nil, width: w, height: ht, bitsPerComponent: 8, bytesPerRow: 0,
                        space: CGColorSpace(name: CGColorSpace.sRGB)!,
                        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
                else { return }
                ctx.draw(source, in: CGRect(x: 0, y: 0, width: w, height: ht))
                guard let drawn = ctx.makeImage(), let out = CFDataCreateMutable(nil, 0),
                      let dest = CGImageDestinationCreateWithData(out, "public.png" as CFString, 1, nil)
                else { return }
                CGImageDestinationAddImage(dest, drawn, nil)
                guard CGImageDestinationFinalize(dest) else { return }
                let png = out as Data
                if png.count <= 128 * 1024 { send(hotX, hotY, png) }
            }
        }
    }
#endif
