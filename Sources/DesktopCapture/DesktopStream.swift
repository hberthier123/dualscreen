#if os(macOS)
    import AVFoundation
    import CoreGraphics
    import Media
    import ScreenCaptureKit
    import VirtualDisplay
    import Wire

    public enum CaptureError: LocalizedError {
        case displayUnavailable, permission
        public var errorDescription: String? {
            guard self == .permission else { return NSLocalizedString("retina.capture.display", comment: "") }
            let name = Bundle.main.object(forInfoDictionaryKey: "CFBundleDisplayName") as? String
                ?? Bundle.main.object(forInfoDictionaryKey: "CFBundleName") as? String ?? "DualScreen"
            return String(format: NSLocalizedString("retina.capture.permission", comment: ""), name)
        }
    }

    /// Keeps the last virtual display alive for `display.keepSeconds` (default 30, 0 turns it off) after its session
    /// ends, so a viewer that reconnects (restart, update, a dropped link) finds the same display: no window reshuffle,
    /// no "could not start the requested display mode" retries while macOS rebuilds the mode, and a lid-closed Mac
    /// never drops to zero displays, which put it into clamshell sleep for 7-9 s on each viewer restart.
    enum MonitorParking {
        private static let lock = NSLock()
        private static var parked: (monitor: DSMonitor, width: Int, height: Int, retina: Bool, generation: Int)?
        private static var generation = 0
        static func take(width: Int, height: Int, retina: Bool) -> DSMonitor? {
            lock.lock()
            defer { lock.unlock() }
            guard let p = parked, p.width == width, p.height == height, p.retina == retina else { return nil }
            parked = nil
            return p.monitor
        }
        private static var epoch = 0
        static func currentEpoch() -> Int {
            lock.lock()
            defer { lock.unlock() }
            return epoch
        }
        static func clear() {
            lock.lock()
            epoch &+= 1
            parked = nil
            lock.unlock()
        }
        static func park(_ monitor: DSMonitor, width: Int, height: Int, retina: Bool, epoch: Int) {
            let seconds = UserDefaults.standard.object(forKey: "display.keepSeconds") as? Double ?? 30
            guard seconds > 0 else { return }
            lock.lock()
            guard epoch == self.epoch else { lock.unlock(); return }
            generation += 1
            let mine = generation
            parked = (monitor, width, height, retina, mine)
            lock.unlock()
            DispatchQueue.main.asyncAfter(deadline: .now() + seconds) {
                lock.lock()
                if parked?.generation == mine { parked = nil }
                lock.unlock()
            }
        }
    }

    public final class DesktopStream: NSObject, SCStreamOutput, SCStreamDelegate {
        public private(set) var canvas = CGSize(width: 1920, height: 1080)
        public private(set) var displayID: CGDirectDisplayID = 0
        private var screen: DSMonitor?
        @MainActor private var displayClock: VirtualDisplayClock?
        private let activityLock = NSLock()
        private var lastActivityKick: CFTimeInterval = 0
        /// The display clock runs on this capture (5K at 60 Hz), and the frames dropped as its ticks.
        private var clockTicks = false, clockFrames = 0
        /// The settling scan: `settleSeconds` after the last changed frame, the last capture is offered once more
        /// without its dirty rectangles, so the encoder scans all of it. Whatever changed outside the rectangles of
        /// the last frames (macOS reports none for the dither of its glass materials, and nothing promises it
        /// reports every other change) is on the display a quarter of a second after the picture came to rest,
        /// instead of whenever something changes next.
        static let settleSeconds = 0.25
        private var lastChangedAt: CFTimeInterval = 0, settleArmed = false
        private var screenSpec = (width: 0, height: 0, retina: false)
        private var stream: SCStream?
        private var configuration: SCStreamConfiguration?
        /// The 5K path captures 8-bit BGRA (Display P3) instead of packed 10-bit RGB.
        public private(set) var depth8 = false
        private let captureQueue = DispatchQueue(label: "net.dualscreen.capture", qos: .userInteractive)
        private let deliver: (CVPixelBuffer, CMTime) -> Void
        private let retainForReplay: Bool
        private var latest: CVPixelBuffer?, lastPTS = CMTime.invalid
        private let audio: (CMSampleBuffer) -> Void
        private let stopped: (Error) -> Void
        public init(
            retainForReplay: Bool = false, frame: @escaping (CVPixelBuffer, CMTime) -> Void,
            audio: @escaping (CMSampleBuffer) -> Void,
            stopped: @escaping (Error) -> Void
        ) {
            self.retainForReplay = retainForReplay
            deliver = frame
            self.audio = audio
            self.stopped = stopped
        }
        public func start(extend: Bool, width: Int, height: Int, fps: Int, sound: Bool, retina: Bool = false,
                          depth8: Bool = false) async throws {
            self.depth8 = retina && depth8
            guard CGPreflightScreenCaptureAccess() || CGRequestScreenCaptureAccess() else {
                throw CaptureError.permission
            }
            guard !retina || (extend && width == RetinaFrame.width && height == RetinaFrame.height) else { throw CaptureError.displayUnavailable }
            let pendingScreen: DSMonitor?
            if extend {
                guard let monitor = MonitorParking.take(width: width, height: height, retina: retina)
                    ?? DSMonitor(width: UInt32(width), height: UInt32(height), retina: retina)
                else {
                    throw CaptureError.displayUnavailable
                }
                pendingScreen = monitor
                screenSpec = (width, height, retina)
                displayID = monitor.displayID
            } else {
                pendingScreen = nil
                displayID = CGMainDisplayID()
            }
            var target: SCDisplay?
            for _ in 0..<20 {
                try Task.checkCancellation()
                let displays = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
                    .displays
                target = displays.first { $0.displayID == displayID }
                if target != nil { break }
                try await Task.sleep(nanoseconds: 100_000_000)
            }
            guard let target else { throw CaptureError.displayUnavailable }
            let settings = SCStreamConfiguration()
            canvas = CGSize(width: width, height: height)
            settings.destinationRect = PictureGeometry.rect(
                source: CGSize(width: target.width, height: target.height), canvas: canvas)
            settings.width = width
            settings.height = height
            // Surfaces SCK can render into. On macOS 27.3, a depth of 3 starves ScreenCaptureKit down to ~30 fps
            // whenever one surface is pinned for replay and another is encoding/queued; depth 8 keeps 5+ free slots
            // and sustains full 60 fps delivery. `capture.queueDepth` overrides (3...8).
            let depth = UserDefaults.standard.integer(forKey: "capture.queueDepth")
            settings.queueDepth = depth > 0 ? min(max(depth, 3), 8) : 8
            // Exactly 1/fps makes ScreenCaptureKit drop every frame that lands a hair early: measured 51.5 of 60 fps
            // on a 60 Hz virtual display, 61 with 1/120. On 5K 60 Hz (`retina`), use 0.33/fps (5.5 ms) so a
            // late-to-early transition (e.g. -3.5 ms -> -13.5 ms, 6.7 ms apart) is never silently dropped.
            let defaultFraction = retina ? 0.33 : 0.75
            let customFraction = UserDefaults.standard.object(forKey: "capture.minIntervalFraction") as? Double
            let fraction = fps == 30 ? 1.0 : min(max(customFraction ?? defaultFraction, 0.0), 1.0)
            settings.minimumFrameInterval = fraction > 0
                ? CMTime(seconds: fraction / Double(fps), preferredTimescale: 600_000)
                : .zero
            settings.pixelFormat = retina ? RetinaFrame.pixelFormat(depth8: self.depth8) : kCVPixelFormatType_32BGRA
            if retina {
                guard extend, let mode = CGDisplayCopyDisplayMode(displayID), mode.pixelWidth == width,
                    mode.pixelHeight == height, mode.width * 2 == width, mode.height * 2 == height
                else { throw CaptureError.displayUnavailable }
                settings.captureResolution = .best
                settings.colorSpaceName = CGColorSpace.displayP3
            }
            settings.showsCursor = false
            settings.capturesAudio = sound
            settings.excludesCurrentProcessAudio = true
            settings.sampleRate = 48000
            settings.channelCount = 2
            let active = SCStream(
                filter: SCContentFilter(display: target, excludingWindows: []), configuration: settings, delegate: self)
            try active.addStreamOutput(self, type: .screen, sampleHandlerQueue: captureQueue)
            if sound { try active.addStreamOutput(self, type: .audio, sampleHandlerQueue: captureQueue) }
            clockTicks = retina && fps == 60
            try await active.startCapture()
            screen = pendingScreen
            stream = active
            configuration = settings
            if retina && fps == 60 {
                await MainActor.run { displayClock = VirtualDisplayClock(displayID: displayID) }
            }
        }
        /// Switch the 5K capture between 10-bit and 8-bit on the running stream: same virtual display, no restart.
        /// Frames already queued keep the old format, so consumers must check each buffer's pixel format.
        public func setDepth8(_ value: Bool) async throws {
            guard let stream, let configuration, configuration.colorSpaceName == CGColorSpace.displayP3 else {
                throw CaptureError.displayUnavailable
            }
            configuration.pixelFormat = RetinaFrame.pixelFormat(depth8: value)
            do {
                try await stream.updateConfiguration(configuration)
            } catch {
                // Rebuild only the stream; the virtual display (`screen`, `displayID`) stays up.
                try? await stream.stopCapture()
                let displays = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true).displays
                guard let target = displays.first(where: { $0.displayID == displayID }) else {
                    throw CaptureError.displayUnavailable
                }
                let rebuilt = SCStream(
                    filter: SCContentFilter(display: target, excludingWindows: []), configuration: configuration, delegate: self)
                try rebuilt.addStreamOutput(self, type: .screen, sampleHandlerQueue: captureQueue)
                if configuration.capturesAudio { try rebuilt.addStreamOutput(self, type: .audio, sampleHandlerQueue: captureQueue) }
                try await rebuilt.startCapture()
                self.stream = rebuilt
            }
            depth8 = value
        }
        /// The encoder found a captured frame different from the previous one. Any thread.
        /// At most one in 30 ms goes on to the clock: it tells a moving picture from a lone change by two of them
        /// arriving within `VirtualDisplayClock.probeSeconds`.
        public func noteChangedFrame() {
            let now = CACurrentMediaTime()
            activityLock.lock()
            let due = now - lastActivityKick > 0.03
            if due { lastActivityKick = now }
            lastChangedAt = now
            let arm = retainForReplay && !settleArmed
            if arm { settleArmed = true }
            activityLock.unlock()
            if arm { settle(after: Self.settleSeconds) }
            // `display.damageClock`: not set, the tick runs only in company of another display; YES, also when the
            // virtual display is the only one (the policy up to 0.7.25); NO, never.
            let setting = UserDefaults.standard.object(forKey: "display.damageClock") as? Bool
            guard due, setting != false else { return }
            DispatchQueue.main.async { [weak self] in self?.displayClock?.noteActivity(at: now, evenAlone: setting == true) }
        }
        /// For the log: whether the damage tick is off because the virtual display is the only display, and the
        /// captured frames dropped since the last call because they carried a damage tick and nothing else.
        @MainActor public func takeClockState() -> (alone: Bool, dropped: Int) {
            activityLock.lock()
            let dropped = clockFrames
            clockFrames = 0
            activityLock.unlock()
            return (displayClock?.isAlone ?? false, dropped)
        }
        private func settle(after delay: Double) {
            captureQueue.asyncAfter(deadline: .now() + delay) { [weak self] in
                guard let self else { return }
                self.activityLock.lock()
                let wait = self.lastChangedAt + Self.settleSeconds - CACurrentMediaTime()
                if wait <= 0.005 { self.settleArmed = false }
                self.activityLock.unlock()
                guard wait <= 0.005 else { return self.settle(after: wait) }
                guard UserDefaults.standard.object(forKey: "capture.settleScan") as? Bool ?? true, let latest = self.latest
                else { return }
                CVBufferRemoveAttachment(latest, RetinaFrame.dirtyMaskKey)
                CVBufferSetAttachment(latest, RetinaFrame.settleKey, kCFBooleanTrue, .shouldNotPropagate)
                self.present(latest, at: CMClockGetTime(CMClockGetHostTimeClock()))
                CVBufferRemoveAttachment(latest, RetinaFrame.settleKey)
            }
        }
        public static func releaseParkedDisplay() { MonitorParking.clear() }
        public func stopForReconnect() {
            let epoch = MonitorParking.currentEpoch()
            Task { await stop(parkingEpoch: epoch) }
        }
        public func stop() async { await stop(parkingEpoch: nil) }
        private func stop(parkingEpoch: Int?) async {
            await MainActor.run {
                displayClock?.close()
                displayClock = nil
            }
            if let stream { try? await stream.stopCapture() }
            stream = nil
            configuration = nil
            captureQueue.async { [weak self] in self?.latest = nil }
            if let parkingEpoch, let screen {
                MonitorParking.park(screen, width: screenSpec.width, height: screenSpec.height, retina: screenSpec.retina, epoch: parkingEpoch)
            }
            screen = nil
        }
        public func stream(_ stream: SCStream, didStopWithError error: Error) { stopped(error) }
        public func stream(
            _ stream: SCStream, didOutputSampleBuffer sample: CMSampleBuffer, of type: SCStreamOutputType
        ) {
            if type == .audio {
                audio(sample)
                return
            }
            guard type == .screen, let pixel = sample.imageBuffer,
                let metadata =
                    (CMSampleBufferGetSampleAttachmentsArray(sample, createIfNecessary: false)
                    as? [[SCStreamFrameInfo: Any]])?.first,
                let status = metadata[.status] as? Int, status == SCFrameStatus.complete.rawValue
            else { return }
            let rects = configuration?.colorSpaceName == CGColorSpace.displayP3 ? Self.dirtyRects(from: metadata[.dirtyRects]) : nil
            // The display clock's damage tick and nothing else: this is the picture already sent. It stays the
            // latest capture (the settling scan reads it), but does not go through the encoder to be compared.
            if clockTicks, let rects, Self.isClockTick(rects),
               UserDefaults.standard.object(forKey: "capture.dropClockFrames") as? Bool ?? true {
                if retainForReplay { latest = pixel }
                activityLock.lock()
                clockFrames += 1
                activityLock.unlock()
                return
            }
            if let rects, UserDefaults.standard.object(forKey: "capture.dirtyRects") as? Bool ?? true,
               let dirtyMask = Self.dirtyStripMask(of: rects), dirtyMask != RetinaFrame.fullMask {
                CVBufferSetAttachment(pixel, RetinaFrame.dirtyMaskKey, NSNumber(value: dirtyMask), .shouldNotPropagate)
            }
            if retainForReplay { latest = pixel }
            present(pixel, at: sample.presentationTimeStamp)
        }
        /// `SCStreamFrameInfo.dirtyRects`: rectangles in pixels, encoded as CFDictionary or NSValue. Nil when there
        /// are none or one cannot be read, so callers scan all strips.
        static func dirtyRects(from raw: Any?) -> [CGRect]? {
            guard let items = raw as? [Any], !items.isEmpty else { return nil }
            var rects = [CGRect]()
            rects.reserveCapacity(items.count)
            for item in items {
                if let value = item as? NSValue {
                    rects.append(value.rectValue)
                } else if CFGetTypeID(item as CFTypeRef) == CFDictionaryGetTypeID(),
                          let parsed = CGRect(dictionaryRepresentation: item as! CFDictionary) {
                    rects.append(parsed)
                } else {
                    return nil
                }
            }
            return rects
        }
        /// Every dirty rectangle lies in the display clock's point (`VirtualDisplayClock.pixelRect`), whose pixels
        /// a damage tick never changes.
        static func isClockTick(_ rects: [CGRect]) -> Bool {
            var any = false
            for rect in rects where !rect.isNull && !rect.isEmpty {
                guard VirtualDisplayClock.pixelRect.contains(rect) else { return false }
                any = true
            }
            return any
        }
        /// The 45-bit Retina strip mask of dirty rectangles, with a ±4 px vertical safety margin. Nil when they
        /// cover nothing, so callers scan all strips.
        static func dirtyStripMask(of rects: [CGRect]) -> UInt64? {
            var mask: UInt64 = 0
            for rect in rects {
                guard !rect.isNull, !rect.isEmpty else { continue }
                let y0 = max(0, Int(floor(rect.minY)) - 4)
                let y1 = min(RetinaFrame.height - 1, Int(ceil(rect.maxY)) + 4)
                guard y0 <= y1 else { continue }
                let s0 = y0 / RetinaFrame.rows
                let s1 = y1 / RetinaFrame.rows
                for s in s0...s1 { mask |= UInt64(1) << UInt64(s) }
                if mask == RetinaFrame.fullMask { return mask }
            }
            return mask == 0 ? nil : mask
        }
        private func present(_ pixel: CVPixelBuffer, at time: CMTime) {
            lastPTS =
                lastPTS.isValid && time <= lastPTS ? CMTimeAdd(lastPTS, CMTime(value: 1, timescale: 1_000_000)) : time
            deliver(pixel, lastPTS)
        }
        public func repeatLatestFrame() {
            captureQueue.async { [weak self] in
                guard let self, let latest = self.latest else { return }
                CVBufferRemoveAttachment(latest, RetinaFrame.dirtyMaskKey)
                self.present(latest, at: CMClockGetTime(CMClockGetHostTimeClock()))
            }
        }
    }
#endif
