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
        static func park(_ monitor: DSMonitor, width: Int, height: Int, retina: Bool) {
            let seconds = UserDefaults.standard.object(forKey: "display.keepSeconds") as? Double ?? 30
            guard seconds > 0 else { return }
            lock.lock()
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
            // Surfaces SCK can render into. A standalone test that held buffers like the 5K host (replay copy, one
            // waiting, one encoding for 6 ms) got the same delivery with 3 and 6, so 3 stays the default.
            // `capture.queueDepth` overrides (3...8).
            let depth = UserDefaults.standard.integer(forKey: "capture.queueDepth")
            settings.queueDepth = depth > 0 ? min(max(depth, 3), 8) : 3
            // Exactly 1/fps makes ScreenCaptureKit drop every frame that lands a hair early: measured 51.5 of 60 fps
            // on a 60 Hz virtual display, 61 with 1/120. Three quarters of the period caps the rate and keeps every frame.
            settings.minimumFrameInterval = CMTime(seconds: 0.75 / Double(fps), preferredTimescale: 600_000)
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
        public func stop() async {
            await MainActor.run {
                displayClock?.close()
                displayClock = nil
            }
            if let stream { try? await stream.stopCapture() }
            stream = nil
            configuration = nil
            if let screen { MonitorParking.park(screen, width: screenSpec.width, height: screenSpec.height, retina: screenSpec.retina) }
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
            if retainForReplay { latest = pixel }
            present(pixel, at: sample.presentationTimeStamp)
        }
        private func present(_ pixel: CVPixelBuffer, at time: CMTime) {
            lastPTS =
                lastPTS.isValid && time <= lastPTS ? CMTimeAdd(lastPTS, CMTime(value: 1, timescale: 1_000_000)) : time
            deliver(pixel, lastPTS)
        }
        public func repeatLatestFrame() {
            captureQueue.async { [weak self] in
                guard let self, let latest = self.latest else { return }
                self.present(latest, at: CMClockGetTime(CMClockGetHostTimeClock()))
            }
        }
    }
#endif
