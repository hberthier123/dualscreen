#if os(macOS)
    import CoreGraphics
    import Darwin
    import Foundation

    /// Reads and adjusts the hardware backlight of a built-in macOS display (such as a 5K iMac or MacBook panel).
    /// Loaded dynamically from `DisplayServices` with `CoreDisplay` fallback so it works from macOS 10.15 through
    /// current macOS on both Intel and Apple Silicon without link-time private framework dependencies.
    public enum DisplayBrightness {
        /// Lowest interactive slider level: dimmer than macOS's lowest visible notch (~6.25%), while preventing
        /// accidental full backlight shutoff (0%) when using the display in clamshell mode.
        public static let minimumInteractive = 0.05

        private typealias CanChangeFn = @convention(c) (CGDirectDisplayID) -> CBool
        private typealias GetBrightnessFn = @convention(c) (CGDirectDisplayID, UnsafeMutablePointer<Float>) -> Int32
        private typealias SetBrightnessFn = @convention(c) (CGDirectDisplayID, Float) -> Int32
        private typealias CoreDisplayGetFn = @convention(c) (CGDirectDisplayID) -> Double
        private typealias CoreDisplaySetFn = @convention(c) (CGDirectDisplayID, Double) -> Void

        private final class Functions {
            let canChange: CanChangeFn?
            let getBrightness: GetBrightnessFn?
            let setBrightness: SetBrightnessFn?
            let coreGet: CoreDisplayGetFn?
            let coreSet: CoreDisplaySetFn?

            init() {
                let ds = dlopen("/System/Library/PrivateFrameworks/DisplayServices.framework/DisplayServices", RTLD_LAZY)
                canChange = ds.flatMap { dlsym($0, "DisplayServicesCanChangeBrightness") }.map { unsafeBitCast($0, to: CanChangeFn.self) }
                getBrightness = ds.flatMap { dlsym($0, "DisplayServicesGetBrightness") }.map { unsafeBitCast($0, to: GetBrightnessFn.self) }
                setBrightness = ds.flatMap { dlsym($0, "DisplayServicesSetBrightness") }.map { unsafeBitCast($0, to: SetBrightnessFn.self) }

                let cd = dlopen("/System/Library/Frameworks/CoreDisplay.framework/CoreDisplay", RTLD_LAZY)
                coreGet = cd.flatMap { dlsym($0, "CoreDisplay_Display_GetUserBrightness") }.map { unsafeBitCast($0, to: CoreDisplayGetFn.self) }
                coreSet = cd.flatMap { dlsym($0, "CoreDisplay_Display_SetUserBrightness") }.map { unsafeBitCast($0, to: CoreDisplaySetFn.self) }
            }
        }

        private static let api = Functions()

        /// Clamps a requested brightness level into `0.0...1.0`, mapping non-finite inputs safely to `0.5`.
        public static func clamp(_ level: Double) -> Double {
            guard level.isFinite else { return 0.5 }
            return min(1.0, max(0.0, level))
        }

        /// Whether `display` supports macOS built-in hardware backlight control.
        public static func canChange(display: CGDirectDisplayID = CGMainDisplayID()) -> Bool {
            if let canChange = api.canChange {
                return canChange(display)
            }
            return current(display: display) != nil
        }

        /// Returns the display's current backlight level in `0.0...1.0`, or `nil` if unsupported.
        public static func current(display: CGDirectDisplayID = CGMainDisplayID()) -> Double? {
            if let canChange = api.canChange, !canChange(display) { return nil }
            if let getBrightness = api.getBrightness {
                var value: Float = -1
                if getBrightness(display, &value) == 0, value.isFinite, value >= 0, value <= 1 {
                    return Double(value)
                }
            }
            if let coreGet = api.coreGet {
                let value = coreGet(display)
                if value.isFinite, value >= 0, value <= 1 {
                    return value
                }
            }
            return nil
        }

        /// Sets the display's backlight level (clamped to `0.0...1.0`). Returns `true` if applied.
        @discardableResult
        public static func set(_ level: Double, display: CGDirectDisplayID = CGMainDisplayID()) -> Bool {
            let clamped = clamp(level)
            if let canChange = api.canChange, !canChange(display) { return false }
            if let setBrightness = api.setBrightness {
                if setBrightness(display, Float(clamped)) == 0 {
                    return true
                }
            }
            if let coreSet = api.coreSet {
                coreSet(display, clamped)
                return true
            }
            return false
        }
    }

    /// Applies remote brightness updates off the main thread, coalescing bursts so rapid slider drags never stall
    /// 60 fps frame presentation or queue stale steps behind `WindowServer`.
    public final class DisplayBrightnessWorker: @unchecked Sendable {
        private let queue = DispatchQueue(label: "net.dualscreen.brightness", qos: .userInitiated)
        private let lock = NSLock()
        private var pending: (level: Double, display: CGDirectDisplayID, completion: (@Sendable (Double) -> Void)?)?
        private var running = false

        public init() {}

        public func set(_ level: Double, display: CGDirectDisplayID, completion: (@Sendable (Double) -> Void)? = nil) {
            let clamped = DisplayBrightness.clamp(level)
            lock.lock()
            pending = (clamped, display, completion)
            let shouldStart = !running
            if shouldStart { running = true }
            lock.unlock()
            if shouldStart {
                queue.async { self.drain() }
            }
        }

        private func drain() {
            while true {
                lock.lock()
                guard let item = pending else {
                    running = false
                    lock.unlock()
                    return
                }
                pending = nil
                lock.unlock()
                if DisplayBrightness.set(item.level, display: item.display) {
                    let actual = DisplayBrightness.current(display: item.display) ?? item.level
                    item.completion?(actual)
                }
            }
        }
    }
#endif
