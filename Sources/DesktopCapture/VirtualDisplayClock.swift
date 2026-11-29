#if os(macOS)
    import AppKit
    import QuartzCore

    /// Keeps WindowServer compositing app-driven changes at the virtual display's refresh rate.
    /// Without a compositor animation it can coalesce pairs of distinct 60 Hz scroll updates.
    /// The animation alone damages nothing, and WindowServer composites an undamaged display at whatever rate its
    /// other displays ask for: with an idle built-in display a scroll decays to ~30 captures a second and a
    /// full-screen video to ~2. So while frames are changing (`noteActivity`), one commit per refresh damages this
    /// point without changing a pixel of it.
    /// A changed frame on its own (a caret, the menu bar clock, a keystroke) only buys `probeSeconds` of that:
    /// with the display composited on every refresh, whatever is moving shows its next change well inside it
    /// (a 24 fps film after 42 ms), and only then does the tick stay for `activeSeconds`. Until 0.7.23 every
    /// changed frame bought a full second, so a blinking caret kept a 5K display composited, captured and
    /// scanned sixty times a second for as long as it blinked.
    /// None of it is needed while the virtual display is the Mac's only display (lid closed, no other monitor):
    /// WindowServer then composites it at its own 60 Hz whenever something changed, and a damage tick is one more
    /// frame composited, captured and compared for nothing. On four hours of work with the lid closed (0.7.25),
    /// 65% of all captured frames were such repeats; without the ticks a 60 fps source still arrived 60/60/60
    /// and the host used about half the CPU on light activity. So the tick runs only in company (`isAlone`).
    @MainActor
    final class VirtualDisplayClock: NSWindow {
        private let targetDisplayFrame: () -> NSRect?
        private let onlyDisplay: () -> Bool
        /// The virtual display is the only display online: no damage tick. Read again with every layout change.
        private(set) var isAlone = false
        /// `display.damageClock YES`: tick even then (the policy up to 0.7.25).
        private var tickAlone = false
        /// The clock's point, in pixels from the top left of a 2x display: a captured frame whose dirty
        /// rectangles all lie in it carries a damage tick and nothing else.
        nonisolated static let offset = (x: 2.0, y: 12.0)
        nonisolated static let pixelRect = CGRect(x: offset.x * 2, y: (offset.y - 1) * 2, width: 2, height: 2)
        /// How long the damage tick outlives the last changed frame of something that moves (two changed frames
        /// within `probeSeconds` of each other), and a changed frame on its own.
        static let activeSeconds = 0.5
        static let probeSeconds = 0.12
        private let damage = CALayer()
        private var damageTimer: Timer?
        private var activeUntil: CFTimeInterval = 0
        private var lastActivity: CFTimeInterval = -1
        private var damagePhase = false
        var isDamaging: Bool { damageTimer != nil }

        convenience init(displayID: CGDirectDisplayID) {
            let screenKey = NSDeviceDescriptionKey("NSScreenNumber")
            self.init(
                targetDisplayFrame: {
                    NSScreen.screens.first {
                        ($0.deviceDescription[screenKey] as? NSNumber)?.uint32Value == displayID
                    }?.frame
                },
                onlyDisplay: { Self.isOnlyOnlineDisplay(displayID) })
        }

        /// No other display is online: not the built-in one (lid closed), not a monitor, not a mirror.
        nonisolated static func isOnlyOnlineDisplay(_ displayID: CGDirectDisplayID) -> Bool {
            var count: UInt32 = 0
            var online = [CGDirectDisplayID](repeating: 0, count: 8)
            guard CGGetOnlineDisplayList(UInt32(online.count), &online, &count) == .success else { return false }
            return count == 1 && online[0] == displayID
        }

        init(targetDisplayFrame: @escaping () -> NSRect?, onlyDisplay: @escaping () -> Bool = { false }) {
            self.targetDisplayFrame = targetDisplayFrame
            self.onlyDisplay = onlyDisplay
            let point = NSRect(x: 0, y: 0, width: 1, height: 1)
            super.init(contentRect: point, styleMask: .borderless, backing: .buffered, defer: false)
            // An occluded layer stops driving composition. Keep this transparent point above full-screen content.
            level = .init(rawValue: NSWindow.Level.screenSaver.rawValue + 1)
            collectionBehavior = [.canJoinAllSpaces, .stationary, .ignoresCycle, .fullScreenAuxiliary]
            isOpaque = false
            backgroundColor = .clear
            hasShadow = false
            ignoresMouseEvents = true
            isExcludedFromWindowsMenu = true
            isReleasedWhenClosed = false
            setAccessibilityElement(false)

            let view = NSView(frame: point)
            let root = CALayer()
            view.layer = root
            view.wantsLayer = true
            contentView = view
            let clock = CALayer()
            clock.frame = point
            clock.backgroundColor = NSColor.clear.cgColor
            root.addSublayer(clock)
            let tick = CABasicAnimation(keyPath: "opacity")
            tick.fromValue = 0.01
            tick.toValue = 0.5
            tick.duration = 0.5
            tick.autoreverses = true
            tick.repeatCount = .infinity
            tick.isRemovedOnCompletion = false
            if #available(macOS 12.0, *) {
                tick.preferredFrameRateRange = CAFrameRateRange(minimum: 60, maximum: 60, preferred: 60)
            }
            clock.add(tick, forKey: "refresh")
            damage.frame = point
            root.addSublayer(damage)

            let center = NotificationCenter.default
            let update = #selector(screenLayoutChanged(_:))
            center.addObserver(self, selector: update, name: NSApplication.didChangeScreenParametersNotification, object: nil)
            center.addObserver(self, selector: update, name: NSWindow.didMoveNotification, object: self)
            center.addObserver(self, selector: update, name: NSWindow.didChangeScreenNotification, object: self)
            placeOnDisplay()
        }

        /// A captured frame differed from the one before it (at `time`, on the CACurrentMediaTime clock): keep the
        /// display composited every refresh for a while, unless it is the only display (`evenAlone` overrides).
        func noteActivity(at time: CFTimeInterval = CACurrentMediaTime(), evenAlone: Bool = false) {
            let moving = lastActivity >= 0 && time - lastActivity <= Self.probeSeconds
            lastActivity = time
            activeUntil = max(activeUntil, time + (moving ? Self.activeSeconds : Self.probeSeconds))
            tickAlone = evenAlone
            guard damageTimer == nil, isVisible, !isAlone || tickAlone, CACurrentMediaTime() < activeUntil else { return }
            let timer = Timer(timeInterval: 1.0 / 60, repeats: true) { [weak self] _ in
                MainActor.assumeIsolated { self?.damageTick() }
            }
            RunLoop.main.add(timer, forMode: .common)
            damageTimer = timer
        }

        private func damageTick() {
            guard CACurrentMediaTime() < activeUntil, isVisible, !isAlone || tickAlone else {
                stopDamage()
                return
            }
            damagePhase.toggle()
            // Same alpha on both phases: what is under the point keeps one value at any bit depth, so these frames
            // reach the encoder unchanged and never count as activity themselves.
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            damage.backgroundColor = CGColor(srgbRed: damagePhase ? 0.02 : 0, green: 0, blue: 0, alpha: 0.002)
            CATransaction.commit()
        }

        private func stopDamage() {
            damageTimer?.invalidate()
            damageTimer = nil
        }

        @objc private func screenLayoutChanged(_ notification: Notification) {
            // AppKit may move windows while delivering a display change. Read the settled layout on the next turn.
            NSObject.cancelPreviousPerformRequests(withTarget: self, selector: #selector(placeOnDisplay), object: nil)
            perform(#selector(placeOnDisplay), with: nil, afterDelay: 0, inModes: [.common])
        }

        @objc private func placeOnDisplay() {
            isAlone = onlyDisplay()
            guard let bounds = targetDisplayFrame() else {
                if isVisible { orderOut(nil) }
                stopDamage()
                return
            }
            let origin = NSPoint(x: bounds.minX + Self.offset.x, y: bounds.maxY - Self.offset.y)
            if frame.origin != origin { setFrameOrigin(origin) }
            if !isVisible { orderFrontRegardless() }
        }

        override func close() {
            stopDamage()
            let center = NotificationCenter.default
            center.removeObserver(self, name: NSApplication.didChangeScreenParametersNotification, object: nil)
            center.removeObserver(self, name: NSWindow.didMoveNotification, object: self)
            center.removeObserver(self, name: NSWindow.didChangeScreenNotification, object: self)
            NSObject.cancelPreviousPerformRequests(withTarget: self, selector: #selector(placeOnDisplay), object: nil)
            super.close()
        }
    }
#endif
