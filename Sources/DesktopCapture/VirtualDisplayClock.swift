#if os(macOS)
    import AppKit
    import QuartzCore

    /// Keeps WindowServer compositing app-driven changes at the virtual display's refresh rate.
    /// Without a compositor animation it can coalesce pairs of distinct 60 Hz scroll updates.
    @MainActor
    final class VirtualDisplayClock: NSWindow {
        private let targetDisplayFrame: () -> NSRect?

        convenience init(displayID: CGDirectDisplayID) {
            let screenKey = NSDeviceDescriptionKey("NSScreenNumber")
            self.init(targetDisplayFrame: {
                NSScreen.screens.first {
                    ($0.deviceDescription[screenKey] as? NSNumber)?.uint32Value == displayID
                }?.frame
            })
        }

        init(targetDisplayFrame: @escaping () -> NSRect?) {
            self.targetDisplayFrame = targetDisplayFrame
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
            clock.add(tick, forKey: "refresh")

            let center = NotificationCenter.default
            let update = #selector(screenLayoutChanged(_:))
            center.addObserver(self, selector: update, name: NSApplication.didChangeScreenParametersNotification, object: nil)
            center.addObserver(self, selector: update, name: NSWindow.didMoveNotification, object: self)
            center.addObserver(self, selector: update, name: NSWindow.didChangeScreenNotification, object: self)
            placeOnDisplay()
        }

        @objc private func screenLayoutChanged(_ notification: Notification) {
            // AppKit may move windows while delivering a display change. Read the settled layout on the next turn.
            NSObject.cancelPreviousPerformRequests(withTarget: self, selector: #selector(placeOnDisplay), object: nil)
            perform(#selector(placeOnDisplay), with: nil, afterDelay: 0, inModes: [.common])
        }

        @objc private func placeOnDisplay() {
            guard let bounds = targetDisplayFrame() else {
                if isVisible { orderOut(nil) }
                return
            }
            let origin = NSPoint(x: bounds.minX + 2, y: bounds.maxY - 12)
            if frame.origin != origin { setFrameOrigin(origin) }
            if !isVisible { orderFrontRegardless() }
        }

        override func close() {
            let center = NotificationCenter.default
            center.removeObserver(self, name: NSApplication.didChangeScreenParametersNotification, object: nil)
            center.removeObserver(self, name: NSWindow.didMoveNotification, object: self)
            center.removeObserver(self, name: NSWindow.didChangeScreenNotification, object: self)
            NSObject.cancelPreviousPerformRequests(withTarget: self, selector: #selector(placeOnDisplay), object: nil)
            super.close()
        }
    }
#endif
