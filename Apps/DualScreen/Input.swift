import Media
import SwiftUI
import Wire

#if os(macOS)
    import AppKit
    import Carbon

    final class InputPoster {
        private var held = Set<CGKeyCode>(), buttons = Set<CGMouseButton.RawValue>()
        private let source = CGEventSource(stateID: .privateState)
        private var last = CGPoint.zero
        private var pendingRelease = false
        private var retry: Timer?

        static var allowed: Bool { AXIsProcessTrusted() && !IsSecureEventInputEnabled() && sessionAllows }
        /// Unlocked and on the console. A round trip to the window server that builds a dictionary: 95 µs with the
        /// main thread blocked (24 µs of it CPU here, the rest the window server's), measured on the M4 Pro.
        private static var sessionAllows: Bool {
            guard let session = CGSessionCopyCurrentDictionary() as? [String: Any] else { return false }
            return session["CGSSessionScreenIsLocked"] as? Bool != true
                && session[kCGSessionOnConsoleKey as String] as? Bool == true
        }
        /// Pointer motion and scrolling arrive by the hundred a second from a fast mouse on the viewer: for those the
        /// session's answer and the display's bounds (11 µs, another round trip) are asked at most this often. A key
        /// or a button always asks afresh, so nothing is typed or clicked on a locked screen.
        private static let askAgain = 0.25
        private var sessionOK = false, sessionAt = -Double.infinity
        private var bounds = CGRect.zero, boundsOf: CGDirectDisplayID = 0, boundsAt = -Double.infinity
        private func allowed(fresh: Bool, now: Double) -> Bool {
            guard AXIsProcessTrusted(), !IsSecureEventInputEnabled() else { return false }
            if fresh || now - sessionAt >= Self.askAgain || now < sessionAt {
                sessionOK = Self.sessionAllows
                sessionAt = now
            }
            return sessionOK
        }
        func post(_ message: Message, display: CGDirectDisplayID, canvas: CGSize?) {
            let motion: Bool
            switch message {
            case .pointerEvents(let action, _, _, _, _, _): motion = action == 0 || action == 3 || action == 4
            case .penEvents(_, _, _, _, _, let action): motion = action != 1 && action != 2
            case .keyboardMouseInput: motion = false
            default:
                // Not input (every message of the link comes through here). It is still the moment to let go of
                // what is held once posting is no longer allowed; with nothing held there is nothing to do and
                // nothing to ask the window server.
                guard pendingRelease || !held.isEmpty || !buttons.isEmpty else { return }
                motion = false
            }
            let now = ProcessInfo.processInfo.systemUptime
            guard allowed(fresh: !motion, now: now) else {
                release()
                return
            }
            if pendingRelease { release() }
            if !motion || display != boundsOf || now - boundsAt >= Self.askAgain || now < boundsAt {
                bounds = CGDisplayBounds(display)
                boundsOf = display
                boundsAt = now
            }
            func point(_ x: Double, _ y: Double) -> CGPoint? {
                PictureGeometry.desktop(normalized: CGPoint(x: x, y: y), desktop: bounds, canvas: canvas ?? bounds.size)
            }
            switch message {
            case .keyboardMouseInput(65535, true, 0, let text) where text.hasPrefix("text:") && text.utf8.count <= 1024:
                let units = Array(text.dropFirst(5).utf16)
                for down in [true, false] {
                    let e = CGEvent(keyboardEventSource: source, virtualKey: 0, keyDown: down)
                    e?.keyboardSetUnicodeString(stringLength: units.count, unicodeString: units)
                    e?.post(tap: .cghidEventTap)
                }
            case .keyboardMouseInput(let code, let down, let modifiers, _) where code < 128:
                let key = CGKeyCode(code)
                if down { held.insert(key) } else { held.remove(key) }
                let event = CGEvent(keyboardEventSource: source, virtualKey: key, keyDown: down)
                event?.flags = CGEventFlags(rawValue: modifiers & 0x00ff_0000)
                event?.post(tap: .cghidEventTap)
            case .pointerEvents(let action, let x, let y, let button, let dx, let dy) where button < 3:
                guard let target = point(x, y) else {
                    if action == 2 { release() }
                    return
                }
                last = target
                guard let btn = CGMouseButton(rawValue: UInt32(button)) else { return }
                if action == 3 || action == 4 {
                    let scroll = CGEvent(
                        scrollWheelEvent2Source: source, units: action == 4 ? .line : .pixel, wheelCount: 2,
                        wheel1: Int32(max(-2048, min(2048, dy))), wheel2: Int32(max(-2048, min(2048, dx))), wheel3: 0)
                    scroll?.location = target
                    scroll?.post(tap: .cghidEventTap)
                    return
                }
                let type: CGEventType
                switch action {
                case 0:
                    type =
                        buttons.contains(btn.rawValue)
                        ? (btn == .right ? .rightMouseDragged : (btn == .center ? .otherMouseDragged : .leftMouseDragged)) : .mouseMoved
                case 1:
                    buttons.insert(btn.rawValue)
                    type = btn == .right ? .rightMouseDown : (btn == .center ? .otherMouseDown : .leftMouseDown)
                case 2:
                    buttons.remove(btn.rawValue)
                    type = btn == .right ? .rightMouseUp : (btn == .center ? .otherMouseUp : .leftMouseUp)
                default: return
                }
                CGEvent(mouseEventSource: source, mouseType: type, mouseCursorPosition: last, mouseButton: btn)?.post(
                    tap: .cghidEventTap)
            case .penEvents(let x, let y, let pressure, let altitude, let azimuth, let action):
                guard let target = point(x, y) else {
                    if action == 2 { release() }
                    return
                }
                last = target
                let type: CGEventType
                switch action {
                case 1:
                    type = .leftMouseDown
                    buttons.insert(0)
                case 2:
                    type = .leftMouseUp
                    buttons.remove(0)
                default: type = buttons.contains(0) ? .leftMouseDragged : .mouseMoved
                }
                let event = CGEvent(
                    mouseEventSource: source, mouseType: type, mouseCursorPosition: last, mouseButton: .left)
                event?.setDoubleValueField(.tabletEventTiltX, value: cos(azimuth) * cos(altitude))
                event?.setDoubleValueField(.tabletEventTiltY, value: sin(azimuth) * cos(altitude))
                event?.setDoubleValueField(.tabletEventPointPressure, value: max(0, min(1, pressure)))
                event?.setDoubleValueField(.mouseEventPressure, value: max(0, min(1, pressure)))
                event?.post(tap: .cghidEventTap)
            default: break
            }
        }
        func release() {
            guard !held.isEmpty || !buttons.isEmpty else { return }
            guard Self.allowed else {
                pendingRelease = true
                if retry == nil {
                    retry = Timer.scheduledTimer(withTimeInterval: 0.2, repeats: true) { [weak self] _ in
                        self?.release()
                    }
                }
                return
            }
            pendingRelease = false
            retry?.invalidate()
            retry = nil
            defer {
                held.removeAll()
                buttons.removeAll()
            }
            for key in held {
                CGEvent(keyboardEventSource: source, virtualKey: key, keyDown: false)?.post(tap: .cghidEventTap)
            }
            for raw in buttons {
                guard let button = CGMouseButton(rawValue: raw) else { continue }
                let type: CGEventType =
                    button == .right ? .rightMouseUp : (button == .center ? .otherMouseUp : .leftMouseUp)
                CGEvent(mouseEventSource: source, mouseType: type, mouseCursorPosition: last, mouseButton: button)?
                    .post(tap: .cghidEventTap)
            }
        }
    }

    private final class InputView: NSView {
        var send: ((Message) -> Void)?
        private var observers = [NSObjectProtocol]()
        private var keyMonitor: Any?
        override func viewWillMove(toWindow next: NSWindow?) {
            super.viewWillMove(toWindow: next)
            for o in observers { NotificationCenter.default.removeObserver(o) }
            observers = []
            if let keyMonitor {
                NSEvent.removeMonitor(keyMonitor)
                self.keyMonitor = nil
            }
            guard let next else {
                send?(.desktopInput(enabled: false))
                return
            }
            for (name, object): (Notification.Name, AnyObject) in [
                (NSWindow.didResignKeyNotification, next), (NSApplication.didResignActiveNotification, NSApp),
            ] {
                observers.append(
                    NotificationCenter.default.addObserver(forName: name, object: object, queue: .main) {
                        [weak self] _ in self?.send?(.desktopInput(enabled: false))
                    })
            }
            keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyUp) { [weak self] event in
                guard let self, self.window?.isKeyWindow == true, self.window?.firstResponder === self,
                    event.modifierFlags.contains(.command)
                else { return event }
                self.key(event, false)
                return nil
            }
        }
        private var tracking: NSTrackingArea?
        override var acceptsFirstResponder: Bool { true }
        override var isFlipped: Bool { true }
        override func updateTrackingAreas() {
            super.updateTrackingAreas()
            if let tracking { removeTrackingArea(tracking) }
            let area = NSTrackingArea(
                rect: .zero, options: [.activeInKeyWindow, .mouseMoved, .inVisibleRect], owner: self, userInfo: nil)
            addTrackingArea(area)
            tracking = area
        }
        private func pointer(_ e: NSEvent, _ action: UInt64) {
            let p = convert(e.locationInWindow, from: nil)
            guard bounds.width > 0, bounds.height > 0 else { return }
            if action == 1 { window?.makeFirstResponder(self) }
            send?(
                .pointerEvents(
                    action: action, x: p.x / bounds.width, y: p.y / bounds.height,
                    button: UInt64(max(0, min(2, e.buttonNumber))), deltaX: e.scrollingDeltaXOrZero,
                    deltaY: e.scrollingDeltaYOrZero))
        }
        override func mouseMoved(with e: NSEvent) { pointer(e, 0) }
        override func mouseDragged(with e: NSEvent) { pointer(e, 0) }
        override func rightMouseDragged(with e: NSEvent) { pointer(e, 0) }
        override func mouseDown(with e: NSEvent) { pointer(e, 1) }
        override func mouseUp(with e: NSEvent) { pointer(e, 2) }
        override func rightMouseDown(with e: NSEvent) { pointer(e, 1) }
        override func rightMouseUp(with e: NSEvent) { pointer(e, 2) }
        override func scrollWheel(with e: NSEvent) { pointer(e, 3) }
        override func keyDown(with e: NSEvent) { key(e, true) }
        override func keyUp(with e: NSEvent) { key(e, false) }
        override func resignFirstResponder() -> Bool {
            send?(.desktopInput(enabled: false))
            return super.resignFirstResponder()
        }
        override func flagsChanged(with e: NSEvent) {
            let masks: [UInt16: NSEvent.ModifierFlags] = [
                56: .shift, 60: .shift, 59: .control, 62: .control, 58: .option, 61: .option, 55: .command,
                54: .command, 57: .capsLock,
            ]
            if let mask = masks[e.keyCode] { key(e, e.modifierFlags.contains(mask)) }
        }
        private func key(_ e: NSEvent, _ down: Bool) {
            send?(
                .keyboardMouseInput(
                    code: UInt64(e.keyCode), pressed: down, modifiers: UInt64(e.modifierFlags.rawValue), layout: "mac"))
        }
    }
    extension NSEvent {
        fileprivate var scrollingDeltaXOrZero: Double { type == .scrollWheel ? scrollingDeltaX : 0 }
        fileprivate var scrollingDeltaYOrZero: Double { type == .scrollWheel ? scrollingDeltaY : 0 }
    }
    struct InputSurface: NSViewRepresentable {
        var send: (Message) -> Void
        func makeNSView(context: Context) -> NSView {
            let v = InputView()
            v.send = send
            return v
        }
        func updateNSView(_ v: NSView, context: Context) { (v as? InputView)?.send = send }
    }
#else
    import UIKit
    private final class TouchInput: UIView, UIKeyInput {
        var hasText: Bool { false }
        override init(frame: CGRect) {
            super.init(frame: frame)
            let hover = UIHoverGestureRecognizer(target: self, action: #selector(pencilHover(_:)))
            hover.allowedTouchTypes = [NSNumber(value: UITouch.TouchType.pencil.rawValue)]
            addGestureRecognizer(hover)
            NotificationCenter.default.addObserver(
                self, selector: #selector(showKeyboard), name: .init("DualScreenKeyboard"), object: nil)
        }
        required init?(coder: NSCoder) { fatalError("init(coder:) is unsupported") }
        @objc private func pencilHover(_ hover: UIHoverGestureRecognizer) {
            guard hover.state == .began || hover.state == .changed, bounds.width > 0, bounds.height > 0 else { return }
            let p = hover.location(in: self)
            send?(
                .penEvents(
                    x: p.x / bounds.width, y: p.y / bounds.height, pressure: 0, altitude: hover.altitudeAngle,
                    azimuth: hover.azimuthAngle(in: self), action: 0))
        }
        @objc private func showKeyboard() { becomeFirstResponder() }
        func insertText(_ text: String) {
            for character in text {
                send?(
                    .keyboardMouseInput(code: 65535, pressed: true, modifiers: 0, layout: "text:" + String(character)))
            }
        }
        func deleteBackward() {
            for down in [true, false] {
                send?(.keyboardMouseInput(code: 51, pressed: down, modifiers: 0, layout: "hid"))
            }
        }
        var send: ((Message) -> Void)?
        override var canBecomeFirstResponder: Bool { true }
        private func post(_ touches: Set<UITouch>, _ action: UInt64) {
            guard let t = touches.first, bounds.width > 0, bounds.height > 0 else { return }
            let p = t.location(in: self)
            let x = p.x / bounds.width
            let y = p.y / bounds.height

            if t.type == .pencil {
                send?(
                    .penEvents(
                        x: x, y: y, pressure: t.force / max(t.maximumPossibleForce, 1), altitude: t.altitudeAngle,
                        azimuth: t.azimuthAngle(in: self), action: action))
            } else {
                send?(.pointerEvents(action: action, x: x, y: y, button: 0, deltaX: 0, deltaY: 0))
            }
        }
        override func touchesBegan(_ t: Set<UITouch>, with e: UIEvent?) { post(t, 1) }
        override func touchesMoved(_ t: Set<UITouch>, with e: UIEvent?) { post(t, 0) }
        override func touchesEnded(_ t: Set<UITouch>, with e: UIEvent?) { post(t, 2) }
        override func touchesCancelled(_ t: Set<UITouch>, with e: UIEvent?) { post(t, 2) }
        private static let keyCodes: [Int: UInt64] = {
            let letters: [UInt64] = [
                0, 11, 8, 2, 14, 3, 5, 4, 34, 38, 40, 37, 46, 45, 31, 35, 12, 15, 1, 17, 32, 9, 13, 7, 16, 6,
            ]
            let digits: [UInt64] = [18, 19, 20, 21, 23, 22, 26, 28, 25, 29]
            var map = Dictionary(uniqueKeysWithValues: letters.enumerated().map { ($0.offset + 4, $0.element) })
            for (i, code) in digits.enumerated() { map[i + 30] = code }
            map.merge([
                40: 36, 41: 53, 42: 51, 43: 48, 44: 49, 45: 27, 46: 24, 47: 33, 48: 30, 49: 42, 51: 41, 52: 39, 53: 50,
                54: 43, 55: 47, 56: 44, 79: 124, 80: 123, 81: 125, 82: 126,
            ]) { old, _ in old }
            return map
        }()
        private func key(_ presses: Set<UIPress>, _ down: Bool) {
            for press in presses {
                guard let key = press.key, let code = Self.keyCodes[key.keyCode.rawValue] else { continue }
                send?(
                    .keyboardMouseInput(
                        code: code, pressed: down, modifiers: UInt64(key.modifierFlags.rawValue), layout: "hid"))
            }
        }
        override func pressesBegan(_ p: Set<UIPress>, with e: UIPressesEvent?) { key(p, true) }
        override func pressesEnded(_ p: Set<UIPress>, with e: UIPressesEvent?) { key(p, false) }
        override func pressesCancelled(_ p: Set<UIPress>, with e: UIPressesEvent?) { key(p, false) }
    }
    struct InputSurface: UIViewRepresentable {
        var send: (Message) -> Void
        func makeUIView(context: Context) -> UIView {
            let v = TouchInput()
            v.send = send
            return v
        }
        func updateUIView(_ v: UIView, context: Context) { (v as? TouchInput)?.send = send }
    }
#endif
