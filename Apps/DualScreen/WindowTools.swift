#if os(macOS)
    import AppKit
    import Carbon
    import SwiftUI

    struct WindowRecord: Codable {
        let app: String, title: String
        let index: Int, display: UInt32
        let relative: CGRect
    }
    private struct DesktopWindow {
        let app: NSRunningApplication, element: AXUIElement, title: String, index: Int, rect: CGRect
    }
    @MainActor
    final class WindowTools: ObservableObject {
        private let worker = DispatchQueue(label: "net.dualscreen.windows", qos: .userInitiated)
        private var hotkeys = [EventHotKeyRef]()
        private var handler: EventHandlerRef?
        var status: ((String) -> Void)?
        func installShortcuts() {
            guard handler == nil else { return }
            var kind = EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed))
            let ctx = Unmanaged.passUnretained(self).toOpaque()
            InstallEventHandler(
                GetApplicationEventTarget(),
                { _, event, ctx in
                    guard let event, let ctx else { return OSStatus(eventNotHandledErr) }
                    var id = EventHotKeyID()
                    guard
                        GetEventParameter(
                            event, EventParamName(kEventParamDirectObject), EventParamType(typeEventHotKeyID), nil,
                            MemoryLayout.size(ofValue: id), nil, &id) == noErr
                    else { return OSStatus(eventNotHandledErr) }
                    let owner = Unmanaged<WindowTools>.fromOpaque(ctx).takeUnretainedValue()
                    MainActor.assumeIsolated { owner.perform(Int(id.id)) }
                    return noErr
                }, 1, &kind, ctx, &handler)
            let keys = [kVK_LeftArrow, kVK_RightArrow, kVK_ANSI_U, kVK_ANSI_I, kVK_ANSI_J, kVK_ANSI_K, kVK_Tab]
            for (i, key) in keys.enumerated() {
                var ref: EventHotKeyRef?
                let mods = i == 6 ? optionKey : controlKey | optionKey
                if RegisterEventHotKey(
                    UInt32(key), UInt32(mods), EventHotKeyID(signature: 0x4453_574e, id: UInt32(i)),
                    GetApplicationEventTarget(), 0, &ref) == noErr, let ref
                {
                    hotkeys.append(ref)
                }
            }
        }
        func uninstall() {
            for key in hotkeys { UnregisterEventHotKey(key) }
            hotkeys = []
            if let handler { RemoveEventHandler(handler) }
            handler = nil
        }
        private nonisolated static func windows(_ apps: [NSRunningApplication], focused: Bool = false)
            -> [DesktopWindow]
        {
            guard AXIsProcessTrusted() else { return [] }
            return apps.filter {
                $0.activationPolicy == .regular && $0.processIdentifier != ProcessInfo.processInfo.processIdentifier
            }.flatMap { app in
                let root = AXUIElementCreateApplication(app.processIdentifier)
                AXUIElementSetMessagingTimeout(root, 0.15)
                var raw: CFTypeRef?
                guard AXUIElementCopyAttributeValue(root, kAXWindowsAttribute as CFString, &raw) == .success,
                    let all = raw as? [AXUIElement]
                else { return [DesktopWindow]() }
                var current: CFTypeRef?
                if focused { AXUIElementCopyAttributeValue(root, kAXFocusedWindowAttribute as CFString, &current) }
                let values = focused ? all.filter { w in current.map { CFEqual(w, $0) } ?? false } : all
                return values.enumerated().compactMap { idx, el in
                    AXUIElementSetMessagingTimeout(el, 0.15)
                    var pos: CFTypeRef?
                    var sz: CFTypeRef?
                    var label: CFTypeRef?
                    guard AXUIElementCopyAttributeValue(el, kAXPositionAttribute as CFString, &pos) == .success,
                        AXUIElementCopyAttributeValue(el, kAXSizeAttribute as CFString, &sz) == .success,
                        let pos, let sz, CFGetTypeID(pos) == AXValueGetTypeID(), CFGetTypeID(sz) == AXValueGetTypeID()
                    else { return nil }
                    var origin = CGPoint.zero
                    var size = CGSize.zero
                    guard AXValueGetValue(pos as! AXValue, .cgPoint, &origin),
                        AXValueGetValue(sz as! AXValue, .cgSize, &size)
                    else { return nil }
                    AXUIElementCopyAttributeValue(el, kAXTitleAttribute as CFString, &label)
                    return DesktopWindow(
                        app: app, element: el, title: label as? String ?? "", index: idx,
                        rect: CGRect(origin: origin, size: size))
                }
            }
        }
        private var screens: [(UInt32, CGRect)] {
            let top = CGFloat(CGDisplayPixelsHigh(CGMainDisplayID()))
            let primaryHeight = NSScreen.screens.first?.frame.height ?? top
            return NSScreen.screens.compactMap { screen in
                guard let id = screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber else {
                    return nil
                }
                let rect = screen.visibleFrame
                return (
                    id.uint32Value,
                    CGRect(x: rect.minX, y: primaryHeight - rect.maxY, width: rect.width, height: rect.height)
                )
            }
        }
        private nonisolated static func screen(_ rect: CGRect, in screens: [(UInt32, CGRect)]) -> (UInt32, CGRect)? {
            screens.max { a, b in
                let x = a.1.intersection(rect)
                let y = b.1.intersection(rect)
                return x.width * x.height < y.width * y.height
            }
        }
        private nonisolated static func place(_ window: DesktopWindow, _ rect: CGRect) {
            var point = rect.origin
            var size = rect.size
            if let p = AXValueCreate(.cgPoint, &point), let s = AXValueCreate(.cgSize, &size) {
                AXUIElementSetAttributeValue(window.element, kAXSizeAttribute as CFString, s)
                AXUIElementSetAttributeValue(window.element, kAXPositionAttribute as CFString, p)
                AXUIElementSetAttributeValue(window.element, kAXSizeAttribute as CFString, s)
            }
        }
        private var switchIndex = 0
        func perform(_ action: Int) {
            guard AXIsProcessTrusted() else {
                _ = AXIsProcessTrustedWithOptions(["AXTrustedCheckOptionPrompt": true] as CFDictionary)
                return
            }
            let apps = NSWorkspace.shared.runningApplications
            let geometry = screens
            let next = switchIndex
            if action == 6 { switchIndex = (switchIndex + 1) % 1_000_000 }
            worker.async {
                let candidates = action == 6 ? apps : apps.filter { $0.isActive }
                let list = Self.windows(candidates, focused: action != 6)
                guard let first = list.first else { return }
                if action == 6 {
                    let w = list[next % list.count]
                    DispatchQueue.main.async { w.app.activate(options: []) }
                    AXUIElementPerformAction(w.element, kAXRaiseAction as CFString)
                    return
                }
                guard (0..<6).contains(action), let (_, screen) = Self.screen(first.rect, in: geometry) else { return }
                let right = action == 1 || action == 3 || action == 5
                let bottom = action >= 4
                let h = action >= 2 ? screen.height / 2 : screen.height
                Self.place(
                    first,
                    CGRect(
                        x: screen.minX + (right ? screen.width / 2 : 0), y: screen.minY + (bottom ? h : 0),
                        width: screen.width / 2, height: h))
            }
        }
        func save() {
            let apps = NSWorkspace.shared.runningApplications
            let geometry = screens
            worker.async {
                let records = Self.windows(apps).compactMap { w -> WindowRecord? in
                    guard let (id, s) = Self.screen(w.rect, in: geometry), let bundle = w.app.bundleIdentifier else {
                        return nil
                    }
                    let r = w.rect
                    return WindowRecord(
                        app: bundle, title: w.title, index: w.index, display: id,
                        relative: CGRect(
                            x: (r.minX - s.minX) / s.width, y: (r.minY - s.minY) / s.height, width: r.width / s.width,
                            height: r.height / s.height))
                }
                if !records.isEmpty, let data = try? JSONEncoder().encode(records) {
                    UserDefaults.standard.set(data, forKey: "workspace.v1")
                }
                DispatchQueue.main.async { self.status?(String(records.count)) }
            }
        }
        func restore() {
            let apps = NSWorkspace.shared.runningApplications
            let geometry = screens
            worker.async {
                guard let data = UserDefaults.standard.data(forKey: "workspace.v1"),
                    let records = try? JSONDecoder().decode([WindowRecord].self, from: data)
                else { return }
                var list = Self.windows(apps)
                var count = 0
                for record in records {
                    let matches = list.indices.filter { list[$0].app.bundleIdentifier == record.app }
                    guard
                        let index = matches.first(where: { list[$0].title == record.title })
                            ?? matches.first(where: { list[$0].index == record.index }),
                        let s = geometry.first(where: { $0.0 == record.display })?.1 ?? geometry.first?.1
                    else { continue }
                    let r = record.relative
                    Self.place(
                        list.remove(at: index),
                        CGRect(
                            x: s.minX + s.width * r.minX, y: s.minY + s.height * r.minY, width: s.width * r.width,
                            height: s.height * r.height))
                    count += 1
                }
                let restored = count
                DispatchQueue.main.async { self.status?(String(restored)) }
            }
        }
    }
#endif
