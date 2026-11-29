import AppKit
import ColorSync
import Media
import Wire

/// Both the local popup and the paired host change the same ColorSync setting on this Mac.
@MainActor
final class DisplayProfileController: NSObject {
    private typealias Snapshot = DisplayColorProfiles.Snapshot
    private let worker = DispatchQueue(label: "net.dualscreen.display.colorProfiles", qos: .userInitiated)
    private let popup = NSPopUpButton()
    private let feedback = NSTextField(wrappingLabelWithString: "")
    private var catalog: Snapshot?
    private var catalogDisplay: CGDirectDisplayID?
    private var reading = false
    private var refreshAgain = false
    private var applying = false
    var send: ((DisplayProfileControl.State) -> Void)?

    private static func text(_ key: String) -> String { NSLocalizedString(key, comment: "") }

    private var builtInDisplay: CGDirectDisplayID? {
        let displays = NSScreen.screens.compactMap { screen -> CGDirectDisplayID? in
            guard let number = screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber,
                  CGDisplayIsBuiltin(number.uint32Value) != 0 else { return nil }
            return number.uint32Value
        }
        return displays.count == 1 ? displays[0] : nil
    }

    func makeControls() -> NSView {
        let title = Self.text("retina.profile")
        popup.setAccessibilityLabel(title)
        popup.target = self
        popup.action = #selector(selectProfile)
        popup.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        popup.widthAnchor.constraint(lessThanOrEqualToConstant: 290).isActive = true
        feedback.textColor = .secondaryLabelColor
        feedback.font = .systemFont(ofSize: NSFont.smallSystemFontSize)
        let row = NSStackView(views: [NSTextField(labelWithString: title), popup])
        let controls = NSStackView(views: [row, feedback])
        controls.orientation = .vertical
        controls.alignment = .leading
        controls.spacing = 3
        render()
        NotificationCenter.default.addObserver(self, selector: #selector(systemChanged),
            name: NSApplication.didChangeScreenParametersNotification, object: nil)
        NotificationCenter.default.addObserver(self, selector: #selector(systemChanged),
            name: NSWindow.didChangeScreenProfileNotification, object: nil)
        for name in [kColorSyncDisplayDeviceProfilesNotification, kColorSyncProfileRepositoryChangeNotification] {
            DistributedNotificationCenter.default().addObserver(self, selector: #selector(systemChanged),
                name: Notification.Name(name!.takeUnretainedValue() as String), object: nil)
        }
        refresh()
        return controls
    }

    @objc private func systemChanged(_ notification: Notification) {
        // Distributed notifications may arrive in bursts when a single display changes its profile.
        NSObject.cancelPreviousPerformRequests(withTarget: self, selector: #selector(refresh), object: nil)
        perform(#selector(refresh), with: nil, afterDelay: 0.15)
    }

    @objc func refresh() {
        if reading || applying { refreshAgain = true; return }
        guard let display = builtInDisplay else {
            catalog = nil
            catalogDisplay = nil
            let error = Self.text("colorProfile.error.display")
            render(error: error)
            send?(state(error: error))
            return
        }
        reading = true
        worker.async { [weak self] in
            let result = Result { try DisplayColorProfiles.snapshot(display: display) }
            DispatchQueue.main.async {
                guard let self else { return }
                self.reading = false
                if self.builtInDisplay != display {
                    self.refreshAgain = true
                } else if !self.applying {
                    switch result {
                    case .success(let snapshot):
                        self.catalog = snapshot
                        self.catalogDisplay = display
                        self.render()
                        self.send?(self.state())
                    case .failure(let error):
                        self.catalog = nil
                        self.catalogDisplay = nil
                        self.render(error: error.localizedDescription)
                        self.send?(self.state(error: error.localizedDescription))
                    }
                }
                self.finishRefresh()
            }
        }
    }

    private func finishRefresh() {
        if refreshAgain && !reading && !applying {
            refreshAgain = false
            refresh()
        }
    }

    /// Only called for messages from the confirmed control session.
    func receive(_ action: String) {
        if action == DisplayProfileControl.request { refresh(); return }
        guard let selection = DisplayProfileControl.Selection(action: action) else { return }
        apply(selection.profileID ?? DisplayColorProfiles.factoryID,
              expected: selection.displayID, requestID: selection.requestID)
    }

    @objc private func selectProfile() {
        guard let id = popup.selectedItem?.representedObject as? String, let catalog else { return }
        apply(id, expected: catalog.displayID, requestID: nil)
    }

    private func apply(_ id: String, expected: String, requestID: UUID?) {
        let reply = send
        guard !applying else {
            reply?(state(requestID: requestID, error: Self.text("colorProfile.error.busy")))
            return
        }
        guard let catalog, catalog.displayID == expected, let display = builtInDisplay, display == catalogDisplay,
              id == DisplayColorProfiles.factoryID || catalog.profiles.contains(where: { $0.id == id }) else {
            let error = Self.text("colorProfile.error.profile")
            render(error: error)
            reply?(state(requestID: requestID, error: error))
            refresh()
            return
        }
        applying = true
        render()
        worker.async { [weak self] in
            let result = Result { try DisplayColorProfiles.apply(id, display: display, expectedDisplayID: expected) }
            let actual: Snapshot?
            let failure: String?
            switch result {
            case .success(let applied):
                actual = applied
                failure = nil
            case .failure(let error):
                actual = try? DisplayColorProfiles.snapshot(display: display)
                failure = error.localizedDescription
            }
            DispatchQueue.main.async {
                guard let self else { return }
                self.applying = false
                let stillPresent = self.builtInDisplay == display
                self.catalog = stillPresent ? actual : nil
                self.catalogDisplay = self.catalog == nil ? nil : display
                let message = stillPresent ? failure : Self.text("colorProfile.error.display")
                self.render(error: message)
                reply?(self.state(requestID: requestID, error: message))
                self.finishRefresh()
            }
        }
    }

    private func state(requestID: UUID? = nil, error: String? = nil) -> DisplayProfileControl.State {
        let selected = catalog?.selectedID
        let isDefault = selected == DisplayColorProfiles.factoryID
        return DisplayProfileControl.State(displayID: catalog?.displayID ?? "",
            profiles: catalog?.profiles.map { .init(id: $0.id, name: $0.name) } ?? [],
            currentID: isDefault ? nil : selected, isDefault: isDefault, requestID: requestID, error: error)
    }

    private func render(error: String? = nil) {
        popup.removeAllItems()
        func add(_ title: String, id: String?) {
            // addItem(withTitle:) drops identically named items. Distinct ICCs can share a name.
            let item = NSMenuItem(title: title, action: nil, keyEquivalent: "")
            item.representedObject = id
            popup.menu?.addItem(item)
        }
        if let catalog {
            if catalog.selectedID == nil { add(Self.text("retina.profile.select"), id: nil) }
            add(Self.text("retina.profile.default"), id: DisplayColorProfiles.factoryID)
            popup.menu?.addItem(.separator())
            for profile in catalog.profiles { add(profile.name, id: profile.id) }
            popup.select(popup.itemArray.first { ($0.representedObject as? String) == catalog.selectedID && !$0.isSeparatorItem })
        } else {
            add(Self.text("retina.profile.unavailable"), id: nil)
        }
        popup.isEnabled = catalog != nil && !applying
        feedback.stringValue = applying ? Self.text("retina.profile.applying") : (error ?? "")
        feedback.isHidden = feedback.stringValue.isEmpty
    }
}
