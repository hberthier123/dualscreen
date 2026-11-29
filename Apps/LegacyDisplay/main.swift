import AppKit
import IOKit.pwr_mgt
import Media
import MetalKit
import Network
import Transport
import Wire

private func label(_ key: String) -> String { NSLocalizedString(key, comment: "") }

/// Latest-wins coalescer for high-rate cursor datagrams: keeps at most one main-queue hop in flight so a busy main
/// thread never builds a stale cursor backlog, while still counting every received datagram.
final class CursorCoalescer: @unchecked Sendable {
    private let lock = NSLock()
    private let deliver: @MainActor (CGPoint?, Int) -> Void
    private var latest: CGPoint?
    private var pendingCount = 0
    private var scheduled = false
    private var cancelled = false

    init(deliver: @escaping @MainActor (CGPoint?, Int) -> Void) {
        self.deliver = deliver
    }

    func offer(_ point: CGPoint?) {
        let shouldSchedule: Bool
        lock.lock()
        if cancelled {
            lock.unlock()
            return
        }
        latest = point
        pendingCount += 1
        if scheduled {
            shouldSchedule = false
        } else {
            scheduled = true
            shouldSchedule = true
        }
        lock.unlock()
        if shouldSchedule {
            DispatchQueue.main.async { [weak self] in
                MainActor.assumeIsolated { self?.drain() }
            }
        }
    }

    func cancel() {
        lock.lock()
        cancelled = true
        pendingCount = 0
        latest = nil
        lock.unlock()
    }

    @MainActor private func drain() {
        lock.lock()
        scheduled = false
        guard !cancelled, pendingCount > 0 else {
            lock.unlock()
            return
        }
        let point = latest
        let count = pendingCount
        pendingCount = 0
        lock.unlock()
        deliver(point, count)
    }
}

/// A display-only AppKit entry point for Intel Macs running Catalina and later.
@MainActor final class LegacyDisplay: NSObject, NSApplicationDelegate, NSWindowDelegate {
    let window = NSWindow(
        contentRect: NSRect(x: 0, y: 0, width: 880, height: 560),
        styleMask: [.titled, .closable, .resizable, .miniaturizable], backing: .buffered, defer: false)
    let hosts = NSPopUpButton(), address = NSTextField(), port = NSTextField()
    let status = NSTextField(labelWithString: ""), surface = FrameSurface(), discovery = Discovery()
    let action = NSButton()
    let maximum = NSButton(checkboxWithTitle: label("retina.quality"), target: nil, action: nil)
    let vsync = NSButton(checkboxWithTitle: label("retina.vsync"), target: nil, action: nil)
    private var viewer: RetinaVideoViewer?, panel: RetinaPanel?, pictureScreen: NSScreen?
    private let brightnessWorker = DisplayBrightnessWorker()
    private let colorProfiles = DisplayProfileController()
    private var lastReportedBrightness: Double?
    private var activeDisplayID: CGDirectDisplayID {
        let screen = pictureScreen ?? window.screen ?? NSScreen.main
        return (screen?.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.uint32Value ?? CGMainDisplayID()
    }
    private func reportBrightness(force: Bool = false) {
        guard let peer, let level = DisplayBrightness.current(display: activeDisplayID) else { return }
        if force || lastReportedBrightness.map({ abs($0 - level) >= 0.005 }) ?? true {
            lastReportedBrightness = level
            peer.send(.controlMessage(action: RetinaHostReport.brightnessStateAction(level)))
        }
    }
    private var remotePoint: CGPoint?
    private var remoteShape: (Double, Double, Data)?
    private var cursorCoalescer: CursorCoalescer?
    private var viewerSerial = 0
    private var requested = false, allowsViewerInput = false, retinaSupported = false, announcedStash = false, announcedGPULZ4 = false
    private let transport = NSPopUpButton()
    private var offeredPlain = false, sessionVSync: Bool?
    private var announcedPipeWindow = false
    var nearby = [NearbyComputer](), peer: PeerLink?, token = UUID(), trusted = (try? TrustedDevices.load()) ?? []
    private var audioRetryAfter = Date.distantPast
    var audio: AudioPlayback?, endpoint: NWEndpoint?, wasConnected = false
    /// Whether the current session was opened on the cable (nil: typed address or non-retina mode, never upgraded).
    private var connectedWired: Bool?
    /// Since when trusted computers are visible only without a cable route (nil: a cable route is visible).
    private var noCableSince: Date?
    private var lastUpgrade = Date.distantPast
    private func logRoute(_ text: String) { RetinaPanel.log(ISO8601DateFormatter().string(from: Date()) + " route " + text + "\n") }
    private var awake: NSObjectProtocol?
    private var activityID: IOPMAssertionID = 0, lastActivity = Date.distantPast
    /// Counts as user activity on the iMac: wakes the panel when a picture starts and, repeated while the picture is
    /// on screen, keeps the screen saver and the lock screen (which follow idle time) from starting.
    private func declareActivity() {
        guard awake != nil else { return }
        lastActivity = Date()
        IOPMAssertionDeclareUserActivity("DualScreen picture" as CFString, kIOPMUserActiveLocal, &activityID)
    }
    private func beginDisplayActivity() {
        guard awake == nil else { return }
        if UserDefaults.standard.object(forKey: "keepAwake") as? Bool ?? true {
            awake = ProcessInfo.processInfo.beginActivity(
                options: [.idleDisplaySleepDisabled, .idleSystemSleepDisabled, .userInitiated, .latencyCritical],
                reason: "DualScreen is showing another Mac's screen")
        }
    }
    func applicationDidFinishLaunching(_ notification: Notification) {
        window.title = "DualScreen Display"
        window.delegate = self
        window.collectionBehavior = .fullScreenPrimary
        let video = MTKView()
        surface.attach(video)
        address.placeholderString = label("address")
        port.placeholderString = label("port")
        address.setAccessibilityLabel(label("address"))
        port.setAccessibilityLabel(label("port"))
        hosts.setAccessibilityLabel(label("computer"))
        action.target = self
        action.action = #selector(toggle)
        hosts.target = self
        hosts.action = #selector(selectDiscoveredHost)
        action.title = label("connect")
        action.bezelStyle = .rounded
        maximum.state = RetinaPanel.preferred ? .on : .off
        maximum.toolTip = label("retina.keys")
        maximum.target = self
        maximum.action = #selector(changeQuality)
        vsync.state = (UserDefaults.standard.object(forKey: "present.vsync") as? Bool ?? false) ? .on : .off
        vsync.toolTip = label("retina.vsync.help")
        vsync.target = self
        vsync.action = #selector(changeVSync)
        let controls = NSStackView(views: [hosts, address, port, action])
        controls.orientation = .horizontal
        controls.spacing = 8
        transport.addItems(withTitles: [label("retina.tlsAlways"), label("retina.tlsCable")])
        transport.selectItem(at: RetinaVideoViewer.announcesPlain ? 1 : 0)
        transport.setAccessibilityLabel(label("retina.transport"))
        transport.toolTip = label("retina.nextConnection")
        transport.target = self
        transport.action = #selector(changeTransport)
        let options = NSStackView(views: [maximum, vsync])
        options.orientation = .horizontal
        options.spacing = 16
        let encryption = NSStackView(views: [NSTextField(labelWithString: label("retina.transport")), transport])
        let root = NSStackView(views: [controls, options, encryption, colorProfiles.makeControls(), video, status])
        root.orientation = .vertical
        root.spacing = 10
        root.edgeInsets = NSEdgeInsets(top: 12, left: 12, bottom: 12, right: 12)
        window.contentView = root
        window.minSize = NSSize(width: 540, height: 400)
        NSLayoutConstraint.activate([
            controls.widthAnchor.constraint(equalTo: root.widthAnchor, constant: -24),
            port.widthAnchor.constraint(equalToConstant: 72),
            video.widthAnchor.constraint(equalTo: controls.widthAnchor),
            video.heightAnchor.constraint(greaterThanOrEqualToConstant: 200),
            hosts.widthAnchor.constraint(greaterThanOrEqualToConstant: 120),
        ])
        window.center()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        status.stringValue = label("state.searching")
        discovery.browse(
            results: { [weak self] peers in
                DispatchQueue.main.async {
                    guard let self else { return }
                    let previous = self.hosts.titleOfSelectedItem
                    self.nearby = peers
                    self.hosts.removeAllItems()
                    self.hosts.addItems(withTitles: peers.map(\.name))
                    if let previous { self.hosts.selectItem(withTitle: previous) }
                    self.autoConnect()
                }
            }, failure: { [weak self] error in DispatchQueue.main.async { self?.status.stringValue = error } })
        // `connect.address` + `connect.port` connect straight to a host address at launch (testing only).
        if let host = UserDefaults.standard.string(forKey: "connect.address"),
           let p = UserDefaults.standard.object(forKey: "connect.port") as? Int, p > 0 {
            address.stringValue = host
            port.stringValue = String(p)
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in
                guard let self, self.endpoint == nil else { return }
                self.toggle()
            }
        }
        // Retry discovery-based connection while idle (host restarted, cable replugged, iMac woke).
        Timer.scheduledTimer(withTimeInterval: 3, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self else { return }
                self.autoConnect()
                self.upgradeToCable()
                self.reportBrightness()
                if self.awake != nil, self.panel != nil, Date().timeIntervalSince(self.lastActivity) > 30 { self.declareActivity() }
            }
        }
    }
    /// Connects by itself, without an address: a computer this display already trusts wins, the cable route first;
    /// with no trusted computer around, a single computer on the network is used (its code is shown once).
    /// `defaults write net.dualscreen.legacydisplay autoConnect -bool NO` turns it off.
    private var userStopped = false, lastAuto = Date.distantPast
    private func autoConnect() {
        let defaults = UserDefaults.standard
        guard defaults.object(forKey: "autoConnect") as? Bool ?? true, !userStopped, endpoint == nil,
              Date().timeIntervalSince(lastAuto) > 4, !nearby.isEmpty else { return }
        let trustedHere = nearby.indices.filter { i in nearby[i].identity.map { trusted.contains($0.base64EncodedString()) } ?? false }
        let pool = trustedHere.isEmpty ? (nearby.count == 1 ? [0] : []) : trustedHere
        let cablePick = pool.first(where: { nearby[$0].wiredInterface != nil })
        if cablePick == nil, !pool.isEmpty {
            // Cable first: after a replug, a wake or a reboot the computer shows up over Wi-Fi a few seconds before
            // the Thunderbolt Bridge carries it. Wait for the cable before settling for Wi-Fi
            // (`cable.waitSeconds`, default 10; 0 connects over whatever route is there).
            let wait = defaults.object(forKey: "cable.waitSeconds") as? Double ?? 10
            let since = noCableSince ?? Date()
            if noCableSince == nil {
                noCableSince = since
                logRoute("computer visible without the cable; waiting up to \(Int(wait)) s for it")
            }
            if Date().timeIntervalSince(since) < wait {
                status.stringValue = label("state.searching")
                return
            }
        } else if cablePick != nil {
            noCableSince = nil
        }
        guard let pick = cablePick ?? pool.first else {
            status.stringValue = label("state.searching")
            return
        }
        lastAuto = Date()
        hosts.selectItem(at: pick)
        address.stringValue = ""
        toggle()
    }
    /// A session opened over Wi-Fi (the cable was not up yet) moves to the cable once the Thunderbolt Bridge carries
    /// the same computer. The host keeps its virtual display through the reconnect, so the switch costs a moment of
    /// picture. `cable.upgrade` NO turns it off.
    private func upgradeToCable() {
        guard UserDefaults.standard.object(forKey: "cable.upgrade") as? Bool ?? true, connectedWired == false,
              wasConnected, let target = endpoint, Date().timeIntervalSince(lastUpgrade) > 15,
              let cable = nearby.first(where: { $0.endpoint == target })?.wiredInterface else { return }
        lastUpgrade = Date()
        logRoute("cable available (\(cable.name)); moving the session off Wi-Fi")
        stop()
        endpoint = target
        connect(target)
    }
    @objc func selectDiscoveredHost() { address.stringValue = "" }
    @objc func changeQuality() { UserDefaults.standard.set(maximum.state == .on, forKey: "retina.maximum") }
    @objc private func changeTransport() {
        UserDefaults.standard.set(transport.indexOfSelectedItem == 1, forKey: RetinaVideoViewer.allowPlainKey)
    }
    private func cableRoute() -> RetinaCableRoute? {
        guard let peer else { return nil }
        return RetinaCableRoute.verified(local: peer.directLocalHost, peer: peer.directHost)
    }
    @objc func changeVSync() {
        UserDefaults.standard.set(vsync.state == .on, forKey: "present.vsync")
        sessionVSync = nil
        panel?.surface.setSessionVSync(nil)
        surface.setSessionVSync(nil)
    }
    @objc func toggle() {
        if endpoint != nil {
            // A click on Stop is the user's choice; automatic connection waits for the next Connect.
            if NSApp.currentEvent?.type == .leftMouseUp || NSApp.currentEvent?.type == .keyDown { userStopped = true }
            stop()
            return
        }
        userStopped = false
        if !address.stringValue.isEmpty {
            guard let n = UInt16(port.stringValue), n > 0, let p = NWEndpoint.Port(rawValue: n) else {
                status.stringValue = label("port")
                return
            }
            endpoint = .hostPort(host: NWEndpoint.Host(address.stringValue), port: p)
        } else if nearby.indices.contains(hosts.indexOfSelectedItem) {
            endpoint = nearby[hosts.indexOfSelectedItem].endpoint
        }
        if let endpoint { connect(endpoint) }
    }
    func connect(_ endpoint: NWEndpoint) {
        let id: MachineIdentity
        do { id = try MachineIdentity.loadPreferringFile() } catch {
            stop()
            status.stringValue = label("identity.error")
            return
        }
        let session = UUID()
        let inbox = DisplayReceiver()
        colorProfiles.send = nil
        token = session
        maximum.isEnabled = false
        pictureScreen = window.screen
        requested = maximum.state == .on
        if requested && !RetinaPanel.supportsRGB10Rendering(on: pictureScreen) {
            stop()
            status.stringValue = label("retina.gpu")
            return
        }
        action.title = label("stop")
        status.stringValue = label("state.connecting")
        let entry = nearby.first { $0.endpoint == endpoint }
        let parameters = entry?.parameters(preferWired: requested) ?? .udp
        connectedWired = requested ? entry.map { $0.wiredInterface != nil } : nil
        logRoute("connecting over " + (entry?.wiredInterface.map { "cable (\($0.name))" } ?? (entry == nil ? "typed address" : "Wi-Fi / other")))
        cursorCoalescer?.cancel()
        let coalescer = CursorCoalescer { [weak self] point, count in
            guard let self, self.token == session else { return }
            self.panel?.cursorUpdates += count
            self.remotePoint = point
            (self.panel?.surface ?? self.surface).point(point)
        }
        cursorCoalescer = coalescer
        peer = PeerLink(connection: NWConnection(to: endpoint, using: parameters), role: .display, identity: id) {
            [weak self] event in
            if case .message(let envelope) = event {
                if case .cursorPosition(let x, let y, let visible) = envelope.message {
                    coalescer.offer(visible ? CGPoint(x: x, y: y) : nil)
                    return
                }
                if case .compressedPicture = envelope.message {
                    inbox.offer(
                        envelope.message,
                        present: { [weak self] pixel, _ in
                            DispatchQueue.main.async { if self?.token == session { self?.surface.show(pixel) } }
                        },
                        repair: { [weak self] in
                            DispatchQueue.main.async {
                                if self?.token == session { self?.peer?.send(.controlMessage(action: "keyframe")) }
                            }
                        })
                    return
                }
            }
            DispatchQueue.main.async {
                guard let self, self.token == session else { return }
                switch event {
                case .compare(let code, let key):
                    self.linkSession = session
                    if self.trusted.contains(key.base64EncodedString()) {
                        self.peer?.confirm()
                        return
                    }
                    let alert = NSAlert()
                    alert.messageText = label("compare.codes")
                    alert.informativeText = code
                    alert.addButton(withTitle: label("match"))
                    alert.addButton(withTitle: label("decline"))
                    alert.beginSheetModal(for: self.window) { response in
                        guard self.token == session else { return }
                        if response == .alertFirstButtonReturn { self.peer?.confirm() } else { self.stop() }
                    }
                case .connected(let key):
                    self.linkSession = session
                    self.beginDisplayActivity()
                    self.wasConnected = true
                    self.trusted.insert(key.base64EncodedString())
                    do { try TrustedDevices.save(self.trusted) }
                    catch { self.logRoute("Could not save paired device: " + error.localizedDescription) }
                    self.status.stringValue = label("state.connected")
                    self.colorProfiles.send = { [weak self] state in
                        guard let self, self.token == session else { return }
                        let action = state.action ?? DisplayProfileControl.State(displayID: "", profiles: [],
                            currentID: nil, isDefault: false, requestID: state.requestID,
                            error: label("colorProfile.error.read")).action
                        if let action { self.peer?.send(.controlMessage(action: action)) }
                    }
                    self.colorProfiles.refresh()
                    self.peer?.send(.controlMessage(action: "cursor.datagram.v1"))
                    self.reportBrightness(force: true)
                    if self.requested {
                        self.status.stringValue = label("retina.wait")
                        self.peer?.send(.controlMessage(action: RetinaTicket.motionCopies))
                        self.announcedStash = RetinaVideoViewer.announcesStripCache
                        if self.announcedStash { self.peer?.send(.controlMessage(action: RetinaTicket.stripCache)) }
                        self.announcedGPULZ4 = RetinaVideoViewer.announcesGPULZ4
                        if self.announcedGPULZ4 { self.peer?.send(.controlMessage(action: RetinaTicket.gpuLZ4)) }
                        // Both depths are shown (the host's `retina.bitDepth` picks one and can switch it live).
                        self.peer?.send(.controlMessage(action: RetinaTicket.depth8))
                        // Plain TCP only on the cable: there AES-GCM is the receive bottleneck (9.6 vs 14 Gbit/s);
                        // over Wi-Fi the link is far slower than the cipher, so the picture stays encrypted for free.
                        self.announcedPipeWindow = false
                        self.offeredPlain = RetinaVideoViewer.announcesPlain && self.cableRoute() != nil
                        if self.offeredPlain {
                            self.peer?.send(.controlMessage(action: RetinaTicket.plain))
                            // The sliding send window exists on the plain-TCP stream only; the host's ticket says
                            // whether it runs it (".w").
                            self.announcedPipeWindow = RetinaVideoViewer.announcesPipeWindow
                            if self.announcedPipeWindow { self.peer?.send(.controlMessage(action: RetinaTicket.pipeWindow)) }
                        }
                        if RetinaVideoViewer.announcesMotionV2 { self.peer?.send(.controlMessage(action: RetinaTicket.motionV2)) }
                        if RetinaVideoViewer.announcesPhoto { self.peer?.send(.controlMessage(action: RetinaTicket.photo)) }
                        if RetinaVideoViewer.announcesPhotoRank { self.peer?.send(.controlMessage(action: RetinaTicket.photoRank)) }
                        if RetinaVideoViewer.announcesChroma {
                            self.peer?.send(.controlMessage(action: RetinaTicket.chroma))
                            self.peer?.send(.controlMessage(action: RetinaTicket.chroma420Prediction))
                            if RetinaVideoViewer.announcesChromaTiles {
                                self.peer?.send(.controlMessage(action: RetinaTicket.chromaTiles))
                            }
                        }
                        // The host's half of each frame's delay, for the statistics overlay (I, or `hud` 0-2).
                        self.peer?.send(.controlMessage(action: RetinaHostReport.capability))
                        self.peer?.send(.controlMessage(action: RetinaTicket.request))
                        DispatchQueue.main.asyncAfter(deadline: .now() + 3) { [weak self] in
                            guard let self, self.token == session, !self.retinaSupported, self.viewer == nil else { return }
                            self.stop()
                            self.status.stringValue = label("retina.unsupported")
                        }
                        DispatchQueue.main.asyncAfter(deadline: .now() + 15) { [weak self] in
                            guard let self, self.token == session, self.panel == nil else { return }
                            self.stop()
                            self.status.stringValue = label("retina.timeout")
                        }
                        return
                    }
                    self.peer?.send(.decoderOffer(h264: true, hevc: VideoCodec.hevc.hardwareDecoder, bc7: false))
                case .message(let frame):
                    if case .controlMessage(let action) = frame.message, self.colorProfiles.send != nil {
                        self.colorProfiles.receive(action)
                    }
                    if case .controlMessage("retina.support.v2") = frame.message { self.retinaSupported = true }
                    if case .controlMessage("retina.mouse.allowed") = frame.message {
                        self.allowsViewerInput = true
                        self.panel?.inputSender = { [weak peer = self.peer] in peer?.send($0) }
                    }
                    if case .cursorShape(let x, let y, let png) = frame.message, png.count <= 128 * 1024 {
                        self.remoteShape = (x, y, png)
                        (self.panel?.surface ?? self.surface).shape(png, hotX: x, hotY: y)
                    }
                    if case .brightnessRequest(let level) = frame.message {
                        let displayID = self.activeDisplayID
                        self.brightnessWorker.set(level, display: displayID) { [weak self] actual in
                            DispatchQueue.main.async {
                                guard let self, self.token == session else { return }
                                self.lastReportedBrightness = actual
                                self.peer?.send(.controlMessage(action: RetinaHostReport.brightnessStateAction(actual)))
                            }
                        }
                    }
                    if case .controlMessage(let action) = frame.message, self.requested {
                        if let report = RetinaHostReport(action: action) {
                            self.panel?.host(report)
                        } else if let mode = RetinaHostReport.hudMode(action: action) {
                            RetinaPanel.hudMode = mode
                            self.panel?.showHUD()
                        } else if let enabled = RetinaHostReport.vsyncEnabled(action: action) {
                            self.sessionVSync = enabled
                            self.vsync.state = enabled ? .on : .off
                            self.panel?.surface.setSessionVSync(enabled)
                            self.surface.setSessionVSync(enabled)
                        }
                    }
                    if case .controlMessage(let action) = frame.message, self.requested,
                       let ticket = RetinaTicket(action: action), let host = self.peer?.directHost {
                        let route = ticket.plain && self.offeredPlain ? self.cableRoute() : nil
                        guard !ticket.plain || route != nil else {
                            self.stop()
                            self.status.stringValue = label("retina.tlsRequired")
                            return
                        }
                        // A second ticket is the host switching depth live: drop the old channel (stopped first, so
                        // its socket closing is not a failure) and keep the panel and its last picture up.
                        if let old = self.viewer {
                            old.stop()
                            self.viewer = nil
                            self.panel?.channelChanged()
                        }
                        // Frames and failures still queued from a replaced channel are ignored.
                        self.viewerSerial &+= 1
                        let serial = self.viewerSerial
                        self.status.stringValue = "5120 × 2880 · " + (ticket.depth8 ? "RGB8" : "RGB10") + " · Display P3 · " + (ticket.plain ? label("retina.unencrypted") : "TLS")
                        RetinaPanel.log(ISO8601DateFormatter().string(from: Date()) + " retina channel "
                            + (ticket.depth8 ? "RGB8" : "RGB10") + " port \(ticket.port)"
                            + (self.announcedPipeWindow && ticket.pipeWindow ? " window" : "") + "\n")
                        // One Metal device + queue for the GPU decoder and the panel that draws its frames.
                        let metal = self.panel?.surface.metal ?? RetinaPanel.metal(for: self.pictureScreen)
                        let openPanel: () -> Void = { [weak self] in
                            guard let self, self.panel == nil else { return }
                            self.declareActivity()
                            let peer = self.peer
                            self.panel = RetinaPanel(screen: self.pictureScreen, metal: metal, send: self.allowsViewerInput ? { peer?.send($0) } : nil) { [weak self] in self?.userStopped = true; self?.stop() }
                            self.panel?.surface.setSessionVSync(self.sessionVSync)
                            if let (x, y, png) = self.remoteShape { self.panel?.surface.shape(png, hotX: x, hotY: y) }
                        }
                        self.viewer = RetinaVideoViewer(host: host, localHost: self.peer?.directLocalHost, ticket: ticket, plainRoute: route, gpu: metal, stripCache: self.announcedStash, gpuLZ4: self.announcedGPULZ4, pipeWindow: self.announcedPipeWindow, ackPhase: {
                            RetinaVBlankClock.shared.noteActivity()
                            return RetinaVBlankClock.shared.vblankMarginMicroseconds()
                        }, presentGPU: { [weak self] frame, bytes, route in
                            guard let self, self.token == session, self.viewerSerial == serial else { return }
                            openPanel()
                            self.panel?.show(frame, bytes: bytes, route: route)
                            self.panel?.surface.point(self.remotePoint)
                        }, present: { [weak self] pixel, bytes, route in
                            guard let self, self.token == session, self.viewerSerial == serial else { return }
                            openPanel()
                            self.panel?.show(pixel, bytes: bytes, route: route)
                            self.panel?.surface.point(self.remotePoint)
                        }, failure: { [weak self] e in DispatchQueue.main.async {
                            guard let self, self.token == session, self.viewerSerial == serial else { return }
                            if self.panel != nil { self.peer?.stop() }
                            else { self.stop(); self.status.stringValue = e.localizedDescription }
                        } })
                    }
                    if case .soundWireImage(48000, 2, let pcm) = frame.message {
                        if self.audio == nil && Date() >= self.audioRetryAfter {
                            do { self.audio = try AudioPlayback() }
                            catch {
                                self.audioRetryAfter = Date().addingTimeInterval(5)
                                self.status.stringValue = error.localizedDescription
                            }
                        }
                        self.audio?.play(pcm)
                    }
                    if case .healthBeat(0, let time) = frame.message {
                        self.peer?.send(.healthBeat(echo: time, sent: DispatchTime.now().uptimeNanoseconds / 1000))
                    }
                case .ended(let error):
                    self.colorProfiles.send = nil
                    self.token = UUID()
                    let retry = self.token
                    self.cursorCoalescer?.cancel()
                    self.cursorCoalescer = nil
                    self.closePicture()
                    self.lastReportedBrightness = nil
                    self.peer = nil
                    self.audio = nil
                    self.surface.clear()
                    if self.wasConnected, self.connectedWired == true,
                       self.nearby.first(where: { $0.endpoint == endpoint })?.wiredInterface == nil {
                        // The cable session dropped and the cable route is gone (unplugged, the other Mac asleep or
                        // restarting): rediscover with the cable wait instead of reconnecting over Wi-Fi at once.
                        self.logRoute("cable session ended and the cable route is gone; rediscovering")
                        self.stop()
                        self.lastAuto = .distantPast
                        self.autoConnect()
                    } else if self.wasConnected {
                        self.status.stringValue = label("state.connecting")
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.4) {
                            if self.token == retry { self.connect(endpoint) }
                        }
                    } else {
                        self.stop()
                        self.status.stringValue = error
                    }
                }
            }
        }
        peer?.start()
        // A link that never comes up (host restarted, Bonjour endpoint gone stale) waits forever in .waiting:
        // drop it so discovery picks the computer again.
        DispatchQueue.main.asyncAfter(deadline: .now() + 8) { [weak self] in
            guard let self, self.token == session, self.peer != nil, self.linkSession != session else { return }
            self.stop()
            self.lastAuto = .distantPast
            self.autoConnect()
        }
    }
    private var linkSession: UUID?
    private func closePicture() {
        if let awake { ProcessInfo.processInfo.endActivity(awake); self.awake = nil }
        if activityID != 0 { IOPMAssertionRelease(activityID); activityID = 0 }
        offeredPlain = false
        sessionVSync = nil
        vsync.state = UserDefaults.standard.bool(forKey: "present.vsync") ? .on : .off
        surface.setSessionVSync(nil)
        panel?.close()
        panel = nil
        viewer?.stop()
        viewer = nil
        remotePoint = nil
        remoteShape = nil
        allowsViewerInput = false
        retinaSupported = false
        surface.clear()
    }
    func stop() {
        colorProfiles.send = nil
        token = UUID()
        cursorCoalescer?.cancel()
        cursorCoalescer = nil
        closePicture()
        lastReportedBrightness = nil
        maximum.isEnabled = true
        endpoint = nil
        wasConnected = false
        peer?.stop()
        peer = nil
        audio = nil
        surface.clear()
        action.title = label("connect")
        status.stringValue = label("state.searching")
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationWillTerminate(_ notification: Notification) {
        stop()
        discovery.stop()
    }
}
@main struct LegacyEntry {
    @MainActor static func main() {
        let app = NSApplication.shared
        let controller = LegacyDisplay()
        app.setActivationPolicy(.regular)
        app.delegate = controller
        withExtendedLifetime(controller) { app.run() }
    }
}
