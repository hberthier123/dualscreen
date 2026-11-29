@preconcurrency import AVFoundation
import Combine
@preconcurrency import CoreVideo
import Foundation
@preconcurrency import Media
import Network
@preconcurrency import Transport
import Wire

#if os(macOS)
    import AppKit
    import DesktopCapture
    import IOKit.pwr_mgt
#else
    import UIKit
#endif

@MainActor
final class SessionModel: ObservableObject {
    enum Phase { case idle, searching, listening, connecting, comparing, connected, failed }
    @Published var phase: Phase = .idle
    @Published var hosting = false
    @Published var nearby = [NearbyComputer]()
    @Published var code = ""
    @Published var error = ""
    @Published var port: UInt16 = 0
    @Published var name = ""
    @Published var measurements = SessionMeasurements()
    /// Most recent 1 s snapshot, kept out of `@Published` until a statistics view is visible.
    private var latestMeasurements = SessionMeasurements()
    private var measurementObservers = 0
    private var meter = MeasurementWindow()
    private var measuredPeer = Data()
    private var clock: Timer?
    private var peerAcceptsBlockRuns = false
    private var shouldReconnect = false
    @Published var frames = 0
    /// Exact presented frame counter; `frames` mirrors it at most once per second while a window is visible.
    private(set) var frameCount = 0
    /// Total payload bytes seen on the control/video link (not shown directly in SwiftUI).
    var bytes = 0
    @Published var format = ""
    #if os(macOS)
        /// Latest normalized cursor position for imperative display surfaces (not read by macOS SwiftUI views).
        var cursor: CGPoint?
    #else
        @Published var cursor: CGPoint?
    #endif
    @Published var activePeer = Data()
    @Published var trusted = (try? TrustedDevices.load()) ?? []
    private var releaseSlot: (() -> Void)?
    let sharing = Sharing()
    let surface = FrameSurface()
    let discovery = Discovery()
    private var cameraSender: CameraSender?
    private var cameraInbox = DisplayReceiver()
    let cameraSurface = FrameSurface()
    @Published var cameraAvailable = false
    #if os(macOS)
        let cameraInstaller = CameraInstaller()
        private var cameraOutput = CameraOutput()
        /// Remote display hardware backlight state reported by the connected viewer (e.g. 5K iMac).
        @Published var peerSupportsBrightness = false
        @Published var peerBrightness: Double = 1.0
        private var lastBrightnessSend = 0.0
        private var pendingBrightness: DispatchWorkItem?
        private let brightnessWorker = DisplayBrightnessWorker()
        @Published private(set) var peerProfiles: DisplayProfileControl.State?
        @Published private(set) var pendingProfile: DisplayProfileControl.Selection?
        @Published private(set) var profileError: String?
    #endif
    private var speaker: AudioPlayback?
    private var microphone: MicrophoneSource?
    private var audioFailed = false
    var link: PeerLink?
    private var identity: MachineIdentity?
    private var generation = UUID()
    private(set) var peerGeneration = UUID()
    private var relayRetries = 0
    private var remoteAddress: RelayAddress?
    let mapping = PortMapping()
    @Published var mappedAddress = ""
    @Published var remoteInvite = ""
    private var lastEndpoint: NWEndpoint?
    private var receiver = DisplayReceiver()
    private var recoveryTask: Task<Void, Never>?
    #if os(macOS)
        private var powerEvents = [NSObjectProtocol]()
        private var lastPowerChange = 0.0
        private func observeDisplayPower() {
            let center = NSWorkspace.shared.notificationCenter
            for event in powerEvents { center.removeObserver(event) }
            powerEvents = []
            guard !hosting else { return }
            for (notice, awake) in [
                (NSWorkspace.screensDidSleepNotification, false), (NSWorkspace.screensDidWakeNotification, true),
            ] {
                powerEvents.append(
                    center.addObserver(forName: notice, object: nil, queue: .main) { [weak self] _ in
                        MainActor.assumeIsolated {
                            guard let self, self.isConnected, UserDefaults.standard.bool(forKey: "syncDisplayPower")
                            else { return }
                            self.link?.send(.powerRequest(awake: awake))
                        }
                    })
            }
        }
        private func followDisplayPower(_ awake: Bool) {
            guard hosting, UserDefaults.standard.bool(forKey: "syncDisplayPower") else { return }
            let now = ProcessInfo.processInfo.systemUptime
            guard now - lastPowerChange > 0.5 else { return }
            lastPowerChange = now
            if awake {
                var assertion = IOPMAssertionID(0)
                IOPMAssertionDeclareUserActivity(
                    "DualScreen display woke" as CFString, kIOPMUserActiveRemote, &assertion)
            } else {
                let p = Process()
                p.executableURL = URL(fileURLWithPath: "/usr/bin/pmset")
                p.arguments = ["displaysleepnow"]
                try? p.run()
            }
        }
        private var floating: FloatingDisplay?
        func showFloating() {
            guard isConnected, !hosting, floating == nil else { return }
            let panel = FloatingDisplay()
            floating = panel
            panel.surface.onPresented = surface.onPresented
            panel.onClose = { [weak self] in
                guard let self else { return }
                self.floating = nil
                if let (x,y,png) = self.receivedShape { self.surface.shape(png, hotX: x, hotY: y) }
                self.surface.point(self.cursor)
                self.link?.send(.controlMessage(action: "pip.off"))
            }
            panel.show(from: NSApp.keyWindow)
            if let (x,y,png) = receivedShape { panel.surface.shape(png, hotX: x, hotY: y) }
            panel.surface.point(cursor)
            link?.send(.controlMessage(action: "pip.on"))
        }
        let studio = Studio()
        let poster = InputPoster()
        private var cursorTimer: Timer?
        private var fastCursor = false, peerAcceptsMotion = false, peerAcceptsStash = false, peerAcceptsGPULZ4 = false
        /// The viewer shows 8-bit BGRA sessions (`RetinaTicket.depth8`); the depth itself is `retina.bitDepth` (10 or 8).
        private var peerAcceptsDepth8 = false
        /// Both endpoints opted in during setup. Each clear-video ticket still requires a verified cable route.
        private var peerAcceptsPlain = false
        private var offeredPlain = false
        private func cableRoute(_ peer: PeerLink?) -> RetinaCableRoute? {
            guard let peer else { return nil }
            return RetinaCableRoute.verified(local: peer.directLocalHost, peer: peer.directHost)
        }
        var native5KActive: Bool { retinaHost != nil || wantsRetina }
        @Published private(set) var videoTransport = ""
        private func transportLabel(_ plain: Bool) -> String {
            plain ? NSLocalizedString("retina.unencrypted", comment: "") : "TLS"
        }
        /// The viewer announced `RetinaTicket.photo`; the host uses it unless `retina.photoFilter` is set to NO.
        private var peerAcceptsPhoto = false
        static var wantsPhoto: Bool { UserDefaults.standard.object(forKey: "retina.photoFilter") as? Bool ?? true }
        /// The viewer announced `RetinaTicket.photoRank`; the host follows unless `retina.photoRank` is set to NO.
        private var peerWantsPhotoRank = false
        /// The viewer announced `RetinaTicket.chroma`; the host can send Tag 9 YCoCg 4:2:2 / 4:2:0 strips.
        private var peerAcceptsChroma = false
        private var peerAccepts420Prediction = false
        private var peerAcceptsChromaTiles = false
        /// The viewer announced `RetinaTicket.motionV2`; the host uses it only with `retina.motionV2 -bool YES`:
        /// measured live it raised host CPU (typing 14 -> 29%, window scroll 50 -> 81% of a core).
        private var peerAcceptsMotionV2 = false
        static var wantsMotionV2: Bool { UserDefaults.standard.object(forKey: "retina.motionV2") as? Bool ?? false }
        /// The viewer announced `RetinaTicket.pipeWindow`; the host uses it on plain TCP unless `retina.pipeWindow`
        /// is set to NO. Both switches are read when a channel is created (session start, depth switch).
        private var peerAcceptsPipeWindow = false
        static var wantsPipeWindow: Bool { UserDefaults.standard.object(forKey: "retina.pipeWindow") as? Bool ?? true }
        static var wantsQualityMode: RetinaQualityMode { RetinaQualityMode.current }
        private func retinaFormatLabel(depth8: Bool, mode: RetinaQualityMode) -> String {
            "5K · " + (depth8 ? "RGB8" : "RGB10") + " P3 · " + mode.shortLabel
        }
        /// The display announced `RetinaHostReport.capability`: it gets this Mac's timings once a second for its
        /// statistics overlay, and follows `retina.hud` (0 off, 1 frame rate and delay, 2 with the stages).
        private var peerAcceptsStats = false
        func applyHUD() {
            guard hosting, peerAcceptsStats else { return }
            link?.send(.controlMessage(action: RetinaHostReport.hudAction(UserDefaults.standard.integer(forKey: "retina.hud"))))
        }
        func applyVSync(_ enabled: Bool? = nil) {
            let wanted = enabled ?? UserDefaults.standard.bool(forKey: "retina.vsync")
            if hosting {
                guard peerAcceptsStats else { return }
                link?.send(.controlMessage(action: RetinaHostReport.vsyncAction(wanted)))
            } else {
                UserDefaults.standard.set(wanted, forKey: "present.vsync")
                retinaPanel?.surface.applyPresentMode()
                surface.applyPresentMode()
            }
        }
        /// Sends a hardware brightness change to the connected display, coalescing rapid slider drags to ~30 Hz.
        func setRemoteBrightness(_ level: Double, immediate: Bool = false) {
            let clamped = DisplayBrightness.clamp(level)
            peerBrightness = clamped
            guard hosting, peerSupportsBrightness else { return }
            pendingBrightness?.cancel()
            pendingBrightness = nil
            let now = ProcessInfo.processInfo.systemUptime
            let interval = 1.0 / 30.0
            if immediate || now - lastBrightnessSend >= interval {
                lastBrightnessSend = now
                link?.send(.brightnessRequest(level: clamped))
            } else {
                let delay = interval - (now - lastBrightnessSend)
                let work = DispatchWorkItem { [weak self] in
                    guard let self, self.hosting, self.peerSupportsBrightness else { return }
                    self.pendingBrightness = nil
                    self.lastBrightnessSend = ProcessInfo.processInfo.systemUptime
                    self.link?.send(.brightnessRequest(level: self.peerBrightness))
                }
                pendingBrightness = work
                DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: work)
            }
        }
        func stepRemoteBrightness(by delta: Double) {
            let target: Double
            if delta > 0, peerBrightness < 0.095 {
                target = 0.10
            } else if delta < 0, peerBrightness <= 0.105 {
                target = DisplayBrightness.minimumInteractive
            } else {
                target = min(1.0, max(DisplayBrightness.minimumInteractive, ((peerBrightness + delta) * 10).rounded() / 10))
            }
            setRemoteBrightness(target, immediate: true)
        }
        func requestRemoteProfiles() {
            guard hosting, isConnected, pendingProfile == nil else { return }
            link?.send(.controlMessage(action: DisplayProfileControl.request))
        }

        func setRemoteProfile(_ profileID: String?, displayID: String) {
            guard hosting, isConnected, let link, pendingProfile == nil,
                  let state = peerProfiles, state.displayID == displayID, !displayID.isEmpty,
                  profileID == nil || state.profiles.contains(where: { $0.id == profileID }) else { return }
            let selection = DisplayProfileControl.Selection(displayID: state.displayID, profileID: profileID, requestID: UUID())
            guard let action = selection.action else { return }
            profileError = nil
            pendingProfile = selection
            link.send(.controlMessage(action: action))
            DispatchQueue.main.asyncAfter(deadline: .now() + 8) { [weak self] in
                guard let self, self.pendingProfile?.requestID == selection.requestID else { return }
                self.pendingProfile = nil
                self.profileError = NSLocalizedString("retina.profile.timeout", comment: "")
                self.requestRemoteProfiles()
            }
        }

        private func receiveRemoteProfiles(_ state: DisplayProfileControl.State) {
            if let reply = state.requestID {
                guard let pending = pendingProfile, pending.requestID == reply else { return }
                pendingProfile = nil
                let applied = pending.profileID.map { state.currentID == $0 } ?? state.isDefault
                profileError = state.error ?? (applied && state.displayID == pending.displayID
                    ? nil : NSLocalizedString("retina.profile.timeout", comment: ""))
            } else if peerProfiles?.displayID != state.displayID {
                pendingProfile = nil
                profileError = state.error
            } else if state.error != nil || peerProfiles?.error != nil {
                profileError = state.error
            }
            if peerProfiles != state { peerProfiles = state }
        }
        private var localDisplayID: CGDirectDisplayID {
            let screen = retinaScreen ?? RetinaPanel.target ?? NSScreen.main
            return (screen?.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.uint32Value ?? CGMainDisplayID()
        }
        private func sendLocalBrightness() {
            guard !hosting, let level = DisplayBrightness.current(display: localDisplayID) else { return }
            link?.send(.controlMessage(action: RetinaHostReport.brightnessStateAction(level)))
        }
        static var wantsPhotoRank: Bool { UserDefaults.standard.object(forKey: "retina.photoRank") as? Bool ?? true }
        private var depthSwitch: Task<Void, Never>?
        /// Capture → channel hand-off that survives a live depth switch (the capture closure outlives the channel).
        private let retinaRoute = RetinaRoute()
        static var wantsDepth8: Bool { UserDefaults.standard.integer(forKey: "retina.bitDepth") == 8 }
        private var retiringHost: RetinaVideoHost?
        private var retinaHost: RetinaVideoHost?, retinaViewer: RetinaVideoViewer?, retinaPanel: RetinaPanel?
        private var wantsRetina = false, allowsViewerInput = false, retinaSupported = false
        private var receivedShape: (Double, Double, Data)?
        private var retinaScreen: NSScreen?
        private var savedShape: Data?
        private var lastHot = CGPoint.zero
        /// Pointer position read on the link's own timer + 60 Hz shape watch (fast cursor viewers). `cursor.tap` YES
        /// brings back the event tap (a datagram for every mouse event), `cursor.timer` YES the old 120 Hz timer.
        private var pointerSampler: PointerSampler?
        private var cursorTracker: EventCursorTracker?
        private var shapeWatcher: CursorShapeWatcher?

        private func requestRetina(_ link: PeerLink) {
            wantsRetina = true
            retinaScreen = RetinaPanel.target
            guard RetinaPanel.supportsRGB10Rendering(on: retinaScreen) else {
                fail(NSLocalizedString("retina.gpu", comment: ""))
                return
            }
            let generation = peerGeneration
            let gpu = RetinaPanel.metal(for: retinaScreen) != nil
            viewerStash = gpu && RetinaVideoViewer.announcesStripCache
            viewerChunks = gpu && RetinaVideoViewer.announcesGPULZ4
            if viewerStash { link.send(.controlMessage(action: RetinaTicket.stripCache)) }
            if viewerChunks { link.send(.controlMessage(action: RetinaTicket.gpuLZ4)) }
            offeredPlain = RetinaVideoViewer.announcesPlain && cableRoute(link) != nil
            viewerWindow = offeredPlain && gpu && RetinaVideoViewer.announcesPipeWindow
            if offeredPlain { link.send(.controlMessage(action: RetinaTicket.plain)) }
            if viewerWindow { link.send(.controlMessage(action: RetinaTicket.pipeWindow)) }
            link.send(.controlMessage(action: RetinaTicket.depth8))
            link.send(.controlMessage(action: RetinaTicket.motionCopies))
            if RetinaVideoViewer.announcesMotionV2 { link.send(.controlMessage(action: RetinaTicket.motionV2)) }
            if RetinaVideoViewer.announcesPhoto { link.send(.controlMessage(action: RetinaTicket.photo)) }
            if RetinaVideoViewer.announcesPhotoRank { link.send(.controlMessage(action: RetinaTicket.photoRank)) }
            if RetinaVideoViewer.announcesChroma {
                link.send(.controlMessage(action: RetinaTicket.chroma))
                link.send(.controlMessage(action: RetinaTicket.chroma420Prediction))
                if RetinaVideoViewer.announcesChromaTiles {
                    link.send(.controlMessage(action: RetinaTicket.chromaTiles))
                }
            }
            link.send(.controlMessage(action: RetinaHostReport.capability))
            link.send(.controlMessage(action: RetinaTicket.request))
            DispatchQueue.main.asyncAfter(deadline: .now() + 3) { [weak self] in
                guard let self, self.peerGeneration == generation, !self.retinaSupported, self.retinaViewer == nil else { return }
                self.fail(NSLocalizedString("retina.unsupported", comment: ""))
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + 15) { [weak self] in
                guard let self, self.peerGeneration == generation, self.wantsRetina, self.retinaPanel == nil else { return }
                self.fail(NSLocalizedString("retina.timeout", comment: ""))
            }
        }
        private var sessionVSync: Bool?
        private var viewerStash = false, viewerChunks = false, viewerWindow = false
        private var viewerSerial = 0
        private func receiveRetina(_ ticket: RetinaTicket) {
            guard wantsRetina, let host = link?.directHost else { return }
            let route = ticket.plain && offeredPlain ? cableRoute(link) : nil
            guard !ticket.plain || route != nil else { fail(NSLocalizedString("retina.tlsRequired", comment: "")); return }
            retinaViewer?.stop()
            retinaPanel?.channelChanged()
            viewerSerial &+= 1
            let serial = viewerSerial, generation = peerGeneration
            let metal = retinaPanel?.surface.metal ?? RetinaPanel.metal(for: retinaScreen)
            videoTransport = transportLabel(ticket.plain)
            let panel: @MainActor () -> RetinaPanel? = { [weak self] in
                guard let self, self.peerGeneration == generation, viewerSerial == serial else { return nil }
                if retinaPanel == nil {
                    let peer = link
                    retinaPanel = RetinaPanel(screen: retinaScreen, metal: metal, send: allowsViewerInput ? { peer?.send($0) } : nil) { [weak self] in self?.stop() }
                    retinaPanel?.surface.setSessionVSync(sessionVSync)
                    retinaPanel?.onPresented = surface.onPresented
                    if let (x, y, png) = receivedShape { retinaPanel?.surface.shape(png, hotX: x, hotY: y) }
                }
                return retinaPanel
            }
            format = "5K · " + (ticket.depth8 ? "RGB8" : "RGB10") + " P3"
            retinaViewer = RetinaVideoViewer(host: host, localHost: link?.directLocalHost, ticket: ticket, plainRoute: route,
                gpu: metal, stripCache: viewerStash, gpuLZ4: viewerChunks, pipeWindow: viewerWindow, ackPhase: {
                    RetinaVBlankClock.shared.noteActivity()
                    return RetinaVBlankClock.shared.vblankMarginMicroseconds()
                }, presentGPU: { [weak self] frame, bytes, route in
                    guard let self, let target = panel() else { return }
                    self.meter.add(bytes: bytes)
                    target.show(frame, bytes: bytes, route: route)
                    target.surface.point(self.cursor)
                }, present: { [weak self] pixel, bytes, route in
                    guard let self, let target = panel() else { return }
                    self.meter.add(bytes: bytes)
                    target.show(pixel, bytes: bytes, route: route)
                    target.surface.point(self.cursor)
                }, failure: { [weak self] error in
                    Task { @MainActor in
                        guard let self, self.peerGeneration == generation, self.viewerSerial == serial else { return }
                        if self.retinaPanel == nil { self.fail(error.localizedDescription) }
                        else { self.handle(.ended(error.localizedDescription)) }
                    }
                })
        }
        var capture: DesktopStream?
        var captureTask: Task<Void, Never>?
    #endif
    var isActive: Bool { phase != .idle && phase != .failed }
    var isConnected: Bool { phase == .connected }

    #if os(macOS)
        /// True while any app window or menu other than the status bar item is visible.
        private var hasVisibleWindow: Bool {
            NSApp?.windows.contains {
                $0.isVisible && !$0.isMiniaturized && !$0.className.contains("StatusBar")
            } ?? false
        }
    #else
        private var hasVisibleWindow: Bool { true }
    #endif

    /// Copy held-back counters into `@Published` properties only while a UI window is showing.
    func publishLiveMetrics() {
        guard hasVisibleWindow else { return }
        if frames != frameCount { frames = frameCount }
        if measurementObservers > 0, measurements != latestMeasurements {
            measurements = latestMeasurements
        }
    }

    /// Bring the published frame counter up to date immediately when a workspace view appears.
    func syncFrames() {
        if frames != frameCount { frames = frameCount }
    }

    /// Start publishing 1 s measurement snapshots while a statistics view is on screen.
    func beginObservingMeasurements() {
        measurementObservers += 1
        if measurements != latestMeasurements { measurements = latestMeasurements }
    }

    /// Stop publishing 1 s measurement snapshots once no statistics view is on screen.
    func endObservingMeasurements() {
        measurementObservers = max(0, measurementObservers - 1)
    }

    func begin(host: Bool) {
        stop()
        if hosting != host { hosting = host }
        do { identity = try MachineIdentity.loadPreferringFile() } catch {
            fail("identity.error")
            return
        }
        guard let identity else { return }
        let token = generation
        let failure: (String) -> Void = { [weak self] error in
            Task { @MainActor in
                guard self?.generation == token else { return }
                self?.fail(error)
            }
        }
        if host {
            if phase != .listening { phase = .listening }
            do {
                try discovery.advertise(
                    name: ProcessInfo.processInfo.hostName, identity: identity.publicKey,
                    ready: { [weak self] port in
                        Task { @MainActor in
                            if let self, self.generation == token, self.port != port { self.port = port }
                        }
                    },
                    incoming: { [weak self] connection, release in
                        Task { @MainActor in
                            guard let self, self.generation == token, self.link == nil else {
                                connection.cancel()
                                release()
                                return
                            }
                            self.releaseSlot = release
                            self.attach(connection)
                        }
                    }, failure: failure)
            } catch { fail(error.localizedDescription) }
        } else {
            if phase != .searching { phase = .searching }
            discovery.browse(
                results: { [weak self] computers in
                    Task { @MainActor in
                        if let self, self.generation == token, self.nearby != computers { self.nearby = computers }
                    }
                }, failure: failure)
        }
    }

    func connect(_ endpoint: NWEndpoint, name: String) {
        guard !hosting, link == nil, isActive else { return }
        if self.name != name { self.name = name }
        lastEndpoint = endpoint
        #if os(macOS)
            let parameters = nearby.first { $0.endpoint == endpoint }?.parameters(preferWired: RetinaPanel.preferred) ?? .udp
        #else
            let parameters = NWParameters.udp
        #endif
        attach(NWConnection(to: endpoint, using: parameters))
    }

    func requestDirectRoute() {
        guard hosting, port > 0 else { return }
        let token = generation
        do {
            try mapping.start(port: port) { [weak self] ip, port in
                Task { @MainActor in
                    guard let self, self.generation == token else { return }
                    let address = port > 0 ? "\(ip):\(port)" : ""
                    if self.mappedAddress != address { self.mappedAddress = address }
                    if port == 0, self.error != "mapping.unavailable" { self.error = "mapping.unavailable" }
                }
            }
        } catch { if self.error != "mapping.unavailable" { self.error = "mapping.unavailable" } }
    }
    func remote(_ value: String, host: Bool, create: Bool) {
        stop()
        do {
            guard let url = URL(string: value) else { throw LinkError.invalidGreeting }
            let relay = try create ? RelayAddress.create(base: url) : RelayAddress(url)
            identity = try MachineIdentity.loadPreferringFile()
            let invite = relay.url.absoluteString
            if remoteInvite != invite { remoteInvite = invite }
            remoteAddress = relay
            if hosting != host { hosting = host }
            let hostName = relay.url.host ?? ""
            if name != hostName { name = hostName }
            attach(nil)
        } catch { fail("remote.invalid") }
    }
    private func attach(_ connection: NWConnection?) {
        guard let identity else {
            connection?.cancel()
            return
        }
        let token = UUID()
        peerGeneration = token
        if phase != .connecting { phase = .connecting }
        let inbox = DisplayReceiver()
        receiver = inbox
        let isDisplay = !hosting
        let events: (LinkEvent) -> Void = { [weak self] event in
            if isDisplay, case .message(let frame) = event,
                frame.message.kind == .compressedPicture || frame.message.kind == .tileUpdate
            {
                let size = frame.message.payloadByteCount()
                inbox.offer(
                    frame.message,
                    present: { [weak self] pixel, codec in
                        MainActor.assumeIsolated {
                            guard let self, self.peerGeneration == token else { return }
                            self.bytes += size
                            self.meter.add(bytes: size)
                            if self.format != codec { self.format = codec }
                            #if os(macOS)
                                (self.floating?.surface ?? self.surface).show(pixel)
                            #else
                                self.surface.show(pixel)
                            #endif
                        }
                    },
                    repair: { [weak self] in
                        DispatchQueue.main.async { if self?.peerGeneration == token { self?.requestKeyframe() } }
                    })
                return
            }
            DispatchQueue.main.async {
                guard let self, self.peerGeneration == token else { return }
                self.handle(event)
            }
        }
        let role: Role = hosting ? .computer : .display
        if let remoteAddress {
            link = PeerLink(relay: remoteAddress, role: role, identity: identity, event: events)
        } else if let connection {
            link = PeerLink(connection: connection, role: role, identity: identity, event: events)
        }
        link?.start()
    }

    private func handle(_ event: LinkEvent) {
        switch event {
        case .compare(let code, let publicKey):
            if self.code != code { self.code = code }
            if activePeer != publicKey { activePeer = publicKey }
            if trusted.contains(publicKey.base64EncodedString()) {
                link?.confirm()
            } else if phase != .comparing {
                phase = .comparing
            }
        case .connected(let peer):
            if phase != .connected { phase = .connected }
            if !code.isEmpty { code = "" }
            if activePeer != peer { activePeer = peer }
            #if os(macOS)
                observeDisplayPower()
                if hosting {
                    link?.send(.controlMessage(action: "retina.support.v2"))
                    requestRemoteProfiles()
                }
            #endif
            shouldReconnect = true
            relayRetries = 0
            surface.onPresented = { [weak self] in
                guard let self, self.isConnected else { return }
                self.frameCount += 1
                self.meter.frame()
            }
            if measuredPeer != peer {
                meter = MeasurementWindow()
                measuredPeer = peer
            }
            meter.resume()
            clock?.invalidate()
            clock = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
                MainActor.assumeIsolated {
                    guard let self, self.isConnected else { return }
                    let ticks = DispatchTime.now().uptimeNanoseconds / 1000
                    self.link?.send(.healthBeat(echo: 0, sent: ticks))
                    if !self.hosting && self.receiver.wantsRepair() { self.requestKeyframe() }
                    self.meter.drop(self.receiver.takeDrops())
                    self.latestMeasurements = self.meter.snapshot()
                    self.publishLiveMetrics()
                }
            }
            let peerKey = peer.base64EncodedString()
            if !trusted.contains(peerKey) { trusted.insert(peerKey) }
            persistTrust()
            if remoteAddress == nil { sharing.offer(self) }
            if !hosting {
                if UserDefaults.standard.bool(forKey: "shareCamera") { enableCamera() }
                if UserDefaults.standard.bool(forKey: "shareMic") { enableMicrophone() }
                #if os(macOS)
                    link?.send(.controlMessage(action: "cursor.datagram.v1"))
                    sendLocalBrightness()
                    if RetinaPanel.preferred, let link, remoteAddress == nil {
                        requestRetina(link)
                        return
                    }
                #endif
                let blockDecoder = (link?.isWired == true) ? BlockVideo.probed() : nil
                receiver.setBlocks(blockDecoder)
                if blockDecoder != nil { link?.send(.controlMessage(action: "bc7.runs.v1")) }
                link?.send(.decoderOffer(h264: true, hevc: VideoCodec.hevc.hardwareDecoder, bc7: blockDecoder != nil))
            }
        case .message(let frame):
            let payload = frame.message.payloadByteCount()
            bytes += payload
            meter.add(bytes: payload)
            #if os(macOS)
                if hosting, isConnected, case .controlMessage(let action) = frame.message,
                   let state = DisplayProfileControl.State(action: action) {
                    receiveRemoteProfiles(state)
                    return
                }
            #endif
            switch frame.message {
            case .healthBeat(let echo, let sent):
                let now = DispatchTime.now().uptimeNanoseconds / 1000
                if echo == 0 {
                    link?.send(.healthBeat(echo: sent, sent: now))
                } else if echo <= now {
                    meter.rtt(Double(now - echo) / 1000)
                }
            #if os(macOS)
            case .controlMessage("retina.support.v2") where !hosting: retinaSupported = true
            case .controlMessage("retina.mouse.allowed") where !hosting:
                allowsViewerInput = true
                retinaPanel?.inputSender = { [weak link] in link?.send($0) }
            case .controlMessage("cursor.datagram.v1") where hosting: fastCursor = true
            case .controlMessage(RetinaTicket.motionCopies) where hosting: peerAcceptsMotion = true
            case .controlMessage(RetinaTicket.stripCache) where hosting: peerAcceptsStash = true
            case .controlMessage(RetinaTicket.gpuLZ4) where hosting: peerAcceptsGPULZ4 = true
            case .controlMessage(RetinaTicket.depth8) where hosting: peerAcceptsDepth8 = true
            case .controlMessage(RetinaTicket.plain) where hosting && retinaHost == nil: peerAcceptsPlain = RetinaVideoViewer.announcesPlain
            case .controlMessage(RetinaTicket.photo) where hosting: peerAcceptsPhoto = true
            case .controlMessage(RetinaTicket.photoRank) where hosting: peerWantsPhotoRank = true
            case .controlMessage(RetinaTicket.chroma) where hosting: peerAcceptsChroma = true
            case .controlMessage(RetinaTicket.chroma420Prediction) where hosting: peerAccepts420Prediction = true
            case .controlMessage(RetinaTicket.chromaTiles) where hosting: peerAcceptsChromaTiles = true
            case .controlMessage(RetinaTicket.motionV2) where hosting: peerAcceptsMotionV2 = true
            case .controlMessage(RetinaTicket.pipeWindow) where hosting: peerAcceptsPipeWindow = true
            case .controlMessage(let action) where hosting && RetinaHostReport.brightnessState(action: action) != nil:
                if let level = RetinaHostReport.brightnessState(action: action) {
                    let first = !peerSupportsBrightness
                    peerSupportsBrightness = true
                    if first || (pendingBrightness == nil && ProcessInfo.processInfo.systemUptime - lastBrightnessSend > 0.3) {
                        peerBrightness = level
                    }
                }
            case .brightnessRequest(let level) where !hosting:
                let displayID = localDisplayID
                let generation = peerGeneration
                brightnessWorker.set(level, display: displayID) { [weak self] actual in
                    Task { @MainActor in
                        guard let self, !self.hosting, self.peerGeneration == generation else { return }
                        self.link?.send(.controlMessage(action: RetinaHostReport.brightnessStateAction(actual)))
                    }
                }
            case .controlMessage(RetinaHostReport.capability) where hosting:
                peerAcceptsStats = true
                // A choice made on this Mac applies from the start of a session; otherwise the display keeps its own.
                if UserDefaults.standard.object(forKey: "retina.hud") != nil { applyHUD() }
                if UserDefaults.standard.object(forKey: "retina.vsync") != nil { applyVSync() }
            case .controlMessage(let action) where !hosting && wantsRetina && RetinaHostReport.hudMode(action: action) != nil:
                RetinaPanel.hudMode = RetinaHostReport.hudMode(action: action) ?? 0
                retinaPanel?.showHUD()
            case .controlMessage(let action) where !hosting && wantsRetina && RetinaHostReport.vsyncEnabled(action: action) != nil:
                let enabled = RetinaHostReport.vsyncEnabled(action: action) ?? false
                retinaPanel?.surface.setSessionVSync(enabled)
                surface.setSessionVSync(enabled)
                sessionVSync = enabled
            case .controlMessage(let action) where !hosting && wantsRetina && action.hasPrefix(RetinaHostReport.capability + " "):
                if let report = RetinaHostReport(action: action) { retinaPanel?.host(report) }
            case .controlMessage(RetinaTicket.request) where hosting:
                guard captureTask == nil, retinaHost == nil, remoteAddress == nil, let peer = link else { return }
                let generation = peerGeneration
                do {
                    if UserDefaults.standard.bool(forKey: "allowInput") && AXIsProcessTrusted() { peer.send(.controlMessage(action: "retina.mouse.allowed")) }
                    let activeQuality = peerAcceptsChroma ? Self.wantsQualityMode : .lossless444
                    let host = try RetinaVideoHost(motionCopies: peerAcceptsMotion, stripCache: peerAcceptsStash, gpuLZ4: peerAcceptsGPULZ4,
                        depth8: peerAcceptsDepth8 && Self.wantsDepth8, plainRoute: peerAcceptsPlain ? cableRoute(peer) : nil,
                        photo: peerAcceptsPhoto && Self.wantsPhoto, photoRank: peerWantsPhotoRank && Self.wantsPhotoRank,
                        chroma: peerAcceptsChroma, predict420: peerAccepts420Prediction, chromaTiles: peerAcceptsChromaTiles,
                        motionV2: peerAcceptsMotion && peerAcceptsMotionV2 && Self.wantsMotionV2,
                        pipeWindow: peerAcceptsPipeWindow && Self.wantsPipeWindow,
                        qualityMode: activeQuality,
                        offer: { peer.send(.controlMessage(action: $0.action)) },
                        failure: { [weak self] e in Task { @MainActor in if self?.peerGeneration == generation { self?.handle(.ended(e.localizedDescription)) } } })
                    retinaHost = host
                    videoTransport = transportLabel(host.plain)
                    retinaRoute.host = host
                    startCapture(preferred: .hevc, cable: false, quality: host)
                } catch { fail(error.localizedDescription) }
            case .controlMessage(let action) where !hosting && wantsRetina && action.hasPrefix(RetinaTicket.prefix):
                if let ticket = RetinaTicket(action: action) { receiveRetina(ticket) }
            #endif
            case .controlMessage("bc7.runs.v1") where hosting: peerAcceptsBlockRuns = true
            case .decoderOffer(let h264, let hevc, let bc7) where hosting:
                #if os(macOS)
                    guard captureTask == nil, h264 || hevc else { return }
                    startCapture(preferred: hevc ? .hevc : .h264, cable: bc7 && link?.isWired == true)
                #endif
            default: handleFeature(frame.message)
            }
        case .ended(let reason):
            let endpoint = lastEndpoint
            let retry = !hosting && shouldReconnect
            resetPeer(keepDisplay: true)
            let nextPhase: Phase = hosting ? .listening : .searching
            if phase != nextPhase { phase = nextPhase }
            let nextError = reason == "closed" ? "" : reason
            if error != nextError { error = nextError }
            if remoteAddress != nil {
                guard relayRetries < 6 else {
                    fail("relay.unavailable")
                    return
                }
                let delay = UInt64(min(4.0, 0.35 * pow(2, Double(relayRetries))) * 1e9)
                relayRetries += 1
                recoveryTask = Task {
                    try? await Task.sleep(nanoseconds: delay)
                    if !Task.isCancelled { attach(nil) }
                }
            } else if retry, reason != "closed", let endpoint {
                guard relayRetries < 6 else {
                    fail("timed out")
                    return
                }
                let delay = UInt64(min(4.0, 0.4 * pow(2, Double(relayRetries))) * 1e9)
                relayRetries += 1
                recoveryTask = Task {
                    try? await Task.sleep(nanoseconds: delay)
                    if !Task.isCancelled { connect(endpoint, name: name) }
                }
            }
        }
    }

    func confirm() {
        link?.confirm()
        if phase != .connecting { phase = .connecting }
    }
    func decline() {
        shouldReconnect = false
        lastEndpoint = nil
        if remoteAddress != nil {
            stop()
            return
        }
        resetPeer()
        let nextPhase: Phase = hosting ? .listening : .searching
        if phase != nextPhase { phase = nextPhase }
    }
    func clearMeasurements() {
        let prefs = UserDefaults.standard
        for key in prefs.dictionaryRepresentation().keys where key.hasPrefix("measurements.") {
            prefs.removeObject(forKey: key)
        }
    }
    func forget() {
        sharing.forgetDomains()
        stop()
        clearMeasurements()
        if !trusted.isEmpty { trusted.removeAll() }
        persistTrust()
    }
    private func persistTrust() {
        do { try TrustedDevices.save(trusted) } catch {
            if self.error != "identity.error" { self.error = "identity.error" }
        }
    }

    func stop() {
        generation = UUID()
        shouldReconnect = false
        relayRetries = 0
        recoveryTask?.cancel()
        recoveryTask = nil
        discovery.stop()
        mapping.stop()
        if !mappedAddress.isEmpty { mappedAddress = "" }
        lastEndpoint = nil
        remoteAddress = nil
        if !remoteInvite.isEmpty { remoteInvite = "" }
        resetPeer()
        meter = MeasurementWindow()
        measuredPeer = Data()
        if phase != .idle { phase = .idle }
        if !nearby.isEmpty { nearby = [] }
        if port != 0 { port = 0 }
        if !name.isEmpty { name = "" }
        if !error.isEmpty { error = "" }
    }
    private func resetPeer(keepDisplay: Bool = false) {
        meter.drop(receiver.takeDrops())
        meter.pause()
        if !activePeer.isEmpty, clock != nil, UserDefaults.standard.bool(forKey: "saveStats"),
            let data = try? JSONEncoder().encode(meter.sessionSummary())
        {
            UserDefaults.standard.set(data, forKey: "measurements." + activePeer.base64EncodedString())
        }
        clock?.invalidate()
        clock = nil
        latestMeasurements = SessionMeasurements()
        if measurements != latestMeasurements { measurements = latestMeasurements }
        peerAcceptsBlockRuns = false
        peerGeneration = UUID()
        link?.stop()
        link = nil
        releaseSlot?()
        releaseSlot = nil
        #if os(macOS)
            for observer in powerEvents { NSWorkspace.shared.notificationCenter.removeObserver(observer) }
            powerEvents = []
            floating?.close()
            floating = nil
            poster.release()
            retinaPanel?.close()
            retinaPanel = nil
            retinaScreen = nil
            retinaViewer?.stop()
            retinaViewer = nil
            retiringHost?.stop()
            retiringHost = nil
            retinaHost?.stop()
            retinaHost = nil
            fastCursor = false
            peerAcceptsMotion = false
            peerAcceptsStash = false
            peerAcceptsGPULZ4 = false
            peerAcceptsDepth8 = false
            peerAcceptsPlain = false
            offeredPlain = false
            sessionVSync = nil
            surface.setSessionVSync(nil)
            videoTransport = ""
            peerAcceptsPhoto = false
            peerWantsPhotoRank = false
            peerAcceptsChroma = false
            peerAccepts420Prediction = false
            peerAcceptsChromaTiles = false
            peerAcceptsMotionV2 = false
            peerAcceptsPipeWindow = false
            peerAcceptsStats = false
            if peerSupportsBrightness { peerSupportsBrightness = false }
            peerProfiles = nil
            pendingProfile = nil
            profileError = nil
            pendingBrightness?.cancel()
            pendingBrightness = nil
            depthSwitch?.cancel()
            depthSwitch = nil
            retinaRoute.host = nil
            wantsRetina = false
            retinaSupported = false
            allowsViewerInput = false
            receivedShape = nil
            savedShape = nil
            cursorTimer?.invalidate()
            cursorTimer = nil
            cursorTracker?.stop()
            cursorTracker = nil
            pointerSampler = nil
            shapeWatcher?.stop()
            shapeWatcher = nil
            captureTask?.cancel()
            captureTask = nil
            if keepDisplay { capture?.stopForReconnect() }
            else {
                DesktopStream.releaseParkedDisplay()
                if let capture { Task { await capture.stop() } }
            }
            capture = nil
        #endif
        stopFeatures()
        receiver = DisplayReceiver()
        surface.onPresented = nil
        surface.clear()
        if cursor != nil { cursor = nil }
        if !activePeer.isEmpty { activePeer = Data() }
        if !code.isEmpty { code = "" }
        frameCount = 0
        if frames != 0 { frames = 0 }
        bytes = 0
        if !format.isEmpty { format = "" }
    }
    func fail(_ detail: String) {
        stop()
        if error != detail { error = detail }
        if phase != .failed { phase = .failed }
    }
    private func requestKeyframe() { link?.send(.controlMessage(action: "keyframe")) }
    #if os(macOS)
        private let gate = KeyframeGate()
        private var lastRepair = 0.0
        private var cableControl = TileControl()
        private var usageCalls = 0, usageAt = 0.0, usageProcess = 0.0, usageMain = 0.0
        /// One Host.log line every ten seconds of a 5K session, busy or not: what this process cost (all threads, and
        /// the main thread of it), how often the link's timer fired and how many pointer datagrams it sent. The
        /// resting cost of the host is read here instead of with an outside sampler.
        private func logUsage() {
            usageCalls += 1
            guard usageCalls % 10 == 0 else { return }
            var info = rusage()
            getrusage(RUSAGE_SELF, &info)
            let process = Double(info.ru_utime.tv_sec + info.ru_stime.tv_sec)
                + Double(info.ru_utime.tv_usec + info.ru_stime.tv_usec) / 1e6
            let main = Double(clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)) / 1e9
            let now = ProcessInfo.processInfo.systemUptime
            let counts = link?.takeCounts() ?? (ticks: 0, pointers: 0)
            if usageAt > 0, now - usageAt > 1, now - usageAt < 60 {
                let span = now - usageAt
                HostDelegate.log(String(format: "usage %.0f s: process %.1f%% of a core, main thread %.1f%% | link timer %.0f/s, pointer %.0f/s",
                    span, (process - usageProcess) / span * 100, (main - usageMain) / span * 100,
                    Double(counts.ticks) / span, Double(counts.pointers) / span))
            }
            usageAt = now
            usageProcess = process
            usageMain = main
        }
        /// One Host.log line per second while the 5K channel is busy: where frames are lost (capture, superseded
        /// before encoding, or never sent) and how long encode and send + acknowledgement take.
        func logPipeline() {
            guard let host = retinaHost else { return }
            logUsage()
            let s = host.takeStats()
            // Every second, also an idle one: the display tells "nothing changed on the Mac" from "no statistics".
            if peerAcceptsStats, let action = RetinaHostReport(s, quality: host.qualityMode).action {
                link?.send(.controlMessage(action: action), disposable: true)
            }
            let clock = capture?.takeClockState() ?? (alone: false, dropped: 0)
            guard s.offered > 0 || s.sent > 0 || clock.dropped > 0 else { return }
            func pct(_ v: [Double], _ p: Double) -> Double {
                guard !v.isEmpty else { return .nan }
                let sorted = v.sorted()
                return sorted[min(sorted.count - 1, Int(Double(sorted.count - 1) * p))]
            }
            HostDelegate.log(String(format: "pipe %@ (%@) captured %d superseded %d encoded %d unchanged %d sent %d %.1f MB | encode ms p50 %.1f p95 %.1f max %.1f | send+ack ms p50 %.1f p95 %.1f max %.1f | scan gpu %d gpuEnc %d %@ | photo %d chroma %d | %@ | waited ms: encoder p50 %.1f p95 %.1f, socket p50 %.1f p95 %.1f | window %d/%d motionV2 %@ | viewer vblank in %d us | hints %@, small %d, settled %d (sent %d) | clock %@, ticks dropped %d | restored %d",
                host.depth8 ? "RGB8" : "RGB10", host.qualityMode.rawValue as NSString,
                s.offered, s.superseded, s.encoded, s.unchanged, s.sent, Double(s.bytes) / 1e6,
                pct(s.encodeMs, 0.5), pct(s.encodeMs, 0.95), pct(s.encodeMs, 1), pct(s.transmitMs, 0.5),
                pct(s.transmitMs, 0.95), pct(s.transmitMs, 1), s.gpuScans, s.gpuEncodes, s.scan as NSString,
                s.photoStrips, s.chromaStrips,
                host.plain ? "plain TCP" : "TLS", pct(s.waitMs, 0.5), pct(s.waitMs, 0.95), pct(s.queuedMs, 0.5), pct(s.queuedMs, 0.95),
                // Sliding window: the most frames on the wire at once this second / the limit (0/0 = stop-and-wait).
                s.windowPeak, host.pipeWindow ? RetinaVideoHost.windowFrames : 0, host.motionV2 ? "on" : "off",
                // Time from the viewer's latest acknowledgement to its next VBlank (0 = not reported).
                Int(host.lastViewerPhaseMicros),
                // Dirty rectangles: in use or paused after a miss, and the frames a small one sent to the CPU path.
                s.hints as NSString, s.smallHints, s.settles, s.settleFinds,
                // The display clock: no damage tick while the virtual display is the only display, and the captured
                // frames that carried a tick and nothing else (not counted in "captured").
                (clock.alone ? "alone" : "in company") as NSString, clock.dropped,
                // Frames that sent chroma strips at rest once more, lossless.
                s.rests))
            // This Mac's half of each frame's delay, and how the capture arrived against its display time.
            let lead = s.leadMs.filter { $0.isFinite }
            if !s.hostMs.isEmpty {
                // The viewer's VBlank against this display's refresh, as a phase of 1/60 s (circular mean; "spread"
                // is how far the second's frames lie from it). It drifts by the difference of the two rates: the
                // virtual display runs at 60.000 Hz whatever rate its mode asks for (59.98 at creation or applied
                // later made no difference on macOS 27.3), the 2017 iMac 5K panel at 59.97996, so 0.33 ms a second.
                let period = 1.0 / 60
                var phase = "none"
                if !s.vblankOffsets.isEmpty {
                    let angles = s.vblankOffsets.map { $0.truncatingRemainder(dividingBy: period) / period * 2 * Double.pi }
                    let x = angles.reduce(0) { $0 + cos($1) }, y = angles.reduce(0) { $0 + sin($1) }
                    var mean = atan2(y, x) / (2 * Double.pi) * period
                    if mean < 0 { mean += period }
                    let spread = 1 - (x * x + y * y).squareRoot() / Double(angles.count)
                    phase = String(format: "%.3f ms (spread %.3f, n %d)", mean * 1000, spread, angles.count)
                }
                HostDelegate.log(String(format: "timing host ms p50 %.1f p95 %.1f max %.1f | capture lead ms p50 %.1f p95 %.1f | frames %d | viewer vblank phase %@",
                    pct(s.hostMs, 0.5), pct(s.hostMs, 0.95), pct(s.hostMs, 1), pct(lead, 0.5), pct(lead, 0.95), s.hostMs.count,
                    phase as NSString))
            }
        }
        /// Switch 5K quality / chroma mode live on the running encoder without reconnecting or tearing down the display.
        func applyRetinaQuality() {
            guard hosting, let host = retinaHost else { return }
            let target = peerAcceptsChroma ? Self.wantsQualityMode : .lossless444
            host.setQualityMode(target)
            let nextFormat = retinaFormatLabel(depth8: host.depth8, mode: target)
            if format != nextFormat { format = nextFormat }
            capture?.repeatLatestFrame()
        }
        /// Apply `retina.bitDepth` to the running 5K session without dropping it: the capture switches format on the
        /// same virtual display first, then the old channel is retired, a new one is offered, the viewer moves to it
        /// (keeping the last picture up), and the old channel closes once the new socket is up. One switch runs at a
        /// time and re-reads the setting, so quick toggles coalesce to the last choice. Viewers that did not announce
        /// `RetinaTicket.depth8` stay at 10 bits. Race review: Gemini 4 Neon High.
        func applyRetinaDepth() {
            guard hosting, peerAcceptsDepth8, retinaHost != nil, capture != nil, link != nil, depthSwitch == nil
            else { return }
            let generation = peerGeneration
            depthSwitch = Task { @MainActor [weak self] in
                defer { if self?.peerGeneration == generation { self?.depthSwitch = nil } }
                while let self, self.hosting, self.peerGeneration == generation, let old = self.retinaHost,
                      let capture = self.capture, let peer = self.link {
                    let target = Self.wantsDepth8
                    do {
                        guard old.depth8 != target else {
                            // Toggled back while the capture was switching: put the capture back too.
                            if capture.depth8 != target { try await capture.setDepth8(target) }
                            break
                        }
                        try await capture.setDepth8(target)
                        guard self.peerGeneration == generation, self.retinaHost === old else { break }
                        if Self.wantsDepth8 != target { continue }
                        let activeQuality = self.peerAcceptsChroma ? Self.wantsQualityMode : .lossless444
                        let host = try RetinaVideoHost(motionCopies: self.peerAcceptsMotion, stripCache: self.peerAcceptsStash,
                            gpuLZ4: self.peerAcceptsGPULZ4, depth8: target,
                            plainRoute: old.plain ? self.cableRoute(peer) : nil,
                            photo: self.peerAcceptsPhoto && Self.wantsPhoto,
                            photoRank: self.peerWantsPhotoRank && Self.wantsPhotoRank,
                            chroma: self.peerAcceptsChroma, predict420: self.peerAccepts420Prediction,
                            chromaTiles: self.peerAcceptsChromaTiles,
                            motionV2: self.peerAcceptsMotion && self.peerAcceptsMotionV2 && Self.wantsMotionV2,
                            pipeWindow: self.peerAcceptsPipeWindow
                                && Self.wantsPipeWindow,
                            qualityMode: activeQuality, connected: { [weak self, weak old] in
                                Task { @MainActor in
                                    old?.stop()
                                    if self?.retiringHost === old { self?.retiringHost = nil }
                                }
                            },
                            offer: { peer.send(.controlMessage(action: $0.action)) },
                            failure: { [weak self] e in Task { @MainActor in if self?.peerGeneration == generation { self?.handle(.ended(e.localizedDescription)) } } })
                        self.retiringHost?.stop()
                        self.retiringHost = old
                        old.retire()
                        self.videoTransport = self.transportLabel(host.plain)
                        host.onChangedFrame = old.onChangedFrame
                        self.retinaHost = host
                        self.retinaRoute.host = host
                        let nextFormat = self.retinaFormatLabel(depth8: target, mode: activeQuality)
                        if self.format != nextFormat { self.format = nextFormat }
                    } catch {
                        if self.peerGeneration == generation { self.fail(error.localizedDescription) }
                        break
                    }
                }
            }
        }
        private func startCapture(preferred: VideoCodec, cable: Bool, quality: RetinaVideoHost? = nil) {
            let token = peerGeneration
            let blockRuns = peerAcceptsBlockRuns
            let prefs = UserDefaults.standard
            let extend = quality != nil || !prefs.bool(forKey: "mirror")
            let fps = prefs.bool(forKey: "lowPower") ? 30 : 60
            let uhd = cable && prefs.bool(forKey: "uhd")
            let width = quality != nil ? RetinaFrame.width : (uhd ? 3840 : 1920)
            let height = quality != nil ? RetinaFrame.height : (uhd ? 2160 : 1080)
            let sound = prefs.bool(forKey: "sendSound")
            let peer = link
            let gate = gate
            gate.request()
            let cableControl = TileControl()
            self.cableControl = cableControl
            captureTask = Task {
                do {
                    let sendPicture: (CVPixelBuffer, CMTime) -> Void
                    if let quality {
                        let nextFormat = retinaFormatLabel(depth8: quality.depth8, mode: quality.qualityMode)
                        if format != nextFormat { format = nextFormat }
                        let route = retinaRoute
                        sendPicture = { pixel, time in route.offer(pixel, shown: time.seconds) }
                    } else {
                        let encoder: VideoEncoder
                        let compressedFormat: String
                        if preferred == .hevc,
                            let hevc = try? VideoEncoder(width: width, height: height, codec: .hevc, fps: fps)
                        {
                            encoder = hevc
                            compressedFormat = "HEVC"
                        } else {
                            encoder = try VideoEncoder(width: width, height: height, codec: .h264, fps: fps)
                            compressedFormat = "H.264"
                        }
                        let tile = cable ? BlockVideo.probed() : nil
                        let tileQueue = DispatchQueue(label: "net.dualscreen.cable.encoder", qos: .userInteractive)
                        let nextFormat = tile != nil ? "BC7" : compressedFormat
                        if format != nextFormat { format = nextFormat }
                        sendPicture = { pixel, time in
                            guard cableControl.shouldCapture(time.seconds) else { return }
                            if let tile, let peer, cableControl.enabled {
                                guard cableControl.reserve() else { return }
                                let image = RetainedPicture(pixel)
                                peer.hasVideoBudget { available in
                                    guard available else {
                                        cableControl.release()
                                        return
                                    }
                                    tileQueue.async {
                                        let reset = gate.take()
                                        do {
                                            if let delta = try tile.encode(image.buffer, reset: reset, blockRuns: blockRuns)
                                            {
                                                peer.send(delta, disposable: true) { ok in
                                                    if !ok { gate.request() }
                                                    cableControl.release()
                                                }
                                            } else {
                                                cableControl.release()
                                            }
                                        } catch {
                                            cableControl.disableCodec()
                                            Task { @MainActor [weak self] in
                                                if let self, self.peerGeneration == token, self.format != compressedFormat
                                                {
                                                    self.format = compressedFormat
                                                }
                                            }
                                            gate.request()
                                            cableControl.release()
                                        }
                                    }
                                }
                                return
                            }
                            let force = gate.take()
                            let accepted = encoder.encode(pixel, at: time, forceKey: force, dropped: { gate.request() }) {
                                message in
                                peer?.send(message, disposable: true) { ok in
                                    encoder.reportDelivery(accepted: ok)
                                    if !ok { gate.request() }
                                }
                            }
                            if force && !accepted { gate.request() }
                        }
                    }
                    let packetizer = AudioPacketizer()
                    let capture = DesktopStream(
                        retainForReplay: true, frame: sendPicture,
                        audio: { sample in
                            packetizer.ingest(sample) { pcm in
                                peer?.send(.soundWireImage(sampleRate: 48000, channels: 2, pcm: pcm), disposable: true)
                            }
                        },
                        stopped: { [weak self] error in
                            Task { @MainActor in
                                if self?.peerGeneration == token { self?.fail(error.localizedDescription) }
                            }
                        })
                    try await capture.start(extend: extend, width: width, height: height, fps: fps, sound: sound, retina: quality != nil,
                                            depth8: quality?.depth8 ?? false)
                    guard peerGeneration == token, !Task.isCancelled else {
                        await capture.stop()
                        return
                    }
                    self.capture = capture
                    quality?.onChangedFrame = { [weak capture] in capture?.noteChangedFrame() }
                    let captureID = capture.displayID
                    let canvas = capture.canvas
                    if self.fastCursor && !UserDefaults.standard.bool(forKey: "cursor.timer") {
                        let link = self.link
                        // Shape changes within ~16 ms.
                        let watcher = CursorShapeWatcher { [weak link] hotX, hotY, png in
                            link?.send(.cursorShape(hotX: hotX, hotY: hotY, png: png))
                        }
                        if UserDefaults.standard.bool(forKey: "cursor.tap") {
                            // Position on every mouse move (event tap thread): 100 µs of CPU an event.
                            let savedHz = UserDefaults.standard.integer(forKey: "cursor.maxHz")
                            let tracker = EventCursorTracker(
                                displayID: captureID, canvas: canvas, maxHz: savedHz > 0 ? savedHz : 1000,
                                onStateChange: { state in
                                    DispatchQueue.main.async {
                                        MainActor.assumeIsolated { HostDelegate.log("cursor " + state) }
                                    }
                                }
                            ) { [weak link] x, y, visible in
                                link?.sendCursor(x: x, y: y, visible: visible)
                            }
                            tracker.start()
                            self.cursorTracker = tracker
                        } else {
                            // Position read on the link's timer: 240 times a second while it moves, 60 at rest.
                            // The shape is watched at 10 Hz while the pointer rests; its first movement wakes it.
                            let sampler = PointerSampler(displayID: captureID, canvas: canvas) { [weak watcher] in
                                DispatchQueue.main.async { MainActor.assumeIsolated { watcher?.wake() } }
                            }
                            link?.trackPointer { sampler.sample() }
                            self.pointerSampler = sampler
                            watcher.slowsAtRest = true
                            HostDelegate.log("cursor read on the link timer (240 Hz moving, 60 Hz at rest)")
                        }
                        watcher.start()
                        self.shapeWatcher = watcher
                        return
                    }
                    var previous: CGPoint?, previousVisible = false
                    var lastSend = 0.0, lastShape = 0.0
                    let timer = Timer(timeInterval: self.fastCursor ? 1.0 / 120 : 1.0 / 30, repeats: true) { [weak self] _ in
                        MainActor.assumeIsolated {
                            guard let self, self.peerGeneration == token, let point = CGEvent(source: nil)?.location else { return }
                            let bounds = CGDisplayBounds(captureID)
                            let n = PictureGeometry.normalized(desktop: point, bounds: bounds, canvas: canvas)
                            let p = CGPoint(x: min(1, max(0, n.x)), y: min(1, max(0, n.y)))
                            let visible = bounds.contains(point)
                            let now = ProcessInfo.processInfo.systemUptime
                            if self.fastCursor && visible && now - lastShape >= 0.15 {
                                self.updateCursorShape()
                                lastShape = now
                            }
                            guard previous != p || previousVisible != visible || now - lastSend >= 0.25 else { return }
                            lastSend = now
                            previous = p
                            previousVisible = visible
                            if self.fastCursor { self.link?.sendCursor(x: p.x, y: p.y, visible: visible) }
                            else { self.link?.send(.cursorPosition(x: p.x, y: p.y, visible: visible), disposable: true) }
                        }
                    }
                    RunLoop.main.add(timer, forMode: .common)
                    self.cursorTimer = timer
                } catch {
                    if peerGeneration == token {
                        if quality != nil { handle(.ended(error.localizedDescription)) } else { fail(error.localizedDescription) }
                    }
                }
            }
        }
        private func updateCursorShape() {
            let cursor = NSCursor.currentSystem ?? .arrow
            let size = cursor.image.size
            guard size.width >= 1, size.height >= 1, size.width <= 128, size.height <= 128,
                  let tiff = cursor.image.tiffRepresentation else { return }
            if savedShape == tiff && lastHot == cursor.hotSpot { return }
            var rect = CGRect(origin: .zero, size: size)
            guard let src = cursor.image.cgImage(forProposedRect: &rect, context: nil, hints: nil),
                  let ctx = CGContext(data: nil, width: Int(size.width * 2), height: Int(size.height * 2), bitsPerComponent: 8, bytesPerRow: 0,
                    space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return }
            ctx.draw(src, in: CGRect(x: 0, y: 0, width: ctx.width, height: ctx.height))
            guard let drawn = ctx.makeImage(), let png = NSBitmapImageRep(cgImage: drawn).representation(using: .png, properties: [:]), png.count <= 128 * 1024 else { return }
            link?.send(.cursorShape(hotX: cursor.hotSpot.x / size.width, hotY: cursor.hotSpot.y / size.height, png: png))
            savedShape = tiff
            lastHot = cursor.hotSpot
        }
    #endif

    func handleFeature(_ message: Message) {
        sharing.receive(message, model: self)
        switch message {
        #if os(macOS)
            case .powerRequest(let awake): followDisplayPower(awake)
        #endif
        case .cameraMessage(1, 1280, 720, let bytes) where hosting:
            guard let msg = try? MessageEnvelope(decoding: bytes).message,
                case .compressedPicture(1, let key, let config, _) = msg
            else { return }
            if key {
                let expected = Data([0, 0, 5, 0, 0, 0, 2, 208])
                guard config.starts(with: expected) else {
                    meter.drop(1)
                    if error != "camera.format.error" { error = "camera.format.error" }
                    return
                }
            }
            let token = peerGeneration
            let peer = link
            cameraInbox.offer(
                msg,
                present: { [weak self] pixel, _ in
                    MainActor.assumeIsolated {
                        guard let self, self.peerGeneration == token, CVPixelBufferGetWidth(pixel) == 1280,
                            CVPixelBufferGetHeight(pixel) == 720
                        else { return }
                        if !self.cameraAvailable { self.cameraAvailable = true }
                        self.cameraSurface.show(pixel)
                        #if os(macOS)
                            self.cameraOutput.publish(pixel)
                        #endif
                    }
                }, repair: { peer?.send(.controlMessage(action: "camera.keyframe")) })
        case .controlMessage("camera.keyframe") where !hosting: cameraSender?.requestKeyframe()
        case .cursorPosition(let x, let y, let visible) where !hosting:
            let next = visible ? CGPoint(x: x, y: y) : nil
            if cursor != next { cursor = next }
            #if os(macOS)
                (retinaPanel?.surface ?? floating?.surface ?? surface).point(cursor)
            #endif
        #if os(macOS)
        case .cursorShape(let x, let y, let png) where !hosting && png.count <= 128 * 1024:
            receivedShape = (x, y, png)
            (retinaPanel?.surface ?? floating?.surface ?? surface).shape(png, hotX: x, hotY: y)
        #endif
        case .soundWireImage(48000, 2, let pcm) where !hosting: play(pcm, virtual: false)
        case .microphoneAudio(48000, 2, let pcm) where hosting: play(pcm, virtual: true)
        default: break
        }
        #if os(macOS)
            if case .controlMessage("pip.on") = message {
                cableControl.suspend(true)
                gate.request()
            }
            if case .controlMessage("pip.off") = message {
                cableControl.suspend(false)
                gate.request()
            }
            if case .controlMessage("keyframe") = message, hosting {
                let now = ProcessInfo.processInfo.systemUptime
                if now - lastRepair >= 0.3 {
                    lastRepair = now
                    gate.request()
                    capture?.repeatLatestFrame()
                }
            }
            if case .desktopInput(enabled: false) = message { poster.release() }
            if hosting, let capture, UserDefaults.standard.bool(forKey: "allowInput") {
                poster.post(message, display: capture.displayID, canvas: capture.canvas)
            }
        #endif
    }
    private func enableCamera() {
        let token = peerGeneration
        Task {
            let granted = await AVCaptureDevice.requestAccess(for: .video)
            guard granted, peerGeneration == token, let link else { return }
            do { cameraSender = try CameraSender(peer: link) } catch {
                let message = error.localizedDescription
                if self.error != message { self.error = message }
            }
        }
    }
    func stopFeatures() {
        cameraSender?.stop()
        cameraSender = nil
        cameraInbox = DisplayReceiver()
        cameraSurface.clear()
        if cameraAvailable { cameraAvailable = false }
        #if os(macOS)
            cameraOutput = CameraOutput()
        #endif
        sharing.reset()
        speaker = nil
        microphone = nil
        audioFailed = false
    }
    private func enableMicrophone() {
        let token = peerGeneration
        Task {
            let allowed = await AVCaptureDevice.requestAccess(for: .audio)
            guard allowed, peerGeneration == token, let peer = link else { return }
            do {
                microphone = try MicrophoneSource { pcm in
                    peer.send(.microphoneAudio(sampleRate: 48000, channels: 2, pcm: pcm), disposable: true)
                }
            } catch {
                let message = error.localizedDescription
                if self.error != message { self.error = message }
            }
        }
    }
    private func play(_ pcm: Data, virtual: Bool) {
        guard !audioFailed, pcm.count == AudioPacketizer.bytes else { return }
        do {
            if speaker == nil { speaker = try AudioPlayback(virtualMicrophone: virtual) }
            speaker?.play(pcm)
        } catch {
            let message = virtual ? "driver.required" : error.localizedDescription
            if self.error != message { self.error = message }
            audioFailed = true
        }
    }
}

// Capture owns the IOSurface. Downstream consumers hold this read-only reference.
private struct RetainedPicture: @unchecked Sendable {
    let buffer: CVPixelBuffer
    init(_ buffer: CVPixelBuffer) { self.buffer = buffer }
}
private final class TileControl: @unchecked Sendable {
    private let lock = NSLock()
    private var paused = false, busy = false, failed = false
    private var lastPicture = -Double.infinity
    func disableCodec() {
        lock.lock()
        failed = true
        lock.unlock()
    }
    func shouldCapture(_ seconds: Double) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if paused && seconds >= lastPicture && seconds - lastPicture < 1.0 / 15 { return false }
        lastPicture = seconds
        return true
    }
    var enabled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return !paused && !failed
    }
    func reserve() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard !busy && !paused else { return false }
        busy = true
        return true
    }
    func release() {
        lock.lock()
        busy = false
        lock.unlock()
    }
    func suspend(_ value: Bool) {
        lock.lock()
        paused = value
        lock.unlock()
    }
}
final class KeyframeGate: @unchecked Sendable {
    private let lock = NSLock()
    private var needed = true
    func request() {
        lock.lock()
        needed = true
        lock.unlock()
    }
    func take() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        let value = needed
        needed = false
        return value
    }
}

extension Message {
    fileprivate func payloadByteCount() -> Int {
        switch self {
        case .compressedPicture(_, _, let config, let sample): return config.count + sample.count
        case .tileUpdate(_, _, _, _, let blocks): return blocks.count
        case .soundWireImage(_, _, let pcm), .microphoneAudio(_, _, let pcm): return pcm.count
        default: return 0
        }
    }
}
#if os(macOS)
    /// Thread-safe pointer from the capture callback to the current 5K channel.
    final class RetinaRoute: @unchecked Sendable {
        private let lock = NSLock()
        private var current: RetinaVideoHost?
        var host: RetinaVideoHost? {
            get { lock.lock(); defer { lock.unlock() }; return current }
            set { lock.lock(); current = newValue; lock.unlock() }
        }
        func offer(_ pixel: CVPixelBuffer, shown: Double = .nan) { host?.offer(pixel, shown: shown) }
    }
#endif
