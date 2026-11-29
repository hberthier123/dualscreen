import Combine
import Media
import SwiftUI

@main
struct DualScreenApp: App {
    #if os(macOS)
        private let updates = Updates.shared
        @NSApplicationDelegateAdaptor(HostDelegate.self) private var host
        private var session: SessionModel { host.session }
    #else
        @StateObject var session = SessionModel()
    #endif
    var body: some Scene {
        WindowGroup(id: "workspace") {
            Dashboard(model: session)
                #if os(macOS)
                    .frame(minWidth: 680, minHeight: 535)
                    .background(WorkspaceOpener())
                    .onAppear {
                        if UserDefaults.standard.bool(forKey: "window.shortcuts") {
                            session.studio.windows.installShortcuts()
                        }
                    }
                #endif
        }
        #if os(macOS)
            .defaultSize(width: 790, height: 625)
        #endif
        #if os(macOS)
            Settings { Preferences(model: session).padding(24).frame(width: 410) }
            MenuBarExtra("DualScreen", systemImage: "display.2") {
                MenuStatus(model: session)
            }
            .menuBarExtraStyle(.window)
        #endif
    }
}
#if os(macOS)
    /// Menu-bar-only host (`LSUIElement` in Info.plist, as the 5K host is packaged): no Dock icon and no window at
    /// launch; sharing starts by itself and restarts after a display disconnects, so the iMac can always reconnect.
    /// While a display is connected the Mac stays awake and unlocked (`keepAwake` NO turns that off).
    @MainActor final class HostDelegate: NSObject, NSApplicationDelegate {
        static weak var shared: HostDelegate?
        static var menuBarOnly: Bool { Bundle.main.object(forInfoDictionaryKey: "LSUIElement") as? Bool ?? false }
        lazy var session = SessionModel()
        /// SwiftUI's openWindow, captured from the first workspace window, for opening one outside a view.
        var openWorkspace: (() -> Void)?
        /// Set by Stop in the menu; automatic sharing waits for Start.
        private var userStopped = false
        private weak var launchWindow: NSWindow?
        private var awake: NSObjectProtocol?
        private var sessionTimer: Timer?
        private var retryAt = Date.distantPast, retryDelay: TimeInterval = 2
        private var pairingShown = false
        override init() {
            // Measured live on 5K scrolls: 13-15% of a core at 60 fps, against 45-50% with the adaptive CPU path.
            // At the default GPU priority the same mode costs WindowServer 2-4 frames a second.
            let defaults = UserDefaults.standard
            let defaultMode = defaults.object(forKey: "retina.gpuEncode") as? Bool == false ? "off" : "efficient"
            defaults.register(defaults: ["retina.gpuEncodeMode": defaultMode, "retina.gpuPriority": 2])
            super.init()
            Self.shared = self
        }
        func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }
        func applicationDidFinishLaunching(_ notification: Notification) {
            // A menu-bar host has no window to show errors in: phase and error changes go to
            // ~/Library/Logs/DualScreen/Host.log.
            session.$phase.combineLatest(session.$error)
                .removeDuplicates { $0.0 == $1.0 && $0.1 == $1.1 }
                .sink { phase, error in Self.log("phase \(phase)" + (error.isEmpty ? "" : " error \(error)")) }
                .store(in: &watchers)
            Self.log("launch \(Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") ?? "?") menuBarOnly \(Self.menuBarOnly)")
            // Check only. The input preference requests Accessibility when the user enables control.
            let trusted = AXIsProcessTrusted()
            Self.log("accessibility \(trusted ? "trusted" : "not trusted")")
            session.$phase.dropFirst().removeDuplicates().receive(on: DispatchQueue.main)
                .sink { [weak self] _ in self?.refreshSession() }
                .store(in: &watchers)
            refreshSession()
        }
        private var watchers = Set<AnyCancellable>()
        private static let logURL: URL = {
            let dir = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs/DualScreen")
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            return dir.appendingPathComponent("Host.log")
        }()
        static func log(_ line: String) {
            let text = ISO8601DateFormatter().string(from: Date()) + " " + line + "\n"
            guard let data = text.data(using: .utf8) else { return }
            if let handle = try? FileHandle(forWritingTo: logURL) {
                handle.seekToEndOfFile()
                handle.write(data)
                try? handle.close()
            } else {
                try? data.write(to: logURL)
            }
        }
        /// Called once the first workspace window exists: a menu-bar host keeps it hidden until asked for.
        func adopt(_ window: NSWindow) {
            guard Self.menuBarOnly, launchWindow == nil, !pairingShown else { return }
            launchWindow = window
            window.orderOut(nil)
            NotificationCenter.default.addObserver(forName: NSWindow.willCloseNotification, object: window, queue: .main) {
                [weak self] _ in MainActor.assumeIsolated { self?.launchWindow = nil }
            }
        }
        func showWorkspace() {
            NSApp.activate(ignoringOtherApps: true)
            if let window = launchWindow ?? NSApp.windows.first(where: {
                $0.isVisible && $0.identifier?.rawValue.hasPrefix("workspace") == true
            }) {
                window.makeKeyAndOrderFront(nil)
                window.orderFrontRegardless()
                session.publishLiveMetrics()
            } else {
                openWorkspace?()
            }
        }
        /// Settings from the menu-bar item. `SettingsLink` opens the window without activating a menu-bar-only app,
        /// so it lands behind the window of whichever app is active, and once it is buried there choosing Settings
        /// again changes nothing: with no Dock icon and no entry in the app switcher, it cannot be reached at all.
        /// Here the app is activated and the window brought forward every time, and it floats above other apps'
        /// windows for as long as it is open, so losing the activation again cannot hide it.
        func showSettings(_ open: () -> Void) {
            NSApp.activate(ignoringOtherApps: true)
            open()
            raiseSettings(attempt: 0)
        }
        private func raiseSettings(attempt: Int) {
            guard let window = NSApp.windows.first(where: { $0.identifier?.rawValue.contains("Settings") == true }) else {
                // SwiftUI creates the window on a later turn of the run loop the first time.
                if attempt < 20 {
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) { [weak self] in self?.raiseSettings(attempt: attempt + 1) }
                }
                return
            }
            // A frame saved on a display that is gone (lid closed, iMac disconnected) can be off every screen.
            if !NSScreen.screens.contains(where: { $0.visibleFrame.intersects(window.frame) }) { window.center() }
            if Self.menuBarOnly { window.level = .floating }
            window.makeKeyAndOrderFront(nil)
            window.orderFrontRegardless()
            NSApp.activate(ignoringOtherApps: true)
        }
        func start() {
            userStopped = false
            retryDelay = 2
            retryAt = .distantPast
            refreshSession()
        }
        func stop() {
            userStopped = true
            session.stop()
            refreshSession()
        }
        private func refreshSession() {
            sessionTimer?.invalidate()
            sessionTimer = nil
            tick()
            let retrying = Self.menuBarOnly && !userStopped && !session.isActive
            guard session.isConnected || retrying else { return }
            let interval = session.isConnected ? 1 : max(1, retryAt.timeIntervalSinceNow)
            sessionTimer = Timer.scheduledTimer(withTimeInterval: interval, repeats: false) { [weak self] _ in
                MainActor.assumeIsolated { self?.refreshSession() }
            }
        }
        private func tick() {
            session.logPipeline()
            let connected = session.isConnected
            let keepAwake = connected && (UserDefaults.standard.object(forKey: "keepAwake") as? Bool ?? true)
            if keepAwake, awake == nil {
                awake = ProcessInfo.processInfo.beginActivity(
                    options: [.idleDisplaySleepDisabled, .idleSystemSleepDisabled, .userInitiated, .latencyCritical],
                    reason: "Sharing this Mac's screen with a DualScreen display")
            } else if !keepAwake, let activity = awake {
                ProcessInfo.processInfo.endActivity(activity)
                awake = nil
            }
            guard Self.menuBarOnly else { return }
            // A new display needs its code compared in the window; a trusted one connects without it.
            if session.phase == .comparing {
                if !pairingShown {
                    pairingShown = true
                    showWorkspace()
                }
            } else {
                pairingShown = false
            }
            if session.isActive {
                retryDelay = 2
                return
            }
            guard !userStopped, Date() >= retryAt else { return }
            // A refused Keychain read would prompt again on every retry: stop and let the user decide.
            if session.error == "identity.error" {
                userStopped = true
                showWorkspace()
                return
            }
            session.begin(host: true)
            retryAt = Date().addingTimeInterval(retryDelay)
            retryDelay = min(retryDelay * 2, 60)
        }
    }
    /// Hands the window's openWindow action and the window itself to the host delegate.
    private struct WorkspaceOpener: NSViewRepresentable {
        @Environment(\.openWindow) private var openWindow
        func makeNSView(context: Context) -> NSView {
            let view = NSView()
            let open = openWindow
            HostDelegate.shared?.openWorkspace = { open(id: "workspace") }
            DispatchQueue.main.async { [weak view] in
                if let window = view?.window { HostDelegate.shared?.adopt(window) }
            }
            return view
        }
        func updateNSView(_ nsView: NSView, context: Context) {}
    }
    struct NextSessionControls: View {
        @AppStorage(RetinaVideoViewer.allowPlainKey) private var allowCable = false
        @AppStorage("lowPower") private var limitFrames = false
        @AppStorage("retina.gpuEncodeMode") private var encoder = "efficient"

        var body: some View {
            VStack(alignment: .leading, spacing: 4) {
                Text("retina.transport")
                Picker("retina.transport", selection: $allowCable) {
                    Text("retina.tlsAlways").tag(false)
                    Text("retina.tlsCable").tag(true)
                }
                .labelsHidden()
                .frame(maxWidth: .infinity)
            }
            Picker("retina.captureRate", selection: $limitFrames) {
                Text(verbatim: "60 fps").tag(false)
                Text(verbatim: "30 fps").tag(true)
            }
            Picker("retina.encoder", selection: $encoder) {
                Text("retina.encoder.efficient").tag("efficient")
                Text("retina.encoder.adaptive").tag("adaptive")
                Text("retina.encoder.gpu").tag("always")
                Text(verbatim: "CPU").tag("off")
            }
        }
    }

    struct MenuStatus: View {
        @ObservedObject var model: SessionModel
        @Environment(\.openWindow) var openWindow
        @Environment(\.openSettings) private var openSettings
        @Environment(\.dismiss) private var dismiss
        /// 5K transmit depth; a change applies live to the running session (`SessionModel.applyRetinaDepth`).
        @AppStorage("retina.bitDepth") var bitDepth = 10
        /// 5K chroma / quality mode; applies live (`SessionModel.applyRetinaQuality`).
        @AppStorage(RetinaQualityMode.defaultsKey) var qualityMode = RetinaQualityMode.smart422.rawValue
        /// Statistics overlay on the display (`SessionModel.applyHUD`).
        @AppStorage("retina.hud") var hud = 0
        /// Tear-free presentation on the display (`SessionModel.applyVSync`).
        @AppStorage("retina.vsync") var vsync = false
        private var statusColor: Color {
            switch model.phase {
            case .connected: return .green
            case .connecting, .comparing, .searching, .listening: return .orange
            case .idle, .failed: return .secondary
            }
        }
        var body: some View {
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 8) {
                    Circle()
                        .fill(statusColor)
                        .frame(width: 8, height: 8)
                    Text(model.phase.title)
                        .font(.headline)
                    Spacer()
                    if !model.format.isEmpty {
                        Text(verbatim: model.format)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                }
                if !model.videoTransport.isEmpty {
                    LabeledContent("retina.activeTransport", value: model.videoTransport)
                        .font(.caption)
                }
                if model.hosting || HostDelegate.menuBarOnly {
                    Divider()
                    if model.peerSupportsBrightness {
                        DisplayBrightnessControl(model: model)
                    }
                    RemoteDisplayProfileControl(model: model)
                }
                Divider()
                VStack(alignment: .leading, spacing: 10) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("retina.mode")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Picker("retina.mode", selection: $qualityMode) {
                            Text("retina.mode.smart422").tag(RetinaQualityMode.smart422.rawValue)
                            Text("retina.mode.smart420").tag(RetinaQualityMode.smart420.rawValue)
                            Text("retina.mode.smart420LowBandwidth").tag(RetinaQualityMode.smart420LowBandwidth.rawValue)
                            Text("retina.mode.lossless444").tag(RetinaQualityMode.lossless444.rawValue)
                            Text("retina.mode.chroma422").tag(RetinaQualityMode.chroma422.rawValue)
                            Text("retina.mode.chroma420").tag(RetinaQualityMode.chroma420.rawValue)
                        }
                        .labelsHidden()
                        .pickerStyle(.menu)
                        .frame(maxWidth: .infinity)
                        .onChange(of: qualityMode) { _, _ in model.applyRetinaQuality() }
                    }
                    HStack {
                        Text("retina.depth")
                            .font(.subheadline)
                        Spacer()
                        Picker("retina.depth", selection: $bitDepth) {
                            Text("retina.depth.10").tag(10)
                            Text("retina.depth.8").tag(8)
                        }
                        .labelsHidden()
                        .pickerStyle(.menu)
                        .fixedSize()
                        .onChange(of: bitDepth) { _, _ in model.applyRetinaDepth() }
                    }
                    HStack {
                        Text("retina.hud")
                            .font(.subheadline)
                        Spacer()
                        Picker("retina.hud", selection: $hud) {
                            Text("retina.hud.off").tag(0)
                            Text("retina.hud.compact").tag(1)
                            Text("retina.hud.detail").tag(2)
                        }
                        .labelsHidden()
                        .pickerStyle(.menu)
                        .fixedSize()
                        .onChange(of: hud) { _, _ in model.applyHUD() }
                    }
                    Toggle("retina.vsync", isOn: Binding(
                        get: { vsync },
                        set: {
                            vsync = $0
                            model.applyVSync($0)
                        }
                    ))
                    .toggleStyle(.switch)
                    .controlSize(.small)
                    .font(.subheadline)
                    .help(Text("retina.vsync.help"))
                }
                Divider()
                Text("retina.nextConnection").font(.caption).foregroundStyle(.secondary)
                NextSessionControls().pickerStyle(.menu).controlSize(.small)
                Divider()
                VStack(spacing: 2) {
                    MenuActionRow("open.app", systemImage: "macwindow") {
                        if let host = HostDelegate.shared, HostDelegate.menuBarOnly {
                            host.showWorkspace()
                        } else {
                            NSApp.activate(ignoringOtherApps: true)
                            openWindow(id: "workspace")
                        }
                        dismiss()
                    }
                    if model.isActive {
                        MenuActionRow("stop", systemImage: "stop.circle") {
                            if let host = HostDelegate.shared, HostDelegate.menuBarOnly { host.stop() } else { model.stop() }
                        }
                    } else if HostDelegate.menuBarOnly {
                        MenuActionRow("start.host", systemImage: "play.circle") {
                            HostDelegate.shared?.start()
                        }
                    }
                    MenuActionRow("settings", systemImage: "gearshape") {
                        if let host = HostDelegate.shared { host.showSettings { openSettings() } } else { openSettings() }
                        dismiss()
                    }
                }
                Divider()
                MenuActionRow("quit", systemImage: "power") {
                    NSApp.terminate(nil)
                }
            }
            .padding(14)
            .frame(width: 316)
        }
    }
    private struct MenuActionRow: View {
        let title: LocalizedStringKey
        let systemImage: String
        let action: () -> Void
        @State private var hovering = false
        init(_ title: LocalizedStringKey, systemImage: String, action: @escaping () -> Void) {
            self.title = title
            self.systemImage = systemImage
            self.action = action
        }
        var body: some View {
            Button(action: action) {
                HStack(spacing: 8) {
                    Image(systemName: systemImage)
                        .frame(width: 16)
                        .foregroundStyle(.secondary)
                    Text(title)
                    Spacer()
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 5)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(
                    RoundedRectangle(cornerRadius: 6)
                        .fill(hovering ? Color.primary.opacity(0.08) : Color.clear)
                )
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .onHover { hovering = $0 }
        }
    }
#endif
extension SessionModel.Phase {
    var title: LocalizedStringKey {
        switch self {
        case .idle: return "state.idle"
        case .searching: return "state.searching"
        case .listening: return "state.listening"
        case .connecting: return "state.connecting"
        case .comparing: return "state.comparing"
        case .connected: return "state.connected"
        case .failed: return "state.failed"
        }
    }
}
