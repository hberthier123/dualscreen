import Combine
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
        private var retryAt = Date.distantPast, retryDelay: TimeInterval = 2
        private var pairingShown = false
        override init() {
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
            // The pointer event tap and iMac control both need Accessibility. A grant made for an older build can
            // carry that build's cdhash and silently stop matching after a rebuild: ask again when it does.
            let trusted = AXIsProcessTrusted()
            Self.log("accessibility \(trusted ? "trusted" : "not trusted, prompting")")
            if !trusted { _ = AXIsProcessTrustedWithOptions(["AXTrustedCheckOptionPrompt": true] as CFDictionary) }
            Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
                MainActor.assumeIsolated { self?.tick() }
            }
            tick()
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
            } else {
                openWorkspace?()
            }
        }
        func start() {
            userStopped = false
            retryDelay = 2
            retryAt = .distantPast
            tick()
        }
        func stop() {
            userStopped = true
            session.stop()
        }
        private func tick() {
            session.logPipeline()
            let connected = session.isConnected
            if connected, awake == nil, UserDefaults.standard.object(forKey: "keepAwake") as? Bool ?? true {
                awake = ProcessInfo.processInfo.beginActivity(
                    options: [.idleDisplaySleepDisabled, .idleSystemSleepDisabled, .userInitiated],
                    reason: "Sharing this Mac's screen with a DualScreen display")
            } else if !connected, let activity = awake {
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
    struct MenuStatus: View {
        @ObservedObject var model: SessionModel
        @Environment(\.openWindow) var openWindow
        /// 5K transmit depth; a change applies live to the running session (`SessionModel.applyRetinaDepth`).
        @AppStorage("retina.bitDepth") var bitDepth = 10
        var body: some View {
            Text(model.phase.title)
            Picker("retina.depth", selection: $bitDepth) {
                Text("retina.depth.10").tag(10)
                Text("retina.depth.8").tag(8)
            }
            .onChange(of: bitDepth) { _, _ in model.applyRetinaDepth() }
            Button("open.app") {
                if let host = HostDelegate.shared, HostDelegate.menuBarOnly {
                    host.showWorkspace()
                } else {
                    NSApp.activate(ignoringOtherApps: true)
                    openWindow(id: "workspace")
                }
            }
            if model.isActive {
                Button("stop") {
                    if let host = HostDelegate.shared, HostDelegate.menuBarOnly { host.stop() } else { model.stop() }
                }
            } else if HostDelegate.menuBarOnly {
                Button("start.host") { HostDelegate.shared?.start() }
            }
            SettingsLink { Text("settings") }
            Divider()
            Button("quit") { NSApp.terminate(nil) }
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
