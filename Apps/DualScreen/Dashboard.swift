import Media
import Network
import SwiftUI
import Transport

struct Dashboard: View {
    @ObservedObject var model: SessionModel
    #if os(macOS)
        @State private var host = true
        @State private var tools = false
    #else
        let host = false
    #endif
    @State private var stats = false
    @State private var remotePanel = false
    @State private var relayAddress = ""
    @State private var files = false
    @State private var controlPad = false
    @State private var manual = false
    @State private var settings = false
    @State private var address = ""
    @State private var port = ""
    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack {
                Label("DualScreen", systemImage: "display.2").font(.title3.weight(.semibold))
                Spacer()
                #if os(macOS)
                    Button {
                        tools = true
                    } label: {
                        Image(systemName: "macwindow.on.rectangle")
                    }.buttonStyle(.borderless).accessibilityLabel(Text("studio"))
                        .sheet(isPresented: $tools) {
                            VStack(alignment: .trailing) {
                                Button("done") { tools = false }
                                StudioPanel(studio: model.studio)
                            }.padding(24)
                        }
                    if model.isConnected && !host {
                        Button {
                            model.showFloating()
                        } label: {
                            Image(systemName: "pip")
                        }.accessibilityLabel(Text("pip"))
                    }
                #endif
                Button {
                    stats = true
                } label: {
                    Image(systemName: "chart.xyaxis.line")
                }.buttonStyle(.borderless).accessibilityLabel(Text("statistics"))
                Button {
                    remotePanel = true
                } label: {
                    Image(systemName: "globe")
                }.buttonStyle(.borderless).accessibilityLabel(Text("remote"))
                Button {
                    files = true
                } label: {
                    Image(systemName: "folder")
                }.buttonStyle(.borderless).accessibilityLabel(Text("files"))
                Button {
                    settings = true
                } label: {
                    Image(systemName: "slider.horizontal.3")
                }
                .buttonStyle(.borderless).accessibilityLabel(Text("settings"))
            }
            HStack {
                Text(model.isConnected && !host ? "display" : "workspace").font(.largeTitle.bold())
                Spacer()
                #if os(macOS)
                    Picker("role", selection: $host) {
                        Text("computer").tag(true)
                        Text("display").tag(false)
                    }.labelsHidden().pickerStyle(.segmented).frame(width: 185).disabled(model.isActive)
                #endif
            }
            if model.isConnected && !host {
                ZStack {
                    StreamView(surface: model.surface)
                    #if !os(macOS)
                    if let p = model.cursor {
                        GeometryReader { geo in
                            Image(systemName: "cursorarrow").foregroundStyle(.white).shadow(radius: 1).position(
                                x: p.x * geo.size.width, y: p.y * geo.size.height)
                        }.allowsHitTesting(false)
                    }
                    #endif
                    InputSurface { model.link?.send($0) }
                }.aspectRatio(16 / 9, contentMode: .fit)
                    .background(.black).clipShape(RoundedRectangle(cornerRadius: 12))
                    .accessibilityLabel(Text("remote.display"))
            } else {
                ZStack(alignment: .bottomLeading) {
                    MonitorDiagram(connected: model.isConnected)
                    Label(model.phase.title, systemImage: model.isConnected ? "link" : "circle.dotted")
                        .font(.callout.weight(.medium)).foregroundStyle(.white).padding(18)
                }.frame(maxWidth: .infinity, minHeight: 135, maxHeight: 250)
                    .clipShape(RoundedRectangle(cornerRadius: 16))
            }
            #if os(macOS)
                if host && model.isConnected {
                    if model.peerSupportsBrightness {
                        DisplayBrightnessControl(model: model)
                    }
                    RemoteDisplayProfileControl(model: model)
                    Toggle("reverse.control", isOn: $controlPad)
                    if controlPad {
                        InputSurface { model.link?.send($0) }.frame(height: 70).background(
                            .quaternary, in: RoundedRectangle(cornerRadius: 8)
                        ).accessibilityLabel(Text("control.pad"))
                    }
                }
            #endif
            #if os(iOS)
                if model.isConnected {
                    Button {
                        NotificationCenter.default.post(name: .init("DualScreenKeyboard"), object: nil)
                    } label: {
                        Label("keyboard", systemImage: "keyboard")
                    }
                }
            #endif
            if model.cameraAvailable {
                StreamView(surface: model.cameraSurface).aspectRatio(16 / 9, contentMode: .fit).frame(maxHeight: 150)
                    .accessibilityLabel(Text("camera"))
            }
            if model.phase == .comparing {
                VStack(alignment: .leading, spacing: 8) {
                    Text("compare.codes").font(.headline)
                    Text(model.code).font(.system(.largeTitle, design: .monospaced).weight(.semibold)).textSelection(
                        .enabled)
                    HStack {
                        Button("match", action: model.confirm).buttonStyle(.borderedProminent)
                        Button("decline", action: model.decline)
                    }
                }
            } else {
                Text(host ? "host.instructions" : "display.instructions").font(.body).foregroundStyle(.secondary)
                if !model.isActive {
                    Button {
                        model.begin(host: host)
                    } label: {
                        Label(
                            host ? "start.host" : "find.computers",
                            systemImage: host ? "antenna.radiowaves.left.and.right" : "magnifyingglass")
                    }.buttonStyle(.borderedProminent).controlSize(.large)
                } else {
                    HStack {
                        if host, model.port != 0 {
                            Text("UDP \(String(model.port))").font(.system(.callout, design: .monospaced))
                        }
                        if !model.format.isEmpty { Text(verbatim: model.format).font(.callout.bold()) }
                        if model.frames > 0 { Text("\(model.frames) frames").font(.caption.monospacedDigit()) }
                        Spacer()
                        Button("stop", action: model.stop)
                    }
                    if !host && model.phase == .searching {
                        ForEach(model.nearby) { peer in
                            Button {
                                model.connect(peer.endpoint, name: peer.name)
                            } label: {
                                HStack {
                                    Image(systemName: "desktopcomputer")
                                    Text(verbatim: peer.name)
                                    Spacer()
                                    Image(systemName: "chevron.right")
                                }
                            }.buttonStyle(.bordered)
                        }
                        Button("manual.connect") { manual.toggle() }.buttonStyle(.borderless)
                        if manual {
                            HStack {
                                TextField("address", text: $address)
                                TextField("port", text: $port).frame(maxWidth: 75)
                                Button("connect") {
                                    if let number = UInt16(port), let nwPort = NWEndpoint.Port(rawValue: number) {
                                        model.connect(
                                            .hostPort(host: NWEndpoint.Host(address), port: nwPort), name: address)
                                    }
                                }.disabled(address.isEmpty || UInt16(port) == nil || UInt16(port) == 0)
                            }.textFieldStyle(.roundedBorder)
                        }
                    }
                }
            }
            if !model.error.isEmpty {
                Text(LocalizedStringKey(model.error)).font(.callout).foregroundStyle(.red).textSelection(.enabled)
            }
            Spacer(minLength: 0)
        }.padding(24)
            .sheet(isPresented: $stats) {
                VStack(alignment: .trailing) {
                    Button("done") { stats = false }
                    StatisticsPanel(model: model)
                }.padding(24)
            }
            .sheet(isPresented: $remotePanel) {
                VStack(alignment: .leading, spacing: 14) {
                    Text("remote").font(.title2.bold())
                    if host && model.isActive && model.port > 0 {
                        Button("map.port") { model.requestDirectRoute() }
                        if !model.mappedAddress.isEmpty { Text(verbatim: model.mappedAddress).textSelection(.enabled) }
                    } else if !model.remoteInvite.isEmpty {
                        Text("remote.share")
                        Text(verbatim: model.remoteInvite).font(.callout.monospaced()).textSelection(.enabled)
                        ShareLink(item: model.remoteInvite) {
                            Label("share.invite", systemImage: "square.and.arrow.up")
                        }
                    } else {
                        Text(host ? "relay.host.help" : "relay.client.help")
                        TextField(host ? "relay.server" : "relay.invite", text: $relayAddress).textFieldStyle(
                            .roundedBorder)
                        Button(host ? "create.invite" : "connect") {
                            model.remote(relayAddress, host: host, create: host)
                            if !host || model.remoteInvite.isEmpty { remotePanel = false }
                        }.disabled(relayAddress.isEmpty || model.isActive)
                    }
                    Button("done") { remotePanel = false }
                }.padding(24).frame(idealWidth: 430)
            }
            .sheet(isPresented: $files) {
                VStack(alignment: .trailing) {
                    Button("done") { files = false }
                    SharingTools(model: model, sharing: model.sharing)
                }.padding().frame(idealWidth: 460, idealHeight: 430)
            }
            .sheet(isPresented: $settings) {
                VStack(alignment: .trailing) {
                    Button("done") { settings = false }
                    Preferences(model: model)
                }.padding(24).frame(idealWidth: 410)
            }
            .onAppear { model.syncFrames() }
    }
}

/// Two monitor outlines illustrate the relationship between Computer and Display.
private struct MonitorDiagram: View {
    let connected: Bool
    var body: some View {
        Canvas { context, size in
            let box = CGRect(origin: .zero, size: size)
            context.fill(
                Path(box),
                with: .linearGradient(
                    Gradient(colors: [
                        Color(red: 0.07, green: 0.12, blue: 0.22),
                        Color(red: 0.14, green: 0.28, blue: 0.44),
                    ]), startPoint: .zero, endPoint: CGPoint(x: size.width, y: size.height)))
            let scale = min(size.width / 600, size.height / 225)
            context.translateBy(x: size.width / 2 - 235 * scale, y: size.height / 2 - 78 * scale)
            context.scaleBy(x: scale, y: scale)
            func monitor(_ rect: CGRect, _ color: Color) {
                let path = Path(roundedRect: rect, cornerRadius: 7)
                context.fill(path, with: .color(Color(red: 0.08, green: 0.14, blue: 0.23)))
                context.stroke(path, with: .color(color.opacity(0.75)), lineWidth: 2)
                let inner = rect.insetBy(dx: 7, dy: 7)
                context.fill(
                    Path(roundedRect: inner, cornerRadius: 3),
                    with: .linearGradient(
                        Gradient(colors: [color.opacity(0.40), color.opacity(0.05)]), startPoint: inner.origin,
                        endPoint: CGPoint(x: inner.maxX, y: inner.maxY)))
                var stand = Path()
                stand.move(to: CGPoint(x: rect.midX, y: rect.maxY))
                stand.addLine(to: CGPoint(x: rect.midX, y: rect.maxY + 12))
                stand.move(to: CGPoint(x: rect.midX - 18, y: rect.maxY + 13))
                stand.addLine(to: CGPoint(x: rect.midX + 18, y: rect.maxY + 13))
                context.stroke(stand, with: .color(color.opacity(0.6)), lineWidth: 2)
            }
            monitor(CGRect(x: 16, y: 0, width: 214, height: 121), .cyan)
            monitor(CGRect(x: 267, y: 31, width: 176, height: 100), Color(red: 0.67, green: 0.81, blue: 1))
            var line = Path()
            line.move(to: CGPoint(x: 231, y: 77))
            line.addLine(to: CGPoint(x: 266, y: 77))
            context.stroke(
                line, with: .color(connected ? .mint : .white.opacity(0.5)),
                style: .init(lineWidth: 2, dash: connected ? [] : [3, 4]))
        }.accessibilityHidden(true)
    }
}

#if os(macOS)
    struct RemoteDisplayProfileControl: View {
        @ObservedObject var model: SessionModel

        private var value: Text {
            guard model.isConnected else { return Text("retina.profile.disconnected") }
            if model.pendingProfile != nil { return Text("retina.profile.applying") }
            guard let state = model.peerProfiles, !state.displayID.isEmpty else { return Text("retina.profile.unavailable") }
            if state.isDefault { return Text("retina.profile.default") }
            if let current = state.profiles.first(where: { $0.id == state.currentID }) { return Text(verbatim: current.name) }
            return Text("retina.profile.select")
        }

        var body: some View {
            VStack(alignment: .leading, spacing: 4) {
                Text("retina.profile").font(.caption).foregroundStyle(.secondary)
                Menu {
                    if let state = model.peerProfiles {
                        Button { model.setRemoteProfile(nil, displayID: state.displayID) } label: {
                            if state.isDefault { Label("retina.profile.default", systemImage: "checkmark") }
                            else { Text("retina.profile.default") }
                        }
                        if !state.profiles.isEmpty { Divider() }
                        ForEach(state.profiles) { profile in
                            Button { model.setRemoteProfile(profile.id, displayID: state.displayID) } label: {
                                if !state.isDefault && profile.id == state.currentID {
                                    Label { Text(verbatim: profile.name) } icon: { Image(systemName: "checkmark") }
                                } else {
                                    Text(verbatim: profile.name)
                                }
                            }
                        }
                    }
                } label: {
                    value.lineLimit(1).frame(maxWidth: .infinity, alignment: .leading)
                }
                .disabled(!model.isConnected || model.peerProfiles?.displayID.isEmpty != false || model.pendingProfile != nil)
                .accessibilityLabel(Text("retina.profile"))
                .accessibilityValue(value)
                if let error = model.profileError {
                    Text(verbatim: error).font(.caption).foregroundStyle(.secondary)
                }
            }
            .onAppear { model.requestRemoteProfiles() }
        }
    }

    struct DisplayBrightnessControl: View {
        @ObservedObject var model: SessionModel
        var body: some View {
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Label("retina.brightness", systemImage: "sun.max.fill")
                        .font(.subheadline.weight(.medium))
                    Spacer()
                    Text("\(Int((model.peerBrightness * 100).rounded()))%")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                HStack(spacing: 8) {
                    Button {
                        model.stepRemoteBrightness(by: -0.1)
                    } label: {
                        Image(systemName: "sun.min")
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(Text("retina.brightness.down"))
                    Slider(
                        value: Binding(
                            get: { max(DisplayBrightness.minimumInteractive, model.peerBrightness) },
                            set: { model.setRemoteBrightness($0) }
                        ),
                        in: DisplayBrightness.minimumInteractive...1.0,
                        onEditingChanged: { editing in
                            if !editing { model.setRemoteBrightness(model.peerBrightness, immediate: true) }
                        }
                    )
                    Button {
                        model.stepRemoteBrightness(by: 0.1)
                    } label: {
                        Image(systemName: "sun.max")
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(Text("retina.brightness.up"))
                }
            }
        }
    }
#endif

struct Preferences: View {
    @ObservedObject var model: SessionModel
    @AppStorage("allowInput") var allowInput = false
    @AppStorage("saveStats") var saveStats = false
    @AppStorage("betaUpdates") var betaUpdates = false
    #if os(macOS)
    @AppStorage("retina.maximum") var maximumQuality = RetinaPanel.preferred
    @AppStorage("retina.bitDepth") var bitDepth = 10
    @AppStorage(RetinaQualityMode.defaultsKey) var qualityMode = RetinaQualityMode.smart422.rawValue
    @AppStorage("retina.hud") var hud = 0
    @AppStorage("retina.vsync") var vsync = false
    #endif
    @AppStorage("uhd") var uhd = false
    @AppStorage("mirror") var mirror = false
    @AppStorage("syncDisplayPower") var syncDisplayPower = false
    @AppStorage("lowPower") var lowPower = false
    @AppStorage("shareCamera") var shareCamera = false
    @AppStorage("shareMic") var shareMic = false
    @AppStorage("sendSound") var sound = false
    var body: some View {
        Form {
            #if os(macOS)
                if Updates.shared.controller != nil {
                    Section("updates") {
                        Toggle("beta.updates", isOn: $betaUpdates)
                        Button("check.updates") { Updates.shared.check() }
                    }
                }
                Section("input") {
                    Toggle("allow.input", isOn: $allowInput).onChange(of: allowInput) { _, new in
                        if new {
                            let opts = ["AXTrustedCheckOptionPrompt": true] as CFDictionary
                            _ = AXIsProcessTrustedWithOptions(opts)
                        } else {
                            model.poster.release()
                        }
                    }
                }
                if model.hosting {
                    Section("remote.display") {
                        if model.peerSupportsBrightness { DisplayBrightnessControl(model: model) }
                        RemoteDisplayProfileControl(model: model)
                    }
                }
                Section("next.session") {
                    Toggle("retina.quality", isOn: $maximumQuality).help(Text("retina.keys"))
                    Picker("retina.mode", selection: $qualityMode) {
                        Text("retina.mode.smart422").tag(RetinaQualityMode.smart422.rawValue)
                        Text("retina.mode.smart420").tag(RetinaQualityMode.smart420.rawValue)
                        Text("retina.mode.smart420LowBandwidth").tag(RetinaQualityMode.smart420LowBandwidth.rawValue)
                        Text("retina.mode.lossless444").tag(RetinaQualityMode.lossless444.rawValue)
                        Text("retina.mode.chroma422").tag(RetinaQualityMode.chroma422.rawValue)
                        Text("retina.mode.chroma420").tag(RetinaQualityMode.chroma420.rawValue)
                    }
                    .onChange(of: qualityMode) { _, _ in model.applyRetinaQuality() }
                    Picker("retina.depth", selection: $bitDepth) {
                        Text("retina.depth.10").tag(10)
                        Text("retina.depth.8").tag(8)
                    }
                    .onChange(of: bitDepth) { _, _ in model.applyRetinaDepth() }
                    Toggle("retina.vsync", isOn: Binding(
                        get: { vsync },
                        set: {
                            vsync = $0
                            model.applyVSync($0)
                        }
                    ))
                    .help(Text("retina.vsync.help"))
                    Toggle("cable.uhd", isOn: $uhd)
                    Toggle("mirror", isOn: $mirror)
                        .disabled(model.native5KActive)
                    if model.native5KActive { Text("retina.extendedOnly").font(.caption) }
                    NextSessionControls()
                    Toggle("sync.display.power", isOn: $syncDisplayPower)
                    Toggle("sound", isOn: $sound)
                }
            #endif
            Section("display") {
                Toggle("share.mic", isOn: $shareMic)
                Toggle("share.camera", isOn: $shareCamera)
                #if os(macOS)
                    Button("activate.camera") {
                        model.cameraInstaller.report = { if model.error != $0 { model.error = $0 } }
                        model.cameraInstaller.activate()
                    }
                #endif
            }
            Section("statistics") {
                #if os(macOS)
                    Picker("retina.hud", selection: $hud) {
                        Text("retina.hud.off").tag(0)
                        Text("retina.hud.compact").tag(1)
                        Text("retina.hud.detail").tag(2)
                    }
                    .onChange(of: hud) { _, _ in model.applyHUD() }
                #endif
                Toggle("save.stats", isOn: $saveStats).onChange(of: saveStats) { _, enabled in
                    if !enabled { model.clearMeasurements() }
                }
            }
            Section("trust") {
                Text("\(model.trusted.count) trusted")
                Button("forget", role: .destructive, action: model.forget).disabled(model.trusted.isEmpty)
            }
        }.formStyle(.grouped)
    }
}
