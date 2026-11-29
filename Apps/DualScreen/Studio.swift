#if os(macOS)
    import AVFoundation
    import CoreImage
    import DesktopCapture
    import ImageIO
    import ScreenCaptureKit
    import SwiftUI
    import UniformTypeIdentifiers
    import Vision

    @MainActor final class Studio: ObservableObject {
        @Published var image: NSImage?
        @Published var strokes = [[CGPoint]]()
        @Published var notice = ""
        @Published var recording = false
        private var capture: DesktopStream?, movie: MovieWriter?
        private var gifTimer: Task<Void, Never>?
        let windows = WindowTools()
        func snap() async {
            do {
                let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
                guard let d = content.displays.first(where: { $0.displayID == CGMainDisplayID() }) else {
                    throw CaptureError.displayUnavailable
                }
                let config = SCStreamConfiguration()
                let mode = CGDisplayCopyDisplayMode(d.displayID)
                config.width = mode?.pixelWidth ?? d.width
                config.height = mode?.pixelHeight ?? d.height
                let cg = try await SCScreenshotManager.captureImage(
                    contentFilter: SCContentFilter(display: d, excludingWindows: []), configuration: config)
                image = NSImage(cgImage: cg, size: NSSize(width: cg.width, height: cg.height))
                strokes = []
            } catch { notice = error.localizedDescription }
        }
        func ocr() {
            guard let cg = image?.cgImage(forProposedRect: nil, context: nil, hints: nil) else { return }
            Task {
                do {
                    let request = VNRecognizeTextRequest()
                    request.recognitionLevel = .accurate
                    request.usesLanguageCorrection = true
                    try await Task.detached { try VNImageRequestHandler(cgImage: cg).perform([request]) }.value
                    let text =
                        request.results?.compactMap { $0.topCandidates(1).first?.string }.joined(separator: "\n") ?? ""
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(text, forType: .string)
                } catch { notice = error.localizedDescription }
            }
        }
        func save() {
            guard let image, let original = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
                notice = "save.failed"
                return
            }
            let panel = NSSavePanel()
            panel.allowedContentTypes = [.png]
            panel.nameFieldStringValue = "DualScreen.png"
            guard panel.runModal() == .OK, let url = panel.url else { return }
            let size = CGSize(width: original.width, height: original.height)
            guard
                let ctx = CGContext(
                    data: nil, width: original.width, height: original.height, bitsPerComponent: 8, bytesPerRow: 0,
                    space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
            else { notice = "save.failed"; return }
            ctx.draw(original, in: CGRect(origin: .zero, size: size))
            ctx.setStrokeColor(NSColor.systemOrange.cgColor)
            ctx.setLineWidth(size.width / 250)
            ctx.setLineCap(.round)
            for stroke in strokes {
                for (i, p) in stroke.enumerated() {
                    let q = CGPoint(x: p.x * size.width, y: (1 - p.y) * size.height)
                    if i == 0 { ctx.move(to: q) } else { ctx.addLine(to: q) }
                }
                ctx.strokePath()
            }
            guard let cg = ctx.makeImage(),
                let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)
            else { notice = "save.failed"; return }
            CGImageDestinationAddImage(dest, cg, nil)
            if !CGImageDestinationFinalize(dest) { notice = "save.failed" }
        }
        func record(gif: Bool) async {
            guard capture == nil else { return }
            let panel = NSSavePanel()
            panel.allowedContentTypes = [gif ? .gif : .mpeg4Movie]
            panel.nameFieldStringValue = gif ? "DualScreen.gif" : "DualScreen.mp4"
            guard panel.runModal() == .OK, let url = panel.url else { return }
            do {
                let movie = try MovieWriter(url: url, gif: gif)
                let c = DesktopStream(
                    frame: { movie.append($0, time: $1) }, audio: { _ in },
                    stopped: { [weak self] e in
                        Task { @MainActor in
                            self?.notice = e.localizedDescription
                            await self?.finish()
                        }
                    })
                self.movie = movie
                capture = c
                try await c.start(extend: false, width: 1920, height: 1080, fps: gif ? 10 : 60, sound: false)
                recording = true
                if gif {
                    gifTimer = Task {
                        try? await Task.sleep(nanoseconds: 30_000_000_000)
                        if !Task.isCancelled { await self.finish() }
                    }
                }
            } catch {
                notice = error.localizedDescription
                capture = nil
                movie = nil
                recording = false
            }
        }
        func finish() async {
            guard let c = capture, let m = movie else { return }
            gifTimer?.cancel()
            gifTimer = nil
            capture = nil
            movie = nil
            recording = false
            let end = CMClockGetTime(CMClockGetHostTimeClock())
            await c.stop()
            do {
                let drops = try await m.finish(at: end)
                notice = m.url.lastPathComponent + " · " + String(localized: "dropped") + " " + String(drops)
            } catch { notice = error.localizedDescription }
        }
    }

    struct StudioPanel: View {
        @ObservedObject var studio: Studio
        @AppStorage("window.shortcuts") var shortcuts = false
        @State private var drawing = false
        var body: some View {
            VStack(alignment: .leading, spacing: 14) {
                Text("studio").font(.title2.bold())
                HStack {
                    Button("screenshot") { Task { await studio.snap() } }
                    Button("copy.text") { studio.ocr() }.disabled(studio.image == nil)
                    Button("save.png") { studio.save() }.disabled(studio.image == nil)
                }
                if let image = studio.image {
                    GeometryReader { geo in
                        ZStack {
                            Image(nsImage: image).resizable()
                            Canvas { ctx, size in
                                for stroke in studio.strokes {
                                    var p = Path()
                                    for (i, point) in stroke.enumerated() {
                                        let xy = CGPoint(x: point.x * size.width, y: point.y * size.height)
                                        if i == 0 { p.move(to: xy) } else { p.addLine(to: xy) }
                                    }
                                    ctx.stroke(p, with: .color(.orange), lineWidth: size.width / 250)
                                }
                            }
                        }.gesture(
                            DragGesture(minimumDistance: 0).onChanged { v in
                                if !drawing {
                                    studio.strokes.append([])
                                    drawing = true
                                }
                                studio.strokes[studio.strokes.count - 1].append(
                                    CGPoint(x: v.location.x / geo.size.width, y: v.location.y / geo.size.height))
                            }.onEnded { _ in drawing = false })
                    }.aspectRatio(image.size.width / image.size.height, contentMode: .fit).frame(maxHeight: 230)
                }
                HStack {
                    if studio.recording {
                        Button("stop.record") { Task { await studio.finish() } }
                    } else {
                        Button("record.movie") { Task { await studio.record(gif: false) } }
                        Button("record.gif") { Task { await studio.record(gif: true) } }
                    }
                }
                Divider()
                Toggle("window.shortcuts", isOn: $shortcuts).onChange(of: shortcuts) { _, enabled in
                    if enabled { studio.windows.installShortcuts() } else { studio.windows.uninstall() }
                }
                HStack {
                    Button("save.workspace") { studio.windows.save() }
                    Button("restore.workspace") { studio.windows.restore() }
                }
                if !studio.notice.isEmpty { Text(LocalizedStringKey(studio.notice)).font(.callout) }
            }.onAppear { studio.windows.status = { studio.notice = $0 } }.frame(minWidth: 410)
        }
    }
#endif
