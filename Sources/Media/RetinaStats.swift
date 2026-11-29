#if os(macOS)
    import CoreGraphics
    import CoreText
    import CoreVideo
    import Foundation
    import Metal

    /// What the 5K host tells the display once a second, so the statistics overlay on the display can show the whole
    /// delay of a frame and not only the display's half. Every value is a duration measured on one Mac: the two
    /// clocks are never compared.
    public struct RetinaHostReport: Codable, Equatable {
        /// A display that announces this understands the reports, the overlay switch (`hudAction`), and the vsync switch (`vsyncAction`).
        public static let capability = "retina.stats.v1"
        private static let prefix = capability + " "
        private static let hudPrefix = "retina.hud."
        private static let vsyncPrefix = "retina.vsync."
        private static let brightnessPrefix = "retina.brightness.state."
        /// Captures handed to the channel, replaced by a newer capture before encoding (dropped), encoded, found
        /// unchanged, and frames sent, with their bytes.
        public var captured = 0, superseded = 0, encoded = 0, unchanged = 0, sent = 0, bytes = 0
        /// Medians over the interval in microseconds (-1: no sample): capture waiting for the encoder, encode,
        /// encoded frame waiting for the socket, write + acknowledgement.
        public var wait = -1, encode = -1, queued = -1, ack = -1
        /// Per sent frame: its number and the microseconds it spent on the host, from the capture being delivered
        /// to the first byte being written.
        public var numbers = [UInt64](), host = [Int]()
        /// Per sent frame, or empty when the capture carries no display time: microseconds between that display
        /// time and the delivery. Negative when macOS hands the frame over before the vsync it is meant for.
        public var lead = [Int]()
        public var quality: RetinaQualityMode?
        public var chromaStrips: Int?
        enum CodingKeys: String, CodingKey {
            case quality, chromaStrips
            case captured = "c", superseded = "x", encoded = "e", unchanged = "u", sent = "s", bytes = "b"
            case wait = "w", encode = "enc", queued = "q", ack = "a", numbers = "n", host = "h", lead = "l"
        }
        public init() {}
        public init(_ stats: RetinaPipelineStats, quality: RetinaQualityMode? = nil) {
            self.quality = quality
            if quality != nil { chromaStrips = stats.chromaStrips }
            func median(_ v: [Double]) -> Int {
                guard !v.isEmpty else { return -1 }
                return Int((v.sorted()[(v.count - 1) / 2] * 1000).rounded())
            }
            captured = stats.offered
            superseded = stats.superseded
            encoded = stats.encoded
            unchanged = stats.unchanged
            sent = stats.sent
            bytes = stats.bytes
            wait = median(stats.waitMs)
            encode = median(stats.encodeMs)
            queued = median(stats.queuedMs)
            ack = median(stats.transmitMs)
            // A stalled timer delivers several seconds at once: the newest frames are the ones still worth pairing.
            let count = min(stats.frameNumbers.count, stats.hostMs.count, stats.leadMs.count)
            let first = max(0, count - Self.maximumFrames)
            func micros(_ ms: Double) -> Int { Int((max(-10_000, min(10_000, ms)) * 1000).rounded()) }
            numbers = Array(stats.frameNumbers[first..<count])
            host = stats.hostMs[first..<count].map { micros($0.isFinite ? $0 : 0) }
            if stats.leadMs[first..<count].allSatisfy({ $0.isFinite }) { lead = stats.leadMs[first..<count].map(micros) }
        }
        static let maximumFrames = 600
        /// The control message that carries this report.
        public var action: String? {
            guard let data = try? JSONEncoder().encode(self), let text = String(data: data, encoding: .utf8),
                  text.utf8.count + Self.prefix.utf8.count <= 60_000
            else { return nil }
            return Self.prefix + text
        }
        public init?(action: String) {
            guard action.hasPrefix(Self.prefix), action.utf8.count <= 65_536,
                  let report = try? JSONDecoder().decode(Self.self, from: Data(action.dropFirst(Self.prefix.count).utf8)),
                  report.numbers.count == report.host.count, report.numbers.count <= 4 * Self.maximumFrames,
                  report.lead.isEmpty || report.lead.count == report.numbers.count
            else { return nil }
            self = report
        }
        /// Host to display: statistics overlay off (0), frame rate and delay (1), or with the stages (2).
        public static func hudAction(_ mode: Int) -> String { hudPrefix + String(min(2, max(0, mode))) }
        public static func hudMode(action: String) -> Int? {
            guard action.hasPrefix(hudPrefix), let mode = Int(action.dropFirst(hudPrefix.count)), (0...2).contains(mode)
            else { return nil }
            return mode
        }
        /// Host to display: tear-free presentation off (false) or on (true).
        public static func vsyncAction(_ enabled: Bool) -> String { vsyncPrefix + (enabled ? "1" : "0") }
        public static func vsyncEnabled(action: String) -> Bool? {
            guard action.hasPrefix(vsyncPrefix) else { return nil }
            switch action.dropFirst(vsyncPrefix.count) {
            case "1": return true
            case "0": return false
            default: return nil
            }
        }
        /// Display to host: remote backlight control is available and its current level is `level` (0...1).
        public static func brightnessStateAction(_ level: Double) -> String {
            let clamped = DisplayBrightness.clamp(level)
            return brightnessPrefix + String(format: "%.4f", locale: Locale(identifier: "en_US_POSIX"), clamped)
        }
        public static func brightnessState(action: String) -> Double? {
            guard action.hasPrefix(brightnessPrefix) else { return nil }
            let raw = action.dropFirst(brightnessPrefix.count)
            guard !raw.isEmpty, let value = Double(raw), value.isFinite, (0.0...1.0).contains(value) else { return nil }
            return value
        }
    }

    /// Adds up the two halves of each frame's delay by frame number: the host's (`RetinaHostReport.host`) and the
    /// display's (header received to the frame being on the panel). Whichever half arrives second completes the
    /// pair, so the frames shown just before a report are not lost. Not thread-safe: the display uses it on the
    /// main thread.
    public struct RetinaDelayMeter {
        /// One frame, in milliseconds. `lead` as in `RetinaHostReport.lead` (nil: unknown).
        public struct Delay: Equatable {
            public let host: Double, display: Double, lead: Double?
            /// From macOS handing the capture to the host until the frame is on the display's panel.
            public var total: Double { host + display }
        }
        private var shownHalf = [UInt64: (ms: Double, at: Double)]()
        private var hostHalf = [UInt64: (ms: Double, lead: Double?, at: Double)]()
        private var done = [Delay]()
        /// Halves older than this (seconds) never found their pair: a frame replaced before it was presented.
        static let patience = 4.0
        public init() {}
        public mutating func shown(number: UInt64, displayMs: Double, now: Double) {
            if let half = hostHalf.removeValue(forKey: number) {
                done.append(Delay(host: half.ms, display: displayMs, lead: half.lead))
            } else {
                shownHalf[number] = (displayMs, now)
            }
            prune(now)
        }
        public mutating func add(_ report: RetinaHostReport, now: Double) {
            for (i, number) in report.numbers.enumerated() {
                let ms = Double(report.host[i]) / 1000
                let lead = report.lead.isEmpty ? nil : Double(report.lead[i]) / 1000
                if let half = shownHalf.removeValue(forKey: number) {
                    done.append(Delay(host: ms, display: half.ms, lead: lead))
                } else {
                    hostHalf[number] = (ms, lead, now)
                }
            }
            prune(now)
        }
        /// The frames completed since the last call.
        public mutating func take() -> [Delay] {
            defer { done.removeAll(keepingCapacity: true) }
            return done
        }
        /// A new channel numbers its frames from the start again.
        public mutating func reset() {
            shownHalf.removeAll()
            hostHalf.removeAll()
            done.removeAll()
        }
        private mutating func prune(_ now: Double) {
            if shownHalf.count > 256 { shownHalf = shownHalf.filter { now - $0.value.at < Self.patience } }
            if hostHalf.count > 256 { hostHalf = hostHalf.filter { now - $0.value.at < Self.patience } }
        }
    }

    /// Responsive sliding-window FPS estimator for the viewer HUD (macOS 10.15+ safe).
    /// Measures active motion bursts over a 0.6 s window so ramp-up reflects real cadence within ~200 ms instead of
    /// lagging through a coarse 1.0 s counter bucket.
    public struct RetinaFPSMeter {
        private var times = [Double]()
        public init() {}
        public mutating func reset() { times.removeAll(keepingCapacity: true) }
        public mutating func record(at now: Double) {
            times.append(now)
            prune(now)
        }
        public mutating func fps(at now: Double) -> Double {
            prune(now)
            guard let newest = times.last, now - newest <= 0.35 else { return 0.0 }
            var start = times.count - 1
            while start > 0 && (times[start] - times[start - 1]) <= 0.10 {
                start -= 1
            }
            let burstCount = times.count - start
            if burstCount >= 4 {
                let span = newest - times[start]
                if span >= 0.04 {
                    return min(60.0, Double(burstCount - 1) / span)
                }
            }
            return Double(times.count) / 0.6
        }
        private mutating func prune(_ now: Double) {
            times.removeAll { now - $0 > 0.6 }
        }
    }

    /// One second of the display's own numbers plus what the host reported, and the overlay's text for them.
    /// A whole delay runs from macOS handing the capture to the host until the frame is on the display's panel; the
    /// time the first bytes of a frame spend on the cable between the two halves (well under a millisecond) is in
    /// neither.
    public struct RetinaHUDContent {
        /// Length of the interval in seconds; frames received and frames confirmed on the panel in it; bytes received.
        public var elapsed = 1.0, received = 0, shown = 0, payload = 0
        /// Optional responsive FPS estimate for the HUD headline (nil falls back to `shown / elapsed`).
        public var displayFPS: Double? = nil
        /// Per frame, milliseconds: header received to the panel, and its parts (reading the frame off the link,
        /// decoding it, and from decoded to the panel).
        public var displayMs = [Double](), receiveMs = [Double](), decodeMs = [Double](), showMs = [Double]()
        /// Frames whose two halves were paired in the interval.
        public var delays = [RetinaDelayMeter.Delay]()
        /// The host's latest report if it is recent, and whether this host has ever sent one (an older host never does).
        public var report: RetinaHostReport?, hostReports = false
        /// Link and picture format, shown as they are.
        public var route = "", format = "", resolution = ""
        public var viewerDrops: Int?
        public init() {}
        private static func mid(_ values: [Double], _ p: Double = 0.5) -> Double? {
            guard !values.isEmpty else { return nil }
            let sorted = values.sorted()
            return sorted[min(sorted.count - 1, Int(Double(sorted.count - 1) * p))]
        }
        private static func text(_ value: Double?, _ format: String = "%.1f") -> String {
            value.map { String(format: format, $0) } ?? "—"
        }
        private var totals: [Double] { delays.map(\.total) }
        /// The same frames against the Mac's own vsync: a capture's lead is negative when macOS delivers the frame
        /// before the vsync it is meant for.
        private var fromVsync: [Double] { delays.compactMap { delay in delay.lead.map { delay.total + $0 } } }
        /// The first line is the headline (frame rate and delay), which is all the compact overlay shows.
        /// `label` turns a key and its values into text (the app's localised format strings).
        public func lines(_ label: (String, [String]) -> String) -> [RetinaHUD.Line] {
            let mid = Self.mid, text = Self.text
            func micros(_ value: Int) -> String { text(value >= 0 ? Double(value) / 1000 : nil, "%.1f") }
            var tone = RetinaHUD.Tone.plain
            if let report, report.captured > 0 {
                // What the host captured and found changed should all reach the panel. The two Macs' seconds do not
                // line up, so a frame or two of difference is not a loss.
                let expected = report.captured - report.unchanged, missing = expected - shown
                tone = missing <= max(2, expected * 7 / 100) ? .good : (missing <= max(3, expected / 5) ? .warn : .bad)
            }
            let shownFPS = displayFPS ?? (Double(shown) / max(0.001, elapsed))
            var headline = [RetinaHUD.Span(String(format: "%.0f fps", shownFPS), tone), RetinaHUD.Span("   ")]
            var lines = [RetinaHUD.Line]()
            if let p50 = mid(totals, 0.5) {
                headline.append(.init(text(p50, "%.1f") + " ms", p50 <= 20 ? .good : (p50 <= 33 ? .warn : .bad)))
                lines.append(.init([.init(label("hud.delay", [text(p50, "%.1f"), text(mid(totals, 0.95), "%.1f"), text(totals.max(), "%.1f")]))]))
            } else if !hostReports, let own = mid(displayMs, 0.5) {
                // No statistics from the host: the display's half alone is a lower bound.
                headline.append(.init("≥" + text(own, "%.1f") + " ms"))
                lines.append(.init([.init(label("hud.delay.display", [text(own, "%.1f"), text(mid(displayMs, 0.95), "%.1f")]))]))
            } else {
                headline.append(.init("—", .dim))
                lines.append(.init([.init(label("hud.delay.none", []), .dim)]))
            }
            if let report {
                let onMac = mid(delays.map(\.host), 0.5) ?? mid(report.host.map { Double($0) / 1000 }, 0.5)
                lines.append(.init([.init(label("hud.mac", [text(onMac, "%.1f"), micros(report.wait), micros(report.encode), micros(report.queued)]))]))
            } else {
                lines.append(.init([.init(label(hostReports ? "hud.mac.silent" : "hud.mac.none", []), .dim)]))
            }
            lines.append(.init([.init(label("hud.display", [text(mid(displayMs, 0.5), "%.1f"), text(mid(receiveMs, 0.5), "%.1f"),
                                                            text(mid(decodeMs, 0.5), "%.1f"), text(mid(showMs, 0.5), "%.1f")]))]))
            if let report {
                lines.append(.init([.init(label("hud.frames", [String(report.captured), String(report.sent), String(shown),
                                                               String(report.superseded)]), .dim)]))
            } else {
                lines.append(.init([.init(label("hud.frames.display", [String(received), String(shown)]), .dim)]))
            }
            if let viewerDrops { lines.append(.init([.init(label("hud.viewerDrops", [String(viewerDrops)]), .dim)])) }
            if !resolution.isEmpty { lines.append(.init([.init(resolution, .dim)])) }
            if let quality = report?.quality, let chroma = report?.chromaStrips {
                lines.append(.init([.init(label("hud.chroma", [label("retina.mode." + quality.rawValue, []), String(chroma)]), .dim)]))
            }
            let link = label("hud.link", [text(received > 0 ? Double(payload) / Double(received) / 1e6 : nil, "%.2f"),
                                          text(Double(payload) * 8e-6 / max(0.001, elapsed), "%.0f")])
            lines.append(.init([.init(([link] + [route, format].filter { !$0.isEmpty }).joined(separator: " · "), .dim)]))
            if let ahead = mid(fromVsync, 0.5) { lines.append(.init([.init(label("hud.vsync", [text(ahead, "%+.1f")]), .dim)])) }
            return [RetinaHUD.Line(headline, large: true)] + lines
        }
        /// Appended to the display's log line of the second when whole delays are known.
        public var logSuffix: String {
            guard !delays.isEmpty else { return "" }
            let mid = Self.mid, text = Self.text
            return " | delay ms p50 \(text(mid(totals, 0.5), "%.1f")) p95 \(text(mid(totals, 0.95), "%.1f")) max \(text(totals.max(), "%.1f")) (n=\(delays.count))"
                + " | mac ms p50 \(text(mid(delays.map(\.host), 0.5), "%.1f")) | display ms p50 \(text(mid(delays.map(\.display), 0.5), "%.1f"))"
                + " | after mac vsync ms p50 \(text(mid(fromVsync, 0.5), "%+.1f"))"
        }
    }

    /// The statistics overlay of the 5K display, drawn into the frame itself: a small box of text rasterised off the
    /// main thread when its text changes (about once a second) and copied into the drawable by the command buffer
    /// that draws the picture. A view or a layer above the picture would be simpler, but it would put a second
    /// surface over the Metal layer for the window server to composite on every frame, which is what the hardware
    /// pointer was introduced to avoid; this way the overlay costs one small copy per frame and no extra surface.
    public final class RetinaHUD: @unchecked Sendable {
        public enum Tone { case plain, dim, good, warn, bad }
        public struct Span: Equatable {
            public let text: String, tone: Tone
            public init(_ text: String, _ tone: Tone = .plain) {
                self.text = text
                self.tone = tone
            }
        }
        public struct Line: Equatable {
            public let spans: [Span], large: Bool
            public init(_ spans: [Span], large: Bool = false) {
                self.spans = spans
                self.large = large
            }
        }
        public enum Corner: Int { case topLeft = 0, topRight, bottomLeft, bottomRight }
        private let device: MTLDevice
        private let work = DispatchQueue(label: "net.dualscreen.retina.hud", qos: .utility)
        private let lock = NSLock()
        private var texture: MTLTexture?
        private var lines = [Line](), format = MTLPixelFormat.invalid, scale: CGFloat = 2, serial = 0, placed = 0
        /// Changes whenever a different box (or none) is in place; `encode` returns the one it drew.
        public var generation: Int {
            lock.lock()
            defer { lock.unlock() }
            return placed
        }
        /// Which corner of the picture the box sits in (the top corners leave room for the host's menu bar).
        private var placement = Corner.topLeft
        public var corner: Corner {
            get { lock.lock(); defer { lock.unlock() }; return placement }
            set {
                lock.lock()
                let changed = placement != newValue && texture != nil
                placement = newValue
                if changed { placed &+= 1 }
                lock.unlock()
                if changed { DispatchQueue.main.async { self.onChange?() } }
            }
        }
        /// Called on the main queue when a different box (or none) is in place, for a redraw while no frame arrives.
        public var onChange: (() -> Void)?
        public init(device: MTLDevice) { self.device = device }
        /// Replace the text; no lines removes the overlay. `format` is the drawable's pixel format and `scale` its
        /// pixels per point. The same text again costs nothing.
        public func show(_ lines: [Line], format: MTLPixelFormat, scale: CGFloat) {
            lock.lock()
            if lines == self.lines, format == self.format, scale == self.scale {
                lock.unlock()
                return
            }
            self.lines = lines
            self.format = format
            self.scale = scale
            serial += 1
            let mine = serial
            lock.unlock()
            if lines.isEmpty {
                place(nil, mine)
            } else {
                work.async { [self] in place(Self.texture(lines, format: format, scale: scale, device: device), mine) }
            }
        }
        private func place(_ made: MTLTexture?, _ mine: Int) {
            lock.lock()
            let current = mine == serial
            if current {
                texture = made
                placed &+= 1
            }
            lock.unlock()
            if current { DispatchQueue.main.async { self.onChange?() } }
        }
        /// Bitmask of 64-row strips of a native 5K `target` that the overlay currently covers (0 when hidden).
        public func stripMask(for target: MTLTexture) -> UInt64 {
            lock.lock()
            let box = texture, scale = self.scale, corner = placement
            lock.unlock()
            guard let box, box.pixelFormat == target.pixelFormat else { return 0 }
            let width = min(box.width, target.width), height = min(box.height, target.height)
            guard width > 0, height > 0 else { return 0 }
            let inset = Int(12 * scale), menuBar = Int(34 * scale)
            let bottom = corner == .bottomLeft || corner == .bottomRight
            let y = max(0, min(target.height - height, bottom ? target.height - height - inset : menuBar))
            let first = max(0, y / RetinaFrame.rows)
            let last = min(RetinaFrame.count - 1, (y + height - 1) / RetinaFrame.rows)
            guard first <= last else { return 0 }
            var mask: UInt64 = 0
            for s in first...last { mask |= UInt64(1) << UInt64(s) }
            return mask
        }
        /// Copy the box into `target` (the drawable), after the picture has been drawn into it. Returns the
        /// `generation` this frame now shows (-1: the box could not be drawn into this frame).
        @discardableResult public func encode(to target: MTLTexture, in command: MTLCommandBuffer) -> Int {
            lock.lock()
            let box = texture, text = lines, scale = self.scale, drawn = placed, corner = placement
            lock.unlock()
            guard let box else { return drawn }
            guard box.pixelFormat == target.pixelFormat else {
                // The session changed depth under the overlay: this frame goes without it, the next ones match.
                show(text, format: target.pixelFormat, scale: scale)
                return -1
            }
            let width = min(box.width, target.width), height = min(box.height, target.height)
            let inset = Int(12 * scale), menuBar = Int(34 * scale)
            let right = corner == .topRight || corner == .bottomRight, bottom = corner == .bottomLeft || corner == .bottomRight
            let x = max(0, min(target.width - width, right ? target.width - width - inset : inset))
            let y = max(0, min(target.height - height, bottom ? target.height - height - inset : menuBar))
            guard width > 0, height > 0, let blit = command.makeBlitCommandEncoder() else { return -1 }
            blit.copy(from: box, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                      sourceSize: MTLSize(width: width, height: height, depth: 1), to: target, destinationSlice: 0,
                      destinationLevel: 0, destinationOrigin: MTLOrigin(x: x, y: y, z: 0))
            blit.endEncoding()
            return drawn
        }
        static func texture(_ lines: [Line], format: MTLPixelFormat, scale: CGFloat, device: MTLDevice) -> MTLTexture? {
            guard format == .bgra8Unorm || format == .bgr10a2Unorm, let image = raster(lines, scale: scale) else { return nil }
            let words = format == .bgr10a2Unorm ? packed10(image.pixels) : image.pixels
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: format, width: image.width, height: image.height, mipmapped: false)
            descriptor.usage = .shaderRead
            guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }
            words.withUnsafeBytes {
                texture.replace(region: MTLRegionMake2D(0, 0, image.width, image.height), mipmapLevel: 0,
                                withBytes: $0.baseAddress!, bytesPerRow: image.width * 4)
            }
            return texture
        }
        /// The box as BGRA8 words (blue in the low byte), top row first.
        static func raster(_ lines: [Line], scale: CGFloat) -> (width: Int, height: Int, pixels: [UInt32])? {
            let pad = (10 * scale).rounded(), gap = (3 * scale).rounded()
            let body = CTFontCreateWithName("Menlo-Regular" as CFString, 11.5 * scale, nil)
            let large = CTFontCreateWithName("Menlo-Bold" as CFString, 21 * scale, nil)
            func colour(_ tone: Tone) -> CGColor {
                switch tone {
                case .plain: return CGColor(red: 0.95, green: 0.95, blue: 0.96, alpha: 1)
                case .dim: return CGColor(red: 0.62, green: 0.64, blue: 0.68, alpha: 1)
                case .good: return CGColor(red: 0.36, green: 0.90, blue: 0.52, alpha: 1)
                case .warn: return CGColor(red: 1.00, green: 0.80, blue: 0.26, alpha: 1)
                case .bad: return CGColor(red: 1.00, green: 0.42, blue: 0.38, alpha: 1)
                }
            }
            var set = [(line: CTLine, width: CGFloat, ascent: CGFloat, descent: CGFloat)]()
            for line in lines {
                let text = NSMutableAttributedString()
                for span in line.spans {
                    text.append(NSAttributedString(string: span.text, attributes: [
                        NSAttributedString.Key(kCTFontAttributeName as String): line.large ? large : body,
                        NSAttributedString.Key(kCTForegroundColorAttributeName as String): colour(span.tone),
                    ]))
                }
                let typeset = CTLineCreateWithAttributedString(text)
                var ascent: CGFloat = 0, descent: CGFloat = 0, leading: CGFloat = 0
                let width = CGFloat(CTLineGetTypographicBounds(typeset, &ascent, &descent, &leading))
                set.append((typeset, width, ascent.rounded(.up), descent.rounded(.up)))
            }
            let width = Int(((set.map(\.width).max() ?? 0) + 2 * pad).rounded(.up))
            let height = Int(set.reduce(0) { $0 + $1.ascent + $1.descent } + gap * CGFloat(max(0, set.count - 1)) + 2 * pad)
            guard !set.isEmpty, width > 0, height > 0, width <= 4096, height <= 2048 else { return nil }
            var pixels = [UInt32](repeating: 0, count: width * height)
            let drawn: Bool = pixels.withUnsafeMutableBytes { raw in
                guard let context = CGContext(
                    data: raw.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                    space: CGColorSpaceCreateDeviceRGB(),
                    bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
                else { return false }
                let box = CGRect(x: 0, y: 0, width: width, height: height)
                context.setFillColor(red: 0.05, green: 0.055, blue: 0.07, alpha: 1)
                context.fill(box)
                context.setStrokeColor(red: 0.30, green: 0.32, blue: 0.36, alpha: 1)
                context.setLineWidth(scale)
                context.stroke(box.insetBy(dx: scale / 2, dy: scale / 2))
                context.setShouldSmoothFonts(false)
                var y = CGFloat(height) - pad
                for item in set {
                    y -= item.ascent
                    context.textPosition = CGPoint(x: pad, y: y)
                    CTLineDraw(item.line, context)
                    y -= item.descent + gap
                }
                return true
            }
            return drawn ? (width, height, pixels) : nil
        }
        /// BGRA8 words as packed 10-bit words (blue in bits 0-9, green 10-19, red 20-29, alpha 30-31), each 8-bit
        /// code widened by repeating its top bits.
        static func packed10(_ bgra: [UInt32]) -> [UInt32] {
            bgra.map { word in
                func wide(_ shift: UInt32) -> UInt32 {
                    let code = (word >> shift) & 0xFF
                    return (code << 2) | (code >> 6)
                }
                return wide(0) | (wide(8) << 10) | (wide(16) << 20) | 0xC000_0000
            }
        }
    }

    /// Tracks hardware display VBlank timing via `CVDisplayLink` so the viewer can report phase margin in
    /// pipelined socket ACKs and latch VSync (`present.vsync = 1`) at minimum latency without idle wakeups.
    public final class RetinaVBlankClock: @unchecked Sendable {
        public static let shared = RetinaVBlankClock()
        private static let idleTimeoutNs: UInt64 = 1_500_000_000
        private static let timebase: mach_timebase_info_data_t = {
            var info = mach_timebase_info_data_t()
            mach_timebase_info(&info)
            return info
        }()
        private var lock = os_unfair_lock_s()
        private var link: CVDisplayLink?
        private var displayID: CGDirectDisplayID = 0
        private var running = false
        private var lastActivityNs: UInt64 = 0
        private var nextVBlankNs: UInt64 = 0
        private var periodNs: UInt64 = 16_666_667
        private var observers: [UUID: () -> Void] = [:]

        public init() {}
        deinit { stop() }

        public static func nowNs() -> UInt64 {
            clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        }

        private static func hostTicksToNs(_ ticks: UInt64) -> UInt64 {
            let num = UInt64(timebase.numer), den = UInt64(timebase.denom)
            guard den > 0 else { return ticks }
            if num == den { return ticks }
            let product = ticks.multipliedFullWidth(by: num)
            guard product.high < den else { return nowNs() }
            return den.dividingFullWidth(product).quotient
        }

        public func noteActivity(displayID: CGDirectDisplayID = CGMainDisplayID()) {
            let now = Self.nowNs()
            var startLink: CVDisplayLink?
            os_unfair_lock_lock(&lock)
            lastActivityNs = now
            if self.displayID != displayID || link == nil {
                if let existing = link {
                    if running { CVDisplayLinkStop(existing) }
                    link = nil
                    running = false
                }
                self.displayID = displayID
                var created: CVDisplayLink?
                if CVDisplayLinkCreateWithCGDisplay(displayID, &created) == kCVReturnSuccess, let created {
                    let nominal = CVDisplayLinkGetNominalOutputVideoRefreshPeriod(created)
                    if (nominal.flags & Int32(CVTimeFlags.isIndefinite.rawValue)) == 0, nominal.timeScale > 0, nominal.timeValue > 0 {
                        periodNs = UInt64((Double(nominal.timeValue) / Double(nominal.timeScale)) * 1_000_000_000.0)
                    } else {
                        periodNs = 16_666_667
                    }
                    CVDisplayLinkSetOutputHandler(created) { [weak self] link, _, outputTime, _, _ in
                        self?.tick(link: link, outputTime: outputTime.pointee)
                        return kCVReturnSuccess
                    }
                    link = created
                }
            }
            if let current = link, !running {
                startLink = current
                running = true
            }
            os_unfair_lock_unlock(&lock)
            if let startLink {
                if CVDisplayLinkStart(startLink) != kCVReturnSuccess {
                    os_unfair_lock_lock(&lock)
                    running = false
                    os_unfair_lock_unlock(&lock)
                }
            }
        }

        public func stop() {
            var toStop: CVDisplayLink?
            os_unfair_lock_lock(&lock)
            if let existing = link, running {
                toStop = existing
                running = false
            }
            link = nil
            displayID = 0
            observers.removeAll()
            os_unfair_lock_unlock(&lock)
            if let toStop { CVDisplayLinkStop(toStop) }
        }

        @discardableResult
        public func addObserver(_ handler: @escaping () -> Void) -> UUID {
            let id = UUID()
            os_unfair_lock_lock(&lock)
            observers[id] = handler
            os_unfair_lock_unlock(&lock)
            return id
        }

        public func removeObserver(_ id: UUID) {
            os_unfair_lock_lock(&lock)
            observers.removeValue(forKey: id)
            os_unfair_lock_unlock(&lock)
        }

        private func tick(link: CVDisplayLink, outputTime: CVTimeStamp) {
            let now = Self.nowNs()
            let period = outputTime.videoRefreshPeriod > 0 && outputTime.videoTimeScale > 0
                ? UInt64((Double(outputTime.videoRefreshPeriod) / Double(outputTime.videoTimeScale)) * 1_000_000_000.0)
                : 0
            let vblankNs: UInt64 = (UInt64(outputTime.flags) & UInt64(CVTimeStampFlags.hostTimeValid.rawValue)) != 0
                ? Self.hostTicksToNs(outputTime.hostTime)
                : now &+ (period > 0 ? period : periodNs)
            var shouldStop = false
            var callbacks: [() -> Void] = []
            os_unfair_lock_lock(&lock)
            if period > 0 { periodNs = period }
            nextVBlankNs = vblankNs
            if now &- lastActivityNs >= Self.idleTimeoutNs, self.link === link, running {
                running = false
                shouldStop = true
            } else if !observers.isEmpty {
                callbacks = Array(observers.values)
            }
            os_unfair_lock_unlock(&lock)
            for cb in callbacks { cb() }
            if shouldStop { CVDisplayLinkStop(link) }
        }

        /// Microseconds remaining until the next predicted hardware VBlank (`0` before the display link has ticked).
        public func vblankMarginMicroseconds(at now: UInt64 = nowNs()) -> UInt16 {
            os_unfair_lock_lock(&lock)
            let target = nextVBlankNs
            let period = max(UInt64(1_000_000), periodNs)
            let idle = now &- lastActivityNs > Self.idleTimeoutNs && !running
            os_unfair_lock_unlock(&lock)
            guard target > 0, !idle else { return 0 }
            let next: UInt64
            if target > now {
                next = target
            } else {
                let elapsed = now &- target
                let steps = elapsed / period &+ 1
                next = target &+ steps &* period
            }
            let us = (next &- now) / 1000
            return UInt16(min(UInt64(UInt16.max), us))
        }

        /// Nominal refresh interval in nanoseconds (defaults to 60 Hz = 16,666,667 ns).
        public var refreshPeriodNs: UInt64 {
            os_unfair_lock_lock(&lock)
            let p = periodNs
            os_unfair_lock_unlock(&lock)
            return p
        }
    }
#endif
