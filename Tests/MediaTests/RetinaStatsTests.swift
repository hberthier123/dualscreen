#if os(macOS)
    import CoreGraphics
    import CoreVideo
    import ImageIO
    @testable import Media
    import Metal
    import QuartzCore
    import XCTest

    /// The statistics overlay: the host's report, pairing its half of a frame's delay with the display's, and the
    /// box drawn into the frame.
    final class RetinaStatsTests: XCTestCase {
        private let sample: [RetinaHUD.Line] = [
            .init([.init("58 fps", .good), .init("   "), .init("12.4 ms", .good)], large: true),
            .init([.init("atraso   p50 12.4 · p95 15.1 · máx 22.0 ms")]),
            .init([.init("Mac      5.9 ms   fila 0.2 · codificar 5.5 · espera do link 0.2")]),
            .init([.init("tela     6.5 ms   receber 1.1 · decodificar 2.4 · mostrar 3.0")]),
            .init([.init("quadros  capturados 60 · enviados 58 · mostrados 58 · substituídos no host 2", .dim)]),
            .init([.init("2.10 MB por quadro · 978 Mbit/s · Ethernet / Thunderbolt · GPU · RGB10 · Display P3", .dim)]),
            .init([.init("na tela a +0.9 ms do vsync do próprio Mac", .dim)]),
        ]

        /// The app's own format strings, so a missing or malformed key fails here and not on the display.
        private func labels(_ language: String) throws -> (String, [String]) -> String {
            let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
                .appendingPathComponent("Apps/DualScreen/\(language).lproj/Localizable.strings")
            let table = try XCTUnwrap(NSDictionary(contentsOf: url) as? [String: String])
            return { key, values in
                guard let format = table[key] else { XCTFail("No \(language) string for \(key)"); return key }
                XCTAssertEqual(format.components(separatedBy: "%@").count - 1, values.count, "\(language) \(key)")
                return String(format: format, arguments: values)
            }
        }
        /// A second of full-screen video at 60 Hz with both halves known.
        private func busySecond() -> RetinaHUDContent {
            var content = RetinaHUDContent()
            content.received = 58
            content.shown = 58
            content.payload = 58 * 2_100_000
            content.route = "Ethernet / Thunderbolt · GPU"
            content.format = "RGB10 · Display P3"
            content.displayMs = (0..<58).map { 6.0 + Double($0 % 5) * 0.25 }
            content.receiveMs = [Double](repeating: 1.1, count: 58)
            content.decodeMs = [Double](repeating: 2.4, count: 58)
            content.showMs = [Double](repeating: 3.0, count: 58)
            content.delays = (0..<58).map { .init(host: 5.9, display: 6.0 + Double($0 % 5) * 0.25, lead: -11.5) }
            var report = RetinaHostReport()
            report.captured = 60
            report.unchanged = 1
            report.superseded = 1
            report.encoded = 58
            report.sent = 58
            report.wait = 200
            report.encode = 5500
            report.queued = 200
            content.report = report
            content.hostReports = true
            return content
        }
        private func flat(_ line: RetinaHUD.Line) -> String { line.spans.map(\.text).joined() }

        func testOverlayTextWithBothHalves() throws {
            for language in ["en", "pt-BR"] {
                let lines = busySecond().lines(try labels(language))
                XCTAssertEqual(lines.count, 7)
                XCTAssertTrue(lines[0].large)
                XCTAssertEqual(lines[0].spans.map(\.text), ["58 fps", "   ", "12.4 ms"])
                XCTAssertEqual(lines[0].spans.map(\.tone), [.good, .plain, .good])
                for line in lines {
                    XCTAssertFalse(flat(line).contains("%"), flat(line))
                    XCTAssertFalse(flat(line).contains("hud."), flat(line))
                }
                XCTAssertTrue(flat(lines[1]).contains("p50 12.4 · p95 12.9"), flat(lines[1]))
                XCTAssertTrue(flat(lines[2]).hasPrefix("Mac      5.9 ms"), flat(lines[2]))
                XCTAssertTrue(flat(lines[2]).contains("0.2") && flat(lines[2]).contains("5.5"))
                XCTAssertTrue(flat(lines[5]).contains("2.10 MB") && flat(lines[5]).hasSuffix("Ethernet / Thunderbolt · GPU · RGB10 · Display P3"))
                XCTAssertTrue(flat(lines[6]).contains("+0.9"), flat(lines[6]))
            }
            XCTAssertEqual(flat(busySecond().lines(try labels("pt-BR"))[4]),
                           "quadros  capturados 60 · enviados 58 · mostrados 58 · substituídos no host 1")
            XCTAssertEqual(busySecond().logSuffix,
                           " | delay ms p50 12.4 p95 12.9 max 12.9 (n=58) | mac ms p50 5.9 | display ms p50 6.5 | after mac vsync ms p50 +0.9")
        }

        func testDetailedOverlayReportsViewerDropsResolutionAndNegotiatedChroma() throws {
            var content = busySecond()
            content.report?.quality = .smart422
            content.report?.chromaStrips = 9
            content.viewerDrops = 3
            content.resolution = "5120 × 2880 → 2560 × 1440"
            let lines = content.lines(try labels("pt-BR")).map(flat)
            XCTAssertTrue(lines.contains("Descartados na tela 3"))
            XCTAssertTrue(lines.contains(content.resolution))
            XCTAssertTrue(lines.contains { $0.contains("4:2:2") && $0.contains("subamostragem 9") })
        }

        func testOverlayTextColoursLossAndLongDelays() throws {
            var content = busySecond()
            content.shown = 40
            content.delays = content.delays.map { .init(host: $0.host + 30, display: $0.display, lead: nil) }
            let lines = content.lines(try labels("en"))
            XCTAssertEqual(lines[0].spans.map(\.tone), [.bad, .plain, .bad])
            XCTAssertEqual(lines.count, 6)   // no display times from the host: no vsync line
            content.shown = 52
            content.delays = content.delays.map { .init(host: $0.host - 15, display: $0.display, lead: nil) }
            XCTAssertEqual(content.lines(try labels("en"))[0].spans.map(\.tone), [.warn, .plain, .warn])
        }

        func testOverlayTextWithAnOlderHostAndWhileIdle() throws {
            // A host that never reports: the display's half alone, marked as a lower bound.
            var old = busySecond()
            old.report = nil
            old.hostReports = false
            old.delays = []
            let lines = old.lines(try labels("pt-BR"))
            XCTAssertEqual(lines[0].spans.map(\.text), ["58 fps", "   ", "≥6.5 ms"])
            XCTAssertEqual(lines[0].spans.map(\.tone), [.plain, .plain, .plain])
            XCTAssertTrue(flat(lines[1]).contains("só a tela"), flat(lines[1]))
            XCTAssertTrue(flat(lines[2]).contains("não envia estatísticas"), flat(lines[2]))
            XCTAssertEqual(flat(lines[4]), "quadros  recebidos 58 · mostrados 58")
            XCTAssertEqual(old.logSuffix, "")
            // Nothing changed on the Mac for a second: no frames, no delay, and no alarm colours.
            var idle = RetinaHUDContent()
            idle.report = RetinaHostReport()
            idle.hostReports = true
            idle.route = "Ethernet / Thunderbolt · GPU"
            let quiet = idle.lines(try labels("en"))
            XCTAssertEqual(quiet[0].spans.map(\.text), ["0 fps", "   ", "—"])
            XCTAssertEqual(quiet[0].spans.map(\.tone), [.plain, .plain, .dim])
            for line in quiet { XCTAssertFalse(flat(line).contains("nan"), flat(line)) }
            // The first second of a session with a new host: its report is not in yet.
            var early = busySecond()
            early.report = nil
            early.delays = []
            XCTAssertEqual(early.lines(try labels("en"))[0].spans.last?.text, "—")
        }

        func testHostReportSurvivesTheControlMessage() throws {
            var stats = RetinaPipelineStats()
            stats.offered = 60
            stats.superseded = 1
            stats.encoded = 58
            stats.unchanged = 1
            stats.sent = 58
            stats.bytes = 121_800_000
            stats.waitMs = [0.1, 0.2, 0.3]
            stats.encodeMs = [5.0, 5.5, 9.0]
            stats.queuedMs = [0.2]
            stats.transmitMs = [2.0, 3.0]
            stats.frameNumbers = [101, 102, 103]
            stats.hostMs = [5.9, 6.1, 14.25]
            stats.leadMs = [-11.5, -9.0, 2.25]
            let report = RetinaHostReport(stats)
            XCTAssertEqual(report.encode, 5500)
            XCTAssertEqual(report.wait, 200)
            XCTAssertEqual(report.host, [5900, 6100, 14250])
            XCTAssertEqual(report.lead, [-11500, -9000, 2250])
            let action = try XCTUnwrap(report.action)
            XCTAssertTrue(action.hasPrefix(RetinaHostReport.capability + " "))
            XCTAssertEqual(RetinaHostReport(action: action), report)
            // Nothing else on the control link is taken for a report, nor a report for anything else.
            XCTAssertNil(RetinaHostReport(action: RetinaHostReport.capability))
            XCTAssertNil(RetinaHostReport(action: "retina.stats.v1 {\"n\":[1],\"h\":[]}"))
            XCTAssertNil(RetinaHostReport(action: "retina.rgb10.v2.request"))
            XCTAssertNil(RetinaTicket(action: action))
            XCTAssertNil(RetinaHostReport.hudMode(action: action))
            XCTAssertNil(RetinaHostReport.vsyncEnabled(action: action))
            XCTAssertNil(RetinaHostReport.brightnessState(action: action))
        }

        func testHostReportWithoutDisplayTimesAndAfterAStall() throws {
            var stats = RetinaPipelineStats()
            let frames = 3 * RetinaHostReport.maximumFrames
            stats.frameNumbers = (1...UInt64(frames)).map { $0 }
            stats.hostMs = [Double](repeating: 6, count: frames)
            stats.leadMs = [Double](repeating: .nan, count: frames)
            let report = RetinaHostReport(stats)
            XCTAssertEqual(report.numbers.count, RetinaHostReport.maximumFrames)
            XCTAssertEqual(report.numbers.last, UInt64(frames))
            XCTAssertTrue(report.lead.isEmpty)
            let action = try XCTUnwrap(report.action)
            XCTAssertLessThan(action.utf8.count, 65_536)
            XCTAssertEqual(RetinaHostReport(action: action), report)
            // An idle second is still a report.
            let idle = try XCTUnwrap(RetinaHostReport(RetinaPipelineStats()).action)
            XCTAssertEqual(RetinaHostReport(action: idle)?.captured, 0)
        }

        func testOverlaySwitch() {
            XCTAssertEqual(RetinaHostReport.hudMode(action: RetinaHostReport.hudAction(2)), 2)
            XCTAssertEqual(RetinaHostReport.hudMode(action: RetinaHostReport.hudAction(0)), 0)
            XCTAssertEqual(RetinaHostReport.hudAction(7), RetinaHostReport.hudAction(2))
            XCTAssertNil(RetinaHostReport.hudMode(action: "retina.hud.3"))
            XCTAssertNil(RetinaHostReport.hudMode(action: "retina.hud.on"))
            XCTAssertNil(RetinaHostReport(action: RetinaHostReport.hudAction(1)))
        }

        func testVSyncSwitch() {
            XCTAssertEqual(RetinaHostReport.vsyncEnabled(action: RetinaHostReport.vsyncAction(true)), true)
            XCTAssertEqual(RetinaHostReport.vsyncEnabled(action: RetinaHostReport.vsyncAction(false)), false)
            XCTAssertNil(RetinaHostReport.vsyncEnabled(action: "retina.vsync.2"))
            XCTAssertNil(RetinaHostReport.vsyncEnabled(action: "retina.vsync.on"))
            XCTAssertNil(RetinaHostReport.vsyncEnabled(action: "retina.vsync."))
            XCTAssertNil(RetinaHostReport(action: RetinaHostReport.vsyncAction(true)))
            XCTAssertNil(RetinaHostReport.hudMode(action: RetinaHostReport.vsyncAction(true)))
            XCTAssertNil(RetinaHostReport.vsyncEnabled(action: RetinaHostReport.hudAction(1)))
        }

        func testBrightnessStateAndClamp() {
            XCTAssertEqual(DisplayBrightness.clamp(-0.5), 0.0)
            XCTAssertEqual(DisplayBrightness.clamp(1.7), 1.0)
            XCTAssertEqual(DisplayBrightness.clamp(0.42), 0.42)
            XCTAssertEqual(DisplayBrightness.clamp(.nan), 0.5)
            XCTAssertEqual(DisplayBrightness.clamp(.infinity), 0.5)
            XCTAssertEqual(DisplayBrightness.clamp(-.infinity), 0.5)

            let full = RetinaHostReport.brightnessStateAction(1.0)
            let mid = RetinaHostReport.brightnessStateAction(0.625)
            let clamped = RetinaHostReport.brightnessStateAction(2.5)
            XCTAssertEqual(RetinaHostReport.brightnessState(action: full) ?? -1, 1.0, accuracy: 0.0001)
            XCTAssertEqual(RetinaHostReport.brightnessState(action: mid) ?? -1, 0.625, accuracy: 0.0001)
            XCTAssertEqual(RetinaHostReport.brightnessState(action: clamped) ?? -1, 1.0, accuracy: 0.0001)
            XCTAssertEqual(RetinaHostReport.brightnessState(action: RetinaHostReport.brightnessStateAction(-0.2)) ?? -1, 0.0, accuracy: 0.0001)
            XCTAssertNil(RetinaHostReport.brightnessState(action: "retina.brightness.state."))
            XCTAssertNil(RetinaHostReport.brightnessState(action: "retina.brightness.state.1.5"))
            XCTAssertNil(RetinaHostReport.brightnessState(action: "retina.brightness.state.-0.1"))
            XCTAssertNil(RetinaHostReport.brightnessState(action: "retina.brightness.state.nan"))
            XCTAssertNil(RetinaHostReport.brightnessState(action: "retina.brightness.state.high"))
            XCTAssertNil(RetinaHostReport(action: mid))
            XCTAssertNil(RetinaHostReport.hudMode(action: mid))
            XCTAssertNil(RetinaHostReport.vsyncEnabled(action: mid))
        }

        func testDelayMeterPairsTheHalvesInEitherOrder() {
            var meter = RetinaDelayMeter()
            var report = RetinaHostReport()
            report.numbers = [1, 2, 3]
            report.host = [6000, 7000, 8000]
            report.lead = [-11000, -10000, -9000]
            // Frames 1 and 2 were shown before the report, frame 3 after it; frame 4 never gets a report.
            meter.shown(number: 1, displayMs: 5, now: 10.00)
            meter.shown(number: 2, displayMs: 6, now: 10.02)
            meter.add(report, now: 10.5)
            XCTAssertEqual(meter.take().map(\.total), [11, 13])
            XCTAssertTrue(meter.take().isEmpty)
            meter.shown(number: 3, displayMs: 7.5, now: 10.52)
            meter.shown(number: 4, displayMs: 9, now: 10.54)
            let late = meter.take()
            XCTAssertEqual(late, [RetinaDelayMeter.Delay(host: 8, display: 7.5, lead: -9)])
            XCTAssertEqual(late.first.map { $0.total + ($0.lead ?? 0) }, 6.5)
            // A new channel starts its numbers again: old halves must not pair with its frames.
            meter.reset()
            var next = RetinaHostReport()
            next.numbers = [4]
            next.host = [1000]
            meter.add(next, now: 11)
            XCTAssertTrue(meter.take().isEmpty)
            meter.shown(number: 4, displayMs: 2, now: 11.01)
            XCTAssertEqual(meter.take(), [RetinaDelayMeter.Delay(host: 1, display: 2, lead: nil)])
        }

        func testOverlayBoxAndItsTenBitWords() throws {
            let image = try XCTUnwrap(RetinaHUD.raster(sample, scale: 2))
            XCTAssertEqual(image.pixels.count, image.width * image.height)
            XCTAssertGreaterThan(image.width, 600)
            XCTAssertLessThan(image.width, 2000)
            XCTAssertGreaterThan(image.height, 200)
            // Opaque everywhere, a dark box, and text in it: some bright pixels, most of them background.
            XCTAssertTrue(image.pixels.allSatisfy { $0 >> 24 == 0xFF })
            let bright = image.pixels.filter { ($0 >> 8) & 0xFF > 150 }.count
            XCTAssertGreaterThan(bright, 2000)
            XCTAssertLessThan(bright, image.pixels.count / 4)
            XCTAssertEqual(RetinaHUD.packed10([0xFFFF_FFFF, 0xFF00_0000, 0xFF80_0000, 0xFF00_8000, 0xFF00_0080]),
                           [0xFFFF_FFFF, 0xC000_0000, 0xE020_0000, 0xC008_0800, 0xC000_0202] as [UInt32])
            XCTAssertNil(RetinaHUD.raster([], scale: 2))
            // HUD_PNG=/path writes the box for a look at it.
            if let path = ProcessInfo.processInfo.environment["HUD_PNG"] {
                let built = busySecond().lines(try labels("pt-BR"))
                var old = busySecond()
                old.report = nil
                old.hostReports = false
                old.delays = []
                for (name, lines) in [("detail", built), ("compact", Array(built.prefix(1))), ("oldhost", old.lines(try labels("pt-BR")))] {
                    let box = try XCTUnwrap(RetinaHUD.raster(lines, scale: 2))
                    let data = box.pixels.withUnsafeBytes { Data($0) }
                    let provider = try XCTUnwrap(CGDataProvider(data: data as CFData))
                    let cg = try XCTUnwrap(CGImage(
                        width: box.width, height: box.height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: box.width * 4,
                        space: CGColorSpaceCreateDeviceRGB(),
                        bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue),
                        provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
                    let url = URL(fileURLWithPath: path + "-" + name + ".png")
                    let out = try XCTUnwrap(CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil))
                    CGImageDestinationAddImage(out, cg, nil)
                    XCTAssertTrue(CGImageDestinationFinalize(out))
                }
            }
        }

        /// The box lands in the drawable where the corner says, word for word, in both pixel formats, and leaves
        /// the rest of the picture alone.
        func testOverlayIsCopiedIntoTheFrame() throws {
            guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
                throw XCTSkip("No Metal device")
            }
            let width = 2048, height = 1024, scale: CGFloat = 2
            let image = try XCTUnwrap(RetinaHUD.raster(sample, scale: scale))
            for (format, corner) in [(MTLPixelFormat.bgr10a2Unorm, RetinaHUD.Corner.topLeft), (.bgra8Unorm, .bottomRight)] {
                let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: false)
                descriptor.usage = [.shaderRead, .renderTarget]
                let target = try XCTUnwrap(device.makeTexture(descriptor: descriptor))
                let picture = [UInt32](repeating: 0x1234_5678, count: width * height)
                picture.withUnsafeBytes {
                    target.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: width * 4)
                }
                let hud = RetinaHUD(device: device)
                hud.corner = corner
                let placed = expectation(description: "Overlay rasterised")
                hud.onChange = { placed.fulfill() }
                hud.show(sample, format: format, scale: scale)
                wait(for: [placed], timeout: 5)
                // The same text again is free: no second rasterisation, no second callback.
                hud.onChange = { XCTFail("Unchanged text was rasterised again") }
                hud.show(sample, format: format, scale: scale)
                let command = try XCTUnwrap(queue.makeCommandBuffer())
                let before = hud.generation
                XCTAssertEqual(hud.encode(to: target, in: command), before)
                let sync = try XCTUnwrap(command.makeBlitCommandEncoder())
                sync.synchronize(resource: target)
                sync.endEncoding()
                command.commit()
                command.waitUntilCompleted()
                var result = [UInt32](repeating: 0, count: width * height)
                result.withUnsafeMutableBytes {
                    target.getBytes($0.baseAddress!, bytesPerRow: width * 4, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
                }
                let expected = format == .bgr10a2Unorm ? RetinaHUD.packed10(image.pixels) : image.pixels
                let x0 = corner == .topLeft ? 24 : width - image.width - 24
                let y0 = corner == .topLeft ? 68 : height - image.height - 24
                var wrong = 0
                for y in 0..<height {
                    for x in 0..<width {
                        let inside = x >= x0 && x < x0 + image.width && y >= y0 && y < y0 + image.height
                        let want = inside ? expected[(y - y0) * image.width + (x - x0)] : 0x1234_5678
                        if result[y * width + x] != want { wrong += 1 }
                    }
                }
                XCTAssertEqual(wrong, 0, "\(format) \(corner)")
                // Turned off: nothing is copied any more.
                let cleared = expectation(description: "Overlay removed")
                hud.onChange = { cleared.fulfill() }
                hud.show([], format: format, scale: scale)
                wait(for: [cleared], timeout: 5)
                picture.withUnsafeBytes {
                    target.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: width * 4)
                }
                let again = try XCTUnwrap(queue.makeCommandBuffer())
                XCTAssertNotEqual(hud.generation, before)
                XCTAssertEqual(hud.encode(to: target, in: again), hud.generation)
                // A drawable of the other depth does not take this box: reported, so the frame is drawn again later.
                hud.onChange = nil
                hud.show(sample, format: format, scale: scale)
                let other = MTLTextureDescriptor.texture2DDescriptor(
                    pixelFormat: format == .bgra8Unorm ? .bgr10a2Unorm : .bgra8Unorm, width: 64, height: 64, mipmapped: false)
                let mismatched = try XCTUnwrap(device.makeTexture(descriptor: other))
                let waited = expectation(description: "Rasterised")
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) { waited.fulfill() }
                wait(for: [waited], timeout: 5)
                XCTAssertEqual(hud.encode(to: mismatched, in: again), -1)
                hud.show([], format: format, scale: scale)
                let resync = try XCTUnwrap(again.makeBlitCommandEncoder())
                resync.synchronize(resource: target)
                resync.endEncoding()
                again.commit()
                again.waitUntilCompleted()
                result.withUnsafeMutableBytes {
                    target.getBytes($0.baseAddress!, bytesPerRow: width * 4, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
                }
                XCTAssertTrue(result.allSatisfy { $0 == 0x1234_5678 })
            }
        }

        /// Over the real channel on loopback: every frame the display shows carries the number the host reports its
        /// own half under, so the two halves pair up frame by frame.
        func testHostAndDisplayHalvesPairOverTheChannel() async throws {
            let attributes: [CFString: Any] = [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary]
            var sources = [CVPixelBuffer]()
            for step in 0..<4 {
                var made: CVPixelBuffer?
                CVPixelBufferCreate(nil, RetinaFrame.width, RetinaFrame.height, kCVPixelFormatType_ARGB2101010LEPacked,
                                    attributes as CFDictionary, &made)
                let source = try XCTUnwrap(made)
                CVPixelBufferLockBaseAddress(source, [])
                for y in 0..<RetinaFrame.height {
                    let row = CVPixelBufferGetBaseAddress(source)!.advanced(by: y * CVPixelBufferGetBytesPerRow(source))
                        .bindMemory(to: UInt32.self, capacity: RetinaFrame.width)
                    for x in 0..<RetinaFrame.width { row[x] = 0xc000_0000 | UInt32((x + step * 7) & 1023) << 10 | UInt32(y & 1023) }
                }
                CVPixelBufferUnlockBaseAddress(source, [])
                sources.append(source)
            }
            let offered = expectation(description: "Video listener")
            var ticket: RetinaTicket?
            let host = try RetinaVideoHost(
                offer: { t in DispatchQueue.main.async { ticket = t; offered.fulfill() } },
                failure: { e in print("Stats host:", e) })
            defer { host.stop() }
            await fulfillment(of: [offered], timeout: 5)
            var meter = RetinaDelayMeter()
            var shown = [UInt64]()
            let first = expectation(description: "First frame")
            let viewer = RetinaVideoViewer(
                host: "127.0.0.1", ticket: try XCTUnwrap(ticket),
                present: { image, _, _ in
                    let now = CACurrentMediaTime()
                    guard let timing = RetinaTiming.from(image) else { return XCTFail("Frame without its timing") }
                    if shown.isEmpty { first.fulfill() }
                    shown.append(timing.number)
                    meter.shown(number: timing.number, displayMs: (now - timing.header) * 1000, now: now)
                }, failure: { error in XCTFail("TLS viewer: " + error.localizedDescription) })
            defer { viewer.stop() }
            // The capture's display time, as ScreenCaptureKit stamps it: here 11 ms after the delivery.
            host.offer(sources[0], shown: CACurrentMediaTime() + 0.011)
            await fulfillment(of: [first], timeout: 8)
            for i in 1...40 {
                try await Task.sleep(nanoseconds: 50_000_000)
                host.offer(sources[i % 4], shown: CACurrentMediaTime() + 0.011)
            }
            try await Task.sleep(nanoseconds: 1_000_000_000)
            let stats = host.takeStats()
            XCTAssertEqual(stats.frameNumbers.count, stats.sent)
            XCTAssertEqual(stats.hostMs.count, stats.sent)
            let report = try XCTUnwrap(RetinaHostReport(action: try XCTUnwrap(RetinaHostReport(stats).action)))
            XCTAssertEqual(report.numbers.count, stats.sent)
            XCTAssertEqual(report.lead.count, stats.sent)
            meter.add(report, now: CACurrentMediaTime())
            let paired = meter.take()
            // Every sent frame was shown (nothing is dropped after encoding) and found its other half.
            XCTAssertGreaterThan(stats.sent, 5)
            XCTAssertEqual(Set(shown), Set(report.numbers))
            XCTAssertEqual(shown.count, Set(shown).count)
            XCTAssertEqual(paired.count, stats.sent)
            for delay in paired {
                XCTAssertGreaterThan(delay.host, 0)
                XCTAssertLessThan(delay.host, 500)
                XCTAssertGreaterThan(delay.display, 0)
                XCTAssertLessThan(delay.display, 500)
                // Delivered about 11 ms before the display time it was offered with.
                XCTAssertEqual(try XCTUnwrap(delay.lead), -11, accuracy: 1)
            }
            _ = try XCTUnwrap(paired.first, "No TLS frame reached the viewer")
            let totals = paired.map(\.total).sorted()
            print(String(format: "Stats over loopback: %d frames paired, delay p50 %.1f ms (host %.1f + display %.1f)",
                         paired.count, totals[totals.count / 2], paired.map(\.host).sorted()[paired.count / 2],
                         paired.map(\.display).sorted()[paired.count / 2]))
        }

        func testFPSMeterRampsQuicklyAndStaysHonest() throws {
            var meter = RetinaFPSMeter()
            XCTAssertEqual(meter.fps(at: 10.0), 0.0, accuracy: 0.01)

            // 60 fps burst starting 200 ms ago after idle -> ramps immediately to 59-60 fps.
            for i in 0..<13 {
                meter.record(at: 10.0 + Double(i) / 60.0)
            }
            let fast = meter.fps(at: 10.0 + 12.0 / 60.0 + 0.005)
            XCTAssertGreaterThanOrEqual(fast, 58.0)
            XCTAssertLessThanOrEqual(fast, 60.0)

            // Idle timeout (> 0.35 s without frames) resets cleanly to 0 fps.
            XCTAssertEqual(meter.fps(at: 10.60), 0.0, accuracy: 0.01)

            // 30 fps burst stays honest at ~30 fps (never inflated).
            meter.reset()
            for i in 0..<15 {
                meter.record(at: 20.0 + Double(i) / 30.0)
            }
            let half = meter.fps(at: 20.0 + 14.0 / 30.0 + 0.005)
            XCTAssertEqual(half, 30.0, accuracy: 1.0)

            // 2 sporadic idle frames do not trigger high burst FPS.
            meter.reset()
            meter.record(at: 30.0)
            meter.record(at: 30.25)
            let sporadic = meter.fps(at: 30.30)
            XCTAssertLessThanOrEqual(sporadic, 5.0)

            // RetinaHUDContent.displayFPS overrides headline FPS cleanly.
            var content = busySecond()
            content.shown = 18
            content.displayFPS = 60.0
            let lines = content.lines(try labels("en"))
            XCTAssertEqual(lines[0].spans.first?.text, "60 fps")
        }
    }
#endif
