#if os(macOS)
    import AppKit
    import AVFoundation
    import CoreText
    import DesktopCapture
    import Media
    import Network
    import Transport
    import Wire

    // Isolated synthetic display fixture. Both processes are pinned through public files
    // in a private directory and constrained to loopback. No physical screen is captured.
    let args = CommandLine.arguments
    guard args.count == 5, let port = UInt16(args[2]).flatMap(NWEndpoint.Port.init(rawValue:)) else { exit(2) }
    let hosting = args[1] == "host"
    let folder = URL(fileURLWithPath: args[3])
    let movieURL = URL(fileURLWithPath: args[4])
    let duration = 30.0
    let identity = MachineIdentity()
    let params = NWParameters.udp
    params.requiredInterfaceType = .loopback
    try identity.publicKey.write(to: folder.appendingPathComponent(hosting ? "host" : "display"), options: .atomic)
    var peer: PeerLink?
    var listener: NWListener?
    var timer: DispatchSourceTimer?
    var encoder: VideoEncoder?
    var writer: MovieWriter?
    let decode = VideoDecoder()
    let w = 1920
    let h = 1080
    var base = [UInt8](repeating: 0, count: w * h * 4)
    var pool: CVPixelBufferPool?
    var frame = 0
    var received = 0
    var firstCapture: UInt64?, lastCapture: UInt64?
    var latencies = [Double]()
    var began = 0.0
    var skips = 0
    var forceKey = true
    let encodeQueue = DispatchQueue(label: "net.dualscreen.videochk")
    let processing = DispatchQueue(label: "net.dualscreen.videocheck.sink")
    func prepare() {
        let space = CGColorSpaceCreateDeviceRGB()
        base.withUnsafeMutableBytes { buffer in
            let ctx = CGContext(
                data: buffer.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: space,
                bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)!
            ctx.setFillColor(red: 0.025, green: 0.06, blue: 0.12, alpha: 1)
            ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
            ctx.setStrokeColor(red: 0.10, green: 0.18, blue: 0.25, alpha: 1)
            for i in stride(from: 0, to: w, by: 60) {
                ctx.move(to: CGPoint(x: i, y: 0))
                ctx.addLine(to: CGPoint(x: i, y: h))
            }
            for i in stride(from: 0, to: h, by: 60) {
                ctx.move(to: CGPoint(x: 0, y: i))
                ctx.addLine(to: CGPoint(x: w, y: i))
            }
            ctx.strokePath()
            func text(_ value: String, _ size: CGFloat, _ x: CGFloat, _ y: CGFloat) {
                let attrs: [NSAttributedString.Key: Any] = [
                    .font: NSFont.systemFont(ofSize: size, weight: .medium), .foregroundColor: NSColor.white,
                ]
                let line = CTLineCreateWithAttributedString(NSAttributedString(string: value, attributes: attrs))
                ctx.textPosition = CGPoint(x: x, y: y)
                CTLineDraw(line, ctx)
            }
            text("DualScreen", 80, 120, 820)
            text("Network video test", 38, 120, 745)
            text("1920 × 1080    /    60 fps source    /    H.264    /    Encrypted KCP", 27, 120, 670)
            for (i, c) in [
                NSColor.systemPink, .systemOrange, .systemYellow, .systemGreen, .systemTeal, .systemBlue, .systemIndigo,
            ].enumerated() {
                ctx.setFillColor(c.cgColor)
                ctx.fill(CGRect(x: 120 + i * 240, y: 235, width: 228, height: 200))
            }
            text("Synthetic input  ·  30-second loopback capture", 27, 120, 130)
        }
        CVPixelBufferPoolCreate(
            nil, nil,
            [
                kCVPixelBufferWidthKey: w, kCVPixelBufferHeightKey: h,
                kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_32BGRA, kCVPixelBufferIOSurfacePropertiesKey: [:],
            ] as CFDictionary, &pool)
    }
    func tick() {
        let time = ProcessInfo.processInfo.systemUptime - began
        if time >= duration {
            timer?.cancel()
            timer = nil
            encoder?.finish()
            peer?.send(.controlMessage(action: "finish." + String(skips)))
            return
        }
        guard let pool, let encoder else { return }
        var p: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &p) == 0, let p else { return }
        CVPixelBufferLockBaseAddress(p, [])
        let stride = CVPixelBufferGetBytesPerRow(p)
        let dst = CVPixelBufferGetBaseAddress(p)!
        base.withUnsafeBytes { src in
            for i in 0..<h { memcpy(dst.advanced(by: i * stride), src.baseAddress!.advanced(by: i * w * 4), w * 4) }
        }
        let x = 120 + Int(time / duration * 1680)
        for y in 475..<525 { memset(dst.advanced(by: y * stride + x * 4), 255, 24) }
        CVPixelBufferUnlockBaseAddress(p, [])
        let captured = DispatchTime.now().uptimeNanoseconds / 1000
        let key = forceKey
        forceKey = false
        frame += 1
        if !encoder.encode(
            p, at: CMTime(seconds: time, preferredTimescale: 60000), forceKey: key,
            output: { msg in
                peer?.send(msg, disposable: true, timestamp: captured) { ok in
                    if !ok {
                        encodeQueue.async {
                            forceKey = true
                            skips += 1
                        }
                    }
                }
            })
        {
            skips += 1
            if key { forceKey = true }
        }
    }
    func attach(_ conn: NWConnection) {
        guard peer == nil else {
            conn.cancel()
            return
        }
        peer = PeerLink(connection: conn, role: hosting ? .computer : .display, identity: identity) { event in
            switch event {
            case .compare(_, let key):
                guard (try? Data(contentsOf: folder.appendingPathComponent(hosting ? "display" : "host"))) == key else {
                    exit(4)
                }
                peer?.confirm()
            case .connected:
                if hosting {
                    encodeQueue.async {
                        prepare()
                        do { encoder = try VideoEncoder(width: w, height: h, codec: .h264) } catch {
                            print(error)
                            exit(5)
                        }
                        FileManager.default.createFile(
                            atPath: folder.appendingPathComponent("streaming").path, contents: nil)
                        began = ProcessInfo.processInfo.systemUptime
                        let t = DispatchSource.makeTimerSource(flags: .strict, queue: encodeQueue)
                        timer = t
                        t.schedule(deadline: .now(), repeating: .nanoseconds(16_666_667))
                        t.setEventHandler(handler: tick)
                        t.resume()
                    }
                }
            case .message(let packet):
                if case .controlMessage("keyframe") = packet.message, hosting {
                    encodeQueue.async { forceKey = true }
                    return
                }
                if case .controlMessage(let action) = packet.message, !hosting, action.hasPrefix("finish."),
                   let hostSkips = Int(action.dropFirst(7)), hostSkips >= 0 {
                    processing.async {
                        Task {
                            guard let writer, !latencies.isEmpty else { exit(6) }
                            do {
                                let dropped = try await writer.finish()
                                let sorted = latencies.sorted()
                                print(
                                    String(
                                        format:
                                            "Synthetic 1080p source, %.0f s, %d decoded frames (%.2f fps). Capture-to-decode ms p50 %.2f, p95 %.2f, worst %.2f. Host skips %d. Recorder drops %d.",
                                        duration, received, Double(received) / duration, sorted[(sorted.count - 1) / 2],
                                        sorted[Int(Double(sorted.count - 1) * 0.95)], sorted.last!, hostSkips, dropped))
                                guard let firstCapture, let lastCapture, lastCapture >= firstCapture,
                                      Double(lastCapture - firstCapture) / 1e6 >= duration - 2,
                                      received - dropped >= Int(duration * 24) else { exit(6) }
                                exit(0)
                            } catch {
                                print(error)
                                exit(7)
                            }
                        }
                    }
                    return
                }
                if case .compressedPicture = packet.message, !hosting {
                    processing.async {
                        do {
                            try decode.decode(packet.message) { pixel in
                                let now = DispatchTime.now().uptimeNanoseconds / 1000
                                latencies.append(Double(now - packet.timestamp) / 1000)
                                if writer == nil { writer = try? MovieWriter(url: movieURL, gif: false) }
                                writer?.append(
                                    pixel, time: CMTime(value: Int64(packet.timestamp), timescale: 1_000_000))
                                if firstCapture == nil { firstCapture = packet.timestamp }
                                lastCapture = packet.timestamp
                                received += 1
                            }
                        } catch { peer?.send(.controlMessage(action: "keyframe")) }
                    }
                }
            case .ended(let reason):
                fputs("video link: \(reason)\n", stderr)
                exit(8)
            }
        }
        peer?.start()
    }
    if hosting {
        let l = try NWListener(using: params, on: port)
        listener = l
        l.newConnectionHandler = attach
        l.stateUpdateHandler = {
            if case .ready = $0 {
                FileManager.default.createFile(atPath: folder.appendingPathComponent("ready").path, contents: nil)
            }
        }
        l.start(queue: .main)
    } else {
        attach(NWConnection(host: "127.0.0.1", port: port, using: params))
    }
    DispatchQueue.main.asyncAfter(deadline: .now() + 55) { exit(9) }
    dispatchMain()
#else
    import Foundation
    print("The loopback recording fixture requires macOS.")
#endif
