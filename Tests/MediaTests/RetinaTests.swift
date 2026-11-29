#if os(macOS)
    import AppKit
    import CoreGraphics
    import CoreVideo
    import DesktopCapture
    import Media
    import Metal
    import QuartzCore
    import XCTest

    final class RetinaTests: XCTestCase {
        private func equal(_ a: CVPixelBuffer, _ b: CVPixelBuffer) -> Bool {
            guard CVPixelBufferGetWidth(a) == RetinaFrame.width, CVPixelBufferGetHeight(a) == RetinaFrame.height,
                CVPixelBufferGetWidth(b) == RetinaFrame.width, CVPixelBufferGetHeight(b) == RetinaFrame.height,
                CVPixelBufferGetPixelFormatType(a) == CVPixelBufferGetPixelFormatType(b)
            else { return false }
            CVPixelBufferLockBaseAddress(a, .readOnly)
            CVPixelBufferLockBaseAddress(b, .readOnly)
            defer {
                CVPixelBufferUnlockBaseAddress(b, .readOnly)
                CVPixelBufferUnlockBaseAddress(a, .readOnly)
            }
            for y in 0..<RetinaFrame.height {
                let pa = CVPixelBufferGetBaseAddress(a)!.advanced(by: y * CVPixelBufferGetBytesPerRow(a))
                let pb = CVPixelBufferGetBaseAddress(b)!.advanced(by: y * CVPixelBufferGetBytesPerRow(b))
                if memcmp(pa, pb, RetinaFrame.pitch) != 0 { return false }
            }
            return true
        }

        func testLosslessFullDeltaAndAtomicRecovery() throws {
            let source = try RetinaFrame.buffer()
            let encoder = RetinaEncoder()
            let decoder = RetinaDecoder()
            CVPixelBufferLockBaseAddress(source, [])
            for row in 0..<RetinaFrame.height {
                let p = CVPixelBufferGetBaseAddress(source)!.advanced(by: row * CVPixelBufferGetBytesPerRow(source))
                    .assumingMemoryBound(to: UInt32.self)
                for x in 0..<RetinaFrame.width {
                    p[x] = 0xc000_0000 | UInt32(x % 1024) << 20 | UInt32(row % 1024) << 10 | UInt32((x + row) % 1024)
                }
            }
            CVPixelBufferUnlockBaseAddress(source, [])
            let full = try XCTUnwrap(encoder.encode(source))
            XCTAssertEqual(full.mask, RetinaFrame.fullMask)
            let first = try decoder.decode(full)
            XCTAssertTrue(equal(source, first))
            XCTAssertNil(try encoder.encode(source))
            CVPixelBufferLockBaseAddress(source, [])
            var rng: UInt32 = 0x3169_fa3d
            for y in 64..<128 {
                let row = CVPixelBufferGetBaseAddress(source)!.advanced(by: y * CVPixelBufferGetBytesPerRow(source))
                    .assumingMemoryBound(to: UInt32.self)
                for x in 0..<RetinaFrame.width {
                    rng ^= rng << 13
                    rng ^= rng >> 17
                    rng ^= rng << 5
                    row[x] = rng
                }
            }
            CVPixelBufferUnlockBaseAddress(source, [])
            let delta = try XCTUnwrap(encoder.encode(source))
            XCTAssertEqual(delta.mask, 2)
            XCTAssertEqual(delta.strips.first?.count, RetinaFrame.stripBytes)
            XCTAssertThrowsError(try RetinaDecoder().decode(delta))
            let bad = try RetinaFrame(number: delta.number, mask: delta.mask, strips: [Data([0xff])])
            XCTAssertThrowsError(try decoder.decode(bad))
            XCTAssertTrue(equal(source, try decoder.decode(delta)))
            XCTAssertFalse(equal(source, first))
            XCTAssertThrowsError(try decoder.decode(delta))
            CVPixelBufferLockBaseAddress(source, [])
            let edit = CVPixelBufferGetBaseAddress(source)!.advanced(by: 200 * CVPixelBufferGetBytesPerRow(source))
            edit.storeBytes(of: UInt32(0xfc37ca89), as: UInt32.self)
            CVPixelBufferUnlockBaseAddress(source, [])
            let editFrame = try XCTUnwrap(encoder.encode(source))
            XCTAssertEqual(editFrame.mask, 1 << 3)
            XCTAssertLessThan(try XCTUnwrap(editFrame.strips.first).count, 10_000)
            XCTAssertTrue(equal(source, try decoder.decode(editFrame)))
        }

        func testLosslessScrollAcrossStripAndTileBoundaries() throws {
            let source = try RetinaFrame.buffer()
            let old = RetinaEncoder(), motion = RetinaEncoder(motionCopies: true), decoder = RetinaDecoder()
            let w = 1480, h = 700, margin = 128, stride = w + margin * 2
            var texture = [UInt32](repeating: 0, count: stride * (h + margin * 2))
            var random: UInt32 = 0x5824_1347
            for i in texture.indices {
                random ^= random << 13
                random ^= random >> 17
                random ^= random << 5
                texture[i] = random
            }
            func page(_ dx: Int, _ dy: Int) {
                CVPixelBufferLockBaseAddress(source, [])
                defer { CVPixelBufferUnlockBaseAddress(source, []) }
                let pitch = CVPixelBufferGetBytesPerRow(source), base = CVPixelBufferGetBaseAddress(source)!
                texture.withUnsafeBytes { bytes in
                    for y in 0..<h {
                        let off = ((y + margin + dy) * stride + margin + dx) * 4
                        memcpy(base + (319 + y) * pitch + 337 * 4, bytes.baseAddress! + off, w * 4)
                    }
                }
            }
            page(0, 0)
            let first = try XCTUnwrap(motion.encode(source))
            XCTAssertTrue(equal(source, try decoder.decode(first)))
            _ = try old.encode(source)
            var oldBytes = 0, newBytes = 0
            for (x, y) in [(0, 4), (0, 17), (0, -19), (19, -19), (-5, -19), (-5, 68)] {
                page(x, y)
                let before = try XCTUnwrap(old.encode(source))
                let after = try XCTUnwrap(motion.encode(source))
                XCTAssertTrue(after.strips.contains { $0.count < RetinaFrame.stripBytes && $0.first == 4 })
                XCTAssertFalse(before.strips.contains { $0.count < RetinaFrame.stripBytes && $0.first == 4 })
                oldBytes += before.strips.reduce(0) { $0 + $1.count }
                newBytes += after.strips.reduce(0) { $0 + $1.count }
                let slot = try XCTUnwrap(after.strips.firstIndex { $0.count < RetinaFrame.stripBytes && $0.first == 4 })
                for offset in [1, 5, 13] {
                    var corrupt = after.strips
                    corrupt[slot][offset] = 0x70
                    XCTAssertThrowsError(try decoder.decode(RetinaFrame(number: after.number, mask: after.mask, strips: corrupt)))
                }
                var truncated = after.strips
                truncated[slot] = Data(truncated[slot].prefix(20))
                XCTAssertThrowsError(try decoder.decode(RetinaFrame(number: after.number, mask: after.mask, strips: truncated)))
                XCTAssertTrue(equal(source, try decoder.decode(after)))
            }
            XCTAssertLessThan(newBytes, oldBytes / 3)
            print("5K textured window scroll, six deltas: legacy", oldBytes, "bytes, motion", newBytes, "bytes")
        }

        @MainActor
        func testNativeMetalCopyIsPixelExact() throws {
            let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
            let blitter = try XCTUnwrap(RetinaBlitter(device: device))
            let pixel = try RetinaFrame.buffer()
            CVPixelBufferLockBaseAddress(pixel, [])
            for y in 0..<RetinaFrame.height {
                let row = CVPixelBufferGetBaseAddress(pixel)!.advanced(by: y * CVPixelBufferGetBytesPerRow(pixel)).assumingMemoryBound(to: UInt32.self)
                for x in 0..<RetinaFrame.width { row[x] = 0xc0000000 | UInt32(x & 1023) << 20 | UInt32(y & 1023) << 10 | UInt32((x ^ y) & 1023) }
            }
            CVPixelBufferUnlockBaseAddress(pixel, [])
            let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgr10a2Unorm, width: RetinaFrame.width, height: RetinaFrame.height, mipmapped: false)
            desc.storageMode = .private
            desc.usage = .shaderRead
            let texture = try XCTUnwrap(device.makeTexture(descriptor: desc))
            let back = try XCTUnwrap(device.makeBuffer(length: RetinaFrame.height * RetinaFrame.pitch, options: .storageModeShared))
            let command = try XCTUnwrap(device.makeCommandQueue()?.makeCommandBuffer())
            let wrongSize = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgr10a2Unorm, width: 16, height: 16, mipmapped: false)
            XCTAssertFalse(blitter.copy(pixel, to: try XCTUnwrap(device.makeTexture(descriptor: wrongSize)), in: command))
            XCTAssertTrue(blitter.copy(pixel, to: texture, in: command))
            let layer = CAMetalLayer()
            layer.device = device
            layer.pixelFormat = .bgr10a2Unorm
            layer.framebufferOnly = false
            layer.colorspace = CGColorSpace(name: CGColorSpace.displayP3)
            layer.drawableSize = CGSize(width: RetinaFrame.width, height: RetinaFrame.height)
            let drawable = try XCTUnwrap(layer.nextDrawable())
            XCTAssertTrue(blitter.copy(pixel, to: drawable.texture, in: command))
            command.present(drawable)
            let library = try device.makeLibrary(source: """
                #include <metal_stdlib>
                using namespace metal;
                kernel void readRGB(texture2d<float, access::read> input [[texture(0)]], device float4 *value [[buffer(0)]]) {
                    value[0] = input.read(uint2(677, 341));
                }
                """, options: nil)
            let pipeline = try device.makeComputePipelineState(function: try XCTUnwrap(library.makeFunction(name: "readRGB")))
            let sample = try XCTUnwrap(device.makeBuffer(length: MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared))
            let compute = try XCTUnwrap(command.makeComputeCommandEncoder())
            compute.setComputePipelineState(pipeline)
            compute.setTexture(texture, index: 0)
            compute.setBuffer(sample, offset: 0, index: 0)
            let one = MTLSize(width: 1, height: 1, depth: 1)
            compute.dispatchThreadgroups(one, threadsPerThreadgroup: one)
            compute.endEncoding()
            let read = try XCTUnwrap(command.makeBlitCommandEncoder())
            read.copy(from: texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: .init(x: 0, y: 0, z: 0),
                      sourceSize: .init(width: RetinaFrame.width, height: RetinaFrame.height, depth: 1),
                      to: back, destinationOffset: 0, destinationBytesPerRow: RetinaFrame.pitch,
                      destinationBytesPerImage: RetinaFrame.height * RetinaFrame.pitch)
            read.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)
            let rgba = sample.contents().load(as: SIMD4<Float>.self)
            for (actual, expected) in zip([rgba.x, rgba.y, rgba.z, rgba.w], [677, 341, 677 ^ 341, 1023]) {
                XCTAssertEqual(actual, Float(expected) / 1023, accuracy: 0.00001)
            }
            CVPixelBufferLockBaseAddress(pixel, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(pixel, .readOnly) }
            for y in 0..<RetinaFrame.height {
                guard memcmp(CVPixelBufferGetBaseAddress(pixel)!.advanced(by: y * CVPixelBufferGetBytesPerRow(pixel)),
                             back.contents().advanced(by: y * RetinaFrame.pitch), RetinaFrame.pitch) == 0 else {
                    return XCTFail("GPU readback differs on row " + String(y))
                }
            }
        }

        @MainActor
        func testNativeCaptureAcrossAuthenticatedTCP() async throws {
            guard ProcessInfo.processInfo.environment["DUALSCREEN_NATIVE_CAPTURE"] == "1" else {
                throw XCTSkip("Enable DUALSCREEN_NATIVE_CAPTURE for the virtual-display and TLS integration test.")
            }
            let offered = expectation(description: "TLS video listener")
            var ticket: RetinaTicket?
            let host = try RetinaVideoHost(
                offer: { value in
                    DispatchQueue.main.async {
                        ticket = value
                        offered.fulfill()
                    }
                },
                failure: { e in print("Retina host:", e) })
            defer { host.stop() }
            await fulfillment(of: [offered], timeout: 10)
            let offer = try XCTUnwrap(ticket)
            let parsed = try XCTUnwrap(RetinaTicket(action: offer.action))
            let rendered = expectation(description: "Received the full virtual display")
            var image: CVPixelBuffer?
            let viewer = RetinaVideoViewer(
                host: "127.0.0.1", ticket: parsed,
                present: { value, _, _ in
                    if image == nil {
                        image = value
                        rendered.fulfill()
                    }
                }, failure: { _ in })
            defer { viewer.stop() }
            let sample = FirstNativeSample()
            let capture = DesktopStream(
                frame: { pixel, _ in
                    if sample.take(pixel) { host.offer(pixel) }
                }, audio: { _ in }, stopped: { e in print("Capture stopped:", e) })
            try await capture.start(extend: true, width: 5120, height: 2880, fps: 60, sound: false, retina: true)
            var target: NSScreen?
            for _ in 0..<30 {
                target = NSScreen.screens.first { ($0.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.uint32Value == capture.displayID }
                if target != nil { break }
                try await Task.sleep(nanoseconds: 50_000_000)
            }
            guard let target else {
                await capture.stop()
                return XCTFail("Could not identify the virtual screen")
            }
            let window = NSWindow(contentRect: target.frame, styleMask: .borderless, backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false
            window.level = .floating
            window.setFrame(target.frame, display: true)
            window.contentView = PixelStripes()
            window.orderFrontRegardless()
            defer { window.close() }
            let mode = CGDisplayCopyDisplayMode(capture.displayID)
            await fulfillment(of: [rendered], timeout: 18)
            await capture.stop()
            XCTAssertEqual(mode?.width, 2560)
            XCTAssertEqual(mode?.pixelWidth, 5120)
            let original = try XCTUnwrap(sample.pixel())
            let received = try XCTUnwrap(image)
            XCTAssertEqual(CVPixelBufferGetPixelFormatType(original), kCVPixelFormatType_ARGB2101010LEPacked)
            let captureColor = try XCTUnwrap(CVImageBufferGetColorSpace(original)?.takeUnretainedValue())
            XCTAssertEqual(captureColor.name, CGColorSpace.displayP3)
            XCTAssertTrue(equal(original, received))
            print(
                "Live ScreenCaptureKit 5120x2880 RGB10, 2560x1440 logical, adjacent physical RGB/white pixels resolved, 58,982,400 bytes compared over authenticated loopback TCP"
            )
        }
        @MainActor
        func testPacedFiveKLoopbackWhenRequested() async throws {
            guard ProcessInfo.processInfo.environment["DUALSCREEN_RETINA_BENCH"] == "1" else {
                throw XCTSkip("Optional paced native 5K benchmark")
            }
            for pattern in ["moving 16px marker", "moving RGB10 ramp", "changing RGB10 noise"] {
                var sources = [CVPixelBuffer]()
                for step in 0..<4 {
                    let source = try RetinaFrame.buffer()
                    CVPixelBufferLockBaseAddress(source, [])
                    var noise = UInt32(step + 1) &* 0x9e37_79b9
                    for y in 0..<RetinaFrame.height {
                        let row = CVPixelBufferGetBaseAddress(source)!.advanced(
                            by: y * CVPixelBufferGetBytesPerRow(source)
                        ).assumingMemoryBound(to: UInt32.self)
                        let offset = pattern == "moving RGB10 ramp" ? step * 19 : 0
                        if pattern == "changing RGB10 noise" {
                            for x in 0..<RetinaFrame.width {
                                noise ^= noise << 13
                                noise ^= noise >> 17
                                noise ^= noise << 5
                                row[x] = noise | 0xc000_0000
                            }
                            continue
                        }
                        for x in 0..<RetinaFrame.width {
                            let r = UInt32((x + offset) & 1023)
                            let g = UInt32((y + offset) & 1023)
                            let b = UInt32((x + y + offset) & 1023)
                            row[x] = 0xc000_0000 | r << 20 | g << 10 | b
                        }
                        if (80..<96).contains(y) {
                            for x in (step * 32)..<(step * 32 + 16) { row[x] = 0xffff_ffff }
                        }
                    }
                    CVPixelBufferGetBaseAddress(source)!.storeBytes(of: UInt32(step), as: UInt32.self)
                    CVPixelBufferUnlockBaseAddress(source, [])
                    sources.append(source)
                }
                let offered = expectation(description: "Video listener")
                var ticket: RetinaTicket?
                let host = try RetinaVideoHost(
                    offer: { t in
                        DispatchQueue.main.async {
                            ticket = t
                            offered.fulfill()
                        }
                    },
                    failure: { XCTFail("Benchmark host: " + $0.localizedDescription) })
                defer { host.stop() }
                await fulfillment(of: [offered], timeout: 5)
                var intervals = [Double]()
                var bytes = 0
                var count = 0
                var start = 0.0
                var last = 0.0
                var lastImage: CVPixelBuffer?
                let initial = expectation(description: "First full frame")
                let viewer = RetinaVideoViewer(
                    host: "127.0.0.1", ticket: try XCTUnwrap(ticket),
                    present: { image, n, _ in
                        lastImage = image
                        let now = ProcessInfo.processInfo.systemUptime
                        if start == 0 {
                            start = now
                            last = now
                            initial.fulfill()
                            return
                        }
                        intervals.append(1000 * (now - last))
                        last = now
                        bytes += n
                        count += 1
                    }, failure: { XCTFail("Benchmark viewer: " + $0.localizedDescription) })
                defer { viewer.stop() }
                host.offer(sources[0])
                await fulfillment(of: [initial], timeout: 8)
                let clock = ContinuousClock()
                let origin = clock.now
                for i in 1...360 {
                    try await clock.sleep(until: origin.advanced(by: .nanoseconds(i * 1_000_000_000 / 60)))
                    host.offer(sources[i % 4])
                }
                try await Task.sleep(nanoseconds: 300_000_000)
                let image = try XCTUnwrap(lastImage)
                CVPixelBufferLockBaseAddress(image, .readOnly)
                let id = Int(CVPixelBufferGetBaseAddress(image)!.load(as: UInt32.self))
                CVPixelBufferUnlockBaseAddress(image, .readOnly)
                XCTAssertTrue((0..<4).contains(id))
                XCTAssertTrue((0..<4).contains(id) && equal(image, sources[id]))
                XCTAssertGreaterThan(count, 4, "The stream must continue to deliver frames during motion")
                let sorted = intervals.sorted()
                XCTAssertFalse(sorted.isEmpty)
                if !sorted.isEmpty {
                    print(
                        String(
                            format:
                                "5K TLS %@, 360 offered after reference, %d decoded, %.2f fps, %.1f Mbit/s, decoded frame interval p95 %.2f ms",
                            pattern, count,
                            Double(count) / (last - start),
                            Double(bytes) * 8e-6 / (last - start), sorted[Int(ceil(0.95 * Double(sorted.count))) - 1]))
                }
            }
        }

    }
    @MainActor private final class PixelStripes: NSView {
        override func draw(_ dirtyRect: NSRect) {
            guard let c = NSGraphicsContext.current?.cgContext else { return }
            c.setShouldAntialias(false)
            let colours = [NSColor.red, .green, .blue, .white]
            let scale = window?.backingScaleFactor ?? 2
            for x in 0..<Int(bounds.width * scale) {
                c.setFillColor(colours[x % 4].cgColor)
                c.fill(CGRect(x: CGFloat(x) / scale, y: 0, width: 1 / scale, height: bounds.height))
            }
        }
    }

    private final class FirstNativeSample: @unchecked Sendable {
        private let lock = NSLock()
        private var value: CVPixelBuffer?
        func take(_ pixel: CVPixelBuffer) -> Bool {
            lock.lock()
            defer { lock.unlock() }
            guard value == nil, CVPixelBufferGetPixelFormatType(pixel) == kCVPixelFormatType_ARGB2101010LEPacked,
                CVPixelBufferGetWidth(pixel) == 5120 else { return false }
            CVPixelBufferLockBaseAddress(pixel, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(pixel, .readOnly) }
            let line = CVPixelBufferGetBaseAddress(pixel)!.advanced(by: 1440 * CVPixelBufferGetBytesPerRow(pixel)).assumingMemoryBound(to: UInt32.self)
            var seen = Set<Int>()
            for x in 2560..<2564 {
                let p = line[x]
                let rgb = (Int((p >> 20) & 1023), Int((p >> 10) & 1023), Int(p & 1023))
                // The macOS drawing colour space can transform saturated primaries to P3.
                let high = (rgb.0 > 800 ? 4 : 0) + (rgb.1 > 800 ? 2 : 0) + (rgb.2 > 800 ? 1 : 0)
                seen.insert(high)
            }
            guard seen == [1, 2, 4, 7] else { return false }
            value = pixel
            return true
        }
        func pixel() -> CVPixelBuffer? {
            lock.lock()
            defer { lock.unlock() }
            return value
        }
    }
#endif
