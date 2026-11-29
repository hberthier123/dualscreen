import CoreImage
import ImageIO
import Media
import Wire
import MetalKit
import SwiftUI

#if os(macOS)
    final class TimingState: @unchecked Sendable {
        private let lock = NSLock()
        private var gpu: Double?, presented: Double?, emitted = false, code: Int?
        func setGPU(_ t: Double, code: Int? = nil) { lock.lock(); gpu = t; self.code = code; lock.unlock() }
        func setPresented(_ t: Double) { lock.lock(); presented = t; lock.unlock() }
        func complete(timing: RetinaTiming, drawn: Double, entered: Double = 0) -> FrameTimingSample? {
            lock.lock(); defer { lock.unlock() }
            guard !emitted, let gpu, let presented else { return nil }
            emitted = true
            let stamped = code.map { timing.with(code: $0) } ?? timing
            return FrameTimingSample(timing: stamped, drawn: drawn, gpuDone: gpu, presented: presented > 0 ? presented : nil,
                                     entered: entered)
        }
    }
    /// Receive timings for one frame, from header arrival to the GPU and the panel (CACurrentMediaTime seconds).
    struct FrameTimingSample {
        let timing: RetinaTiming, drawn: Double, gpuDone: Double, presented: Double?
        /// `draw(in:)` entered on the main thread, before it asks for the drawable (0: not recorded). `drawn` is
        /// taken once the frame is encoded, just before it is presented and committed.
        var entered = 0.0
    }

    /// A filesystem write on the iMac can take several refresh periods. Keep both logs off the presentation thread.
    private enum DisplayLog {
        private static let queue = DispatchQueue(label: "net.dualscreen.display.log", qos: .utility)
        private static let logURL: URL = {
            let dir = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs/DualScreen")
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            return dir.appendingPathComponent("LegacyDisplay.log")
        }()
        private static let probeHandle: FileHandle? = {
            let url = logURL.deletingLastPathComponent().appendingPathComponent("probe.log")
            if !FileManager.default.fileExists(atPath: url.path) { FileManager.default.createFile(atPath: url.path, contents: nil) }
            let handle = try? FileHandle(forWritingTo: url)
            handle?.seekToEndOfFile()
            return handle
        }()

        static func probe(_ sample: FrameTimingSample) {
            queue.async {
                let t = sample.timing
                let line = String(format: "%d %.6f %.6f %.6f %.6f %.6f %.6f %d\n", t.code, t.header,
                                  t.read, t.decoded, sample.drawn, sample.gpuDone, sample.presented ?? 0, t.strips)
                probeHandle?.write(Data(line.utf8))
            }
        }

        static func write(_ line: String) {
            queue.async {
                let data = Data(line.utf8)
                if let handle = try? FileHandle(forWritingTo: logURL) {
                    handle.seekToEndOfFile()
                    handle.write(data)
                    try? handle.close()
                } else {
                    try? data.write(to: logURL)
                }
            }
        }
    }
#endif

final class FrameSurface: NSObject, MTKViewDelegate {
    var onPresented: (() -> Void)?
    #if os(macOS)
        var onTiming: ((FrameTimingSample) -> Void)?
    #endif
    private var sequence: UInt64 = 0, reported: UInt64 = 0
    private weak var view: MTKView?
    private var pixel: CVPixelBuffer?
    private var context: CIContext?
    private var queue: MTLCommandQueue?
    private var outputColorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
    #if os(macOS)
        private var blitter: RetinaBlitter?
        private var gpuPresenter: RetinaGPUPresenter?
        /// Frame shown by the GPU decode path; replacing it lets its pin go once its last draw has completed.
        private var gpuFrame: RetinaGPUFrame?
        /// One decoded GPU frame may wait for the next VSync slot; the decoder uses three VRAM reference buffers.
        /// Prevents frame overwrites when two frames arrive within one VBlank presentation-callback jitter window.
        private var pendingGPUFrames = [RetinaGPUFrame]()
        private static let pendingGPUQueueLimit = 1
        /// Smooth 60 Hz presentation pacing under VSync (`present.smoothPacing`, default ON): uses Metal's
        /// `present(_:afterMinimumDuration:)` during continuous motion so consecutive frames lock onto strictly
        /// consecutive 60 Hz refreshes instead of doubling up or dropping.
        private static let smoothPacing: Bool = UserDefaults.standard.object(forKey: "present.smoothPacing") as? Bool ?? true
        /// Minimum presentation spacing (`present.minDurationMs`, default 10 ms — strictly > 8.33 ms so two frames
        /// never collide in one 60 Hz VBlank, and < 16.67 ms with 6.6 ms jitter margin so a refresh is never skipped).
        private static let smoothMinDuration: Double = {
            let ms = UserDefaults.standard.object(forKey: "present.minDurationMs") as? Double ?? 10.0
            return min(max(ms, 4.0), 15.0) / 1000.0
        }()
        /// Statistics overlay, copied into every drawn frame (`RetinaHUD`).
        private(set) var hud: RetinaHUD?
        private var timedSequence: UInt64 = 0, lastDraw = 0.0, overlayDrawn = 0, overlayRetry = false
        /// Tear-free presentation (`present.vsync`, off unless set to YES): a frame goes on the panel at a refresh,
        /// whole, which on this path costs about 20 ms (measured: header to glass 30 ms against 10 to 14). Off, a
        /// frame flips the moment it is drawn, part-way down the panel: sooner, and torn wherever the picture
        /// moves. Read again every second, so the default can be changed on a running display.
        private(set) var syncPresent = false
        /// Frames handed to the panel and not on it yet, and since when. With vsync each refresh shows one frame,
        /// so a second one presented in the same refresh would queue behind the first and every later frame behind
        /// it: a delay that only grows (the host's 60 frames a second and this panel's 60 Hz are two clocks). Here
        /// a frame that arrives while the pipeline is full is queued (up to 2) and drawn as soon as an in-flight
        /// frame reaches the panel.
        private var inFlight = 0, inFlightSince = 0.0, heldFrame = false
        private var retryWork: DispatchWorkItem?
        /// Changes whenever the count is started over, so that a frame presented before that does not count down
        /// one presented after it (which would let two frames into one refresh from then on).
        private var flightEpoch: UInt64 = 0
        /// Frames replaced while held (never shown), since the last `takeSkipped()`.
        private var skipped = 0
        func takeSkipped() -> Int {
            defer { skipped = 0 }
            return skipped
        }
        private var sessionVSync: Bool?
        func setSessionVSync(_ enabled: Bool?) {
            sessionVSync = enabled
            applyPresentMode()
        }
        func applyPresentMode() {
            let wanted = sessionVSync ?? (UserDefaults.standard.object(forKey: "present.vsync") as? Bool ?? false)
            let layer = view?.layer as? CAMetalLayer
            guard wanted != syncPresent || layer?.displaySyncEnabled != wanted else { return }
            syncPresent = wanted
            layer?.displaySyncEnabled = wanted
            if wanted, UserDefaults.standard.integer(forKey: "present.drawables") == 0 {
                layer?.maximumDrawableCount = 3
            }
            resetFlight()
            if !wanted, !pendingGPUFrames.isEmpty {
                let newest = pendingGPUFrames.removeLast()
                pendingGPUFrames.removeAll(keepingCapacity: true)
                sequence &+= 1
                pixel = nil
                gpuFrame = newest
                blitter?.reset()
                drawHeld()
            } else if !pendingGPUFrames.isEmpty {
                drainPendingGPUFrames()
            } else if heldFrame {
                drawHeld()
            }
        }
        private func resetFlight() {
            retryWork?.cancel()
            retryWork = nil
            inFlight = 0
            flightEpoch &+= 1
        }
        /// Maximum frames allowed in flight simultaneously under VSync (`present.vsyncDepth`, default 2, range 1...3).
        /// Allowing 2 in flight lets frame N+1 prepare for VBlank k+1 while frame N is latched/scanning out on VBlank k
        /// (full 60 fps instead of locking to 30 fps when `addPresentedHandler` fires after scan-out), while still
        /// capping queued depth so drift between the host and panel 60 Hz clocks never builds unbounded latency.
        private static let vsyncMaxInFlight: Int = {
            let v = UserDefaults.standard.integer(forKey: "present.vsyncDepth")
            return v > 0 ? min(max(v, 1), 3) : 2
        }()
        /// Whether the frame just shown has to wait for an earlier one to reach the panel. A presented frame
        /// that never reports back (panel asleep, window covered) stops counting after a few refreshes.
        private func mustHold() -> Bool {
            guard syncPresent, inFlight >= Self.vsyncMaxInFlight else { return false }
            if CACurrentMediaTime() - inFlightSince > (inFlight > 1 ? 0.12 : 0.05) {
                resetFlight()
                return false
            }
            return true
        }
        private func presentedOne(_ epoch: UInt64) {
            guard epoch == flightEpoch else { return }
            inFlight = max(0, inFlight - 1)
            if inFlight > 0 { inFlightSince = CACurrentMediaTime() }
            if !pendingGPUFrames.isEmpty {
                drainPendingGPUFrames()
            } else if heldFrame, inFlight < Self.vsyncMaxInFlight {
                drawHeld()
            }
        }
        private func drainPendingGPUFrames() {
            while !pendingGPUFrames.isEmpty {
                if mustHold() {
                    heldFrame = true
                    retryHeld(after: inFlight > 1 ? 0.10 : 0.05, startingOver: true)
                    return
                }
                let next = pendingGPUFrames.removeFirst()
                sequence &+= 1
                pixel = nil
                gpuFrame = next
                blitter?.reset()
                drawHeld()
                if heldFrame {
                    // Drawable pool was temporarily busy; keep this frame at the head so retry draws it in order.
                    pendingGPUFrames.insert(next, at: 0)
                    return
                }
            }
        }
        /// Show the current picture: now, or once the frame before it is on the panel (vsync only).
        private func presentNow() {
            if mustHold() {
                if heldFrame { skipped += 1 }
                heldFrame = true
                // Should the frame in flight never report (its drawable was dropped), this one still shows.
                retryHeld(after: inFlight > 1 ? 0.10 : 0.05, startingOver: true)
                return
            }
            drawHeld()
        }
        /// Draw now. `draw(in:)` clears `heldFrame` once it has a drawable; without one (the pool is busy, the
        /// panel is waking) the picture would stay undrawn until the next frame, which on a still screen never
        /// comes, so it is tried once more.
        private func drawHeld() {
            heldFrame = true
            view?.draw()
            if heldFrame { retryHeld(after: 0.02, startingOver: false) }
        }
        private func retryHeld(after delay: Double, startingOver: Bool) {
            retryWork?.cancel()
            let waiting = sequence
            let work = DispatchWorkItem { [weak self] in
                guard let self else { return }
                self.retryWork = nil
                guard self.heldFrame, self.sequence == waiting else { return }
                if startingOver { self.resetFlight() }
                if !self.pendingGPUFrames.isEmpty {
                    self.drainPendingGPUFrames()
                    return
                }
                self.view?.draw()
                self.heldFrame = false  // one retry per picture: no polling while the window cannot draw
            }
            retryWork = work
            DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: work)
        }
        /// Draw the current picture again so that a changed overlay shows while no new frame arrives. Frames that
        /// are flowing carry the overlay themselves, so within half a second of the last draw this waits to see
        /// whether one does.
        func refreshOverlay() {
            guard let view, let hud, hud.generation != overlayDrawn else { return }
            let idle = CACurrentMediaTime() - lastDraw
            if idle > 0.5 {
                view.draw()
            } else if !overlayRetry {
                overlayRetry = true
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.55 - idle) { [weak self] in
                    self?.overlayRetry = false
                    self?.refreshOverlay()
                }
            }
        }
        /// Metal device and queue for a GPU decoder: frames decoded on this queue are ordered before their draws.
        var metal: (device: MTLDevice, queue: MTLCommandQueue)? {
            guard let device = view?.device, let queue else { return nil }
            return (device, queue)
        }
        /// The host's pointer, drawn on the iMac as a Core Animation layer over the picture: one `position` write
        /// per update, no implicit animation, no AppKit layout (layer design: Gemini 4 Neon High).
        private let pointer = PointerLayer()
        /// Switches for bisecting the pointer path on a running display, all ON unless set to NO (read at launch):
        /// `cursor.warpAsync` issues hardware warps on `CursorWarper`'s queue instead of the main thread;
        /// `pointer.detachOverlays` keeps the pointer layer (and RetinaPanel's hint) out of the view while hidden,
        /// so the Metal layer is the only layer in it; `pointer.holdHardware` lets RetinaPanel keep the hardware
        /// path while its window is not key (`RetinaPanel.updateHardwarePointer`).
        static let warpAsync = UserDefaults.standard.object(forKey: "cursor.warpAsync") as? Bool ?? true
        static let detachOverlays = UserDefaults.standard.object(forKey: "pointer.detachOverlays") as? Bool ?? true
        static let holdHardware = UserDefaults.standard.object(forKey: "pointer.holdHardware") as? Bool ?? true
        private let warper: CursorWarper? = FrameSurface.warpAsync ? CursorWarper(minInterval: FrameSurface.warpMinInterval) : nil
        private var hardwareMoves = 0, layerMoves = 0, mainWarps = 0, shapeUpdates = 0
        /// Pointer work since the last call, for the per-second log line: positions handed to the hardware cursor,
        /// moves of the layer, warps issued, shapes set, and how many layers sit in the view with the Metal layer.
        func takePointerStats() -> (hardware: Int, layer: Int, warps: Int, shapes: Int, overlays: Int) {
            defer { hardwareMoves = 0; layerMoves = 0; mainWarps = 0; shapeUpdates = 0 }
            return (hardwareMoves, layerMoves, mainWarps + (warper?.takeIssued() ?? 0), shapeUpdates,
                    view?.layer?.sublayers?.count ?? 0)
        }
        /// Leaving the hardware path: nothing still queued, on either thread, may move the cursor afterwards.
        private func forgetWarps() {
            cancelPendingWarp()
            if lastWarpedPoint != nil { warper?.cancel() }
            lastWarpedPoint = nil
        }
        private func hidePointerLayer() {
            pointer.hide()
            if Self.detachOverlays, pointer.superlayer != nil { pointer.removeFromSuperlayer() }
        }
        var localMouse = false { didSet { placePointer() } }
        var cursorUpdated: ((NSCursor) -> Void)?
        /// Move the iMac's hardware cursor to the host position instead of drawing the layer (`pointer.hardware`):
        /// the cursor plane skips window compositing. Set by RetinaPanel, which also owns mouse association.
        var hardwarePointer = false {
            didSet {
                if !hardwarePointer {
                    forgetWarps()
                    setHardwareCursorHidden(false)
                }
                placePointer()
            }
        }
        private var hardwareCursorHidden = false
        private var lastWarpedPoint: CGPoint?
        private var lastWarpAt = 0.0
        private var pendingWarpPoint: CGPoint?
        private var warpWork: DispatchWorkItem?
        /// Cap hardware cursor `CGWarpMouseCursorPosition` IPC rate (`cursor.warpMaxHz`, default 120 Hz; 0 = unthrottled).
        /// Calling `CGWarpMouseCursorPosition` 400-530 times/s on a 60 Hz display thrashes WindowServer and drops
        /// video frames on macOS Ventura; 120 Hz (2x panel refresh) stays silky smooth with 4.5x fewer WindowServer IPCs.
        private static let warpMinInterval: Double = {
            if let v = UserDefaults.standard.object(forKey: "cursor.warpMaxHz") as? Double {
                return v <= 0 ? 0 : (1.0 / min(max(v, 30.0), 1000.0))
            }
            return 1.0 / 120.0
        }()
        private var pointerPosition: CGPoint?
        private var pointerHotSpot = NSCursor.arrow.hotSpot
        private var pointerImage: NSImage?
        private func cancelPendingWarp() {
            warpWork?.cancel()
            warpWork = nil
            pendingWarpPoint = nil
        }
        private func flushPendingWarp() {
            warpWork = nil
            guard hardwarePointer, !localMouse, let target = pendingWarpPoint else {
                pendingWarpPoint = nil
                return
            }
            pendingWarpPoint = nil
            if target != lastWarpedPoint {
                CGWarpMouseCursorPosition(target)
                mainWarps += 1
                lastWarpedPoint = target
                lastWarpAt = CACurrentMediaTime()
            }
        }
        private func setHardwareCursorHidden(_ hidden: Bool) {
            guard hidden != hardwareCursorHidden else { return }
            hardwareCursorHidden = hidden
            if hidden {
                CGDisplayHideCursor(CGMainDisplayID())
            } else {
                CGDisplayShowCursor(CGMainDisplayID())
            }
        }
        deinit {
            cancelPendingWarp()
            warper?.cancel()
            if hardwareCursorHidden { CGDisplayShowCursor(CGMainDisplayID()) }
        }
        func point(_ value: CGPoint?) {
            pointerPosition = value
            placePointer()
        }
        func shape(_ data: Data, hotX: Double, hotY: Double) {
            guard data.count <= 128 * 1024, (0...1).contains(hotX), (0...1).contains(hotY),
                  let source = CGImageSourceCreateWithData(data as CFData, nil),
                  CGImageSourceGetType(source) as String? == "public.png",
                  let info = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
                  let w = info[kCGImagePropertyPixelWidth] as? Int, let h = info[kCGImagePropertyPixelHeight] as? Int,
                  (1...256).contains(w), (1...256).contains(h),
                  let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { return }
            shapeUpdates += 1
            let size = CGSize(width: CGFloat(w)/2, height: CGFloat(h)/2)
            let picture = NSImage(cgImage: image, size: size)
            pointerImage = picture
            pointerHotSpot = CGPoint(x: hotX * size.width, y: hotY * size.height)
            pointer.setShape(image, size: size, hotX: hotX, hotY: hotY)
            // A fresh `NSCursor(image:)` is a new cursor image for WindowServer to register every time the host's
            // pointer changes shape; the same few shapes come back constantly (arrow, I-beam, hand), so keep them.
            let key = ShapeKey(data: data, hotX: hotX, hotY: hotY)
            let cursor: NSCursor
            if Self.shapeCache, let known = shapeCursors[key] {
                cursor = known
                shapeCacheHits += 1
            } else {
                cursor = NSCursor(image: picture, hotSpot: pointerHotSpot)
                if Self.shapeCache {
                    if shapeCursors.count >= 64 { shapeCursors.removeAll(keepingCapacity: true) }
                    shapeCursors[key] = cursor
                }
            }
            cursorUpdated?(cursor)
            placePointer()
        }
        private struct ShapeKey: Hashable { let data: Data, hotX: Double, hotY: Double }
        /// `cursor.shapeCache` (default ON): reuse the `NSCursor` of a shape seen before.
        private static let shapeCache = UserDefaults.standard.object(forKey: "cursor.shapeCache") as? Bool ?? true
        private var shapeCursors: [ShapeKey: NSCursor] = [:]
        /// Shapes answered from `shapeCursors` since the panel last logged.
        private var shapeCacheHits = 0
        func takeShapeCacheHits() -> Int { defer { shapeCacheHits = 0 }; return shapeCacheHits }
        private func placePointer() {
            let source = gpuFrame != nil ? CGSize(width: RetinaFrame.width, height: RetinaFrame.height)
                : pixel.map { CGSize(width: CVPixelBufferGetWidth($0), height: CVPixelBufferGetHeight($0)) }
            // RetinaPanel clears `hardwarePointer` whenever the hardware path has to end; the key-window test here
            // only remains for `pointer.holdHardware` NO.
            if hardwarePointer, !localMouse, let view, let window = view.window,
               Self.holdHardware || (window.isKeyWindow && NSApp.isActive), let primary = NSScreen.screens.first {
                hidePointerLayer()
                guard let p = pointerPosition, let source else {
                    forgetWarps()
                    setHardwareCursorHidden(true)
                    return
                }
                let fit = PictureGeometry.rect(source: source, canvas: view.bounds.size)
                let at = CGPoint(x: fit.minX + p.x * fit.width, y: fit.maxY - p.y * fit.height)
                // View point -> screen (bottom-left origin) -> CG global (top-left of the primary display).
                let onScreen = window.convertPoint(toScreen: view.convert(at, to: nil))
                let target = CGPoint(x: (onScreen.x * 2).rounded() * 0.5,
                                     y: ((primary.frame.maxY - onScreen.y) * 2).rounded() * 0.5)
                if let warper {
                    // `lastWarpedPoint` is the last target handed over: the queue warps to the newest one.
                    if target != lastWarpedPoint {
                        hardwareMoves += 1
                        lastWarpedPoint = target
                        warper.warp(to: target)
                    }
                } else if target != lastWarpedPoint {
                    if target != pendingWarpPoint { hardwareMoves += 1 }
                    let now = CACurrentMediaTime()
                    let minGap = Self.warpMinInterval
                    let elapsed = now - lastWarpAt
                    if minGap == 0 || elapsed >= minGap {
                        cancelPendingWarp()
                        CGWarpMouseCursorPosition(target)
                        mainWarps += 1
                        lastWarpedPoint = target
                        lastWarpAt = now
                    } else {
                        pendingWarpPoint = target
                        if warpWork == nil {
                            let item = DispatchWorkItem { [weak self] in self?.flushPendingWarp() }
                            warpWork = item
                            DispatchQueue.main.asyncAfter(deadline: .now() + (minGap - elapsed), execute: item)
                        }
                    }
                } else {
                    cancelPendingWarp()
                }
                setHardwareCursorHidden(false)
                return
            }
            forgetWarps()
            setHardwareCursorHidden(false)
            guard !localMouse, let view, let p = pointerPosition, let source else { hidePointerLayer(); return }
            let fit = PictureGeometry.rect(source: source, canvas: view.bounds.size)
            let at = CGPoint(x: fit.minX + p.x * fit.width, y: fit.maxY - p.y * fit.height)
            if pointer.superlayer == nil { view.layer?.addSublayer(pointer); pointer.applyPendingShape() }
            if pointer.isHidden || pointer.position != at { layerMoves += 1 }
            pointer.place(at, contentsScale: view.window?.backingScaleFactor ?? 2)
        }
    #endif
    /// Device and queue to draw with, set before `attach` when a GPU decoder shares them.
    var preferredMetal: (device: MTLDevice, queue: MTLCommandQueue)?
    func attach(_ view: MTKView) {
        self.view = view
        if let preferredMetal {
            view.device = preferredMetal.device
        } else {
            #if os(macOS)
                let displayID = (view.window?.screen?.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.uint32Value
                view.device = displayID.flatMap(CGDirectDisplayCopyCurrentMetalDevice) ?? MTLCreateSystemDefaultDevice()
            #else
                view.device = MTLCreateSystemDefaultDevice()
            #endif
        }
        guard let device = view.device else { return }
        queue = preferredMetal?.queue ?? device.makeCommandQueue()
        context = CIContext(mtlDevice: device, options: [.cacheIntermediates: false])
        #if os(macOS)
            blitter = RetinaBlitter(device: device)
            gpuPresenter = RetinaGPUPresenter(device: device)
            hud = RetinaHUD(device: device)
            view.wantsLayer = true
            if let arrow = NSCursor.arrow.image.cgImage(forProposedRect: nil, context: nil, hints: nil) {
                let size = NSCursor.arrow.image.size
                pointer.setShape(arrow, size: size, hotX: NSCursor.arrow.hotSpot.x / size.width,
                                 hotY: NSCursor.arrow.hotSpot.y / size.height)
            }
            if !Self.detachOverlays { view.layer?.addSublayer(pointer); pointer.applyPendingShape() }
        #endif
        (view.layer as? CAMetalLayer)?.colorspace = outputColorSpace
        #if os(macOS)
            // Present-path switches on the receiver: `present.vsync` (see `syncPresent`);
            // `present.drawables` 2 keeps one frame less queued than the default 3 (read once per panel).
            if let layer = view.layer as? CAMetalLayer {
                let d = UserDefaults.standard
                syncPresent = d.object(forKey: "present.vsync") as? Bool ?? false
                layer.displaySyncEnabled = syncPresent
                let count = d.integer(forKey: "present.drawables")
                if count == 2 || count == 3 {
                    layer.maximumDrawableCount = count
                } else if syncPresent {
                    layer.maximumDrawableCount = 3
                }
                layer.isOpaque = true
            }
        #endif
        view.delegate = self
        view.framebufferOnly = false
        view.isPaused = true
        view.enableSetNeedsDisplay = true
        view.clearColor = MTLClearColorMake(0.04, 0.045, 0.06, 1)
        redraw()
    }
    func show(_ buffer: CVPixelBuffer) {
        sequence &+= 1
        pixel = buffer
        #if os(macOS)
            gpuFrame = nil
            gpuPresenter?.reset()
            let deep = CVPixelBufferGetPixelFormatType(buffer) == kCVPixelFormatType_ARGB2101010LEPacked
            // The native 5K path is Display P3 at either depth (10-bit packed or an 8-bit BGRA session); the
            // compressed paths top out at 3840 x 2160 and are sRGB.
            let native = deep || (CVPixelBufferGetWidth(buffer) == RetinaFrame.width
                && CVPixelBufferGetHeight(buffer) == RetinaFrame.height)
            let format: MTLPixelFormat = deep ? .bgr10a2Unorm : .bgra8Unorm
            let space = native ? CGColorSpace.displayP3 : CGColorSpace.sRGB
            if let view, view.colorPixelFormat != format || outputColorSpace.name != space {
                view.colorPixelFormat = format
                outputColorSpace = CGColorSpace(name: space)!
                (view.layer as? CAMetalLayer)?.colorspace = outputColorSpace
            }
            blitter?.note(buffer)
            placePointer()
            // The native 5K path draws now instead of waiting for the next display pass.
            if native, view != nil {
                presentNow()
                return
            }
        #endif
        redraw()
    }
    #if os(macOS)
        /// Show a frame decoded on the GPU (native 5K path): drawn now, or queued FIFO under VSync for smooth 60 Hz pacing.
        func show(_ frame: RetinaGPUFrame) {
            let hadGPUFrame = gpuFrame != nil
            if let view {
                let format: MTLPixelFormat = frame.depth8 ? .bgra8Unorm : .bgr10a2Unorm
                if view.colorPixelFormat != format || outputColorSpace.name != CGColorSpace.displayP3 {
                    view.colorPixelFormat = format
                    outputColorSpace = CGColorSpace(name: CGColorSpace.displayP3)!
                    (view.layer as? CAMetalLayer)?.colorspace = outputColorSpace
                }
                if syncPresent {
                    pendingGPUFrames.append(frame)
                    while pendingGPUFrames.count > Self.pendingGPUQueueLimit {
                        pendingGPUFrames.removeFirst()
                        skipped += 1
                    }
                    drainPendingGPUFrames()
                    if !hadGPUFrame { placePointer() }
                    return
                }
                sequence &+= 1
                pixel = nil
                gpuFrame = frame
                pendingGPUFrames.removeAll(keepingCapacity: true)
                blitter?.reset()
                if !hadGPUFrame { placePointer() }
                presentNow()
                return
            }
            sequence &+= 1
            pixel = nil
            gpuFrame = frame
            pendingGPUFrames.removeAll(keepingCapacity: true)
            blitter?.reset()
            redraw()
        }
        func resetPresenter() { gpuPresenter?.reset() }
    #endif
    func clear() {
        sequence &+= 1
        reported = sequence
        pixel = nil
        #if os(macOS)
            gpuFrame = nil
            pendingGPUFrames.removeAll(keepingCapacity: true)
            heldFrame = false
            retryWork?.cancel()
            retryWork = nil
            cancelPendingWarp()
            blitter?.reset()
            gpuPresenter?.reset()
            point(nil)
        #endif
        redraw()
    }
    private func redraw() {
        #if os(macOS)
            view?.needsDisplay = true
        #else
            view?.setNeedsDisplay()
        #endif
    }
    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        #if os(macOS)
            gpuPresenter?.reset()
            placePointer()
        #endif
        redraw()
    }
    func draw(in view: MTKView) {
        #if os(macOS)
            let entered = CACurrentMediaTime()
        #endif
        guard let drawable = view.currentDrawable, let command = queue?.makeCommandBuffer(), let context else { return }
        #if os(macOS)
            let hudMask = hud?.stripMask(for: drawable.texture) ?? 0
            let copied = gpuFrame.map { gpuPresenter?.encode($0, to: drawable.texture, in: command, hudStripMask: hudMask) == true }
                ?? pixel.map { blitter?.copy($0, to: drawable.texture, in: command) == true } ?? false
            if gpuFrame != nil && !copied {
                skipped += 1
                heldFrame = false
                gpuPresenter?.reset()
                return
            }
            let hasPicture = gpuFrame != nil || pixel != nil
        #else
            let copied = false
            let hasPicture = pixel != nil
        #endif
        if !copied {
            let bounds = CGRect(origin: .zero, size: view.drawableSize)
            var image = CIImage(color: .black).cropped(to: bounds)
            if let pixel {
                let frame = CIImage(cvPixelBuffer: pixel)
                let scale = min(bounds.width / frame.extent.width, bounds.height / frame.extent.height)
                let scaled = frame.transformed(by: .init(scaleX: scale, y: scale))
                let placed = scaled.transformed(
                    by: .init(
                        translationX: (bounds.width - scaled.extent.width) / 2,
                        y: (bounds.height - scaled.extent.height) / 2))
                image = placed.composited(over: image)
            }
            context.render(
                image, to: drawable.texture, commandBuffer: command, bounds: bounds,
                colorSpace: outputColorSpace)
        }
        let submitted = sequence
        #if os(macOS)
            let shown = gpuFrame
            let prevDraw = lastDraw
            lastDraw = CACurrentMediaTime()
            heldFrame = false
            retryWork?.cancel()
            retryWork = nil
            if syncPresent {
                if inFlight == 0 { inFlightSince = lastDraw }
                inFlight += 1
                let epoch = flightEpoch
                drawable.addPresentedHandler { [weak self] _ in DispatchQueue.main.async { self?.presentedOne(epoch) } }
            }
            let useSmoothPacing = syncPresent && Self.smoothPacing && (inFlight > 1 || (lastDraw - prevDraw) < 0.045)
            if let hud { overlayDrawn = hud.encode(to: drawable.texture, in: command) }
            // One timing sample per frame: drawing the same picture again (overlay refresh, resize) is not a frame.
            let firstDraw = submitted != timedSequence
            timedSequence = submitted
            if firstDraw, let onTiming, let timing = shown?.timing ?? pixel.flatMap(RetinaTiming.from) {
                let drawn = CACurrentMediaTime()
                let state = TimingState()
                // Emit once both the GPU completion and the presentation callbacks have run, in either order.
                // GPU frames carry their probe code in VRAM: read it once the draw (ordered after the decode) is done.
                // Only the completion handler holds the frame, so its pin is not kept until scan-out.
                func finish() {
                    guard let sample = state.complete(timing: timing, drawn: drawn, entered: entered) else { return }
                    DispatchQueue.main.async { onTiming(sample) }
                }
                command.addCompletedHandler { _ in
                    let code = shown.map { RetinaProbe.enabled ? $0.probeCodeUnchecked() : -1 }
                    state.setGPU(CACurrentMediaTime(), code: code)
                    finish()
                }
                drawable.addPresentedHandler { drawable in state.setPresented(drawable.presentedTime); finish() }
            }
        #endif
        if hasPicture && submitted > reported {
            drawable.addPresentedHandler { [weak self] drawable in
                guard drawable.presentedTime > 0 else { return }
                DispatchQueue.main.async {
                    guard let self, submitted > self.reported else { return }
                    self.reported = submitted
                    self.onPresented?()
                }
            }
        }
        #if os(macOS)
            if useSmoothPacing {
                command.present(drawable, afterMinimumDuration: Self.smoothMinDuration)
            } else {
                command.present(drawable)
            }
        #else
            command.present(drawable)
        #endif
        command.commit()
    }
}

#if os(macOS)
    /// Hardware cursor warps, off the main thread (`cursor.warpAsync`). `CGWarpMouseCursorPosition` is a synchronous
    /// round trip to WindowServer, and the main thread is the one that draws. Only the newest target is ever kept:
    /// a warp is followed, `minInterval` later at the earliest, by one warp to wherever the pointer is by then, so a
    /// burst of positions never becomes a backlog (`minInterval` 0: as fast as WindowServer answers).
    final class CursorWarper: @unchecked Sendable {
        private let queue = DispatchQueue(label: "net.dualscreen.cursor.warp", qos: .userInteractive)
        private let state = NSLock(), issuing = NSLock()
        private var target: CGPoint?, draining = false, issued = 0
        private var lastAt = 0.0  // `queue` only
        private let minInterval: Double
        init(minInterval: Double) { self.minInterval = minInterval }
        func warp(to point: CGPoint) {
            state.lock()
            target = point
            let start = !draining
            draining = true
            state.unlock()
            if start { queue.async { self.drain() } }
        }
        /// Drops the target not warped to yet, and returns once no warp is in flight: none lands after this.
        func cancel() {
            state.lock()
            target = nil
            state.unlock()
            issuing.lock()
            issuing.unlock()
        }
        /// Warps issued since the last call.
        func takeIssued() -> Int {
            state.lock()
            defer { issued = 0; state.unlock() }
            return issued
        }
        private func drain() {
            while true {
                let wait = minInterval - (CACurrentMediaTime() - lastAt)
                if wait > 0 { Thread.sleep(forTimeInterval: wait) }
                issuing.lock()
                state.lock()
                guard let next = target else {
                    draining = false
                    state.unlock()
                    issuing.unlock()
                    return
                }
                target = nil
                issued += 1
                state.unlock()
                CGWarpMouseCursorPosition(next)
                lastAt = CACurrentMediaTime()
                issuing.unlock()
            }
        }
    }

    /// Pointer overlay layer (main thread only). The anchor sits on the hot spot, so a move is one `position` write.
    final class PointerLayer: CALayer {
        override class func defaultAction(forKey event: String) -> CAAction? { nil }
        override init() {
            super.init()
            contentsGravity = .resize
            zPosition = 1000
            isHidden = true
        }
        override init(layer: Any) { super.init(layer: layer) }
        required init?(coder: NSCoder) { fatalError("init(coder:) is not supported") }
        /// A shape that arrived while the layer was out of the view; `applyPendingShape()` after attaching.
        private var pendingShape: (image: CGImage, size: CGSize, hotX: Double, hotY: Double)?
        func applyPendingShape() {
            guard let p = pendingShape, superlayer != nil else { return }
            pendingShape = nil
            setShape(p.image, size: p.size, hotX: p.hotX, hotY: p.hotY)
        }
        func setShape(_ image: CGImage, size: CGSize, hotX: Double, hotY: Double) {
            // Measured on the iMac: a Core Animation transaction here, even for a layer that is in no view, makes
            // WindowServer hold the Metal layer's next presents for one to two refreshes (header→glass p95 4 ms ->
            // 26-30 ms at 5 shape changes/s). The hardware pointer path never shows this layer: keep the shape.
            guard superlayer != nil else {
                pendingShape = (image, size, hotX, hotY)
                return
            }
            pendingShape = nil
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            contents = image
            bounds = CGRect(origin: .zero, size: size)
            // Non-flipped layer: anchor (0,0) is bottom-left; hotY is measured from the top.
            anchorPoint = CGPoint(x: hotX, y: 1 - hotY)
            CATransaction.commit()
        }
        func place(_ point: CGPoint, contentsScale scale: CGFloat) {
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            if contentsScale != scale { contentsScale = scale }
            position = point
            isHidden = false
            CATransaction.commit()
        }
        func hide() {
            guard !isHidden else { return }
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            isHidden = true
            CATransaction.commit()
        }
    }

    @MainActor final class FloatingDisplay: NSObject, NSWindowDelegate {
        let surface = FrameSurface()
        private let panel = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 480, height: 270),
            styleMask: [.titled, .closable, .resizable, .utilityWindow, .nonactivatingPanel], backing: .buffered,
            defer: false)
        private weak var workspace: NSWindow?
        var onClose: (() -> Void)?
        func show(from workspace: NSWindow?) {
            self.workspace = workspace
            let metal = MTKView()
            surface.attach(metal)
            panel.title = "DualScreen"
            panel.contentView = metal
            panel.contentAspectRatio = NSSize(width: 16, height: 9)
            panel.minSize = NSSize(width: 240, height: 135)
            panel.delegate = self
            panel.isFloatingPanel = true
            panel.isReleasedWhenClosed = false
            panel.hidesOnDeactivate = false
            panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
            if !panel.setFrameUsingName("DualScreenPictureInPicture") { panel.center() }
            panel.setFrameAutosaveName("DualScreenPictureInPicture")
            workspace?.miniaturize(nil)
            panel.orderFrontRegardless()
        }
        func close() { panel.close() }
        func windowWillClose(_ notification: Notification) {
            surface.onPresented = nil
            surface.clear()
            workspace?.deminiaturize(nil)
            workspace = nil
            onClose?()
        }
    }
    struct StreamView: NSViewRepresentable {
        let surface: FrameSurface
        func makeNSView(context: Context) -> MTKView {
            let view = MTKView()
            surface.attach(view)
            return view
        }
        func updateNSView(_ view: MTKView, context: Context) {}
    }
#else
    struct StreamView: UIViewRepresentable {
        let surface: FrameSurface
        func makeUIView(context: Context) -> MTKView {
            let view = MTKView()
            surface.attach(view)
            return view
        }
        func updateUIView(_ view: MTKView, context: Context) {}
    }
#endif

#if os(macOS)
    import IOKit.hidsystem

    /// Track individual keys so releasing one Shift still works while the other is held.
    private struct ViewerKeyboard {
        private var held = Set<UInt16>()
        private var activationKey: UInt16?
        init(activationKey: UInt16) { self.activationKey = activationKey }

        mutating func reconcileModifiers(before event: NSEvent, send: (Message) -> Void) {
            let raw = event.modifierFlags.rawValue
            for code in held {
                guard code != event.keyCode, let (flag, side, both) = Self.modifiers[code] else { continue }
                let stillDown = raw & both != 0 ? raw & side != 0 : event.modifierFlags.contains(flag)
                if !stillDown {
                    held.remove(code)
                    send(.keyboardMouseInput(code: UInt64(code), pressed: false, modifiers: UInt64(raw), layout: "mac"))
                }
            }
        }
        mutating func message(for event: NSEvent) -> Message? {
            let code = event.keyCode
            guard code < 128 else { return nil }
            if code == activationKey {
                if event.type == .keyUp { activationKey = nil }
                return nil
            }
            let pressed: Bool
            switch event.type {
            case .keyDown: pressed = true
            case .keyUp: pressed = false
            case .flagsChanged:
                if code == 57 { pressed = event.modifierFlags.contains(.capsLock) }
                else if code == 63 { pressed = event.modifierFlags.contains(.function) }
                else if let (flag, side, both) = Self.modifiers[code] {
                    let raw = event.modifierFlags.rawValue
                    pressed = raw & both != 0 ? raw & side != 0 : event.modifierFlags.contains(flag) && !held.contains(code)
                } else { return nil }
            default: return nil
            }
            if pressed {
                if !held.insert(code).inserted && event.type == .flagsChanged { return nil }
            } else if held.remove(code) == nil { return nil }
            return .keyboardMouseInput(code: UInt64(code), pressed: pressed,
                                       modifiers: UInt64(event.modifierFlags.rawValue), layout: "mac")
        }
        private static let modifiers: [UInt16: (NSEvent.ModifierFlags, UInt, UInt)] = {
            var result = [UInt16: (NSEvent.ModifierFlags, UInt, UInt)]()
            func pair(_ flag: NSEvent.ModifierFlags, _ left: UInt16, _ right: UInt16, _ l: UInt, _ r: UInt) {
                result[left] = (flag, l, l | r)
                result[right] = (flag, r, l | r)
            }
            pair(.shift, 56, 60, UInt(NX_DEVICELSHIFTKEYMASK), UInt(NX_DEVICERSHIFTKEYMASK))
            pair(.control, 59, 62, UInt(NX_DEVICELCTLKEYMASK), UInt(NX_DEVICERCTLKEYMASK))
            pair(.option, 58, 61, UInt(NX_DEVICELALTKEYMASK), UInt(NX_DEVICERALTKEYMASK))
            pair(.command, 55, 54, UInt(NX_DEVICELCMDKEYMASK), UInt(NX_DEVICERCMDKEYMASK))
            return result
        }()
    }

    private final class PanelWindow: NSWindow {
        var escape: (() -> Void)?, info: (() -> Void)?, control: ((UInt16) -> Void)?, resigned: (() -> Void)?
        override func resignKey() { super.resignKey(); resigned?() }
        override var canBecomeKey: Bool { true }
        override func keyDown(with event: NSEvent) {
            let shortcuts = event.modifierFlags.intersection([.shift, .control, .option, .command])
            guard shortcuts.isEmpty, !event.isARepeat else { super.keyDown(with: event); return }
            if event.keyCode == 53 { escape?() }
            else if event.charactersIgnoringModifiers?.lowercased() == "i" { info?() }
            else if event.charactersIgnoringModifiers?.lowercased() == "c" { control?(event.keyCode) }
            else { super.keyDown(with: event) }
        }
    }
    private final class PanelMetalView: MTKView {
        private let transparentPointer = NSCursor(image: NSImage(size: NSSize(width: 1, height: 1)), hotSpot: .zero)
        var enabled = false { didSet { window?.invalidateCursorRects(for: self) } }
        /// Hardware-pointer mode shows the host's shape on the iMac's own cursor even outside control mode.
        var hardware = false { didSet { window?.invalidateCursorRects(for: self) } }
        /// `cursor.shapeRects` NO (default; YES restores invalidating on every shape): while the hardware pointer owns the cursor (`setsShapeDirectly`), a new shape is
        /// only `set()`, and the cursor rect picks it up the next time rects are rebuilt.
        static let shapeRects = UserDefaults.standard.object(forKey: "cursor.shapeRects") as? Bool ?? false
        var setsShapeDirectly = false
        var shape: NSCursor = .arrow {
            didSet { if Self.shapeRects || !setsShapeDirectly { window?.invalidateCursorRects(for: self) } }
        }
        var send: ((Message) -> Void)?
        /// Local mouse events that reached this view, and those forwarded to the host, since RetinaPanel last logged.
        var mouseHandled = 0, mouseSent = 0
        private var mouseTracking: NSTrackingArea?
        override func updateTrackingAreas() {
            super.updateTrackingAreas()
            if let mouseTracking { removeTrackingArea(mouseTracking) }
            let area = NSTrackingArea(rect: .zero, options: [.inVisibleRect, .activeInKeyWindow, .mouseMoved],
                                      owner: self, userInfo: nil)
            addTrackingArea(area)
            mouseTracking = area
        }
        override func hitTest(_ point: NSPoint) -> NSView? { bounds.contains(convert(point, from: superview)) ? self : nil }
        func mouse(_ e: NSEvent, action: UInt64) {
            mouseHandled += 1
            guard enabled else { return }
            let scroll = action == 3
            let button = scroll ? 0 : e.buttonNumber
            guard (0..<3).contains(button) else { return }
            let p = convert(e.locationInWindow, from: nil)
            let area = PictureGeometry.rect(source: CGSize(width: 5120, height: 2880), canvas: bounds.size)
            let dragging = e.type == .leftMouseDragged || e.type == .rightMouseDragged || e.type == .otherMouseDragged
            guard area.width > 0, area.height > 0, area.contains(p) || dragging || action == 2 else { return }
            let wireAction: UInt64 = scroll && !e.hasPreciseScrollingDeltas ? 4 : action
            mouseSent += 1
            send?(.pointerEvents(action: wireAction, x: min(1, max(0, (p.x-area.minX)/area.width)),
                y: min(1, max(0, (area.maxY-p.y)/area.height)), button: UInt64(button),
                deltaX: scroll ? e.scrollingDeltaX : 0, deltaY: scroll ? e.scrollingDeltaY : 0))
        }
        override func mouseMoved(with e: NSEvent) { mouse(e, action: 0) }
        override func mouseDragged(with e: NSEvent) { mouse(e, action: 0) }
        override func rightMouseDragged(with e: NSEvent) { mouse(e, action: 0) }
        override func otherMouseDragged(with e: NSEvent) { mouse(e, action: 0) }
        override func mouseDown(with e: NSEvent) { mouse(e, action: 1) }
        override func mouseUp(with e: NSEvent) { mouse(e, action: 2) }
        override func rightMouseDown(with e: NSEvent) { mouse(e, action: 1) }
        override func rightMouseUp(with e: NSEvent) { mouse(e, action: 2) }
        override func otherMouseDown(with e: NSEvent) { mouse(e, action: 1) }
        override func otherMouseUp(with e: NSEvent) { mouse(e, action: 2) }
        override func scrollWheel(with e: NSEvent) { mouse(e, action: 3) }
        override func resetCursorRects() {
            super.resetCursorRects()
            addCursorRect(bounds, cursor: enabled || hardware ? shape : transparentPointer)
        }
    }

    @MainActor final class RetinaPanel {
        let surface = FrameSurface()
        private let window: PanelWindow
        private let controlHint = NSTextField(labelWithString: "")
        private var keyboardMonitor: Any?
        private var activeObservers = [(NotificationCenter, NSObjectProtocol)]()
        private var hideHint: DispatchWorkItem?
        private var keyboard: ViewerKeyboard?
        /// `pointer.hardware`: drive the iMac's hardware cursor from the host position (default ON; mouse movement on
        /// the iMac is detached meanwhile, re-attached in control mode, when inactive, and on close).
        private let hardwarePointer = UserDefaults.standard.object(forKey: "pointer.hardware") as? Bool ?? true
        private var hardwareActive = false
        /// The hardware path with this panel key in the active app (the only state in which the iMac's mouse is
        /// detached), as opposed to held without the keyboard: see `updateHardwarePointer`.
        private var hardwareFocused = false
        private var unfocusedSince: Double?, holdBroken = false, lastReclaim = 0.0
        /// `pointer.activateOnOpen` (default ON): opening a session's panel activates the app, so a display started
        /// in the background (relaunched by its agent) gets the hardware pointer too.
        private static let activateOnOpen = UserDefaults.standard.object(forKey: "pointer.activateOnOpen") as? Bool ?? true
        /// `pointer.reclaimFocus` (default ON): while the hardware pointer is held without the keyboard, ask for
        /// the keyboard back (at most every 2 s, never once the iMac's own mouse or keyboard was touched).
        private static let reclaimFocus = UserDefaults.standard.object(forKey: "pointer.reclaimFocus") as? Bool ?? true
        var inputSender: ((Message) -> Void)? {
            willSet { if newValue == nil { releaseControl() } }
            didSet { (window.contentView as? PanelMetalView)?.send = inputSender }
        }
        private var last = ProcessInfo.processInfo.systemUptime, count = 0, received = 0, payload = 0
        private var fpsMeter = RetinaFPSMeter()
        private var displayedHUDFPS: Int?
        private var route = "IP"
        private var timer: Timer?, hudTimer: Timer?
        var onPresented: (() -> Void)?
        func show(_ pixel: CVPixelBuffer, bytes: Int, route: String) {
            self.route = route
            received += 1
            payload += bytes
            surface.show(pixel)
        }
        func show(_ frame: RetinaGPUFrame, bytes: Int, route: String) {
            self.route = route
            received += 1
            payload += bytes
            surface.show(frame)
        }
        private func updateInfo() {
            let now = ProcessInfo.processInfo.systemUptime, elapsed = max(0.001, now - last)
            let view = window.contentView as? MTKView
            let surfaceFormat = view?.colorPixelFormat == .bgr10a2Unorm ? "RGB10" : "RGB8"
            let color = (view?.layer as? CAMetalLayer)?.colorspace?.name == CGColorSpace.displayP3 ? "Display P3" : "sRGB"
            let presented = count == 0 && received > 0 ? "unconfirmed" : String(format: "%.1f fps", Double(count) / elapsed)
            surface.applyPresentMode()
            let skipped = surface.takeSkipped()
            let pointerField = pointerLog()
            let drawable = view?.drawableSize ?? .zero
            let resolution = "\(RetinaFrame.width) × \(RetinaFrame.height) → \(Int(drawable.width)) × \(Int(drawable.height))"
            let delays = updateOverlay(elapsed: elapsed, skipped: skipped, resolution: resolution, format: surfaceFormat + " · " + color + (surface.syncPresent ? " · vsync" : " · vsync off"))
                + (surface.syncPresent ? " | vsync, \(skipped) frames replaced before their refresh" : " | vsync off")
                + pointerField
            if received > 0 || !samples.isEmpty || cursorUpdates > 0 {
                func pct(_ v: [Double], _ p: Double) -> Double {
                    guard !v.isEmpty else { return .nan }
                    let s = v.sorted()
                    return s[min(s.count - 1, Int(Double(s.count - 1) * p))] * 1000
                }
                func pair(_ v: [Double]) -> String { String(format: "p50 %.1f p95 %.1f", pct(v, 0.5), pct(v, 0.95)) }
                let wire = samples.map { $0.timing.read - $0.timing.header }
                let decode = samples.map { $0.timing.decoded - $0.timing.read }
                let toDraw = samples.map { $0.drawn - $0.timing.decoded }
                let gpu = samples.map { $0.gpuDone - $0.drawn }
                let glass = samples.compactMap { s in s.presented.map { $0 - s.timing.header } }
                let gpuEnd = samples.map { $0.gpuDone - $0.timing.header }
                let strips = samples.map { Double($0.timing.strips) / 1000 }
                // Idle between frames: end of reading frame n to the header of frame n+1 (acknowledgement transit,
                // host turnaround and first bytes; ~0 when the host has the next frame ready and the ack left at once).
                let ordered = samples.sorted { $0.timing.header < $1.timing.header }
                let gap = zip(ordered, ordered.dropFirst()).map { $1.timing.header - $0.timing.read }.filter { $0 >= 0 && $0 < 1 }
                let line = String(format: "%@ [\(route) · \(surfaceFormat)] cursor \(cursorUpdates) Hz | recv %.1f fps, presented %@, %.1f Mbit/s, %d timed | wire ms %@ | decode ms %@ | queue ms %@ | gpu ms %@ | header→gpuDone ms %@ | header→glass ms %@ (n=%d) | strips p50 %.0f max %.0f | gap ms %@%@\n",
                                  ISO8601DateFormatter().string(from: Date()), Double(received) / elapsed, presented,
                                  Double(payload) * 8e-6 / elapsed, samples.count, pair(wire), pair(decode), pair(toDraw),
                                  pair(gpu), pair(gpuEnd), pair(glass), glass.count, pct(strips, 0.5), pct(strips, 1.0), pair(gap), delays)
                Self.log(line)
            }
            samples.removeAll(keepingCapacity: true)
            cursorUpdates = 0
            last = now; count = 0; received = 0; payload = 0
            applySyntheticMouse()
        }
        /// The end of the per-second log line: which pointer path ran and how often (`hw`: positions handed to the
        /// hardware cursor, `layer`: moves of the pointer layer, else `idle`), warps issued, cursor shapes set, the
        /// mode (`hw`, `hw-held` without the keyboard, `layer`, `local` in control mode), layers in the view besides
        /// the Metal layer, then where a frame's time went (decode handed over → `draw(in:)` entered on the main
        /// thread → drawable taken and frame encoded → GPU done → glass) and the local mouse events handled.
        private func pointerLog() -> String {
            let p = surface.takePointerStats()
            let view = window.contentView as? PanelMetalView
            let handled = view?.mouseHandled ?? 0, sent = view?.mouseSent ?? 0
            view?.mouseHandled = 0
            view?.mouseSent = 0
            var path = [String]()
            if p.hardware > 0 { path.append("hw \(p.hardware) Hz") }
            if p.layer > 0 { path.append("layer \(p.layer) Hz") }
            let mode = keyboardMonitor != nil ? "local" : (hardwareActive ? (hardwareFocused ? "hw" : "hw-held") : "layer")
            func p95(_ v: [Double]) -> Double {
                guard !v.isEmpty else { return .nan }
                let s = v.sorted()
                return s[min(s.count - 1, Int(Double(s.count - 1) * 0.95))] * 1000
            }
            let timed = samples.filter { $0.entered > 0 }
            return " | pointer " + (path.isEmpty ? "idle" : path.joined(separator: " + "))
                + ", \(p.warps) warps, \(p.shapes) shapes (\(surface.takeShapeCacheHits()) cached), mode \(mode), overlays \(p.overlays)"
                + String(format: " | decoded→draw ms p95 %.1f | draw→present ms p95 %.1f | gpuDone→glass ms p95 %.1f | local mouse %d (%d sent)",
                         p95(timed.map { $0.entered - $0.timing.decoded }), p95(timed.map { $0.drawn - $0.entered }),
                         p95(samples.compactMap { s in s.presented.map { $0 - s.gpuDone } }), handled, sent)
        }
        /// `debug.localMouseHz` (0: off; read every second, so `defaults write` works on a running display): in
        /// control mode, stand in for the iMac's own mouse for 8 s at that rate. Each tick posts a mouse-moved event
        /// to this window through the application's event queue (`debug.localMouseDirect` YES calls the view's
        /// handler instead), so it is handled and forwarded to the host like a real one, and moves the hardware
        /// cursor along the same small circle (`debug.localMouseWarp` NO leaves the cursor alone). The switch
        /// clears itself when the run ends. No Accessibility permission: nothing is posted to the system.
        private var syntheticMouse: DispatchSourceTimer?, syntheticHz = 0, syntheticAngle = 0.0, syntheticCentre = CGPoint.zero
        private var syntheticUntil = 0.0
        private let syntheticWarper = CursorWarper(minInterval: 1.0 / 120)
        private func applySyntheticMouse() {
            let d = UserDefaults.standard
            // A run that is over, or a switch set outside control mode (it would start with the next control mode).
            if syntheticHz > 0 ? CACurrentMediaTime() >= syntheticUntil : keyboardMonitor == nil && d.object(forKey: "debug.localMouseHz") != nil {
                d.removeObject(forKey: "debug.localMouseHz")
            }
            let hz = keyboardMonitor != nil ? min(2000, max(0, d.integer(forKey: "debug.localMouseHz"))) : 0
            guard hz != syntheticHz else { return }
            syntheticHz = hz
            syntheticMouse?.cancel()
            syntheticMouse = nil
            syntheticWarper.cancel()
            guard hz > 0 else { return }
            syntheticCentre = window.mouseLocationOutsideOfEventStream
            syntheticUntil = CACurrentMediaTime() + 8
            let direct = d.bool(forKey: "debug.localMouseDirect")
            let warp = d.object(forKey: "debug.localMouseWarp") as? Bool ?? true
            let timer = DispatchSource.makeTimerSource(flags: .strict, queue: .main)
            timer.schedule(deadline: .now(), repeating: 1.0 / Double(hz), leeway: .nanoseconds(0))
            timer.setEventHandler { [weak self] in
                MainActor.assumeIsolated { self?.syntheticMouseTick(direct: direct, warp: warp) }
            }
            syntheticMouse = timer
            timer.resume()
        }
        private func syntheticMouseTick(direct: Bool, warp: Bool) {
            guard syntheticHz > 0, let view = window.contentView as? PanelMetalView else { return }
            if CACurrentMediaTime() >= syntheticUntil { applySyntheticMouse(); return }
            syntheticAngle += 2 * Double.pi * 1.5 / Double(syntheticHz)
            let at = CGPoint(x: syntheticCentre.x + 120 * CGFloat(cos(syntheticAngle)),
                             y: syntheticCentre.y + 120 * CGFloat(sin(syntheticAngle)))
            guard let event = NSEvent.mouseEvent(with: .mouseMoved, location: at, modifierFlags: [],
                                                 timestamp: ProcessInfo.processInfo.systemUptime,
                                                 windowNumber: window.windowNumber, context: nil, eventNumber: 0,
                                                 clickCount: 0, pressure: 0) else { return }
            if direct { view.mouseMoved(with: event) } else { NSApp.postEvent(event, atStart: false) }
            if warp, let primary = NSScreen.screens.first {
                let onScreen = window.convertPoint(toScreen: at)
                syntheticWarper.warp(to: CGPoint(x: onScreen.x, y: primary.frame.maxY - onScreen.y))
            }
        }
        /// Statistics overlay: 0 off, 1 frame rate and delay, 2 with the stages. Lives in the `hud` default, read
        /// every second (`defaults write <app> hud -int 2` works on a running display); the I key steps through
        /// the three and the host can set it (`RetinaHostReport.hudAction`). `hud.corner` 0-3 moves the box.
        static var hudMode: Int {
            get { min(2, max(0, UserDefaults.standard.integer(forKey: "hud"))) }
            set { UserDefaults.standard.set(min(2, max(0, newValue)), forKey: "hud") }
        }
        private var meter = RetinaDelayMeter()
        private var hostReport: (report: RetinaHostReport, at: Double)?
        private var hudLines = [RetinaHUD.Line]()
        /// The host's statistics for the second that just ended (`retina.stats.v1`).
        func host(_ report: RetinaHostReport) {
            let now = CACurrentMediaTime()
            meter.add(report, now: now)
            hostReport = (report, now)
        }
        /// A new channel (live depth switch) numbers its frames from the start again.
        func channelChanged() {
            meter.reset()
            fpsMeter.reset()
            displayedHUDFPS = nil
            surface.resetPresenter()
        }
        func showHUD() {
            guard let view = window.contentView as? MTKView, let hud = surface.hud else { return }
            let mode = Self.hudMode
            hud.corner = RetinaHUD.Corner(rawValue: UserDefaults.standard.integer(forKey: "hud.corner")) ?? .topLeft
            hud.show(mode == 0 ? [] : (mode == 1 ? Array(hudLines.prefix(1)) : hudLines), format: view.colorPixelFormat,
                     scale: window.backingScaleFactor)
        }
        private func updateHUDRate() {
            let mode = Self.hudMode
            guard mode > 0, !hudLines.isEmpty else { return }
            let fps = fpsMeter.fps(at: CACurrentMediaTime())
            let rounded = Int(fps.rounded())
            guard rounded != displayedHUDFPS else { return }
            displayedHUDFPS = rounded
            let headline = hudLines[0]
            guard !headline.spans.isEmpty else { return }
            var spans = headline.spans
            let oldTone = spans[0].tone
            let tone: RetinaHUD.Tone = rounded == 0 ? .plain : (oldTone == .plain && rounded >= 55 ? .good : oldTone)
            spans[0] = RetinaHUD.Span("\(rounded) fps", tone)
            hudLines[0] = RetinaHUD.Line(spans, large: headline.large)
            showHUD()
        }
        /// The overlay's text for the second that just ended; returns what the log line says about whole delays.
        private func updateOverlay(elapsed: Double, skipped: Int, resolution: String, format: String) -> String {
            var content = RetinaHUDContent()
            content.elapsed = elapsed
            content.received = received
            content.shown = count
            content.viewerDrops = skipped
            content.resolution = resolution
            let liveFPS = fpsMeter.fps(at: CACurrentMediaTime())
            if count > 0 || liveFPS > 0 { content.displayFPS = liveFPS }
            content.payload = payload
            content.route = route
            content.format = format
            content.delays = meter.take()
            content.hostReports = hostReport != nil
            content.report = hostReport.flatMap { CACurrentMediaTime() - $0.at < 2.5 ? $0.report : nil }
            content.receiveMs = samples.map { ($0.timing.read - $0.timing.header) * 1000 }
            content.decodeMs = samples.map { ($0.timing.decoded - $0.timing.read) * 1000 }
            for sample in samples {
                guard let shown = sample.presented else { continue }
                content.displayMs.append((shown - sample.timing.header) * 1000)
                content.showMs.append((shown - sample.timing.decoded) * 1000)
            }
            hudLines = content.lines { key, values in String(format: NSLocalizedString(key, comment: ""), arguments: values) }
            let shownFPS = (count > 0 || liveFPS > 0) ? liveFPS : (Double(count) / max(0.001, elapsed))
            displayedHUDFPS = Int(shownFPS.rounded())
            showHUD()
            return content.logSuffix
        }
        private var samples = [FrameTimingSample]()
        /// Pointer positions received from the host in the current 1 s window (logged as `cursor N Hz`).
        var cursorUpdates = 0
        static func log(_ line: String) { DisplayLog.write(line) }
        static var target: NSScreen? { NSApp.keyWindow?.screen ?? NSScreen.main }
        static func supportsRGB10Rendering(on screen: NSScreen?) -> Bool {
            let id = (screen?.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.uint32Value
            guard let device = id.flatMap(CGDirectDisplayCopyCurrentMetalDevice) ?? MTLCreateSystemDefaultDevice() else { return false }
            let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgr10a2Unorm, width: 16, height: 16, mipmapped: false)
            desc.usage = .renderTarget
            return device.makeTexture(descriptor: desc) != nil
        }
        static var preferred: Bool {
            if let saved = UserDefaults.standard.object(forKey: "retina.maximum") as? Bool { return saved }
            guard let screen = target else { return false }
            let size = screen.convertRectToBacking(screen.frame).size
            return size.width == 5120 && size.height == 2880
        }
        private func hint(_ key: String) {
            hideHint?.cancel()
            controlHint.stringValue = NSLocalizedString(key, comment: "")
            attachHint()
            controlHint.isHidden = false
            let hide = DispatchWorkItem { [weak self] in self?.dismissHint() }
            hideHint = hide
            DispatchQueue.main.asyncAfter(deadline: .now() + 4, execute: hide)
        }
        /// The hint is in the view only while it shows (`pointer.detachOverlays`), as the pointer layer is.
        private func attachHint() {
            guard controlHint.superview == nil, let view = window.contentView else { return }
            view.addSubview(controlHint)
            NSLayoutConstraint.activate([controlHint.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 12),
                controlHint.bottomAnchor.constraint(equalTo: view.bottomAnchor, constant: -12)])
        }
        private func dismissHint() {
            controlHint.isHidden = true
            if FrameSurface.detachOverlays { controlHint.removeFromSuperview() }
        }
        private func startControl(activationKey: UInt16) {
            guard let view = window.contentView as? PanelMetalView, keyboardMonitor == nil else { return }
            guard inputSender != nil else { hint("retina.input.unavailable"); return }
            keyboard = ViewerKeyboard(activationKey: activationKey)
            view.enabled = true
            surface.localMouse = true
            keyboardMonitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .keyUp, .flagsChanged]) { [weak self] event in
                guard let self, self.window.isKeyWindow, NSApp.isActive,
                      event.window == nil || event.window === self.window else { return event }
                if event.type == .keyDown, event.keyCode == 53,
                   event.modifierFlags.intersection([.control, .option, .command, .shift]) == [.control, .option] {
                    self.releaseControl()
                } else if let send = self.inputSender {
                    self.keyboard?.reconcileModifiers(before: event, send: send)
                    if let message = self.keyboard?.message(for: event) { send(message) }
                }
                return nil
            }
            hint("retina.input.active")
            updateHardwarePointer()
        }
        /// Seconds since the iMac's own keyboard or mouse last produced an event of any kind (hardware events
        /// only: the warps here generate none).
        private static func secondsSinceLocalInput() -> Double {
            CGEventSource.secondsSinceLastEventType(.hidSystemState, eventType: CGEventType(rawValue: ~0)!)
        }
        /// The hardware pointer runs while this panel is key in the active app, with the iMac's mouse detached.
        /// When the panel loses the keyboard without anyone having touched the iMac (another app came forward by
        /// itself, the app was started in the background), the pointer stays on the hardware cursor instead of
        /// dropping to the layer (`pointer.holdHardware`), for as long as the panel is the visible picture and the
        /// iMac's own mouse and keyboard stay untouched. The mouse is attached again at once in that state, as it
        /// always was without the keyboard, so the first local input (which is also what a Command-Tab is: input
        /// within the second before the loss) ends the hold, and the iMac is the user's as before.
        private func updateHardwarePointer(closing: Bool = false) {
            let focused = window.isKeyWindow && NSApp.isActive
            let wanted = !closing && hardwarePointer && keyboardMonitor == nil
            var active = wanted && focused
            if focused {
                unfocusedSince = nil
                holdBroken = false
            } else if wanted, FrameSurface.holdHardware {
                let now = CACurrentMediaTime(), idle = Self.secondsSinceLocalInput()
                if let since = unfocusedSince {
                    if idle < now - since { holdBroken = true }
                } else {
                    unfocusedSince = now
                    if idle < 1 { holdBroken = true }
                }
                active = !holdBroken && window.isVisible && window.isOnActiveSpace && window.occlusionState.contains(.visible)
            }
            guard active != hardwareActive || (active && focused) != hardwareFocused || closing else { return }
            let started = active && !hardwareActive
            hardwareActive = active
            hardwareFocused = active && focused
            let view = window.contentView as? PanelMetalView
            view?.hardware = active
            if active {
                // Disassociate first so local mouse motion cannot race the host warp; AppKit cursor rects do not
                // refresh while disassociated, so push the current host shape directly.
                CGAssociateMouseAndMouseCursorPosition(focused ? 0 : 1)
                if focused { view?.shape.set() }
                if started { surface.hardwarePointer = true }
            } else {
                surface.hardwarePointer = false
                CGAssociateMouseAndMouseCursorPosition(1)
            }
        }
        /// Every quarter second without the keyboard: end the hold once the iMac's own input was touched, start it
        /// again when the panel is back in view, and ask for the keyboard back (`pointer.reclaimFocus`).
        private func tendHold() {
            guard hardwarePointer, FrameSurface.holdHardware, keyboardMonitor == nil, !hardwareFocused, !holdBroken else { return }
            updateHardwarePointer()
            guard Self.reclaimFocus, NSApp.isActive, hardwareActive, !hardwareFocused, let since = unfocusedSince else { return }
            let now = CACurrentMediaTime()
            guard now - since >= 0.25, now - lastReclaim >= 2 else { return }
            lastReclaim = now
            window.makeKeyAndOrderFront(nil)
        }
        private func releaseControl() {
            guard let keyboardMonitor else { return }
            NSEvent.removeMonitor(keyboardMonitor)
            self.keyboardMonitor = nil
            keyboard = nil
            (window.contentView as? PanelMetalView)?.enabled = false
            surface.localMouse = false
            inputSender?(.desktopInput(enabled: false))
            hint("retina.input.released")
            updateHardwarePointer()
            applySyntheticMouse()
        }
        /// Metal device and command queue for the picture on `screen` (shared by the panel and a GPU decoder).
        static func metal(for screen: NSScreen?) -> (device: MTLDevice, queue: MTLCommandQueue)? {
            let id = (screen?.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.uint32Value
            guard let device = id.flatMap(CGDirectDisplayCopyCurrentMetalDevice) ?? MTLCreateSystemDefaultDevice(),
                  let queue = device.makeCommandQueue() else { return nil }
            return (device, queue)
        }
        init(screen: NSScreen?, metal: (device: MTLDevice, queue: MTLCommandQueue)? = nil, send: ((Message) -> Void)? = nil,
             escape: @escaping () -> Void) {
            let rect = screen?.frame ?? NSRect(x: 0, y: 0, width: 1280, height: 720)
            window = PanelWindow(contentRect: rect, styleMask: [.borderless], backing: .buffered, defer: false)
            window.setFrame(rect, display: false)
            window.isReleasedWhenClosed = false
            window.escape = escape
            window.level = .init(rawValue: NSWindow.Level.mainMenu.rawValue + 1)
            window.collectionBehavior = [.fullScreenAuxiliary, .moveToActiveSpace]
            let view = PanelMetalView()
            window.contentView = view
            window.acceptsMouseMovedEvents = true
            view.send = send
            inputSender = send
            surface.cursorUpdated = { [weak self, weak view] cursor in
                // Only while the mouse is disassociated: there AppKit does not consult cursor rects, and every
                // hardware-state change rebuilds them from the latest shape (`hardware`'s didSet).
                view?.setsShapeDirectly = self?.hardwareFocused == true
                view?.shape = cursor
                // AppKit cursor rects do not update while the mouse is disassociated.
                if self?.hardwareActive == true { cursor.set() }
            }
            window.control = { [weak self] key in self?.startControl(activationKey: key) }
            window.resigned = { [weak self] in self?.releaseControl() }
            let workspace = NSWorkspace.shared.notificationCenter
            let lossEvents: [(NotificationCenter, Notification.Name)] = [
                (.default, NSApplication.didResignActiveNotification), (workspace, NSWorkspace.sessionDidResignActiveNotification),
                (workspace, NSWorkspace.willSleepNotification), (workspace, NSWorkspace.screensDidSleepNotification),
            ]
            for (center, name) in lossEvents {
                let observer = center.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                    MainActor.assumeIsolated {
                        // Another login session took the screen, or it went to sleep: no hold across that.
                        if center !== NotificationCenter.default, let self, !self.hardwareFocused {
                            self.holdBroken = true
                            self.updateHardwarePointer()
                        }
                        self?.releaseControl()
                    }
                }
                activeObservers.append((center, observer))
            }
            surface.preferredMetal = metal
            surface.attach(view)
            surface.onPresented = { [weak self] in
                self?.count += 1
                self?.fpsMeter.record(at: CACurrentMediaTime())
                self?.onPresented?()
            }
            surface.onTiming = { [weak self] sample in
                self?.samples.append(sample)
                if let shown = sample.presented {
                    self?.meter.shown(number: sample.timing.number, displayMs: (shown - sample.timing.header) * 1000,
                                      now: CACurrentMediaTime())
                }
                if sample.timing.code >= 0 {
                    DisplayLog.probe(sample)
                }
            }
            Self.log("--- session start \(ISO8601DateFormatter().string(from: Date())) screen \(screen.map { "\($0.convertRectToBacking($0.frame).size)" } ?? "?")\n")
            controlHint.textColor = .white
            controlHint.backgroundColor = .black
            controlHint.drawsBackground = true
            controlHint.translatesAutoresizingMaskIntoConstraints = false
            controlHint.isHidden = true
            if !FrameSurface.detachOverlays { attachHint() }
            window.info = { [weak self] in
                Self.hudMode = (Self.hudMode + 1) % 3
                self?.showHUD()
            }
            surface.hud?.onChange = { [weak self] in self?.surface.refreshOverlay() }
            timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
                MainActor.assumeIsolated { self?.updateInfo() }
            }
            hudTimer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
                MainActor.assumeIsolated {
                    self?.updateHUDRate()
                    self?.tendHold()
                }
            }
            window.makeKeyAndOrderFront(nil)
            if Self.activateOnOpen { NSApp.activate(ignoringOtherApps: true) }
            if hardwarePointer {
                let center = NotificationCenter.default
                for name in [NSApplication.didBecomeActiveNotification, NSApplication.didResignActiveNotification,
                             NSWindow.didBecomeKeyNotification, NSWindow.didResignKeyNotification] {
                    let observer = center.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                        MainActor.assumeIsolated { self?.updateHardwarePointer() }
                    }
                    activeObservers.append((center, observer))
                }
                DispatchQueue.main.async { [weak self] in self?.updateHardwarePointer() }
            }
        }
        func close() {
            releaseControl()
            updateHardwarePointer(closing: true)
            hideHint?.cancel()
            syntheticMouse?.cancel()
            syntheticMouse = nil
            syntheticWarper.cancel()
            for (center, observer) in activeObservers { center.removeObserver(observer) }
            activeObservers.removeAll()
            timer?.invalidate()
            hudTimer?.invalidate()
            window.escape = nil
            window.info = nil
            window.close()
            surface.clear()
        }
    }
#endif
