// RetinaLoop: local loopback benchmark of the real 5K lossless host + viewer (TLS TCP on 127.0.0.1).
// Frames are offered at 60 Hz from a background queue; the present runs on the main queue and only reads the frame
// id, so the numbers measure the pipeline, not the harness. Reports offer->present latency and presented fps.
//   swift run -c release RetinaLoop [seconds-per-scenario] [early|late] [cpu|gpu] [-probe YES]
// gpu: RetinaGPUDecoder + RetinaGPUPresenter (offscreen 5K target); latency from the probe code read back from VRAM,
// so it needs `-probe YES`.
import CoreVideo
import Foundation
import Media
import Metal
import QuartzCore

let seconds = Double(CommandLine.arguments.dropFirst().first ?? "5") ?? 5
if CommandLine.arguments.count > 2 { RetinaVideoViewer.earlyAck = CommandLine.arguments[2] != "late" }
let useGPU = CommandLine.arguments.count > 3 && CommandLine.arguments[3] == "gpu"
let useStash = CommandLine.arguments.contains("stash")
let useChunks = CommandLine.arguments.contains("chunks")
let usePlain = CommandLine.arguments.contains("plain")
let usePhoto = CommandLine.arguments.contains("photo") || CommandLine.arguments.contains("rank")
let useRank = CommandLine.arguments.contains("rank")
let device = MTLCreateSystemDefaultDevice()!
let metalQueue = device.makeCommandQueue()!
let presenter = RetinaGPUPresenter(device: device)!
let target: MTLTexture = {
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgr10a2Unorm, width: F.width, height: F.height, mipmapped: false)
    d.storageMode = .private
    d.usage = [.renderTarget]
    return device.makeTexture(descriptor: d)!
}()
if useGPU && !RetinaProbe.enabled { print("gpu mode needs -probe YES"); exit(2) }
typealias F = RetinaFrame
/// Plain-memory buffer (no IOSurface): CPU writes into IOSurface-backed buffers capped the offer loop at ~6 Hz.
func plainBuffer() -> CVPixelBuffer {
    var px: CVPixelBuffer?
    CVPixelBufferCreate(nil, F.width, F.height, kCVPixelFormatType_ARGB2101010LEPacked, nil, &px)
    return px!
}

/// "raw": captured 5K frames (RAWDIR/f00.raw ..., packed RGB10 words) replayed in a loop: real full-screen video.
func rawFrames(_ dir: String) -> [CVPixelBuffer] {
    var frames = [CVPixelBuffer]()
    for i in 0..<16 {
        guard let d = FileManager.default.contents(atPath: String(format: "%@/f%02d.raw", dir, i)), d.count == F.pitch * F.height else { break }
        let px = plainBuffer()
        CVPixelBufferLockBaseAddress(px, [])
        let base = CVPixelBufferGetBaseAddress(px)!, pitch = CVPixelBufferGetBytesPerRow(px)
        d.withUnsafeBytes { src in for y in 0..<F.height { memcpy(base + y * pitch, src.baseAddress! + y * F.pitch, F.pitch) } }
        CVPixelBufferUnlockBaseAddress(px, [])
        frames.append(px)
    }
    return frames
}

func makeFrames(_ scenario: String, count: Int) -> [CVPixelBuffer] {
    if scenario == "raw" { return rawFrames(ProcessInfo.processInfo.environment["RAWDIR"] ?? "") }
    var frames = [CVPixelBuffer]()
    var noise: UInt32 = 0x9e37_79b9
    for k in 0..<count {
        let px = plainBuffer()
        CVPixelBufferLockBaseAddress(px, [])
        let base = CVPixelBufferGetBaseAddress(px)!, pitch = CVPixelBufferGetBytesPerRow(px)
        // "return": desktop A for 20 frames, then B (lines moved), then A again: stash REUSE when coming back.
        let shift = scenario == "scroll" ? k * 12 : scenario == "return" ? ((k / 20) % 2) * 7 : 0
        for y in 0..<F.height {
            let row = (base + y * pitch).assumingMemoryBound(to: UInt32.self)
            let sy = y + shift
            for x in 0..<F.width {
                // text-like content: thin coloured lines on white, so scrolled rows are exact copies
                let line = (sy % 37 < 2) || (x % 211 < 2)
                row[x] = line ? 0xC000_0000 | UInt32((x * 3) & 1023) << 20 | UInt32((sy * 5) & 1023) << 10 | 0x155
                              : 0xFFFF_FFFF
            }
            if scenario == "video", (900..<1980).contains(y) {
                for x in 1600..<3520 {
                    noise ^= noise << 13; noise ^= noise >> 17; noise ^= noise << 5
                    row[x] = 0xC000_0000 | (noise & 0x3FFF_FFFF)
                }
            }
            if scenario == "marker", (80..<96).contains(y) {
                for x in (k * 32 % 4000)..<(k * 32 % 4000 + 16) { row[x] = 0xC000_0000 }
            }
        }
        CVPixelBufferUnlockBaseAddress(px, [])
        frames.append(px)
    }
    return frames
}

func stamp(_ px: CVPixelBuffer, _ id: UInt32) {
    CVPixelBufferLockBaseAddress(px, [])
    let base = CVPixelBufferGetBaseAddress(px)!, pitch = CVPixelBufferGetBytesPerRow(px)
    base.storeBytes(of: id, as: UInt32.self)
    // RetinaProbe pattern: 24-bit counter + 8-bit check as 32 blocks of 16x16 px at (400, 400).
    let counter = id & 0xFF_FFFF, word = counter | ((counter &* 7 &+ 0x5A) & 0xFF) << 24
    let b = RetinaProbe.block
    for y in RetinaProbe.y0..<(RetinaProbe.y0 + b) {
        let row = (base + y * pitch).assumingMemoryBound(to: UInt32.self)
        for i in 0..<32 {
            let v: UInt32 = (word >> UInt32(i)) & 1 == 1 ? 0xFFFF_FFFF : 0xC000_0000
            for x in (RetinaProbe.x0 + i * b)..<(RetinaProbe.x0 + (i + 1) * b) { row[x] = v }
        }
    }
    CVPixelBufferUnlockBaseAddress(px, [])
}
func readId(_ px: CVPixelBuffer) -> UInt32 {
    CVPixelBufferLockBaseAddress(px, .readOnly); defer { CVPixelBufferUnlockBaseAddress(px, .readOnly) }
    return CVPixelBufferGetBaseAddress(px)!.load(as: UInt32.self)
}
func pct(_ v: [Double], _ p: Double) -> Double { let s = v.sorted(); return s.isEmpty ? .nan : s[min(s.count - 1, Int(Double(s.count - 1) * p))] }

final class Run: @unchecked Sendable {
    let lock = NSLock()
    var offered = [UInt32: Double](), latency = [Double](), presented = 0, first = 0.0, last = 0.0
    func record(_ id: UInt32, at now: Double) {
        lock.lock()
        if let t = offered[id] { latency.append((now - t) * 1000) }
        if presented == 0 { first = now }
        presented += 1
        last = now
        lock.unlock()
    }
}
var shownGPU: RetinaGPUFrame?

func scenario(_ name: String, done: @escaping () -> Void) {
    // Distinct buffers per offer: the host keeps the latest one until encoded, so a buffer is never rewritten here.
    let frames = makeFrames(name, count: name == "return" ? 40 : 30)
    let ring = (0..<8).map { _ in plainBuffer() }
    let run = Run()
    var viewer: RetinaVideoViewer?
    var host: RetinaVideoHost?
    host = try! RetinaVideoHost(motionCopies: true, stripCache: useStash, gpuLZ4: useChunks, plainRoute: usePlain ? .loopback : nil, photo: usePhoto, photoRank: useRank, offer: { ticket in
        DispatchQueue.main.async {
            let drawGPU: @MainActor (RetinaGPUFrame, Int, String) -> Void = { frame, _, _ in
                // Like the panel: draw the frame on the shared queue, keep it until the next one replaces it.
                let command = metalQueue.makeCommandBuffer()!
                _ = presenter.encode(frame, to: target, in: command)
                command.addCompletedHandler { _ in
                    let code = frame.probeCodeUnchecked()
                    if code >= 0 { run.record(UInt32(code), at: CACurrentMediaTime()) } else { print("bad probe") }
                }
                command.commit()
                shownGPU = frame
            }
            let metal: (device: MTLDevice, queue: MTLCommandQueue)? = useGPU ? (device, metalQueue) : nil
            viewer = RetinaVideoViewer(host: "127.0.0.1", ticket: ticket, plainRoute: .loopback, gpu: metal, stripCache: useStash && useGPU, gpuLZ4: useChunks && useGPU, presentGPU: useGPU ? drawGPU : nil,
                                       present: { px, _, _ in
                run.record(readId(px), at: CACurrentMediaTime())
            }, failure: { e in print("viewer:", e) })
            // Offer at 60 Hz for `seconds` from a dedicated thread (GCD asyncAfter fired ~150 ms late in this tool),
            // then report once and move on.
            let start = CACurrentMediaTime()
            let pacer = Thread {
                var k: UInt32 = 0
                var due = start
                while CACurrentMediaTime() - start < seconds {
                    let px = frames[Int(k) % frames.count]
                    // Each offer must look new (the id word changes). A ring of 8 buffers: the host holds at most the
                    // latest one, encoded within a few ms, long before the ring wraps (133 ms).
                    let copy = ring[Int(k) % ring.count]
                    CVPixelBufferLockBaseAddress(px, .readOnly); CVPixelBufferLockBaseAddress(copy, [])
                    memcpy(CVPixelBufferGetBaseAddress(copy)!, CVPixelBufferGetBaseAddress(px)!,
                           CVPixelBufferGetBytesPerRow(px) * F.height)
                    CVPixelBufferUnlockBaseAddress(px, .readOnly); CVPixelBufferUnlockBaseAddress(copy, [])
                    k += 1
                    stamp(copy, k)
                    run.lock.lock(); run.offered[k] = CACurrentMediaTime(); run.lock.unlock()
                    host?.offer(copy)
                    due += 1.0 / 60
                    let wait = due - CACurrentMediaTime()
                    if wait > 0 { Thread.sleep(forTimeInterval: wait) }
                }
                Thread.sleep(forTimeInterval: 1.0)
                if let s = host?.takeStats(), s.sent > 0 {
                    func q(_ v: [Double], _ p: Double) -> Double { v.isEmpty ? 0 : v.sorted()[min(v.count - 1, Int(Double(v.count) * p))] }
                    print(String(format: "        host: offered %d superseded %d sent %d, %.2f MB/frame | encode ms p50 %.1f p95 %.1f max %.1f | send+ack ms p50 %.1f p95 %.1f max %.1f | gpu scans %d %@ | waited for encoder p50 %.1f p95 %.1f, for socket p50 %.1f p95 %.1f ms",
                                 s.offered, s.superseded, s.sent, Double(s.bytes) / Double(s.sent) / 1e6, q(s.encodeMs, 0.5), q(s.encodeMs, 0.95), q(s.encodeMs, 1),
                                 q(s.transmitMs, 0.5), q(s.transmitMs, 0.95), q(s.transmitMs, 1), s.gpuScans, s.scan as NSString,
                                 q(s.waitMs, 0.5), q(s.waitMs, 0.95), q(s.queuedMs, 0.5), q(s.queuedMs, 0.95)))
                }
                DispatchQueue.main.async {
                    run.lock.lock()
                    let steady = Array(run.latency.dropFirst(30))
                    let fps = Double(run.presented) / max(run.last - run.first, 0.001)
                    print(String(format: "%-7@ %@ %@ offered %d presented %d (%.1f fps) | offer->present ms p50 %.1f p95 %.1f max %.1f",
                                 (useStash ? name + "+stash" : name) as NSString, RetinaVideoViewer.earlyAck ? "early-ack" : "late-ack ",
                                 (viewer?.decodesOnGPU == true ? "GPU" : "CPU") as NSString, Int(k), run.presented,
                                 fps, pct(steady, 0.5), pct(steady, 0.95), steady.max() ?? .nan))
                    if useStash, let counts = host?.stashCounts { print("        stash records: reused \(counts.reused), stashed \(counts.stashed)") }
                    run.lock.unlock()
                    viewer?.stop(); host?.stop(); viewer = nil; host = nil; shownGPU = nil
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { done() }
                }
            }
            pacer.qualityOfService = .userInteractive
            pacer.start()
        }
    }, failure: { e in print("host:", e) })
}

let names = ProcessInfo.processInfo.environment["RAWDIR"] != nil ? ["raw"]
    : useStash ? ["return", "marker", "scroll"] : ["marker", "scroll", "video", "return"]
func next(_ i: Int) {
    guard i < names.count else { exit(0) }
    scenario(names[i]) { next(i + 1) }
}
next(0)
dispatchMain()
