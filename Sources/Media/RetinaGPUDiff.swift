import CoreVideo
import Foundation
import IOSurface
import Metal

/// The scheduling priority of a host encoder queue on Apple GPUs (`retina.gpuPriority`: 0 high, 1 the system default,
/// 2 low; unset leaves the queue alone). At low priority WindowServer's compositing goes ahead of the encoder's passes.
func retinaApplyGPUPriority(_ queue: AnyObject) {
    #if os(macOS)
        guard let wanted = UserDefaults.standard.object(forKey: "retina.gpuPriority") as? Int, (0...2).contains(wanted) else { return }
        let selector = NSSelectorFromString("setGPUPriority:")
        guard queue.responds(to: selector), let method = class_getMethodImplementation(object_getClass(queue), selector) else { return }
        typealias Setter = @convention(c) (AnyObject, Selector, UInt) -> Void
        unsafeBitCast(method, to: Setter.self)(queue, selector, UInt(wanted))
    #endif
}

/// Change scan on the GPU for the 5K encoder (host): one compute pass reads the captured IOSurface as raw 32-bit words,
/// compares every word with the previous frame and flags the strips that changed. The CPU then locks the surface,
/// which by then costs ~0.01 ms instead of ~3 ms (the lock only waits for WindowServer's GPU writes, and the Metal read
/// already waited for them through the kernel's implicit IOSurface fences), and skips the 59 MB memcmp of unchanged
/// strips. Pass 2 is unchanged: changed strips are copied into `next` and encoded while hot in cache. Measured exact
/// against a synced CPU read on live SCK frames, unlike IOSurfaceLock(.avoidSync), which reads torn frames.
///
/// The GPU never writes the encoder's references, so a failed or wrong pass can only produce a wrong mask, which
/// `RetinaEncoder`'s spot check catches; it then disables the GPU scan for the session.
final class RetinaGPUDiff {
    private typealias F = RetinaFrame
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pipeline: MTLComputePipelineState
    private let flags: MTLBuffer
    private var refBuffers = [UnsafeMutableRawPointer: MTLBuffer]()
    private struct Bound { let texture: MTLTexture; var lastRun: Int }
    private var textures = [IOSurfaceID: Bound]()
    private var runs = 0
    /// The last run bound a new surface or was among the first (pipeline warm-up): its time is not representative.
    private(set) var lastWasCold = true

    private static let source = """
        #include <metal_stdlib>
        using namespace metal;
        // One thread per 4 consecutive words of a row; grid = (5120 / 4, 2880), rows of 1280 uint4, strips of 64 rows.
        // A SIMD group covers consecutive x of one row (one strip), so one lane publishes the group's result.
        kernel void retina_diff_mask(texture2d<uint, access::read> cur [[texture(0)]],
                                     device const uint4 *prev [[buffer(0)]],
                                     device atomic_uint *changed [[buffer(1)]],
                                     uint2 gid [[thread_position_in_grid]]) {
            uint x = gid.x * 4, y = gid.y;
            uint4 w = uint4(cur.read(uint2(x, y)).r, cur.read(uint2(x + 1, y)).r,
                            cur.read(uint2(x + 2, y)).r, cur.read(uint2(x + 3, y)).r);
            bool differs = any(w != prev[y * 1280 + gid.x]);
            if (simd_any(differs) && simd_is_first()) {
                atomic_store_explicit(&changed[y / 64], 1u, memory_order_relaxed);
            }
        }
        """

    init?() {
        // The kernel hard-codes the 5K strip geometry.
        guard F.width == 5120, F.height == 2880, F.rows == 64, F.count == 45, F.pitch == 5120 * 4,
            let device = MTLCreateSystemDefaultDevice(), device.hasUnifiedMemory,
            let queue = device.makeCommandQueue(),
            let library = try? device.makeLibrary(source: Self.source, options: nil),
            let function = library.makeFunction(name: "retina_diff_mask"),
            let pipeline = try? device.makeComputePipelineState(function: function),
            let flags = device.makeBuffer(length: F.count * 4, options: .storageModeShared)
        else { return nil }
        self.device = device
        self.queue = queue
        retinaApplyGPUPriority(queue as AnyObject)
        self.pipeline = pipeline
        self.flags = flags
    }

    private func buffer(_ pointer: UnsafeMutableRawPointer) -> MTLBuffer? {
        if let b = refBuffers[pointer] { return b }
        // The references are 16 KB aligned and 45 x 1.31 MB = 3600 pages long, as bytesNoCopy requires. They must
        // outlive this object: RetinaEncoder releases it before freeing them.
        let b = device.makeBuffer(bytesNoCopy: pointer, length: F.stripBytes * F.count, options: .storageModeShared,
                                  deallocator: nil)
        refBuffers[pointer] = b
        return b
    }

    /// Drops cached surface textures (each retains a 59 MB IOSurface).
    func clearTextures() { textures.removeAll() }

    private func texture(for surface: IOSurfaceRef) -> MTLTexture? {
        let id = IOSurfaceGetID(surface)
        // Keyed by ID alone: SCK hands over a new IOSurfaceRef object for the same surface on every frame, and an ID
        // cannot be reused while a cached texture (which retains its surface) is alive.
        guard id != 0 else { return nil }  // only global surfaces have a usable identity
        if var bound = textures[id] {
            bound.lastRun = runs
            textures[id] = bound
            return bound.texture
        }
        // Evict entries not seen for 600 runs, then the least recently used beyond 16 (SCK cycles up to 8 surfaces;
        // a new session or a bit-depth switch brings new ones).
        textures = textures.filter { runs - $0.value.lastRun <= 600 }
        while textures.count >= 16, let oldest = textures.min(by: { $0.value.lastRun < $1.value.lastRun }) {
            textures.removeValue(forKey: oldest.key)
        }
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Uint, width: F.width, height: F.height,
                                                         mipmapped: false)
        d.usage = [.shaderRead]
        d.storageMode = .shared
        guard let t = device.makeTexture(descriptor: d, iosurface: surface, plane: 0) else { return nil }
        textures[id] = Bound(texture: t, lastRun: runs)
        lastWasCold = true
        return t
    }

    /// Flags the strips of `pixel` that differ from `prev`, or nil if the surface cannot be scanned (the caller uses
    /// the CPU path). Returns once the GPU has read the surface, so a CPU lock right after it does not wait.
    func run(_ pixel: CVPixelBuffer, prev: UnsafeMutableRawPointer) -> [Bool]? {
        withExtendedLifetime(pixel) {
            guard let surfaceRef = CVPixelBufferGetIOSurface(pixel) else { return nil }
            let surface = surfaceRef.takeUnretainedValue()
            // A single linear plane of 4-byte pixels, exactly the 5K geometry: what the .r32Uint alias assumes.
            guard IOSurfaceGetPlaneCount(surface) == 0, IOSurfaceGetBytesPerElement(surface) == 4,
                IOSurfaceGetBytesPerRow(surface) == F.pitch, IOSurfaceGetWidth(surface) == F.width,
                IOSurfaceGetHeight(surface) == F.height, IOSurfaceGetAllocSize(surface) >= F.pitch * F.height,
                let prevBuffer = buffer(prev)
            else { return nil }
            runs += 1
            lastWasCold = runs <= 2
            guard let texture = texture(for: surface), let commands = queue.makeCommandBuffer(),
                let encoder = commands.makeComputeCommandEncoder()
            else { return nil }
            memset(flags.contents(), 0, F.count * 4)
            encoder.setComputePipelineState(pipeline)
            encoder.setTexture(texture, index: 0)
            encoder.setBuffer(prevBuffer, offset: 0, index: 0)
            encoder.setBuffer(flags, offset: 0, index: 1)
            encoder.dispatchThreads(MTLSize(width: F.width / 4, height: F.height, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 64, height: 4, depth: 1))
            encoder.endEncoding()
            commands.commit()
            commands.waitUntilCompleted()
            guard commands.status == .completed else { return nil }
            let f = flags.contents().assumingMemoryBound(to: UInt32.self)
            return (0..<F.count).map { f[$0] != 0 }
        }
    }
}

/// Picks the GPU or the CPU change scan from the time each takes (scan + pass 1 only: pass 2 is identical on both
/// paths), for the frames `RetinaEncoder` leaves to it: those that follow a small change (`gpuScanMaxStrips`). Its
/// times do not show what the GPU pass costs the capture on frames that change a lot, so those never reach it. The GPU stays in use unless it is 25% slower, because it also removes most of the encoder's CPU time
/// (live typing: 20 ms -> under 1 ms per frame), which costs capture frames under load; a single very slow GPU scan (a render holding the GPU: the
/// public Metal queue has no priority over it) moves to the CPU at once, and the GPU is then re-tried one frame at a
/// time with exponential backoff, so a long render costs one slow frame every few seconds at most.
struct RetinaGPUDiffPolicy {
    private(set) var gpuMs: Double?, cpuMs: Double?
    private(set) var usingGPU = true
    private var countdown = 240, backoff = 120

    /// Path for the next frame.
    mutating func useGPU() -> Bool {
        countdown -= 1
        if countdown > 0 { return usingGPU }
        // Probe the other path for one frame: refresh the CPU time while on the GPU, re-try the GPU while on the CPU.
        countdown = usingGPU ? 240 : backoff
        return !usingGPU
    }

    mutating func record(gpu: Bool, ms: Double, failed: Bool = false) {
        if gpu {
            let cpu = cpuMs ?? 7
            if failed || ms > max(cpu * 2, 12) {
                // Tripwire: back to the CPU now, and wait longer before each new GPU try while it stays slow.
                usingGPU = false
                countdown = backoff
                backoff = min(backoff * 2, 960)
                return
            }
            gpuMs = gpuMs.map { $0 + (ms - $0) * 0.2 } ?? ms
            if !usingGPU, ms <= cpu * 1.15 {
                usingGPU = true  // a clean probe: the GPU is free again
                backoff = 120
                countdown = 240
            } else if usingGPU, let g = gpuMs, g > cpu * 1.25 {
                usingGPU = false
                countdown = backoff
            }
        } else {
            cpuMs = cpuMs.map { $0 + (ms - $0) * 0.2 } ?? ms
        }
    }

    var summary: String {
        String(format: "%@ gpu %.1f cpu %.1f ms", usingGPU ? "GPU" : "CPU", gpuMs ?? -1, cpuMs ?? -1)
    }
}
