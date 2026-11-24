#if os(macOS)
    import Foundation
    import IOSurface
    import Metal

    /// Presents a `RetinaGPUFrame` into a bgr10a2Unorm (or, for 8-bit sessions, bgra8Unorm) target.
    ///
    /// At native 5120 x 2880 with a non-framebufferOnly target (the live `CAMetalLayer` path), tracks each recycled
    /// `IOSurface` drawable's last presented frame number and HUD strip mask, and blits ONLY the contiguous runs of
    /// strips that changed since that drawable was last drawn (`MTLBlitCommandEncoder.copy` directly from VRAM
    /// `frame.buffer` to `target`). This is bit-exact and cuts discrete-GPU presentation time from ~5.2 ms to
    /// ~0.4–1.3 ms on idle/light desktop updates when the GPU sits at low memory clocks.
    ///
    /// Other drawable sizes, framebufferOnly targets, or `present.dirtyBlit = NO` use the full-screen triangle shader
    /// (aspect-fit with bilinear filtering when scaled).
    public final class RetinaGPUPresenter {
        typealias F = RetinaFrame
        /// Dirty-strip blit presentation (`present.dirtyBlit`, default ON; `NO_DIRTY_BLIT=1` disables for A/B).
        public static var dirtyBlitEnabled: Bool = {
            if ProcessInfo.processInfo.environment["NO_DIRTY_BLIT"] != nil { return false }
            return UserDefaults.standard.object(forKey: "present.dirtyBlit") as? Bool ?? true
        }()
        private struct Params {
            var origin: SIMD2<Float>, scale: SIMD2<Float>
            var width: UInt32, height: UInt32, exact: UInt32, pad: UInt32
        }
        static let source = """
            #include <metal_stdlib>
            using namespace metal;
            struct Params { float2 origin; float2 scale; uint width; uint height; uint exact; uint pad; };
            constant bool depth8 [[function_constant(0)]];
            inline float4 unpack(uint w) {
                if (depth8) {  // BGRA8 in memory: B bits 0-7, G 8-15, R 16-23, A 24-31
                    return float4(float((w >> 16u) & 0xFFu) / 255.0f, float((w >> 8u) & 0xFFu) / 255.0f,
                                  float(w & 0xFFu) / 255.0f, float(w >> 24u) / 255.0f);
                }
                return float4(float((w >> 20u) & 0x3FFu) / 1023.0f, float((w >> 10u) & 0x3FFu) / 1023.0f,
                              float(w & 0x3FFu) / 1023.0f, float((w >> 30u) & 0x3u) / 3.0f);
            }
            vertex float4 retina_present_vs(uint vid [[vertex_id]]) {
                float2 p = float2((vid << 1) & 2, vid & 2);
                return float4(p * 2.0f - 1.0f, 0.0f, 1.0f);
            }
            fragment float4 retina_present_fs(float4 pos [[position]], device const uint* src [[buffer(0)]],
                                              constant Params& u [[buffer(1)]]) {
                if (u.exact != 0u) { return unpack(src[uint(pos.y) * u.width + uint(pos.x)]); }
                float2 sp = (pos.xy - u.origin) * u.scale;
                if (sp.x < 0.0f || sp.y < 0.0f || sp.x >= float(u.width) || sp.y >= float(u.height)) {
                    return float4(0.0f, 0.0f, 0.0f, 1.0f);
                }
                float2 p = sp - 0.5f;
                int2 p0 = int2(floor(p));
                float2 f = p - float2(p0);
                int2 hi = int2(int(u.width) - 1, int(u.height) - 1);
                int2 a = clamp(p0, int2(0), hi), b = clamp(p0 + 1, int2(0), hi);
                float4 c00 = unpack(src[uint(a.y) * u.width + uint(a.x)]);
                float4 c10 = unpack(src[uint(a.y) * u.width + uint(b.x)]);
                float4 c01 = unpack(src[uint(b.y) * u.width + uint(a.x)]);
                float4 c11 = unpack(src[uint(b.y) * u.width + uint(b.x)]);
                return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
            }
            """
        /// One pipeline per transmitted depth: 10-bit codes into bgr10a2Unorm, 8-bit BGRA into bgra8Unorm.
        private let pipeline10: MTLRenderPipelineState, pipeline8: MTLRenderPipelineState
        /// Recent frame dirty masks (oldest first, capped at 16) and per-drawable persistence state.
        private var history = [(number: UInt64, mask: UInt64)]()
        private var drawableState = [IOSurfaceID: (number: UInt64, hudMask: UInt64)]()
        private var lastFrameNumber: UInt64?
        private var lastDepth8: Bool?
        private var lastSize: (w: Int, h: Int) = (0, 0)
        /// Last blit strip count (exposed for diagnostics and unit tests).
        public private(set) var lastBlitStrips = 0
        public private(set) var lastUsedDirtyBlit = false

        public init?(device: MTLDevice) {
            guard let library = try? device.makeLibrary(source: Self.source, options: nil),
                  let vs = library.makeFunction(name: "retina_present_vs")
            else { return nil }
            func make(_ depth8: Bool) -> MTLRenderPipelineState? {
                let constants = MTLFunctionConstantValues()
                var flag = depth8
                constants.setConstantValue(&flag, type: .bool, index: 0)
                guard let fs = try? library.makeFunction(name: "retina_present_fs", constantValues: constants) else { return nil }
                let desc = MTLRenderPipelineDescriptor()
                desc.vertexFunction = vs
                desc.fragmentFunction = fs
                desc.colorAttachments[0].pixelFormat = depth8 ? .bgra8Unorm : .bgr10a2Unorm
                return try? device.makeRenderPipelineState(descriptor: desc)
            }
            guard let p10 = make(false), let p8 = make(true) else { return nil }
            pipeline10 = p10
            pipeline8 = p8
        }

        /// Clear tracked drawable history (call on channel reset, surface clear, or resize).
        public func reset() {
            history.removeAll(keepingCapacity: true)
            drawableState.removeAll(keepingCapacity: true)
            lastFrameNumber = nil
            lastDepth8 = nil
            lastSize = (0, 0)
        }

        /// Encode presentation into `target`. `hudStripMask` is the bitmask of 64-row strips where the HUD overlay
        /// will be blitted onto `target` in the same command buffer (so those strips are refreshed on the drawable's
        /// next turn even if the HUD shrinks, moves, or turns off).
        /// The command buffer keeps `frame` (and so its pin) alive until the presentation has completed.
        public func encode(_ frame: RetinaGPUFrame, to target: MTLTexture, in command: MTLCommandBuffer,
                           hudStripMask: UInt64 = 0) -> Bool {
            guard target.pixelFormat == (frame.depth8 ? .bgra8Unorm : .bgr10a2Unorm) else { return false }
            let exact = target.width == F.width && target.height == F.height
            if Self.dirtyBlitEnabled && exact && !target.isFramebufferOnly {
                if lastDepth8 != frame.depth8 || lastSize.w != target.width || lastSize.h != target.height {
                    reset()
                } else if let prev = lastFrameNumber, frame.number < prev || (frame.number == 0 && prev != 0) {
                    reset()
                }
                lastDepth8 = frame.depth8
                lastSize = (target.width, target.height)
                if let prev = lastFrameNumber {
                    if frame.number == prev + 1 {
                        history.append((frame.number, frame.mask & F.fullMask))
                    } else if frame.number > prev + 1 {
                        // One or more frames were skipped before presentation: conservatively require a full blit.
                        history.append((frame.number, F.fullMask))
                    }
                    // frame.number == prev (overlay refresh / redundant draw): history already reflects this frame.
                } else {
                    history.append((frame.number, F.fullMask))
                }
                lastFrameNumber = frame.number
                if history.count > 16 { history.removeFirst(history.count - 16) }

                let surfID: IOSurfaceID = target.iosurface.map { IOSurfaceGetID($0) } ?? 0
                let neededMask: UInt64
                if surfID != 0, let state = drawableState[surfID], let oldest = history.first,
                   oldest.number == 0 || state.number + 1 >= oldest.number {
                    var m = state.hudMask
                    for entry in history where entry.number > state.number { m |= entry.mask }
                    neededMask = m & F.fullMask
                } else {
                    neededMask = F.fullMask
                }

                if neededMask != 0 {
                    guard let blit = command.makeBlitCommandEncoder() else { return false }
                    var s = 0
                    while s < F.count {
                        if (neededMask & (UInt64(1) << UInt64(s))) == 0 { s += 1; continue }
                        var e = s + 1
                        while e < F.count && (neededMask & (UInt64(1) << UInt64(e))) != 0 { e += 1 }
                        let rows = (e - s) * F.rows
                        blit.copy(from: frame.buffer, sourceOffset: s * F.stripBytes,
                                  sourceBytesPerRow: F.pitch, sourceBytesPerImage: rows * F.pitch,
                                  sourceSize: MTLSize(width: F.width, height: rows, depth: 1),
                                  to: target, destinationSlice: 0, destinationLevel: 0,
                                  destinationOrigin: MTLOrigin(x: 0, y: s * F.rows, z: 0))
                        s = e
                    }
                    blit.endEncoding()
                    command.addCompletedHandler { _ in withExtendedLifetime(frame) {} }
                }
                if surfID != 0 {
                    if drawableState.count >= 8 && drawableState[surfID] == nil {
                        drawableState.removeAll(keepingCapacity: true)
                    }
                    drawableState[surfID] = (frame.number, hudStripMask & F.fullMask)
                }
                lastBlitStrips = neededMask.nonzeroBitCount
                lastUsedDirtyBlit = true
                return true
            }

            // Full-screen triangle render pass (scaled window, framebufferOnly target, or dirtyBlit disabled).
            reset()
            lastUsedDirtyBlit = false
            lastBlitStrips = F.count
            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = target
            pass.colorAttachments[0].loadAction = .dontCare
            pass.colorAttachments[0].storeAction = .store
            guard let encoder = command.makeRenderCommandEncoder(descriptor: pass) else { return false }
            let sw = Float(F.width), sh = Float(F.height), dw = Float(target.width), dh = Float(target.height)
            let fit = min(dw / sw, dh / sh)
            var params = Params(origin: SIMD2((dw - sw * fit) * 0.5, (dh - sh * fit) * 0.5),
                                scale: SIMD2(repeating: 1 / fit), width: UInt32(F.width), height: UInt32(F.height),
                                exact: exact ? 1 : 0, pad: 0)
            encoder.setRenderPipelineState(frame.depth8 ? pipeline8 : pipeline10)
            encoder.setFragmentBuffer(frame.buffer, offset: 0, index: 0)
            encoder.setFragmentBytes(&params, length: MemoryLayout<Params>.stride, index: 1)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            encoder.endEncoding()
            command.addCompletedHandler { _ in withExtendedLifetime(frame) {} }
            return true
        }
    }
#endif
