#if os(macOS)
    import Foundation
    import Metal

    /// Draws a `RetinaGPUFrame` into a bgr10a2Unorm (or, for 8-bit sessions, bgra8Unorm) target with one full-screen triangle that reads the decoder's
    /// VRAM buffer directly: no 59 MB buffer-to-texture copy per present. At 5120 x 2880 the fragment shader returns
    /// each packed RGB10 code as code / 1023, which the unorm store maps back to the same code (bit-exact; checked
    /// by reading the drawn target back on the receiver's own GPU). Other drawable sizes are aspect-fit with bilinear filtering.
    public final class RetinaGPUPresenter {
        typealias F = RetinaFrame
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
        /// Encode the draw. The command buffer keeps `frame` (and so its pin) alive until the draw has completed.
        public func encode(_ frame: RetinaGPUFrame, to target: MTLTexture, in command: MTLCommandBuffer) -> Bool {
            guard target.pixelFormat == (frame.depth8 ? .bgra8Unorm : .bgr10a2Unorm) else { return false }
            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = target
            pass.colorAttachments[0].loadAction = .dontCare
            pass.colorAttachments[0].storeAction = .store
            guard let encoder = command.makeRenderCommandEncoder(descriptor: pass) else { return false }
            let sw = Float(F.width), sh = Float(F.height), dw = Float(target.width), dh = Float(target.height)
            let exact = target.width == F.width && target.height == F.height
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
