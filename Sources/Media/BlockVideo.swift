import CoreVideo
import Foundation
import Metal
import Wire

/// Mode 6 BC7 uses one subset, 7-bit endpoints plus a shared p-bit per endpoint,
/// and 4-bit interpolation indices (the anchor index has an implicit high zero).
private let blockShader = """
    #include <metal_stdlib>
    using namespace metal;
    inline void emit(thread uint4 &v, thread uint &offset, uint bits, uint count) {
        uint word = offset >> 5, shift = offset & 31;
        v[word] |= bits << shift;
        if (shift + count > 32) v[word+1] |= bits >> (32-shift);
        offset += count;
    }
    kernel void compressBlocks(texture2d<float, access::read> src [[texture(0)]],
                               device uint4 *dst [[buffer(0)]], uint2 block [[thread_position_in_grid]]) {
        uint2 dimensions = uint2(src.get_width(), src.get_height());
        uint2 blocks = (dimensions + 3) / 4;
        if (any(block >= blocks)) return;
        float3 pixels[16], lo=float3(255), hi=float3(0);
        for(uint i=0;i<16;i++) {
            pixels[i] = round(src.read(min(block*4 + uint2(i%4,i/4), dimensions-1)).rgb * 255);
            lo = min(lo,pixels[i]); hi = max(hi,pixels[i]);
        }
        float3 mean=0; for(uint i=0;i<16;i++) mean+=pixels[i]/16.0f;
        float3 rr=0, gg=0, bb=0;
        for(uint i=0;i<16;i++){float3 d=pixels[i]-mean;rr+=d*d.r;gg+=d*d.g;bb+=d*d.b;}
        float3 axis=rr.r>=gg.g && rr.r>=bb.b ? float3(1,0,0) : (gg.g>=bb.b ? float3(0,1,0):float3(0,0,1));
        for(uint i=0;i<4;i++){float3 v=float3(dot(rr,axis),dot(gg,axis),dot(bb,axis));if(dot(v,v)>0.0001f) axis=normalize(v);}
        float low=INFINITY, high=-INFINITY;
        for(uint i=0;i<16;i++) {
            float t=dot(pixels[i],axis);
            if(t<low){low=t;lo=pixels[i];}
            if(t>high){high=t;hi=pixels[i];}
        }
        uint3 a=uint3(lo), b=uint3(hi);
        uint pa=((a.r&1)+(a.g&1)+(a.b&1)+1)>=2, pb=((b.r&1)+(b.g&1)+(b.b&1)+1)>=2;
        a=(a&254u)+pa; b=(b&254u)+pb;
        float3 delta=float3(b)-float3(a); float norm=max(dot(delta,delta),1.0f);
        uint indices[16];
        for(uint i=0;i<16;i++) indices[i]=uint(clamp(round(dot(pixels[i]-float3(a),delta)*15/norm),0.0f,15.0f));
        if(indices[0]>=8) {
            uint3 tmp=a; a=b; b=tmp; uint p=pa;pa=pb;pb=p;
            for(uint i=0;i<16;i++) indices[i]=15-indices[i];
        }
        uint4 out=0; uint bit=0;
        emit(out,bit,64,7);
        for(uint ch=0;ch<3;ch++){emit(out,bit,a[ch]>>1,7);emit(out,bit,b[ch]>>1,7);}
        emit(out,bit,127,7);emit(out,bit,127,7);emit(out,bit,pa,1);emit(out,bit,pb,1);
        emit(out,bit,indices[0],3);
        for(uint i=1;i<16;i++) emit(out,bit,indices[i],4);
        dst[block.y*blocks.x+block.x]=out;
    }
    kernel void composeBlocks(texture2d<float,access::sample> src [[texture(0)]],
                              texture2d<float,access::write> dst [[texture(1)]], uint2 p [[thread_position_in_grid]]) {
        if(p.x>=dst.get_width() || p.y>=dst.get_height()) return;
        constexpr sampler sp(coord::pixel, filter::nearest);
        dst.write(src.sample(sp,float2(p)+0.5),p);
    }
    """

public final class BlockVideo {
    private let gpu: MTLDevice, commands: MTLCommandQueue
    private let encodePipeline: MTLComputePipelineState, composePipeline: MTLComputePipelineState
    private var cache: CVMetalTextureCache?
    private var previous = Data()
    private var canvas: MTLTexture?
    private var pool: CVPixelBufferPool?
    private var expectedFrame: UInt64 = 0
    private var nextFrame: UInt64 = 0
    private var lastSize = CGSize.zero
    private var buffer: MTLBuffer?
    public init() throws {
        guard #available(macOS 11.0, *), let gpu = MTLCreateSystemDefaultDevice(), gpu.supportsBCTextureCompression,
            let commands = gpu.makeCommandQueue()
        else { throw VideoError.missingCodec }
        let library = try gpu.makeLibrary(source: blockShader, options: nil)
        guard let encode = library.makeFunction(name: "compressBlocks"),
            let compose = library.makeFunction(name: "composeBlocks")
        else { throw VideoError.missingCodec }
        encodePipeline = try gpu.makeComputePipelineState(function: encode)
        composePipeline = try gpu.makeComputePipelineState(function: compose)
        self.gpu = gpu
        self.commands = commands
        try checked(CVMetalTextureCacheCreate(nil, nil, gpu, nil, &cache))
    }

    private func surface(_ pixel: CVPixelBuffer) throws -> CVMetalTexture {
        var result: CVMetalTexture?
        guard let cache else { throw VideoError.invalidFrame }
        try checked(
            CVMetalTextureCacheCreateTextureFromImage(
                nil, cache, pixel, nil, .bgra8Unorm,
                CVPixelBufferGetWidth(pixel), CVPixelBufferGetHeight(pixel), 0, &result))
        guard let result else { throw VideoError.invalidFrame }
        return result
    }
    private func run(
        _ pipeline: MTLComputePipelineState, width: Int, height: Int, configure: (MTLComputeCommandEncoder) -> Void
    ) throws {
        guard let command = commands.makeCommandBuffer(), let pass = command.makeComputeCommandEncoder() else {
            throw VideoError.invalidFrame
        }
        pass.setComputePipelineState(pipeline)
        configure(pass)
        pass.dispatchThreads(
            .init(width: width, height: height, depth: 1), threadsPerThreadgroup: .init(width: 8, height: 8, depth: 1))
        pass.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else { throw VideoError.invalidFrame }
    }

    public func encode(_ pixel: CVPixelBuffer, reset: Bool, blockRuns: Bool = false) throws -> Message? {
        let w = CVPixelBufferGetWidth(pixel)
        let h = CVPixelBufferGetHeight(pixel)
        guard w > 0, h > 0, w <= 4096, h <= 2160, w % 4 == 0, h % 4 == 0 else { throw VideoError.invalidFrame }
        let row = w / 4 * 16
        let count = row * h / 4
        let size = CGSize(width: w, height: h)
        let full = reset || previous.count != count || lastSize != size
        if buffer?.length != count { buffer = gpu.makeBuffer(length: count, options: .storageModeShared) }
        guard let buffer else { throw VideoError.missingCodec }
        let source = try surface(pixel)
        try withExtendedLifetime(source) {
            try run(encodePipeline, width: w / 4, height: h / 4) { pass in
                pass.setTexture(CVMetalTextureGetTexture(source), index: 0)
                pass.setBuffer(buffer, offset: 0, index: 0)
            }
        }
        let current = Data(bytes: buffer.contents(), count: count)
        // Each band contains four rows of blocks. Identical bands require zero bandwidth.
        let band = row * 4
        var delta = Data()
        var runs = Data()
        var buildRuns = blockRuns && !full
        current.withUnsafeBytes { now in
            previous.withUnsafeBytes { old in
                let data = now.bindMemory(to: UInt8.self).baseAddress!
                for start in stride(from: 0, to: count, by: band) {
                    let end = min(count, start + band)
                    guard full || memcmp(data + start, old.baseAddress!.advanced(by: start), end - start) != 0 else {
                        continue
                    }
                    withUnsafeBytes(of: UInt16(start / band).bigEndian) { delta.append(contentsOf: $0) }
                    delta.append(data + start, count: end - start)
                    guard buildRuns else { continue }
                    for line in stride(from: start, to: end, by: row) {
                        let limit = line + row
                        var cursor = line
                        while cursor < limit {
                            if memcmp(data + cursor, old.baseAddress!.advanced(by: cursor), 16) == 0 {
                                cursor += 16
                                continue
                            }
                            let first = cursor
                            cursor += 16
                            while cursor < limit
                                && memcmp(data + cursor, old.baseAddress!.advanced(by: cursor), 16) != 0
                            { cursor += 16 }
                            withUnsafeBytes(of: UInt32(first / 16).bigEndian) { runs.append(contentsOf: $0) }
                            withUnsafeBytes(of: UInt16((cursor - first) / 16).bigEndian) { runs.append(contentsOf: $0) }
                            runs.append(data + first, count: cursor - first)
                        }
                    }
                    if runs.count >= 128 * 1024 && runs.count >= delta.count {
                        runs.removeAll()
                        buildRuns = false
                    }
                }
            }
        }
        guard !delta.isEmpty else { return nil }
        let sparse = buildRuns && !runs.isEmpty && runs.count < delta.count
        var packed = try BandCompression.pack(sparse ? runs : delta)
        if sparse { packed[packed.startIndex] += 2 }
        guard packed.count < MessageEnvelope.maximumBytes - 64 else { throw WireFailure.oversized }
        let frame = nextFrame
        nextFrame &+= 1
        previous = current
        lastSize = size
        return .tileUpdate(frame: frame, width: UInt64(w), height: UInt64(h), reset: full, blocks: packed)
    }

    public func decode(_ message: Message) throws -> CVPixelBuffer {
        guard case .tileUpdate(let frame, let width, let height, let reset, let packed) = message, width > 0,
            height > 0,
            width <= 4096, height <= 2160, width % 4 == 0, height % 4 == 0, !packed.isEmpty
        else { throw VideoError.invalidFrame }
        let w = Int(width)
        let h = Int(height)
        let row = w / 4 * 16
        let bands = (h + 15) / 16
        let sparse = packed.first == 2 || packed.first == 3
        guard !sparse || !reset else { throw VideoError.invalidFrame }
        let bytes = try BandCompression.unpack(packed, maximum: row * h / 4 + bands * 2)
        // Reject the entire record before changing the reference surface.
        func apply(to target: MTLTexture?) throws {
            var offset = 0
            var last = -1
            try bytes.withUnsafeBytes { raw in
                if sparse {
                    let across = w / 4
                    let total = across * (h / 4)
                    var next = 0
                    while offset < bytes.count {
                        guard offset + 6 <= bytes.count else { throw VideoError.invalidFrame }
                        let first = Int(UInt32(bigEndian: raw.loadUnaligned(fromByteOffset: offset, as: UInt32.self)))
                        let blocks = Int(
                            UInt16(bigEndian: raw.loadUnaligned(fromByteOffset: offset + 4, as: UInt16.self)))
                        offset += 6
                        guard first >= next, first < total, blocks > 0, blocks <= across - first % across,
                            blocks * 16 <= bytes.count - offset
                        else { throw VideoError.invalidFrame }
                        target?.replace(
                            region: MTLRegionMake2D(first % across * 4, first / across * 4, blocks * 4, 4),
                            mipmapLevel: 0,
                            withBytes: raw.baseAddress!.advanced(by: offset), bytesPerRow: blocks * 16)
                        offset += blocks * 16
                        next = first + blocks
                    }
                    return
                }
                while offset < bytes.count {
                    guard offset + 2 <= bytes.count else { throw VideoError.invalidFrame }
                    let index = Int(UInt16(bigEndian: raw.loadUnaligned(fromByteOffset: offset, as: UInt16.self)))
                    offset += 2
                    guard index > last, index < bands, !reset || index == last + 1 else {
                        throw VideoError.invalidFrame
                    }
                    let bandHeight = min(16, h - index * 16)
                    let length = row * bandHeight / 4
                    guard length <= bytes.count - offset else { throw VideoError.invalidFrame }
                    target?.replace(
                        region: MTLRegionMake2D(0, index * 16, w, bandHeight), mipmapLevel: 0,
                        withBytes: raw.baseAddress!.advanced(by: offset), bytesPerRow: row)
                    offset += length
                    last = index
                }
                if reset && last != bands - 1 { throw VideoError.invalidFrame }
            }
        }
        try apply(to: nil)
        if reset {
            let desc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .bc7_rgbaUnorm, width: w, height: h, mipmapped: false)
            desc.storageMode = .shared
            desc.usage = .shaderRead
            canvas = gpu.makeTexture(descriptor: desc)
            let attributes: [CFString: Any] = [
                kCVPixelBufferWidthKey: w, kCVPixelBufferHeightKey: h,
                kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_32BGRA, kCVPixelBufferMetalCompatibilityKey: true,
                kCVPixelBufferIOSurfacePropertiesKey: [:],
            ]
            try checked(CVPixelBufferPoolCreate(nil, nil, attributes as CFDictionary, &pool))
        }
        guard let canvas, canvas.width == w, canvas.height == h, reset || frame == expectedFrame else {
            throw VideoError.invalidFrame
        }
        try apply(to: canvas)
        var pixel: CVPixelBuffer?
        guard let pool else { throw VideoError.invalidFrame }
        try checked(CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pixel))
        guard let pixel else { throw VideoError.invalidFrame }
        let out = try surface(pixel)
        try withExtendedLifetime(out) {
            try run(composePipeline, width: w, height: h) { pass in
                pass.setTexture(canvas, index: 0)
                pass.setTexture(CVMetalTextureGetTexture(out), index: 1)
            }
        }
        expectedFrame = frame &+ 1
        return pixel
    }

    public static func probed() -> BlockVideo? {
        do {
            let codec = try BlockVideo()
            var pixel: CVPixelBuffer?
            try checked(
                CVPixelBufferCreate(
                    nil, 16, 16, kCVPixelFormatType_32BGRA,
                    [kCVPixelBufferMetalCompatibilityKey: true, kCVPixelBufferIOSurfacePropertiesKey: [:]]
                        as CFDictionary, &pixel))
            guard let pixel else { return nil }
            func sample(_ x: Int, _ y: Int) -> SIMD4<UInt8> {
                SIMD4(UInt8((x / 4) * 64), UInt8((y / 4) * 64), UInt8((x % 4) * 80), 255)
            }
            guard CVPixelBufferLockBaseAddress(pixel, []) == kCVReturnSuccess else { return nil }
            let source = CVPixelBufferGetBaseAddress(pixel)!
            for y in 0..<16 {
                let row = source.advanced(by: y * CVPixelBufferGetBytesPerRow(pixel)).assumingMemoryBound(to: SIMD4<UInt8>.self)
                for x in 0..<16 { row[x] = sample(x, y) }
            }
            CVPixelBufferUnlockBaseAddress(pixel, [])
            guard let msg = try codec.encode(pixel, reset: true) else { return nil }
            let out = try codec.decode(msg)
            guard CVPixelBufferLockBaseAddress(out, .readOnly) == kCVReturnSuccess else { return nil }
            defer { CVPixelBufferUnlockBaseAddress(out, .readOnly) }
            for y in 0..<16 {
                let row = CVPixelBufferGetBaseAddress(out)!.advanced(by: y * CVPixelBufferGetBytesPerRow(out))
                    .assumingMemoryBound(to: SIMD4<UInt8>.self)
                for x in 0..<16 {
                    let expected = sample(x, y)
                    for c in 0..<4 where abs(Int(row[x][c]) - Int(expected[c])) > 4 { return nil }
                }
            }
            return codec
        } catch { return nil }
    }
}
