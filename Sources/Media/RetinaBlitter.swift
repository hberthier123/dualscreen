#if os(macOS)
import CoreVideo
import Foundation
import Metal

/// Copy the negotiated P3 RGB10 codes directly when the drawable matches the virtual display pixel for pixel.
/// A persistent private texture holds the screen in VRAM; only the strips named by the decoder's dirty mask cross
/// the bus, and the drawable is filled from VRAM. Buffers without a mask are uploaded whole.
public final class RetinaBlitter {
    private let cache: CVMetalTextureCache
    private let device: MTLDevice
    private var screen: MTLTexture?
    private var pending: UInt64 = 0
    private var needsFull = true
    public init?(device: MTLDevice) {
        var created: CVMetalTextureCache?
        guard CVMetalTextureCacheCreate(nil, nil, device, nil, &created) == 0, let created else { return nil }
        cache = created
        self.device = device
    }
    /// Record which strips of `pixel` changed since the previous buffer handed to `note`.
    public func note(_ pixel: CVPixelBuffer) {
        if let n = CVBufferGetAttachment(pixel, RetinaFastDecoder.maskKey, nil)?.takeUnretainedValue() as? NSNumber {
            pending |= n.uint64Value
        } else {
            needsFull = true
        }
    }
    public func reset() {
        needsFull = true
        pending = 0
    }
    public func copy(_ pixel: CVPixelBuffer, to destination: MTLTexture, in command: MTLCommandBuffer) -> Bool {
        let format = CVPixelBufferGetPixelFormatType(pixel)
        let metalFormat: MTLPixelFormat = format == kCVPixelFormatType_32BGRA ? .bgra8Unorm : .bgr10a2Unorm
        guard RetinaFrame.isRetinaFormat(format),
              destination.pixelFormat == metalFormat, destination.width == CVPixelBufferGetWidth(pixel),
              destination.height == CVPixelBufferGetHeight(pixel), !destination.isFramebufferOnly else { return false }
        let width = destination.width, height = destination.height
        if screen == nil || screen!.width != width || screen!.height != height || screen!.pixelFormat != metalFormat {
            let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: metalFormat, width: width, height: height,
                                                                mipmapped: false)
            desc.storageMode = .private
            desc.usage = [.shaderRead]
            screen = device.makeTexture(descriptor: desc)
            needsFull = true
        }
        guard let screen else { return false }
        let rows = RetinaFrame.rows
        // Fast-decoder buffers: DMA the dirty rows straight out of the decoder's memory.
        if let token = CVBufferGetAttachment(pixel, RetinaFastDecoder.tokenKey, nil)?.takeUnretainedValue()
            as? RetinaFrameToken, height == RetinaFrame.height {
            if token.gpuBuffer == nil {
                token.gpuBuffer = device.makeBuffer(bytesNoCopy: token.base, length: token.length,
                                                    options: .storageModeShared, deallocator: nil)
            }
            guard let buffer = token.gpuBuffer as? MTLBuffer, let blit = command.makeBlitCommandEncoder() else {
                return false
            }
            let pitch = CVPixelBufferGetBytesPerRow(pixel)
            func upload(_ y: Int, _ h: Int) {
                blit.copy(from: buffer, sourceOffset: y * pitch, sourceBytesPerRow: pitch, sourceBytesPerImage: pitch * h,
                          sourceSize: .init(width: width, height: h, depth: 1), to: screen, destinationSlice: 0,
                          destinationLevel: 0, destinationOrigin: .init(x: 0, y: y, z: 0))
            }
            eachRun(full: needsFull) { upload($0 * rows, $1 * rows) }
            needsFull = false
            pending = 0
            blit.copy(from: screen, sourceSlice: 0, sourceLevel: 0, sourceOrigin: .init(x: 0, y: 0, z: 0),
                      sourceSize: .init(width: width, height: height, depth: 1),
                      to: destination, destinationSlice: 0, destinationLevel: 0, destinationOrigin: .init(x: 0, y: 0, z: 0))
            blit.endEncoding()
            token.begin()
            command.addCompletedHandler { _ in withExtendedLifetime(pixel) { token.end() } }
            return true
        }
        var cvTexture: CVMetalTexture?
        guard CVMetalTextureCacheCreateTextureFromImage(nil, cache, pixel, nil, metalFormat, width, height, 0,
                                                         &cvTexture) == 0,
              let cvTexture, let source = CVMetalTextureGetTexture(cvTexture), let blit = command.makeBlitCommandEncoder()
        else { return false }
        // The command retains this wrapper until completion. Release cache-owned IOSurfaces immediately.
        CVMetalTextureCacheFlush(cache, 0)
        func upload(_ y: Int, _ h: Int) {
            blit.copy(from: source, sourceSlice: 0, sourceLevel: 0, sourceOrigin: .init(x: 0, y: y, z: 0),
                      sourceSize: .init(width: width, height: h, depth: 1),
                      to: screen, destinationSlice: 0, destinationLevel: 0, destinationOrigin: .init(x: 0, y: y, z: 0))
        }
        if needsFull || height != RetinaFrame.height {
            upload(0, height)
        } else {
            eachRun(full: false) { upload($0 * rows, $1 * rows) }
        }
        needsFull = false
        pending = 0
        blit.copy(from: screen, sourceSlice: 0, sourceLevel: 0, sourceOrigin: .init(x: 0, y: 0, z: 0),
                  sourceSize: .init(width: width, height: height, depth: 1),
                  to: destination, destinationSlice: 0, destinationLevel: 0, destinationOrigin: .init(x: 0, y: 0, z: 0))
        blit.endEncoding()
        command.addCompletedHandler { _ in withExtendedLifetime((cvTexture, pixel)) {} }
        return true
    }
    /// Calls `body(firstStrip, stripCount)` once per run of adjacent dirty strips (or once for the whole frame).
    private func eachRun(full: Bool, _ body: (Int, Int) -> Void) {
        if full {
            body(0, RetinaFrame.count)
            return
        }
        var i = 0
        while i < RetinaFrame.count {
            guard pending & (1 << UInt64(i)) != 0 else { i += 1; continue }
            var j = i
            while j + 1 < RetinaFrame.count && pending & (1 << UInt64(j + 1)) != 0 { j += 1 }
            body(i, j - i + 1)
            i = j + 1
        }
    }
}
#endif
