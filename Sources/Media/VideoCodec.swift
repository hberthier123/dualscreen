import CoreMedia
import CoreVideo
import Foundation
import VideoToolbox
import Wire

public enum VideoError: Error {
    case status(OSStatus)
    case invalidFrame, missingCodec
}
func checked(_ status: OSStatus) throws {
    if status != noErr { throw VideoError.status(status) }
}

public enum VideoCodec: UInt64 {
    case h264 = 1
    case hevc = 2
    public var type: CMVideoCodecType { self == .hevc ? kCMVideoCodecType_HEVC : kCMVideoCodecType_H264 }
    var atom: String { self == .hevc ? "hvcC" : "avcC" }
    public var hardwareDecoder: Bool { VTIsHardwareDecodeSupported(type) }
}

public final class VideoEncoder {
    private let session: VTCompressionSession
    private let codec: VideoCodec
    private let admission = DispatchSemaphore(value: 2)
    private let width: Int, height: Int
    private let feedbackLock = NSLock()
    private var rate: AdaptiveBitrate
    /// One observation for each frame admitted or rejected by this stream's send queue.
    public func reportDelivery(accepted: Bool) {
        feedbackLock.lock()
        defer { feedbackLock.unlock() }
        if let bits = rate.observe(accepted: accepted, at: ProcessInfo.processInfo.systemUptime) {
            VTSessionSetProperty(session, key: kVTCompressionPropertyKey_AverageBitRate, value: NSNumber(value: bits))
        }
    }

    public init(width: Int, height: Int, codec: VideoCodec, fps: Int = 60) throws {
        guard (1...4096).contains(width), (1...4096).contains(height), (1...60).contains(fps) else {
            throw VideoError.invalidFrame
        }
        self.width = width
        self.height = height
        self.codec = codec
        rate = AdaptiveBitrate(ceiling: max(1_000_000, width * height * fps / 6))
        var session: VTCompressionSession?
        var spec: CFDictionary?
        if #available(iOS 17.4, *) {
            let requirement =
                codec == .hevc
                ? kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder
                : kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder
            spec = [requirement: true] as CFDictionary
        }
        try checked(
            VTCompressionSessionCreate(
                allocator: nil, width: Int32(width), height: Int32(height), codecType: codec.type,
                encoderSpecification: spec, imageBufferAttributes: nil, compressedDataAllocator: nil,
                outputCallback: nil, refcon: nil, compressionSessionOut: &session))
        guard let session else { throw VideoError.missingCodec }
        self.session = session
        let properties: [CFString: Any] = [
            kVTCompressionPropertyKey_RealTime: true, kVTCompressionPropertyKey_AllowFrameReordering: false,
            kVTCompressionPropertyKey_MaxKeyFrameInterval: fps * 2, kVTCompressionPropertyKey_ExpectedFrameRate: fps,
            kVTCompressionPropertyKey_AverageBitRate: max(1_000_000, width * height * fps / 6),
        ]
        try checked(VTSessionSetProperties(session, propertyDictionary: properties as CFDictionary))
        // Bound a one-second burst below the wire envelope ceiling when the codec supports it.
        VTSessionSetProperty(
            session, key: kVTCompressionPropertyKey_DataRateLimits,
            value: [min(7_500_000, max(250_000, width * height * fps / 24)), 1] as CFArray)
        try checked(VTCompressionSessionPrepareToEncodeFrames(session))
    }

    @discardableResult
    public func encode(
        _ pixel: CVPixelBuffer, at time: CMTime, forceKey: Bool = false, dropped: @escaping () -> Void = {},
        output: @escaping (Message) -> Void
    ) -> Bool {
        guard admission.wait(timeout: .now()) == .success else { return false }
        let gate = admission
        let codec = codec
        let width = width
        let height = height
        let properties = forceKey ? [kVTEncodeFrameOptionKey_ForceKeyFrame: true] as CFDictionary : nil
        let status = VTCompressionSessionEncodeFrame(
            session, imageBuffer: pixel, presentationTimeStamp: time,
            duration: .invalid, frameProperties: properties, infoFlagsOut: nil
        ) { status, _, sample in
            var delivered = false
            defer {
                gate.signal()
                if !delivered { dropped() }
            }
            guard status == noErr, let sample, let block = sample.dataBuffer, let format = sample.formatDescription
            else { return }
            let attachments =
                CMSampleBufferGetSampleAttachmentsArray(sample, createIfNecessary: false) as? [[CFString: Any]]
            let key = (attachments?.first?[kCMSampleAttachmentKey_NotSync] as? Bool) != true
            var config = Data()
            if key {
                guard
                    let atoms = CMFormatDescriptionGetExtension(
                        format, extensionKey: kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms)
                        as? [String: Any],
                    let atom = atoms[codec.atom] as? Data
                else { return }
                config = withUnsafeBytes(of: UInt32(width).bigEndian) { Data($0) }
                config += withUnsafeBytes(of: UInt32(height).bigEndian) { Data($0) }
                config += atom
            }
            let length = CMBlockBufferGetDataLength(block)
            guard length > 0, length < MessageEnvelope.maximumBytes - 100_000 else { return }
            var data = Data(count: length)
            let copied = data.withUnsafeMutableBytes {
                CMBlockBufferCopyDataBytes(block, atOffset: 0, dataLength: length, destination: $0.baseAddress!)
            }
            if copied == noErr {
                delivered = true
                output(.compressedPicture(codec: codec.rawValue, keyframe: key, configuration: config, sample: data))
            }
        }
        if status != noErr { gate.signal() }
        return status == noErr
    }

    public func finish() { VTCompressionSessionCompleteFrames(session, untilPresentationTimeStamp: .invalid) }
    deinit { VTCompressionSessionInvalidate(session) }
}

/// Confine decode calls to one queue. Output can arrive on a VideoToolbox thread.
public final class VideoDecoder {
    private var session: VTDecompressionSession?, format: CMVideoFormatDescription?
    private var configuration = Data()
    private var currentCodec: VideoCodec?
    public init() {}
    public func decode(_ message: Message, output: @escaping (CVPixelBuffer) -> Void) throws {
        guard case .compressedPicture(let raw, let key, let config, let data) = message,
            let codec = VideoCodec(rawValue: raw), !data.isEmpty, data.count <= MessageEnvelope.maximumBytes
        else { throw VideoError.invalidFrame }
        if key && (configuration != config || currentCodec != codec || session == nil) {
            guard config.count > 8, config.count < 65536 else { throw VideoError.invalidFrame }
            let dimensions = config.withUnsafeBytes {
                (
                    UInt32(bigEndian: $0.loadUnaligned(as: UInt32.self)),
                    UInt32(bigEndian: $0.loadUnaligned(fromByteOffset: 4, as: UInt32.self))
                )
            }
            guard (1...4096).contains(dimensions.0), (1...4096).contains(dimensions.1) else {
                throw VideoError.invalidFrame
            }
            let ext =
                [kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms: [codec.atom: Data(config.dropFirst(8))]]
                as CFDictionary
            var desc: CMVideoFormatDescription?
            try checked(
                CMVideoFormatDescriptionCreate(
                    allocator: nil, codecType: codec.type, width: Int32(dimensions.0),
                    height: Int32(dimensions.1), extensions: ext, formatDescriptionOut: &desc))
            guard let desc else { throw VideoError.invalidFrame }
            var created: VTDecompressionSession?
            let attrs: [CFString: Any] = [
                kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_32BGRA,
                kCVPixelBufferMetalCompatibilityKey: true, kCVPixelBufferIOSurfacePropertiesKey: [:],
            ]
            try checked(
                VTDecompressionSessionCreate(
                    allocator: nil, formatDescription: desc, decoderSpecification: nil,
                    imageBufferAttributes: attrs as CFDictionary, outputCallback: nil, decompressionSessionOut: &created
                ))
            if let session { VTDecompressionSessionInvalidate(session) }
            self.session = created
            format = desc
            configuration = config
            currentCodec = codec
        }
        guard let session, let format, currentCodec == codec else { throw VideoError.invalidFrame }
        var block: CMBlockBuffer?
        try checked(
            CMBlockBufferCreateWithMemoryBlock(
                allocator: nil, memoryBlock: nil, blockLength: data.count,
                blockAllocator: kCFAllocatorDefault, customBlockSource: nil, offsetToData: 0,
                dataLength: data.count, flags: 0, blockBufferOut: &block))
        guard let block else { throw VideoError.invalidFrame }
        try checked(
            data.withUnsafeBytes {
                CMBlockBufferReplaceDataBytes(
                    with: $0.baseAddress!, blockBuffer: block, offsetIntoDestination: 0, dataLength: data.count)
            })
        var sample: CMSampleBuffer?
        var size = data.count
        try checked(
            CMSampleBufferCreateReady(
                allocator: nil, dataBuffer: block, formatDescription: format, sampleCount: 1,
                sampleTimingEntryCount: 0, sampleTimingArray: nil, sampleSizeEntryCount: 1, sampleSizeArray: &size,
                sampleBufferOut: &sample))
        guard let sample else { throw VideoError.invalidFrame }
        try checked(
            VTDecompressionSessionDecodeFrame(session, sampleBuffer: sample, flags: [], infoFlagsOut: nil) {
                status, _, pixel, _, _ in
                if status == noErr, let pixel { output(pixel) }
            })
    }
    deinit { if let session { VTDecompressionSessionInvalidate(session) } }
}

struct AdaptiveBitrate {
    let ceiling: Int
    private(set) var current: Int
    private var window: Double?, attempts = 0, rejections = 0
    init(ceiling: Int) {
        self.ceiling = ceiling
        current = ceiling
    }
    mutating func observe(accepted: Bool, at now: Double) -> Int? {
        attempts += 1
        if !accepted { rejections += 1 }
        if window == nil { window = now }
        guard now - (window ?? now) >= 1, attempts >= 3 else { return nil }
        let previous = current
        if rejections * 20 >= attempts {
            current = max(min(ceiling, 750_000), current * 3 / 4)
        } else if rejections == 0 {
            current = min(ceiling, current + max(125_000, current / 12))
        }
        attempts = 0
        rejections = 0
        window = now
        return current == previous ? nil : current
    }
}
