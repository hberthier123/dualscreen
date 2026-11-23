#if os(macOS)
    import AVFoundation
    import CoreImage
    import ImageIO
    import UniformTypeIdentifiers

    public final class MovieWriter {
        public let url: URL
        private let temporary: URL
        private let queue = DispatchQueue(label: "net.dualscreen.movie")
        private var writer: AVAssetWriter?, input: AVAssetWriterInput?, adaptor: AVAssetWriterInputPixelBufferAdaptor?
        private let images: URL?
        private var gifTimes = [Double]()
        private var start: CMTime?, last = -Double.infinity, count = 0, drops = 0
        private let context = CIContext()
        public init(url: URL, gif: Bool) throws {
            self.url = url
            temporary = url.deletingLastPathComponent().appendingPathComponent(
                ".dualscreen-" + UUID().uuidString + (gif ? ".gif" : ".mp4"))
            if gif {
                let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
                try FileManager.default.createDirectory(
                    at: dir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
                images = dir
            } else {
                images = nil
                let w = try AVAssetWriter(outputURL: temporary, fileType: .mp4)
                let i = AVAssetWriterInput(
                    mediaType: .video,
                    outputSettings: [
                        AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: 1920, AVVideoHeightKey: 1080,
                    ])
                i.expectsMediaDataInRealTime = true
                let a = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: i, sourcePixelBufferAttributes: nil)
                guard w.canAdd(i) else { throw CocoaError(.fileWriteUnknown) }
                w.add(i)
                guard w.startWriting() else { throw w.error ?? CocoaError(.fileWriteUnknown) }
                writer = w
                input = i
                adaptor = a
            }
        }
        public func append(_ pixel: CVPixelBuffer, time: CMTime) {
            queue.sync {
                if start == nil {
                    start = time
                    writer?.startSession(atSourceTime: time)
                }
                if let images {
                    guard time.seconds - last >= 0.099, count < 300 else { return }
                    let image = CIImage(cvPixelBuffer: pixel).transformed(by: .init(scaleX: 0.5, y: 0.5))
                    let path = images.appendingPathComponent("\(count).png")
                    do {
                        try context.writePNGRepresentation(
                            of: image, to: path, format: .RGBA8, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!)
                        count += 1
                        last = time.seconds
                        gifTimes.append(last)
                    } catch { drops += 1 }
                } else if input?.isReadyForMoreMediaData == true,
                    adaptor?.append(pixel, withPresentationTime: time) == true
                {
                    count += 1
                } else {
                    drops += 1
                }
            }
        }
        @discardableResult public func finish(at stopped: CMTime? = nil) async throws -> Int {
            let stats: (Int, Int) = queue.sync {
                if let stopped, let start, stopped > start { writer?.endSession(atSourceTime: stopped) }
                input?.markAsFinished()
                return (count, drops)
            }
            guard stats.0 > 0 else { throw CocoaError(.fileWriteUnknown) }
            if let writer {
                await writer.finishWriting()
                guard writer.status == .completed else { throw writer.error ?? CocoaError(.fileWriteUnknown) }
            } else if let images {
                guard
                    let dest = CGImageDestinationCreateWithURL(
                        temporary as CFURL, UTType.gif.identifier as CFString, stats.0, nil)
                else { throw CocoaError(.fileWriteUnknown) }
                CGImageDestinationSetProperties(
                    dest, [kCGImagePropertyGIFDictionary: [kCGImagePropertyGIFLoopCount: 0]] as CFDictionary)
                for i in 0..<stats.0 {
                    let src = images.appendingPathComponent("\(i).png")
                    guard let img = CGImageSourceCreateWithURL(src as CFURL, nil) else {
                        throw CocoaError(.fileReadCorruptFile)
                    }
                    CGImageDestinationAddImageFromSource(
                        dest, img, 0,
                        [
                            kCGImagePropertyGIFDictionary: [
                                kCGImagePropertyGIFDelayTime: max(
                                    0.02,
                                    (i + 1 < gifTimes.count ? gifTimes[i + 1] : (stopped?.seconds ?? gifTimes[i] + 0.1))
                                        - gifTimes[i])
                            ]
                        ] as CFDictionary)
                }
                guard CGImageDestinationFinalize(dest) else { throw CocoaError(.fileWriteUnknown) }
            }
            if FileManager.default.fileExists(atPath: url.path) {
                _ = try FileManager.default.replaceItemAt(url, withItemAt: temporary)
            } else {
                try FileManager.default.moveItem(at: temporary, to: url)
            }
            return stats.1
        }
        deinit {
            if writer?.status == .writing { writer?.cancelWriting() }
            try? FileManager.default.removeItem(at: temporary)
            if let images { try? FileManager.default.removeItem(at: images) }
        }
    }
#endif
