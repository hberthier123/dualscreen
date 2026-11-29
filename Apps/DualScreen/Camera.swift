import AVFoundation
import Media
import Transport
import Wire

#if os(macOS)
    import CoreMediaIO
    import SystemExtensions
#endif

final class CameraSender: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    private let session = AVCaptureSession(), queue = DispatchQueue(label: "net.dualscreen.camera.send")
    private let peer: PeerLink
    private var encoder: VideoEncoder?
    private var last = Double(-100)
    private let gate = KeyframeGate()
    func requestKeyframe() { gate.request() }
    init(peer: PeerLink) throws {
        self.peer = peer
        super.init()
        guard let device = AVCaptureDevice.default(for: .video), device.uniqueID != "net.dualscreen.camera.device",
            let input = try? AVCaptureDeviceInput(device: device), session.canAddInput(input),
            session.canSetSessionPreset(.hd1280x720)
        else { throw VideoError.missingCodec }
        session.beginConfiguration()
        session.sessionPreset = .hd1280x720
        session.addInput(input)
        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = true
        guard session.canAddOutput(output) else {
            session.commitConfiguration()
            throw VideoError.missingCodec
        }
        session.addOutput(output)
        output.setSampleBufferDelegate(self, queue: queue)
        session.commitConfiguration()
        encoder = try VideoEncoder(width: 1280, height: 720, codec: .h264, fps: 30)
        queue.async { [session] in session.startRunning() }
    }
    func captureOutput(
        _ output: AVCaptureOutput, didOutput sample: CMSampleBuffer, from connection: AVCaptureConnection
    ) {
        guard let image = sample.imageBuffer, CVPixelBufferGetWidth(image) == 1280,
            CVPixelBufferGetHeight(image) == 720,
            sample.presentationTimeStamp.seconds - last >= 1.0 / 31
        else { return }
        last = sample.presentationTimeStamp.seconds
        let force = gate.take()
        let accepted = encoder?.encode(
            image, at: sample.presentationTimeStamp, forceKey: force, dropped: { [gate] in gate.request() }
        ) {
            [peer, gate] message in
            if let data = try? MessageEnvelope(sequence: 0, timestamp: 0, message: message).encoded() {
                peer.send(.cameraMessage(format: 1, width: 1280, height: 720, sample: data), disposable: true) { ok in
                    if !ok { gate.request() }
                }
            }
        }
        if accepted != true { gate.request() }
    }
    func stop() { queue.async { [session] in session.stopRunning() } }
}

#if os(macOS)
    final class CameraOutput {
        private var device: CMIODeviceID = 0, stream: CMIOStreamID = 0
        private var queue: CMSimpleQueue?
        private var lastAttempt = Date.distantPast
        private func ids(_ object: CMIOObjectID, _ selector: CMIOObjectPropertySelector) -> [UInt32] {
            var address = CMIOObjectPropertyAddress(
                mSelector: selector, mScope: UInt32(kCMIOObjectPropertyScopeGlobal),
                mElement: UInt32(kCMIOObjectPropertyElementMain))
            var size: UInt32 = 0
            guard CMIOObjectGetPropertyDataSize(object, &address, 0, nil, &size) == noErr, size > 0 else { return [] }
            var ids = [UInt32](repeating: 0, count: Int(size) / 4)
            let status = ids.withUnsafeMutableBytes {
                CMIOObjectGetPropertyData(object, &address, 0, nil, size, &size, $0.baseAddress)
            }
            return status == noErr ? ids : []
        }
        private func bind() {
            guard Date().timeIntervalSince(lastAttempt) > 2 else { return }
            lastAttempt = Date()
            for id in ids(CMIOObjectID(kCMIOObjectSystemObject), UInt32(kCMIOHardwarePropertyDevices)) {
                var a = CMIOObjectPropertyAddress(
                    mSelector: UInt32(kCMIODevicePropertyDeviceUID), mScope: UInt32(kCMIOObjectPropertyScopeGlobal),
                    mElement: UInt32(kCMIOObjectPropertyElementMain))
                var uid: Unmanaged<CFString>?
                var size = UInt32(MemoryLayout.size(ofValue: uid))
                guard CMIOObjectGetPropertyData(id, &a, 0, nil, size, &size, &uid) == noErr, let uid,
                    uid.takeRetainedValue() as String == "net.dualscreen.camera.device"
                else { continue }
                for s in ids(id, UInt32(kCMIODevicePropertyStreams)) {
                    var direction: UInt32 = 1
                    var sz: UInt32 = 4
                    var dir = CMIOObjectPropertyAddress(
                        mSelector: UInt32(kCMIOStreamPropertyDirection), mScope: UInt32(kCMIOObjectPropertyScopeGlobal),
                        mElement: UInt32(kCMIOObjectPropertyElementMain))
                    guard CMIOObjectGetPropertyData(s, &dir, 0, nil, 4, &sz, &direction) == noErr, direction == 0 else {
                        continue
                    }
                    var q: Unmanaged<CMSimpleQueue>?
                    guard CMIOStreamCopyBufferQueue(s, nil, nil, &q) == noErr, let q else { continue }
                    let bufferQueue = q.takeRetainedValue()
                    guard CMIODeviceStartStream(id, s) == noErr else { continue }
                    device = id
                    stream = s
                    queue = bufferQueue
                    return
                }
            }
        }
        func publish(_ pixel: CVPixelBuffer) {
            if queue == nil { bind() }
            guard let queue, CMSimpleQueueGetCount(queue) < CMSimpleQueueGetCapacity(queue) else { return }
            var format: CMVideoFormatDescription?
            var sample: CMSampleBuffer?
            guard
                CMVideoFormatDescriptionCreateForImageBuffer(
                    allocator: nil, imageBuffer: pixel, formatDescriptionOut: &format) == noErr, let format
            else { return }
            var timing = CMSampleTimingInfo(
                duration: CMTime(value: 1, timescale: 30),
                presentationTimeStamp: CMClockGetTime(CMClockGetHostTimeClock()), decodeTimeStamp: .invalid)
            guard
                CMSampleBufferCreateReadyWithImageBuffer(
                    allocator: nil, imageBuffer: pixel, formatDescription: format, sampleTiming: &timing,
                    sampleBufferOut: &sample) == noErr, let sample
            else { return }
            let retained = Unmanaged.passRetained(sample)
            if CMSimpleQueueEnqueue(queue, element: retained.toOpaque()) != noErr { retained.release() }
        }
        deinit { if stream != 0 { CMIODeviceStopStream(device, stream) } }
    }

    final class CameraInstaller: NSObject, OSSystemExtensionRequestDelegate {
        var report: ((String) -> Void)?
        func activate() {
            let req = OSSystemExtensionRequest.activationRequest(
                forExtensionWithIdentifier: "net.dualscreen.studio.camera", queue: .main)
            req.delegate = self
            OSSystemExtensionManager.shared.submitRequest(req)
        }
        func request(
            _ request: OSSystemExtensionRequest, actionForReplacingExtension existing: OSSystemExtensionProperties,
            withExtension ext: OSSystemExtensionProperties
        ) -> OSSystemExtensionRequest.ReplacementAction { .replace }
        func requestNeedsUserApproval(_ request: OSSystemExtensionRequest) { report?("camera.approval") }
        func request(_ request: OSSystemExtensionRequest, didFinishWithResult result: OSSystemExtensionRequest.Result) {
            report?(result == .willCompleteAfterReboot ? "camera.reboot" : "camera.activated")
        }
        func request(_ request: OSSystemExtensionRequest, didFailWithError error: Error) {
            report?(error.localizedDescription)
        }
    }
#endif
