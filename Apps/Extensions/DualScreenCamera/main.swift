import CoreMediaIO
import Foundation
import IOKit.audio
import Security

private enum CameraFault: Error { case format, stream }

private final class CameraStream: NSObject, CMIOExtensionStreamSource {
    var stream: CMIOExtensionStream!
    let formats: [CMIOExtensionStreamFormat]
    let sink: Bool
    weak var device: CameraDevice?
    private var owner: CMIOExtensionClient?
    init(format: CMIOExtensionStreamFormat, sink: Bool, device: CameraDevice) {
        self.formats = [format]
        self.sink = sink
        self.device = device
        super.init()
        stream = CMIOExtensionStream(
            localizedName: sink ? "DualScreen Feed" : "DualScreen Camera",
            streamID: UUID(
                uuidString: sink ? "F98BE923-E813-465E-8ED1-4FB2944D2B00" : "399D5634-8505-4233-A670-4BEC2120CA58")!,
            direction: sink ? .sink : .source, clockType: .hostTime, source: self)
    }
    var activeFormatIndex: Int = 0
    var availableProperties: Set<CMIOExtensionProperty> {
        var result: Set<CMIOExtensionProperty> = [.streamActiveFormatIndex, .streamFrameDuration]
        if sink { result.formUnion([.streamSinkBufferQueueSize, .streamSinkBuffersRequiredForStartup]) }
        return result
    }
    func streamProperties(forProperties properties: Set<CMIOExtensionProperty>) throws -> CMIOExtensionStreamProperties
    {
        let p = CMIOExtensionStreamProperties(dictionary: [:])
        p.activeFormatIndex = 0
        p.frameDuration = CMTime(value: 1, timescale: 30)
        if sink {
            p.sinkBufferQueueSize = 3
            p.sinkBuffersRequiredForStartup = 1
        }
        return p
    }
    func setStreamProperties(_ p: CMIOExtensionStreamProperties) throws {
        if let i = p.activeFormatIndex, i != 0 { throw CameraFault.format }
    }
    func authorizedToStartStream(for client: CMIOExtensionClient) -> Bool {
        if !sink { return true }
        guard owner == nil, client.signingID == "net.dualscreen.studio",
            let team = Bundle.main.object(forInfoDictionaryKey: "DualScreenTeam") as? String, !team.isEmpty,
            team.range(of: "^[A-Z0-9]{10}$", options: .regularExpression) != nil
        else { return false }
        var guest: SecCode?
        var requirement: SecRequirement?
        let attrs = [kSecGuestAttributePid: client.pid] as CFDictionary
        let policy =
            "anchor apple generic and identifier \"net.dualscreen.studio\" and certificate leaf[subject.OU] = \"\(team)\""
        guard SecCodeCopyGuestWithAttributes(nil, attrs, [], &guest) == errSecSuccess, let guest,
            SecRequirementCreateWithString(policy as CFString, [], &requirement) == errSecSuccess, let requirement,
            SecCodeCheckValidity(guest, [], requirement) == errSecSuccess
        else { return false }
        owner = client
        return true
    }
    func startStream() throws { if sink, let owner { device?.start(owner) } }
    func stopStream() throws {
        if sink {
            device?.stop()
            owner = nil
        }
    }
}

private final class CameraDevice: NSObject, CMIOExtensionDeviceSource {
    var device: CMIOExtensionDevice!
    var input: CameraStream!, output: CameraStream!
    private var timer: DispatchSourceTimer?
    private var pending = false
    let queue: DispatchQueue
    init(queue: DispatchQueue) throws {
        self.queue = queue
        super.init()
        device = CMIOExtensionDevice(
            localizedName: "DualScreen Camera", deviceID: UUID(uuidString: "E8B2D010-7145-4277-AF93-2E7B021F4E65")!,
            legacyDeviceID: "net.dualscreen.camera.device", source: self)
        var desc: CMVideoFormatDescription?
        guard
            CMVideoFormatDescriptionCreate(
                allocator: nil, codecType: kCVPixelFormatType_32BGRA, width: 1280, height: 720, extensions: nil,
                formatDescriptionOut: &desc) == noErr, let desc
        else { throw CameraFault.format }
        let t = CMTime(value: 1, timescale: 30)
        let f = CMIOExtensionStreamFormat(
            formatDescription: desc, maxFrameDuration: t, minFrameDuration: t, validFrameDurations: nil)
        output = CameraStream(format: f, sink: false, device: self)
        input = CameraStream(format: f, sink: true, device: self)
        try device.addStream(output.stream)
        try device.addStream(input.stream)
    }
    var availableProperties: Set<CMIOExtensionProperty> { [.deviceTransportType, .deviceModel] }
    func deviceProperties(forProperties properties: Set<CMIOExtensionProperty>) throws -> CMIOExtensionDeviceProperties
    {
        let p = CMIOExtensionDeviceProperties(dictionary: [:])
        p.transportType = kIOAudioDeviceTransportTypeVirtual
        p.model = "DualScreen"
        return p
    }
    func setDeviceProperties(_ p: CMIOExtensionDeviceProperties) throws {}
    func start(_ client: CMIOExtensionClient) {
        stop()
        let t = DispatchSource.makeTimerSource(queue: queue)
        timer = t
        t.schedule(deadline: .now(), repeating: .milliseconds(33))
        t.setEventHandler { [weak self] in
            guard let self, !self.pending else { return }
            self.pending = true
            self.input.stream.consumeSampleBuffer(from: client) { buffer, seq, flags, _, _ in
                self.queue.async {
                    self.pending = false
                    guard self.timer != nil, let buffer, let pixel = buffer.imageBuffer,
                        CVPixelBufferGetWidth(pixel) == 1280,
                        CVPixelBufferGetHeight(pixel) == 720,
                        CVPixelBufferGetPixelFormatType(pixel) == kCVPixelFormatType_32BGRA
                    else { return }
                    let time = DispatchTime.now().uptimeNanoseconds
                    self.output.stream.send(buffer, discontinuity: flags, hostTimeInNanoseconds: time)
                    self.input.stream.notifyScheduledOutputChanged(
                        CMIOExtensionScheduledOutput(sequenceNumber: seq, hostTimeInNanoseconds: time))
                }
            }
        }
        t.resume()
    }
    func stop() {
        timer?.cancel()
        timer = nil
        pending = false
    }
}

private final class Provider: NSObject, CMIOExtensionProviderSource {
    var provider: CMIOExtensionProvider!
    let camera: CameraDevice
    init(queue: DispatchQueue) throws {
        camera = try CameraDevice(queue: queue)
        super.init()
        provider = CMIOExtensionProvider(source: self, clientQueue: queue)
        try provider.addDevice(camera.device)
    }
    func connect(to client: CMIOExtensionClient) throws {}
    func disconnect(from client: CMIOExtensionClient) {}
    var availableProperties: Set<CMIOExtensionProperty> { [.providerManufacturer] }
    func providerProperties(forProperties properties: Set<CMIOExtensionProperty>) throws
        -> CMIOExtensionProviderProperties
    {
        let p = CMIOExtensionProviderProperties(dictionary: [:])
        p.manufacturer = "DualScreen"
        return p
    }
    func setProviderProperties(_ p: CMIOExtensionProviderProperties) throws {}
}
private let source = try Provider(queue: DispatchQueue(label: "net.dualscreen.camera.provider"))
CMIOExtensionProvider.startService(provider: source.provider)
CFRunLoopRun()
