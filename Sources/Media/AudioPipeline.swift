import AVFAudio
import CoreMedia
import Foundation
import Wire

#if os(macOS)
    import CoreAudio
    import AudioToolbox
#endif

/// Confine each packetizer to its own audio source queue.
public final class AudioPacketizer {
    public static let rate = 48_000
    public static let frames = 480
    public static let channels = 2
    public static let bytes = frames * channels * MemoryLayout<Float>.size
    static let stereo = AVAudioFormat(standardFormatWithSampleRate: Double(rate), channels: 2)!
    private var converter: AVAudioConverter?
    private var pending = Data()
    public init() {}

    public func ingest(_ sample: CMSampleBuffer, output: (Data) -> Void) {
        guard let desc = sample.formatDescription,
            let descPtr = CMAudioFormatDescriptionGetStreamBasicDescription(desc),
            let format = AVAudioFormat(streamDescription: descPtr),
            sample.numSamples > 0, sample.numSamples < 65536,
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(sample.numSamples))
        else { return }
        buffer.frameLength = buffer.frameCapacity
        guard
            CMSampleBufferCopyPCMDataIntoAudioBufferList(
                sample, at: 0, frameCount: Int32(sample.numSamples), into: buffer.mutableAudioBufferList) == noErr
        else { return }
        ingest(buffer, output: output)
    }

    public func ingest(_ input: AVAudioPCMBuffer, output: (Data) -> Void) {
        guard input.frameLength > 0, input.format.sampleRate >= 8000 else { return }
        var stereo = input
        if !input.format.isEqual(Self.stereo) {
            if converter?.inputFormat != input.format {
                converter = AVAudioConverter(from: input.format, to: Self.stereo)
                pending.removeAll()
            }
            let count = Int(ceil(Double(input.frameLength) * 48000 / input.format.sampleRate)) + 64
            guard let converter, count < 131072,
                let converted = AVAudioPCMBuffer(pcmFormat: Self.stereo, frameCapacity: AVAudioFrameCount(count))
            else { return }
            var supplied = false
            var error: NSError?
            let status = converter.convert(to: converted, error: &error) { _, flag in
                if supplied {
                    flag.pointee = .noDataNow
                    return nil
                }
                supplied = true
                flag.pointee = .haveData
                return input
            }
            guard status != .error else { return }
            stereo = converted
        }
        guard let ch = stereo.floatChannelData else { return }
        let frames = Int(stereo.frameLength)
        var interleaved = [Float](repeating: 0, count: frames * 2)
        for i in 0..<frames {
            interleaved[i * 2] = ch[0][i]
            interleaved[i * 2 + 1] = ch[1][i]
        }
        interleaved.withUnsafeBytes { pending.append(contentsOf: $0) }
        while pending.count >= Self.bytes {
            output(Data(pending.prefix(Self.bytes)))
            pending.removeFirst(Self.bytes)
        }
    }
}

public final class AudioPlayback {
    private let engine = AVAudioEngine(), player = AVAudioPlayerNode()
    private let control = DispatchQueue(label: "net.dualscreen.audio.playback")
    private var slots = DispatchSemaphore(value: 6)
    private var observers = [NSObjectProtocol]()
    public init(virtualMicrophone: Bool = false) throws {
        #if os(iOS)
            let audio = AVAudioSession.sharedInstance()
            if audio.category != .playAndRecord { try audio.setCategory(.playback) }
            try audio.setActive(true)
        #endif
        #if os(macOS)
            if virtualMicrophone {
                var uid: CFString = "DualScreenSound_UID" as CFString
                var id = AudioDeviceID(kAudioObjectUnknown)
                var address = AudioObjectPropertyAddress(
                    mSelector: kAudioHardwarePropertyTranslateUIDToDevice,
                    mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
                var size = UInt32(MemoryLayout.size(ofValue: id))
                try checked(
                    withUnsafePointer(to: &uid) { ptr in
                        AudioObjectGetPropertyData(
                            AudioObjectID(kAudioObjectSystemObject), &address,
                            UInt32(MemoryLayout<CFString>.size), ptr, &size, &id)
                    })
                guard id != kAudioObjectUnknown, let unit = engine.outputNode.audioUnit else {
                    throw VideoError.status(-1)
                }
                try checked(
                    AudioUnitSetProperty(
                        unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0, &id, size))
            }
        #endif
        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: AudioPacketizer.stereo)
        try engine.start()
        player.play()
        let center = NotificationCenter.default
        observers.append(
            center.addObserver(forName: .AVAudioEngineConfigurationChange, object: engine, queue: nil) {
                [weak self] _ in self?.restart()
            })
        #if os(iOS)
            observers.append(
                center.addObserver(forName: AVAudioSession.interruptionNotification, object: nil, queue: nil) {
                    [weak self] note in
                    guard
                        (note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt)
                            == AVAudioSession.InterruptionType.ended.rawValue
                    else { return }
                    self?.restart()
                })
        #endif
    }
    private func restart() {
        control.async { [weak self] in
            guard let self else { return }
            self.player.stop()
            self.slots = DispatchSemaphore(value: 6)
            do {
                #if os(iOS)
                    try AVAudioSession.sharedInstance().setActive(true)
                #endif
                if !self.engine.isRunning { try self.engine.start() }
                self.player.play()
            } catch { NSLog("DualScreen audio restart: %@", error.localizedDescription) }
        }
    }
    public func play(_ pcm: Data) { control.sync { schedule(pcm) } }
    private func schedule(_ pcm: Data) {
        guard pcm.count == AudioPacketizer.bytes,
            let buffer = AVAudioPCMBuffer(
                pcmFormat: AudioPacketizer.stereo,
                frameCapacity: AVAudioFrameCount(AudioPacketizer.frames)), let channels = buffer.floatChannelData,
            slots.wait(timeout: .now()) == .success
        else { return }
        buffer.frameLength = buffer.frameCapacity
        pcm.withUnsafeBytes { raw in
            for i in 0..<AudioPacketizer.frames {
                for c in 0..<2 {
                    let value = raw.loadUnaligned(fromByteOffset: (i * 2 + c) * 4, as: Float.self)
                    channels[c][i] = value.isFinite ? max(-1, min(1, value)) : 0
                }
            }
        }
        let slots = slots
        player.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { _ in slots.signal() }
    }
    deinit {
        for observer in observers { NotificationCenter.default.removeObserver(observer) }
        player.stop()
        engine.stop()
    }
}

public final class MicrophoneSource {
    private let engine = AVAudioEngine()
    public init(send: @escaping (Data) -> Void) throws {
        #if os(iOS)
            try AVAudioSession.sharedInstance().setCategory(.playAndRecord, options: [.defaultToSpeaker])
            try AVAudioSession.sharedInstance().setActive(true)
        #endif
        let input = engine.inputNode
        let format = input.outputFormat(forBus: 0)
        guard format.channelCount > 0, format.sampleRate > 0 else { throw VideoError.invalidFrame }
        let pack = AudioPacketizer()
        input.installTap(onBus: 0, bufferSize: 480, format: format) { buffer, _ in pack.ingest(buffer, output: send) }
        try engine.start()
    }
    deinit {
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
    }
}
