import CoreVideo
import Foundation
@preconcurrency import Media
import Wire

/// Two reservations cover both decoding and delivery to the main thread. A busy
/// display drops predictive frames until the sender provides a fresh reference.
final class DisplayReceiver {
    private let queue = DispatchQueue(label: "net.dualscreen.display.decode", qos: .userInteractive)
    private let admission = DispatchSemaphore(value: 2)
    private let lock = NSLock()
    private var needsReference = true
    private var lastRequest = 0.0
    private var drops = 0
    private let decoder = VideoDecoder()
    private var blocks: BlockVideo?
    func setBlocks(_ codec: BlockVideo?) { queue.async { self.blocks = codec } }
    func takeDrops() -> Int {
        lock.lock()
        defer { lock.unlock() }
        let n = drops
        drops = 0
        return n
    }
    func offer(_ message: Message, present: @escaping (CVPixelBuffer, String) -> Void, repair: @escaping () -> Void) {
        let reference: Bool
        let codec: String
        switch message {
        case .compressedPicture(let raw, let key, _, _):
            reference = key
            codec = raw == 2 ? "HEVC" : "H.264"
        case .tileUpdate(_, _, _, let reset, _):
            reference = reset
            codec = "BC7"
        default: return
        }
        lock.lock()
        if needsReference && !reference {
            drops += 1
            let ask = shouldRequest()
            lock.unlock()
            if ask { repair() }
            return
        }
        if admission.wait(timeout: .now()) != .success {
            needsReference = true
            drops += 1
            let ask = shouldRequest()
            lock.unlock()
            if ask { repair() }
            return
        }
        if reference { needsReference = false }
        lock.unlock()
        queue.async {
            var output: CVPixelBuffer?
            do {
                if case .tileUpdate = message {
                    guard let blocks = self.blocks else { throw VideoError.missingCodec }
                    output = try blocks.decode(message)
                } else {
                    try self.decoder.decode(message) { output = $0 }
                }
            } catch {}
            guard let pixel = output else {
                self.lock.lock()
                self.needsReference = true
                self.drops += 1
                let ask = self.shouldRequest()
                self.lock.unlock()
                self.admission.signal()
                if ask { repair() }
                return
            }
            DispatchQueue.main.async {
                present(pixel, codec)
                self.admission.signal()
            }
        }
    }
    func wantsRepair() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return needsReference && shouldRequest()
    }
    /// Caller holds lock.
    private func shouldRequest() -> Bool {
        let now = ProcessInfo.processInfo.systemUptime
        guard now - lastRequest > 0.4 else { return false }
        lastRequest = now
        return true
    }
}
