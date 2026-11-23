import Foundation
import Wire

let start = DispatchTime.now().uptimeNanoseconds
var timings = [UInt64]()
for seq in 0..<1000 {
    let frame = MessageEnvelope(
        sequence: UInt64(seq), timestamp: 0,
        message: .fileContent(offset: 0, content: Data(repeating: 0x5a, count: 1024)))
    let begin = DispatchTime.now().uptimeNanoseconds
    guard try MessageEnvelope(decoding: frame.encoded()) == frame else { exit(1) }
    timings.append(DispatchTime.now().uptimeNanoseconds - begin)
}
let sorted = timings.sorted()
print("Wire v1 · \(MessageKind.allCases.count) kinds · 1000 × 1 KiB round trips")
print("Codec nanoseconds: p50 \(sorted[499]) · p95 \(sorted[949]) · worst \(sorted[999])")
