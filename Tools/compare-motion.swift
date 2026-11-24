import CoreMedia
import CoreVideo
import Foundation
import Media
import Wire

// Build and run instructions are in Reviews/retina-display-audit.md.
// Both scenes contain the same marker and texture. Only camera motion changes.
let width = 3840
let height = 2160
let frames = 120
let fieldWidth = width + 8 * frames
let fieldHeight = height + 4 * frames
let cell = 32
let gridWidth = fieldWidth / cell + 2
let gridHeight = fieldHeight / cell + 2

func mix(_ input: UInt32) -> UInt32 {
  var v = input
  v ^= v >> 16
  v = v &* 0x7feb_352d
  v ^= v >> 15
  v = v &* 0x846c_a68b
  return v ^ (v >> 16)
}

let colors = (0..<(gridWidth * gridHeight)).map { mix(UInt32($0 + 1)) }
var field = [UInt32](repeating: 0, count: fieldWidth * fieldHeight)
for y in 0..<fieldHeight {
  for x in 0..<fieldWidth {
    let corner = y / cell * gridWidth + x / cell
    let dx = x % cell
    let dy = y % cell
    let grain = Int(mix(UInt32(y * fieldWidth + x)) & 7) - 3
    var bgra = UInt32(0xff00_0000)
    for shift in [0, 8, 16] {
      func component(_ index: Int) -> Int { Int((colors[index] >> shift) & 255) }
      let top = component(corner) * (cell - dx) + component(corner + 1) * dx
      let bottom =
        component(corner + gridWidth) * (cell - dx) + component(corner + gridWidth + 1) * dx
      let value = (top * (cell - dy) + bottom * dy) / (cell * cell) + grain
      bgra |= UInt32(min(255, max(0, value))) << shift
    }
    field[y * fieldWidth + x] = bgra
  }
}

func compare(pan: Bool) throws {
  let tile = try BlockVideo()
  let video = try VideoEncoder(width: width, height: height, codec: .h264)
  var referenceBytes = 0
  var tileBytes = 0
  var h264Bytes = 0
  var received = 0
  var times = [Double]()
  let lock = NSLock()
  var surface: CVPixelBuffer?
  let attrs = [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary
  let status = CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA, attrs, &surface)
  guard status == kCVReturnSuccess, let surface else { throw VideoError.invalidFrame }
  let pitch = CVPixelBufferGetBytesPerRow(surface)
  for i in 0..<frames {
    CVPixelBufferLockBaseAddress(surface, [])
    let dst = CVPixelBufferGetBaseAddress(surface)!
    field.withUnsafeBytes { backing in
      let origin = pan ? (i * 4 * fieldWidth + i * 8) : 0
      for y in 0..<height {
        let row = dst.advanced(by: y * pitch)
        memcpy(row, backing.baseAddress!.advanced(by: (origin + y * fieldWidth) * 4), width * 4)
        if y >= 32 && y < 48 { memset(row.advanced(by: i * 24 * 4), 255, 16 * 4) }
      }
    }
    CVPixelBufferUnlockBaseAddress(surface, [])
    let t = DispatchTime.now().uptimeNanoseconds
    guard let update = try tile.encode(surface, reset: i == 0, blockRuns: true) else {
      throw VideoError.invalidFrame
    }
    _ = try tile.decode(update)
    let elapsed = Double(DispatchTime.now().uptimeNanoseconds - t) / 1e6
    if i > 0 { times.append(elapsed) }
    let n = try MessageEnvelope(sequence: UInt64(i), timestamp: 0, message: update).encoded().count
    if i == 0 { referenceBytes = n }
    tileBytes += n
    let accepted = video.encode(
      surface, at: CMTime(value: Int64(i), timescale: 60), forceKey: i == 0
    ) { sample in
      let count = try? MessageEnvelope(sequence: UInt64(i), timestamp: 0, message: sample).encoded()
        .count
      lock.lock()
      defer { lock.unlock() }
      if let count {
        received += 1
        h264Bytes += count
      }
    }
    if !accepted { throw VideoError.invalidFrame }
    video.finish()
  }
  guard received == frames else { throw VideoError.invalidFrame }
  times.sort()
  func percentile(_ p: Double) -> Double { times[Int(ceil(Double(times.count) * p)) - 1] }
  print(
    String(
      format:
        "%@ frames=%d BC7=%d H264=%d firstBC7=%d BC7 delta encode+decode ms p50=%.2f p95=%.2f worst=%.2f",
      pan ? "pan" : "marker", frames, tileBytes, h264Bytes, referenceBytes, percentile(0.5),
      percentile(0.95), times.last!))
}

try compare(pan: false)
try compare(pan: true)
