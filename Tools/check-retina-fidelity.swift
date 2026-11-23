import Compression
import CoreImage
import CoreMedia
import CoreText
import CoreVideo
import Foundation
import Media
import Wire

// A numerical reference for the Retina audit. Neither tiled BC7 nor the
// lossless strips below introduce a shipping 5K protocol.
let useLZ4 = CommandLine.arguments.dropFirst().contains("--lz4")
let stripAlgorithm = useLZ4 ? COMPRESSION_LZ4 : COMPRESSION_LZFSE
let stripName = useLZ4 ? "LZ4" : "LZFSE"
let width = 5120
let height = 2880
let tileWidth = width / 2
let tileHeight = height / 2
let palette: [UInt32] = [0xff16_1616, 0xffed_4545, 0xff43_bf68, 0xff48_7efa]
enum CheckError: Error { case allocation, compression, mismatch, missingFrame }

func fixturePixel(_ x: Int, _ y: Int) -> UInt32 {
  switch y {
  case 0..<960:
    // Four colours within a BC7 block, with one-pixel vertical strokes.
    return palette[x % 4]
  case 960..<1920:
    let v = UInt32((x + 1) % 256)
    return 0xff00_0000 | (v << 16) | (v << 8) | v
  default:
    return 0xff20_2128
  }
}

func pixelBuffer(_ w: Int, _ h: Int) throws -> CVPixelBuffer {
  var allocated: CVPixelBuffer?
  let attrs = [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary
  guard CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_32BGRA, attrs, &allocated) == 0,
    let allocated
  else { throw CheckError.allocation }
  return allocated
}

func drawTile(x originX: Int, y originY: Int) throws -> CVPixelBuffer {
  let buffer = try pixelBuffer(tileWidth, tileHeight)
  CVPixelBufferLockBaseAddress(buffer, [])
  defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
  let pitch = CVPixelBufferGetBytesPerRow(buffer)
  let base = CVPixelBufferGetBaseAddress(buffer)!
  for y in 0..<tileHeight {
    let row = base.advanced(by: y * pitch).assumingMemoryBound(to: UInt32.self)
    for x in 0..<tileWidth { row[x] = fixturePixel(originX + x, originY + y) }
  }
  guard originY > 0 else { return buffer }
  let flags = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.noneSkipFirst.rawValue
  guard let space = CGColorSpace(name: CGColorSpace.displayP3),
    let ctx = CGContext(
      data: base, width: tileWidth, height: tileHeight, bitsPerComponent: 8,
      bytesPerRow: pitch, space: space, bitmapInfo: flags)
  else { throw CheckError.allocation }
  let ink: [[CGFloat]] = [[0.96, 0.41, 0.47], [0.36, 0.72, 0.98], [0.55, 0.90, 0.56]]
  for (idx, rgb) in ink.enumerated() {
    let attrs: [CFString: Any] = [
      kCTFontAttributeName: CTFontCreateWithName("Menlo" as CFString, 15, nil),
      kCTForegroundColorAttributeName: CGColor(colorSpace: space, components: rgb + [1])!,
    ]
    let str = CFAttributedStringCreate(
      nil, "Retina 5K  •  RGB 4:4:4  •  AaBb 0123456789" as CFString, attrs as CFDictionary)!
    let line = CTLineCreateWithAttributedString(str)
    for y in stride(from: idx * 25 + 5, to: 955, by: 75) {
      for x in stride(from: 8, to: tileWidth - 480, by: 480) {
        ctx.textPosition = CGPoint(x: x, y: y)
        CTLineDraw(line, ctx)
      }
    }
  }
  return buffer
}

struct Score {
  var count = 0, changed = 0, maxError = 0
  mutating func observe(_ a: UInt32, _ b: UInt32) {
    count += 1
    guard (a ^ b) & 0x00ff_ffff != 0 else { return }
    changed += 1
    for shift in [0, 8, 16] {
      maxError = max(maxError, abs(Int((a >> shift) & 255) - Int((b >> shift) & 255)))
    }
  }
}

func inspectBC7() throws -> CVPixelBuffer {
  let full = try pixelBuffer(width, height)
  CVPixelBufferLockBaseAddress(full, [])
  defer { CVPixelBufferUnlockBaseAddress(full, []) }
  var scores = [Score(), Score(), Score()]
  var exactBytes = 0
  let codec = try BlockVideo()
  for originY in [0, tileHeight] {
    for originX in [0, tileWidth] {
      let input = try drawTile(x: originX, y: originY)
      guard let update = try codec.encode(input, reset: true) else { throw CheckError.missingFrame }
      let output = try codec.decode(update)
      CVPixelBufferLockBaseAddress(input, .readOnly)
      CVPixelBufferLockBaseAddress(output, .readOnly)
      for top in stride(from: 0, to: tileHeight, by: 64) {
        let rows = min(64, tileHeight - top)
        var packed = Data(count: rows * tileWidth * 4)
        packed.withUnsafeMutableBytes { dst in
          for dy in 0..<rows {
            let src = CVPixelBufferGetBaseAddress(input)!.advanced(
              by: (top + dy) * CVPixelBufferGetBytesPerRow(input))
            memcpy(dst.baseAddress!.advanced(by: dy * tileWidth * 4), src, tileWidth * 4)
          }
        }
        exactBytes += try packed.withUnsafeBytes { try verifyLosslessStrip($0) }
      }
      for y in 0..<tileHeight {
        let a = CVPixelBufferGetBaseAddress(input)!.advanced(
          by: y * CVPixelBufferGetBytesPerRow(input)
        )
        .assumingMemoryBound(to: UInt32.self)
        let b = CVPixelBufferGetBaseAddress(output)!.advanced(
          by: y * CVPixelBufferGetBytesPerRow(output)
        )
        .assumingMemoryBound(to: UInt32.self)
        memcpy(
          CVPixelBufferGetBaseAddress(full)!.advanced(
            by: (originY + y) * CVPixelBufferGetBytesPerRow(full) + originX * 4), a, tileWidth * 4)
        let region = (originY + y) / 960
        for x in 0..<tileWidth { scores[region].observe(a[x], b[x]) }
      }
      CVPixelBufferUnlockBaseAddress(output, .readOnly)
      CVPixelBufferUnlockBaseAddress(input, .readOnly)
    }
  }
  print(
    "Exact BGRA8 strips on the same strokes, ramp and text, \(width * height) pixels verified, \(exactBytes) payload bytes"
  )
  printTimings()
  for (name, score) in zip(
    ["one-pixel colour strokes", "neutral ramp", "coloured text and background"], scores)
  {
    print(
      "\(name): \(score.changed)/\(score.count) RGB pixels changed, maximum channel error \(score.maxError)/255"
    )
  }
  return full
}

// Compare the restored strip with its source bytes before accepting the result.
private var encodeNS: UInt64 = 0
private var decodeNS: UInt64 = 0
func printTimings() {
  print(
    String(
      format: "\(stripName) CPU on this machine, sum over strips, encode %.2f ms, decode %.2f ms",
      Double(encodeNS) / 1e6, Double(decodeNS) / 1e6))
  encodeNS = 0
  decodeNS = 0
}

func verifyLosslessStrip(_ src: UnsafeRawBufferPointer) throws -> Int {
  let size = src.count
  var stored = [UInt8](repeating: 0, count: size)
  var restored = [UInt8](repeating: 0, count: size)
  let start = DispatchTime.now().uptimeNanoseconds
  let n = compression_encode_buffer(
    &stored, size, src.bindMemory(to: UInt8.self).baseAddress!, size, nil, stripAlgorithm)
  let afterEncode = DispatchTime.now().uptimeNanoseconds
  encodeNS += afterEncode - start
  let compressed = n > 0 && n < size
  if compressed {
    let written = compression_decode_buffer(&restored, size, stored, n, nil, stripAlgorithm)
    guard written == size else { throw CheckError.compression }
  } else {
    stored.withUnsafeMutableBytes { dst in dst.copyMemory(from: src) }
    restored = stored
  }
  decodeNS += DispatchTime.now().uptimeNanoseconds - afterEncode
  let identical = restored.withUnsafeBytes { memcmp($0.baseAddress!, src.baseAddress!, size) == 0 }
  guard identical else { throw CheckError.mismatch }
  return compressed ? n : size
}

// Compare packed 10-bit RGB on a single native-resolution 1024-level ramp.
// Use fixed 64-row strips and literal data when compression cannot save space.
func inspectLossless() throws {
  let rowsPerStrip = 64
  var source = [UInt32](repeating: 0, count: width * rowsPerStrip)
  var sent = 0
  var strips = 0
  for top in stride(from: 0, to: height, by: rowsPerStrip) {
    let rows = min(rowsPerStrip, height - top)
    let count = width * rows
    for y in 0..<rows {
      for x in 0..<width {
        let r = UInt32(x % 1024)
        let g = UInt32((top + y) % 1024)
        let b = UInt32((x + top + y) % 1024)
        source[y * width + x] = 0xc000_0000 | (r << 20) | (g << 10) | b
      }
    }
    sent += try source.withUnsafeBytes { src in
      try verifyLosslessStrip(UnsafeRawBufferPointer(rebasing: src.prefix(count * 4)))
    }
    strips += 1
  }
  print(
    "5120x2880 packed RGB10, \(strips) exact strips, \(width * height) pixels verified, \(sent) payload bytes"
  )
}

func inspectLiteralFallback() throws {
  var seed = UInt32(0x216c_a987)
  var pixels = [UInt32](repeating: 0, count: width * 64)
  for i in pixels.indices {
    seed ^= seed << 13
    seed ^= seed >> 17
    seed ^= seed << 5
    pixels[i] = seed
  }
  let bytes = try pixels.withUnsafeBytes { try verifyLosslessStrip($0) }
  guard bytes == pixels.count * 4 else { throw CheckError.mismatch }
  print("Incompressible 5120x64 strip, \(bytes) literal bytes verified")
}

let reference = try inspectBC7()
try inspectLossless()
printTimings()
try inspectLiteralFallback()

// Model one frame at the shipping stream sizes with release encoders. The host
// and the legacy iMac's actual display compositor are outside this fixture.
let context = CIContext(options: [.workingColorSpace: NSNull(), .outputColorSpace: NSNull()])
func resized(_ input: CVPixelBuffer, to w: Int, _ h: Int) throws -> CVPixelBuffer {
  let output = try pixelBuffer(w, h)
  let scaled = CIImage(cvPixelBuffer: input, options: [.colorSpace: NSNull()]).transformed(
    by:
      CGAffineTransform(
        scaleX: CGFloat(w) / CGFloat(CVPixelBufferGetWidth(input)),
        y: CGFloat(h) / CGFloat(CVPixelBufferGetHeight(input))))
  context.render(
    scaled, to: output, bounds: CGRect(x: 0, y: 0, width: w, height: h), colorSpace: nil)
  return output
}

func compareAtPanelSize(_ output: CVPixelBuffer, label: String) throws {
  let expanded = try resized(output, to: width, height)
  CVPixelBufferLockBaseAddress(reference, .readOnly)
  CVPixelBufferLockBaseAddress(expanded, .readOnly)
  defer {
    CVPixelBufferUnlockBaseAddress(expanded, .readOnly)
    CVPixelBufferUnlockBaseAddress(reference, .readOnly)
  }
  var scores = [Score(), Score(), Score()]
  for y in 0..<height {
    let a = CVPixelBufferGetBaseAddress(reference)!.advanced(
      by: y * CVPixelBufferGetBytesPerRow(reference)
    ).assumingMemoryBound(to: UInt32.self)
    let b = CVPixelBufferGetBaseAddress(expanded)!.advanced(
      by: y * CVPixelBufferGetBytesPerRow(expanded)
    ).assumingMemoryBound(to: UInt32.self)
    for x in 0..<width { scores[y / 960].observe(a[x], b[x]) }
  }
  print(
    label, "RGB pixel changes and max channel errors for strokes, ramp, text:",
    scores.map { "\($0.changed)/\($0.count) max \($0.maxError)" }.joined(separator: ", "))
}

let hd = try resized(reference, to: 1920, 1080)
try compareAtPanelSize(hd, label: "1080p scale only")
for codec in [VideoCodec.h264, .hevc] {
  let encoder = try VideoEncoder(width: 1920, height: 1080, codec: codec)
  var record: Message?
  guard encoder.encode(hd, at: .zero, forceKey: true, output: { record = $0 }) else {
    throw CheckError.missingFrame
  }
  encoder.finish()
  guard let record else { throw CheckError.missingFrame }
  let decoder = VideoDecoder()
  var decoded: CVPixelBuffer?
  try decoder.decode(record) { decoded = $0 }
  guard let decoded else { throw CheckError.missingFrame }
  try compareAtPanelSize(decoded, label: "1080p \(codec)")
}
let uhd = try resized(reference, to: 3840, 2160)
try compareAtPanelSize(uhd, label: "4K scale only")
let block = try BlockVideo()
guard let frame = try block.encode(uhd, reset: true) else { throw CheckError.missingFrame }
try compareAtPanelSize(try block.decode(frame), label: "4K BC7")
