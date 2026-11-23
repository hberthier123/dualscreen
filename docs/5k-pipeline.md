# The 5K lossless path

**English** · [Português (Brasil)](5k-pipeline.pt-BR.md)

How a 5120 × 2880, 10-bit frame gets from a MacBook to a 2017 iMac without losing a bit. Every statement below is about the code in this repository; measured numbers are in the [README](../README.md#status) and were taken on one pair of machines.

## The frame

- 5120 × 2880 pixels, 4 bytes each: packed 10-bit RGB (`ARGB2101010`, Display P3) or, for an 8-bit session, `BGRA8`. A raw frame is about 59 MB; at 60 fps that is far more than the cable carries, so every frame is coded.
- A frame is 45 **strips** of 64 rows. A 64-bit mask has one bit per strip, and only strips that changed are sent. A strip is cut into 40 **tiles** 128 pixels wide where a codec needs them.
- On the wire a frame is a 20-byte header (the magic `DR20`, the frame number, the strip mask), then for each strip in the mask a 4-byte length and its record. The viewer answers every frame with an 8-byte acknowledgement. When the socket is busy the host drops older captures and sends the newest.

## Host: from capture to records

1. **Capture.** ScreenCaptureKit, 10-bit Display P3, queue depth 3, `minimumFrameInterval` of three quarters of a frame (exactly one frame period makes the system drop every frame that arrives slightly early).
2. **Change scan.** Which strips differ from the previous frame. A Metal pass compares the capture with the previous frame and flags strips, or the CPU compares with `memcmp` inside the parallel encode loop. The GPU pass is serial time in front of the encode and the CPU compare is not, so the GPU scans only a frame that follows a change of at most 8 strips (`retina.gpuScanMaxStrips`); a timing policy chooses between the two for those frames. A spot check against `memcmp` guards the GPU result, and the GPU path switches itself off for the session if it ever disagrees.
3. **One record per changed strip**, chosen per strip and always lossless:
   - **Strip cache** (`REUSE`/`STASH`, when the viewer announced support): the strip is one the viewer already holds.
   - **Motion record** (tag 4): tiles that did not change are copied from the previous frame, optionally shifted by a scroll vector found by a search that votes across strips; changed tiles carry a residual compressed with LZ4.
   - **Photo record** (tag 8): for video and photographs (below). Chosen when a sample of the strip codes smaller than the alternatives by a margin of a quarter. If more than 12 of a strip's 40 tiles would need a residual and the photo record wins the sample, the motion residual is never computed. When 16 or more strips of the previous frame were photo records, a strip that was a photo skips the motion search, except every fourth, whose votes still feed the scroll hint.
   - **Filtered strip**: a reversible difference filter (plain, horizontal or temporal) and LZ4, or the raw strip if nothing is smaller.
4. **Parallel encode** across strips, `max(4, cores − 2)` workers (`retina.encodeWorkers`).

## The photo codec

For pictures decoded from video, most detail is in luma. Each strip is predicted from the pixel above, per colour field with no borrow between fields; differences are zigzag-coded and bit-transposed in blocks of 2048 pixels (bitshuffle), which gives 32 bit planes per block. A plane is stored absent, raw, or sparse; nothing is searched, so both directions run close to `memcpy` speed.

Layouts: `2` splits each 10-bit difference into a multiple of 4 and a remainder, because the virtual display is 8-bit and its 10-bit codes sit about 4 apart. `1` is for four 8-bit fields. Flags subtract the green difference from blue and red, so grey and luma-heavy content loses two of three fields. **Layout 3 (rank words)** applies when a strip uses at most 256 codes per field, which is every picture drawn through an 8-bit path: each code is replaced by its index among the codes the strip uses, with a small table, and the words are coded as layout 1. Strips with more codes fall back to layout 2. The C implementation is in `Sources/CRetinaPhoto` (NEON on the host, AVX2/BMI2 on Intel).

## Channel

Control and pairing use KCP over UDP. Pixels use a separate TCP connection, TLS with a pre-shared key from the paired session, or plain TCP when both ends are on a wired link (see [Security](../README.md#security)). The host starts the connection offer; the viewer connects and presents a secret.

## Viewer: from socket to glass

1. **Read.** Over TLS, `FrameReader` on an `NWConnection` delivers whole frames and points strips straight at the received bytes, copying only the strips that straddle two chunks. Over plain TCP, `SocketReader` is a thread doing blocking `recv` into a reused frame-sized buffer and parsing in place, so each strip is contiguous with no copy in user space.
2. **Decode.** Worker queues run the CPU part (LZ4, motion records, unpacking photo records into staging memory). Photo strips are finished by Metal kernels: one pass for frames with 10 or more photo strips, two passes (rows, then columns) for fewer, split into one command buffer per 15 strips, at most 3. Queue priority is *default* over TLS and *user-initiated* over plain TCP: user-initiated starves the decrypting receive path, and *default* lets a loaded iMac decode late.
3. **Present.** The decoded strips live in a texture that a presenter draws at the display's refresh. The pointer is drawn locally from a separate 1000 Hz stream.

## Settings

Set with `defaults write <domain> <key> ...`. Host domain `net.dualscreen.retina5k.host`; viewer domain `net.dualscreen.legacydisplay`. The keys are read at the start of a session or process.

| Key | Side | Default | Effect |
|---|---|---|---|
| `retina.plainTCP` | both | on | Plain TCP on a wired link; `NO` forces TLS. |
| `retina.photoFilter` | both | on | The photo codec. |
| `retina.photoRank` | both | on | Rank words (layout 3). |
| `retina.gpuDiff` | host | on | Allow the GPU change scan. |
| `retina.gpuScanMaxStrips` | host | 8 | Largest previous change the GPU scans after; 45 allows it always, 0 never. |
| `retina.encodeWorkers` | host | cores − 2, at least 4 | Encode threads. |
| `retina.singleSend` | host | off | One write per frame instead of per strip. |
| `capture.queueDepth` | host | 3 | ScreenCaptureKit queue, 3–8. |
| `retina.bitDepth` | host | 10 | 10-bit or 8-bit session. |
| `retina.socketReader` | viewer | on | `SocketReader` for plain TCP. |
| `retina.frameReader` | viewer | on | `FrameReader` for TLS. |
| `retina.gpuPhoto` | viewer | on | Photo strips finished on the GPU. |
| `retina.gpuPhotoStrips` | viewer | 10 | Photo-strip count where the one-pass kernel takes over. |
| `retina.decodeQoS` | viewer | by channel | `utility`, `default`, `initiated` or `interactive`. |

Other keys (`retina.gpuBatches`, `retina.gpuWorkers`, `retina.gpuMirror`, `retina.chunkReader`, `retina.pipelinedAck`, `retina.earlyAck`, `retina.readPriority`, …) exist as switches for measuring; grep `UserDefaults` in `Sources/Media`.

## Things that were tried and dropped

Measured on the pair described in the README: several parallel TCP connections (no gain, 3–4 connections lost throughput), a lossless temporal residual before LZ4 (no size gain), LZ4 decoded on the iMac's GPU (left off), a capture queue deeper than 3, 8-bit capture under load, and a mirror of the staging memory in VRAM (slower than reading staging directly).
