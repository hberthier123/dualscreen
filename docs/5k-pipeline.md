# The 5K lossless path

**English** · [Português (Brasil)](5k-pipeline.pt-BR.md)

How a 5120 × 2880, 10-bit frame gets from a MacBook to a 2017 iMac without losing a bit. Every statement below is about the code in this repository; measured numbers are in the [README](../README.md#status) and were taken on one pair of machines.

## The frame

- 5120 × 2880 pixels, 4 bytes each: packed 10-bit RGB (`ARGB2101010`, Display P3) or, for an 8-bit session, `BGRA8`. A raw frame is about 59 MB; at 60 fps that is far more than the cable carries, so every frame is coded.
- A frame is 45 **strips** of 64 rows. A 64-bit mask has one bit per strip, and only strips that changed are sent. A strip is cut into 40 **tiles** 128 pixels wide where a codec needs them.
- On the wire a frame is a 20-byte header (the magic `DR20`, the frame number, the strip mask), then for each strip in the mask a 4-byte length and its record. The viewer answers every frame with an 8-byte acknowledgement. When the socket is busy the host drops older captures and sends the newest.

## Host: from capture to records

1. **Capture.** ScreenCaptureKit, 10-bit or 8-bit Display P3, queue depth 3, `minimumFrameInterval` of three quarters of a frame (exactly one frame period makes the system drop every frame that arrives slightly early).
2. **Hybrid adaptive CPU/GPU encoder (`retina.gpuEncodeMode`, default `adaptive`).**
   - **CPU work-interval path (`os_workgroup`):** Light desktop updates, typing, unchanged polling, and post-idle wake frames (`> 120 ms` since the previous GPU run) run on the CPU with a 2-worker memory-bandwidth-capped Pass-1 scan (`~1.1–2.5 ms`), avoiding GPU idle wake spikes (`25–36 ms`).
   - **Single-command-buffer Metal GPU path (`RetinaGPUEncoder`):** Video, windowed video, photo bursts, and sustained high-CPU-duty scrolling automatically promote to a 100% indirectly dispatched Metal encoder on Apple Silicon unified memory (using a vectorized `.rgba32Uint` `1280×2880` texture alias for tile-early-exit diffing and direct GPU DR20 wire packing), keeping host CPU under 20% even at 5K60 video. A spot check against `memcmp` guards the GPU result.
3. **One record per changed strip**, chosen per strip:
   - **Strip cache** (`REUSE`/`STASH`, tags 5/6): reuses strips the viewer already holds in VRAM.
   - **Motion record** (tag 4): copies unchanged/scrolled tiles from the previous frame and LZ4-compresses only dirty tiles.
   - **Chroma record** (tag 9, `RetinaChroma`): optional YCoCg 4:2:2 or 4:2:0 (full-strip or tile-masked per 128×64 tile) for continuous-tone video when a Smart or Chroma quality mode is active (`smart422`, `smart420`, `smart420LowBandwidth`, `chroma422`, `chroma420`). In Smart modes, a per-strip and per-tile classifier keeps all crisp text and UI strictly bit-exact 4:4:4; live switching to `lossless444` immediately refreshes all chroma strips.
   - **Photo record** (tag 8, `RetinaPhoto`): lossless vertical-difference bit-plane codec for video/photos and lossless 4:4:4 mode.
   - **Filtered / chunked strip** (tags 1–3, 7): reversible difference filter + LZ4 (or GPU-decoded chunks), or raw strip fallback.

## The photo codec

For pictures decoded from video, most detail is in luma. Each strip is predicted from the pixel above, per colour field with no borrow between fields; differences are zigzag-coded and bit-transposed in blocks of 2048 pixels (bitshuffle), which gives 32 bit planes per block. A plane is stored absent, raw, or sparse; nothing is searched, so both directions run close to `memcpy` speed.

Layouts: `2` splits each 10-bit difference into a multiple of 4 and a remainder, because the virtual display is 8-bit and its 10-bit codes sit about 4 apart. `1` is for four 8-bit fields. Flags subtract the green difference from blue and red, so grey and luma-heavy content loses two of three fields. **Layout 3 (rank words)** applies when a strip uses at most 256 codes per field, which is every picture drawn through an 8-bit path: each code is replaced by its index among the codes the strip uses, with a small table, and the words are coded as layout 1. Strips with more codes fall back to layout 2. The C implementation is in `Sources/CRetinaPhoto` (NEON on the host, AVX2/BMI2 on Intel).

## Channel

Control and pairing use KCP over UDP. The 5K pixel stream uses TLS over TCP with a pre-shared key from the paired session. Both Macs can opt in to plain TCP on a verified direct Thunderbolt route with link-local addresses. The host offers the connection and the viewer authenticates it. [Video encryption](../README.md#security)

## Viewer: from socket to glass

1. **Read.** Over TLS, `FrameReader` on an `NWConnection` delivers whole frames and points strips straight at the received bytes, copying only the strips that straddle two chunks. Over plain TCP, `SocketReader` is a thread doing blocking `recv` into a reused frame-sized buffer and parsing in place, so each strip is contiguous with no copy in user space.
2. **Decode.** Worker queues run the CPU part (LZ4, motion residuals, unpacking Tag 8 photo and Tag 9 chroma planes into staging memory). All GPU stages per batch (VRAM carry/reuse/stash copies, vectorized `uint4` motion/temporal reconstruction, Tag 8 photo, Tag 9 4:2:2/4:2:0/tile-masked chroma) execute inside a single `MTLComputeCommandEncoder`.
3. **Present.** At native 5K (`5120×2880`, non-`framebufferOnly`), `RetinaGPUPresenter` tracks each recycled `IOSurface` drawable's last presented frame number and HUD strip coverage (`present.dirtyBlit`, default on) and blits only the contiguous runs of changed strips from VRAM directly to the drawable texture — cutting discrete-GPU idle presentation from ~5–9 ms to ~0.2–0.8 ms. Scaled targets fall back to a full-screen triangle shader. The optional statistics overlay (`RetinaHUD`) blits into the drawable in the same command buffer, and the pointer is drawn locally from a separate 1000 Hz stream.

## Settings

Set with `defaults write <domain> <key> ...`. Host domain `net.dualscreen.retina5k.host`; viewer domain `net.dualscreen.legacydisplay`. The keys are read at the start of a session or process.

| Key | Side | Default | Effect |
|---|---|---|---|
| `retina.allowDirectThunderbolt` | both | off | Allow unencrypted video on a verified direct Thunderbolt connection if both Macs opt in. |
| `retina.gpuEncodeMode` | host | `adaptive` | `adaptive` (CPU for light/cold-wake, Metal GPU for video/heavy), `always`, or `off`. |
| `retina.qualityMode` | host | `lossless444` | `lossless444`, `smart422`, `smart420`, `smart420LowBandwidth`, `chroma422`, or `chroma420`. |
| `retina.photoFilter` | both | on | The photo codec. |
| `retina.photoRank` | both | on | Rank words (layout 3). |
| `retina.hud` / `hud` | host / viewer | 0 | Statistics overlay (`0` off, `1` headline, `2` stages). |
| `present.dirtyBlit` | viewer | on | Dirty-strip VRAM blit presentation at native 5K. |
| `present.vsync` | viewer | off | Tear-free presentation (re-read every second; adds ~15–20 ms). |
| `retina.bitDepth` | host | 10 | 10-bit or 8-bit session (live-switchable). |
| `retina.encodeWorkers` | host | cores − 2, at least 4 | CPU pass-2 encode threads (`retina.scanWorkers` caps Pass-1 scan, default 2). |
| `capture.queueDepth` | host | 3 | ScreenCaptureKit queue, 3–8. |
| `retina.socketReader` | viewer | on | `SocketReader` for plain TCP. |
| `retina.frameReader` | viewer | on | `FrameReader` for TLS. |
| `retina.gpuPhoto` | viewer | on | Photo and chroma strips finished on the GPU. |
| `retina.decodeQoS` | viewer | by channel | `utility`, `default`, `initiated` or `interactive`. |

Other keys (`retina.gpuBatches`, `retina.gpuWorkers`, `retina.gpuMirror`, `retina.chunkReader`, `retina.pipelinedAck`, `retina.earlyAck`, `retina.readPriority`, …) exist as switches for measuring; grep `UserDefaults` in `Sources/Media`.

## Things that were tried and dropped

Measured on the pair described in the README: several parallel TCP connections (no gain, 3–4 connections lost throughput), a lossless temporal residual before LZ4 (no size gain), LZ4 decoded on the iMac's GPU (left off), a capture queue deeper than 3, 8-bit capture under load, and a mirror of the staging memory in VRAM (slower than reading staging directly).
