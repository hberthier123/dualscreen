# Wire v1 values

The canonical field order and IDs are in [wire-v1.txt](wire-v1.txt). The envelope version selects the byte layout. The file-handshake version describes the file service. The computerGreeting and its version are reserved. It never changes how the containing envelope is decoded. Unknown envelope versions and kinds discard one complete record. The control channel ignores reserved kinds and unknown control actions. The separate TLS file RPC closes a conversation on an unsupported record kind, unknown operation or malformed envelope. Known file operations that fail return status 1.

| Field | Values used by the applications |
| --- | --- |
| Envelope timestamp and healthBeat | Monotonic microseconds since local boot. Echo zero requests a reply. RTT subtracts an echoed value on the originating clock. |
| connectionPreamble.flags | Computer 1, Display 2. Two 32-byte keys and a 32-byte nonce. Other roles are rejected. |
| joinNonce | The nonce is a 32-byte random challenge. A commitment is bound to this challenge on the control link. |
| joinHandshake | For a commitment, nonceEcho is the peer challenge, signature is empty, and admission is the 32-byte SHA-256 commitment. For a proof, nonceEcho is the ordered 32-byte transcript hash, signature is the 64-byte Ed25519 signature over that hash, and admission is empty. |
| cursorPosition | Normalized X/Y use the top-left of the transmitted canvas. The visible flag hides the remote cursor outside the captured desktop. |
| cursorShape | Cursor hotspot and PNG on the paired control link. |
| brightnessRequest | Normalized target brightness of the receiving display. |
| desktopInput | False requests release of all locally held remote keys and buttons. True grants no permission. |
| decoderOffer | Three independent booleans for H.264, HEVC and BC7. BC7 requires a wired path and a successful local probe. |
| compressedPicture.codec | H.264 1, HEVC 2. A keyframe carries 32-bit big-endian width and height, then the codec configuration atom. The sample contains length-prefixed NAL units. |
| controlMessage.action | keyframe and camera.keyframe request references. pip.on and pip.off switch the cable presentation policy. bc7.runs.v1 advertises sparse block-run support. |
| tileUpdate | Width and height in pixels divisible by four. Frame is an increasing sequence. Reset replaces the full surface. Band index is a 16-bit big-endian number, each band covers up to 16 pixel rows. The payload starts with raw 0 or LZFSE 1 for bands, or negotiated raw 2 or LZFSE 3 for sparse runs. A 32-bit big-endian decoded length follows. |
| pointerEvents | Move 0, press 1, release 2, pixel scroll 3, line scroll 4. Left 0, right 1, middle 2. X/Y are normalized to the transmitted canvas, origin top left. Scroll deltas use the units selected by the action. |
| penEvents | Move/hover 0, press 1, release 2. Pressure ranges from zero to one. Altitude and azimuth are in radians. |
| keyboardMouseInput | Hardware key codes 0–127 use macOS virtual key numbering. Device-independent modifiers use CGEventFlags bits. Code 65535 with layout prefix text: carries committed Unicode text. |
| powerRequest | True asks a participating host to wake its screen. False asks it to put its screens to sleep. Both Macs opt in. |
| soundWireImage and microphoneAudio | 48,000 samples/s, stereo, 480 frames. PCM uses interleaved little-endian binary32. Each payload is 3,840 bytes. |
| cameraMessage.format | 1 carries an inner H.264 compressedPicture envelope for 1280×720. |
| filesHandshake | version is 1. challenge is the UTF-8 DNS-SD service label with prefix DS- and a length under 64 bytes. proof is a single writable flag byte (0 or 1) followed by the 32-byte session PSK. This ticket is delivered on the authenticated control channel. |
| filesRequest.operation | List 0, metadata 1, read 2, create 3, write 4, mkdir 5, rename 6, remove 7, replace 8. Offsets and lengths use bytes. Chunk limit is 1 MiB. Paths are relative to the selected folder. |
| filesReply.status | 0 success, 1 error. Caller matches the request ID. |
| clipboardData.type | public.utf8-plain-text, up to 65,536 bytes. |

The authenticated control link carries these native 5K actions. Capabilities take effect before the viewer sends its session request.

| Actions | Meaning |
| --- | --- |
| `retina.support.v2`, `retina.rgb10.v2.request`, `retina.rgb10.v2.port.…` | Host support, viewer request, then the host's per-session video ticket. |
| `retina.bgra8.v1`, `retina.direct-thunderbolt-plain.v2`, `retina.pipe-window.v1` | Permit 8-bit colour, optional direct-cable clear video, and windowed acknowledgements respectively. |
| `retina.motion-copy.v1`, `retina.motion-v2.v1`, `retina.strip-cache.v1`, `retina.gpu-lz4.v1` | Viewer support for motion copies, extended motion records, cached strips and GPU LZ4 chunks. |
| `retina.photo-filter.v3`, `retina.photo-rank.v1`, `retina.chroma.v1`, `retina.chroma420-prediction.v1`, `retina.chroma-tiles.v1` | Viewer support for photo records, ranked colours, chroma subsampling, 4:2:0 prediction and masked tiles. |
| `retina.stats.v1`, `retina.stats.v1 …`, `retina.hud.0/1/2`, `retina.vsync.0/1` | Statistics capability, JSON interval report, overlay mode and current session presentation policy. |
| `retina.brightness.state.…`, `cursor.datagram.v1`, `retina.mouse.allowed` | Backlight status, independent pointer updates and host permission to send desktop input. |

To construct a pairing commitment, concatenate the UTF-8 bytes of `DualScreen/1/pair` and the local hello, then hash with SHA-256. Each hello contains a single role byte, the 32-byte Ed25519 identity public key, the 32-byte X25519 ephemeral public key and the 32-byte random hello nonce, in that order. The transcript hash is SHA-256 over the same domain bytes, Computer hello and Display hello, in that order. Each endpoint signs that hash using its own Ed25519 identity private key.

Each TLS file RPC record begins with a four-byte big-endian unsigned length. The body is one complete v1 envelope, from 1 byte through 4 MiB inclusive. Unknown versions close the conversation. The client also closes on an unexpected reply kind, request ID or status. A matched reply with status 1 is an operation denial.

Tile data uses mode-6 BC7 blocks of 16 bytes per 4×4 pixels in row-major order. The five-byte raw/LZFSE header is followed by one payload whose compressed length is the enclosing blob length minus five. The decoded body concatenates bands until the declared uncompressed length is reached. Each record has a two-byte index and exactly `(width / 4) × 16 × (bandHeight / 4)` bytes. Band height is the lesser of 16 and the remaining image height. Indices are strictly increasing. A reset contains all `ceil(height / 16)` bands starting at zero. A delta contains only changed bands.

An upgraded display can advertise the bc7.runs.v1 control action before its decoder offer. That additional capability permits non-reset updates with header 2 (raw) or 3 (LZFSE). Each decoded run consists of a big-endian 32-bit row-major block offset, a big-endian 16-bit positive block count, and that many BC7 blocks. Runs are sorted, do not overlap, and fit within a single row of blocks. Width is at most 4096 pixels and height is at most 2160. Resizing requires a full reset. Receivers consume the entire decoded body, which must be no larger than the full band representation including all band indices. Sparse encoders use band framing if runs would exceed this bound. Both forms use absolute replacement blocks. Full resets and peers without this capability retain the original band framing.

V1 reserves IDs 2, 7, 9, 11, 13–16, 23, 25–28, 32–33, 35–38 and 40–47 for future application behavior. In particular, the reserved computerGreeting.capabilities field is sent as zero by any producer and ignored by consumers. The current apps use decoderOffer and the optional bc7.runs.v1 action for compatible video. The native 5K handshake uses retina.support.v2, capability actions and retina.rgb10.v2.request. The returned port ticket defaults to TLS. Only retina.direct-thunderbolt-plain.v2 permits the optional clear-video suffix on a verified direct cable. The retina.stats.v1 report optionally includes the active chroma policy and number of subsampled strips. ID 34 is a data payload used by the transport benchmark. Production file contents travel within filesReply and filesRequest on the file channel. In particular, encoding a lock-state or path-candidate message grants no authority and selects no network route. Future incompatible assignments require another envelope version. The fixtures freeze the named fields, bytes and ordering of all 51 catalog entries.
