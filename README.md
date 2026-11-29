# DualScreen

**English** · [Português (Brasil)](README.pt-BR.md)

DualScreen turns a second Mac, iPad or iPhone into a display for a Mac. Its main feature is a **lossless native-5K path** (5120 × 2880, 10-bit Display P3, byte-exact) for a 27-inch Retina 5K iMac connected to a MacBook over Thunderbolt Bridge. It also works over Wi-Fi with H.264/HEVC. No account, no subscription, no server in the normal path. The host creates an extended desktop by default; mirroring is a setting.

> **License: source available, not open source.** MIT + Commons Clause. You can use, copy, modify and redistribute it, including inside a company, but you cannot sell it or sell a product or service whose value comes from it (hosting, consulting and support for a fee included). See [LICENSE](LICENSE) ([pt-BR summary](LICENSE.pt-BR.md)). Third-party components keep their own licenses: [NOTICE.md](NOTICE.md).

## Current release

Install **DualScreen 5K Host 0.7.33 (build 69)** on the sharing Mac and **Legacy Display 0.11.20 (build 59)** on the iMac. Both ZIPs contain universal Mac apps for Intel and Apple silicon. [Download both apps](https://github.com/hberthier123/dualscreen/releases/tag/host-0.7.33-viewer-0.11.20)

With the iMac connected, open **iMac color profile** in the host’s menu bar or **Settings → Remote display**. Choose one of the ICC profiles installed on the iMac, or select **Display default** to restore the panel’s factory profile. The same control is available in the Legacy Display window.

On a 2017 5K iMac, switching to the factory profile and back to sRGB from the host produced the original ICC profile again, as verified by ColorSync. The video connection used TLS over Thunderbolt Bridge. The release test suite passed 113 tests and skipped three optional tests.

## Status

Developed and measured on **one pair of machines**: a MacBook Pro 16-inch (M4 Pro, macOS 15) as host and a 27-inch 5K iMac from 2017 (i5-7500, Radeon Pro 570, macOS 13) as viewer, joined by a Thunderbolt cable. Nothing else has been tested. The iOS app, the Finder and camera extensions, remote sessions through the relay and software updates are in the source but were not exercised in the work described below.

### Measured: 5K host 0.7.10 + Legacy Display 0.11.6

Measured on the pair above (M4 Pro host → 2017 5K iMac over Thunderbolt Bridge, plain TCP, `RGB8`, `smart420LowBandwidth`, `present.vsync` off). Live desktop interaction (`Host.log` + `LegacyDisplay.log`) runs at **6.3–6.6 ms total delay p50** (2.5–2.6 ms host + 3.9 ms display, 0.2 ms iMac GPU, 2.4–3.5 ms host cold wake).

Paced host encoder benchmarks (unclamped, M4 Pro, `RETINA_GPU_MODE=adaptive`):

| Workload | Host encode p50 / p95 | Host CPU (1 core) | Path |
|---|---|---|---|
| Unchanged 60 Hz | 1.32 / 1.75 ms | 15.3% | Hybrid (CPU) |
| Typing 60 Hz | 1.72 / 2.55 ms | 19.8% | Hybrid (CPU) |
| Typing 2 Hz (cold wake) | 1.71–4.48 ms | 1.5% | Hybrid (CPU) |
| Desktop 9 strips 20 Hz | 4.99 / 6.42 ms | 1.9% | Hybrid (GPU) |
| Full-screen scroll 60 Hz | 4.87 / 7.63 ms | 11.2% | Hybrid (GPU) |
| Windowed 1080p video 60 Hz | 4.21 / 8.87 ms | 4.7% | Hybrid (GPU, Tile-Masked Tag 9) |
| Full-screen 5K video 60 Hz | 6.46 / 10.22 ms | 4.3% | Hybrid (GPU, Tag 9 4:2:0) |

Viewer GPU decode + dirty-strip blit presentation on the 2017 iMac (Radeon Pro 570, 2 recycled `IOSurface` targets, bit-exact readback verified):

| Workload | Decode + Present p50 / p95 | Present GPU p50 |
|---|---|---|
| Typing 10 Hz (idle GPU clocks) | 1.00 / 1.23 ms | 0.23 ms |
| Typing 60 Hz | 0.22 / 1.74 ms | 0.06 ms |
| Desktop 9 strips 15 Hz (idle clocks) | 2.96 / 5.05 ms | 0.75 ms |
| Desktop 9 strips 60 Hz | 1.95 / 2.38 ms | 0.55 ms |
| Full-screen scroll 60 Hz | 4.74 ms | 2.49 ms |
| Full-screen 5K video 60 Hz | 6.51 / 6.80 ms | 2.49 ms |

- **Bit-exactness and text sharpness are checked, not assumed.** All 57 release unit tests (`swift test -c release`, 3 optional benchmarks skipped, 0 failures) verify bit-exact agreement across `RetinaDecoder`, `RetinaFastDecoder`, `RetinaGPUDecoder`, and `RetinaGPUPresenter`, including zero-error 4:4:4 text/UI preservation in Smart modes (`smart422`, `smart420`, `smart420LowBandwidth`) and zero drift across live CPU↔GPU and quality-mode transitions.
- **Cable throughput in these measurements** reached about 14 Gbit/s with plain TCP and about 9.6 Gbit/s with TLS.
- **Not measured:** other Macs, Wi-Fi sessions, iPad/iPhone, end-to-end latency from keypress to glass.

How the 5K path works and every setting that changes it: [docs/5k-pipeline.md](docs/5k-pipeline.md).

## Components

| Part | Where | What it is |
|---|---|---|
| DualScreen | `Apps/DualScreen` | macOS 14+ app: share a desktop or receive one; menu-bar controls, window tools, recorder. |
| DualScreen 5K Host | `Tools/stage-5k-host.sh` | The same app packaged menu-bar-only, with its own macOS permission entry, for the 5K setup. |
| Legacy Display | `Apps/LegacyDisplay`, `Tools/package-legacy.py` | AppKit viewer for older Macs: native 5K lossless RGB10/P3, H.264/HEVC, independent cursor, system audio. Deployment target 10.15.7 (Intel) and 11.0 (Apple silicon). |
| iOS display | `Tools/package-ios.py` | iPhone/iPad display with touch, Pencil, keyboard, optional camera and microphone. Needs Apple signing and provisioning to install. |
| Extensions | `Apps/Extensions` | File Provider (Finder), virtual camera, virtual microphone driver ([GPL-3.0](Apps/Extensions/DualScreenSound)). |
| Relay | `Relay` | Optional Node.js WebSocket relay for remote sessions. |

The downloadable Mac apps have ad hoc signatures. The camera system extension and Finder integration need a team-signed build with the right entitlements; the built-in file browser works without them. The optional virtual microphone installer restarts Core Audio when installed.

## Start a local session

1. On the sharing Mac, select **Computer** and **Start sharing**. Enable **Mirror the main display** first if you want to send the existing desktop. The host needs Screen Recording permission.
2. On the receiving device, select **Display** and **Find a computer**. In Legacy Display, pick the host and click **Connect**. **Connect by address** takes the host address and the UDP port shown on the sharing Mac. A cable connection needs an IP interface, such as Thunderbolt Bridge.
3. Compare the eight digits on both devices and click **Codes match** on each. Remembered peers use identities stored in the local Keychain.
4. **Stop session** releases capture and the virtual display. **Forget all devices** clears trust and stored diagnostics. Keyboard/mouse control, clipboard, writable folders, camera, microphone and synchronized screen power are opt-in.

For Finder or in-app file access, choose the folder on the device serving the files, then use **Shared files** on its peer to browse and download. Finder can also create, replace, rename and remove items when the folder owner enables writing. Clipboard transfer is explicit. Camera and microphone travel from Display to Computer; system audio travels from Computer to Display.

**Capture & windows** has tiling, workspace save/restore, screenshots, annotation, OCR, MP4 and GIF recording, and a floating picture-in-picture window for the remote display. **Connection statistics** measures presented frames on the display and round-trip time with one local clock.

## The 27-inch 5K iMac as a display

1. Connect the Macs with a Thunderbolt cable and enable Thunderbolt Bridge on both. Legacy Display can discover the host through Bonjour.
2. Open **DualScreen 5K Host** on the sharing Mac and enable it in **Screen & System Audio Recording**; it has its own permission entry and preferences.
3. Open Legacy Display on the iMac, select **Receive native 5K** and connect. In the modern Mac viewer the option is in Settings. The profile creates an extended 2560 × 1440 desktop with a 5120 × 2880 backing image at 60 Hz. The default **Sharp Text · 4:2:2 Video** mode can subsample color in video. For full chroma on every strip, select **Lossless 4:4:4** in the host menu. The compatible video mode stays available for earlier hosts.
4. The viewer fills its screen. Press **I** for stream size, drawable size, 10-bit colour mode, route, received and presented frame rates and throughput; a 1:1 session reads **5120 × 2880 → 5120 × 2880**. If Bonjour picks another interface, enter the host's Thunderbolt Bridge address and the UDP port the host shows. An idle picture sends no video frames.
5. The iMac draws the pointer locally. To use its keyboard and mouse on the host, enable **Allow paired device to control this desktop** in the host's Settings and **Accessibility** for the host under macOS **Privacy & Security**, reconnect the viewer, press **C** and click a host window to give it keyboard focus. The host's keyboard layout applies. **Control–Option–Esc** releases control; changing focus back to another iMac app also releases held input. **Esc** disconnects.

## Build

Requirements: macOS with Xcode (built here with Xcode 26.3, Swift 6.2), Python 3, and Node.js for the relay. The package targets macOS 14 and iOS 17. The Mac build resolves the pinned Sparkle package.

```sh
swift build -c release                        # libraries and command-line checks
Tools/package-mac.sh                          # Mac app, ad hoc signed unless SIGN_IDENTITY is set
python3 Tools/package-legacy.py               # Legacy Display for older Macs
Tools/stage-5k-host.sh /tmp/dualscreen-stage   # arm64 host from Apps/Release.xcconfig, into a new directory
python3 Tools/package-ios.py                  # iOS archive, unsigned
(cd Relay && npm ci && npm test)              # relay tests
DUALSCREEN_NATIVE_CAPTURE=1 DUALSCREEN_RETINA_BENCH=1 DUALSCREEN_CABLE_BENCH=1 DUALSCREEN_GIGABYTE=1 swift test -c release
python3 Tools/check-link.py
python3 Tools/check-relay.py
python3 Tools/check-video.py --with-files
```

`Tools/stage-5k-host.sh` requires a destination directory that does not yet exist. The test fixture generates its own moving 1080p picture.

On a clean copy of this repository (23 Nov 2026, Xcode 26.3): `swift build -c release`, `Tools/stage-5k-host.sh`, `Tools/package-legacy.py` and the relay's `npm ci && npm test` all completed without errors; `swift test -c release` ran the Wire, Transport, Files and Media tests with 0 failures (3 optional tests skipped, one of them the paced native-5K benchmark). The switched checks (native capture, cable and gigabyte benches), `Tools/package-mac.sh`, `Tools/package-ios.py` and the three `Tools/check-*.py` scripts were not run on the clean copy.

A Developer ID release needs `SIGN_IDENTITY`, `INSTALLER_IDENTITY`, `DEVELOPER_TEAM`, `NOTARY_PROFILE`, an increasing numeric `RELEASE_BUILD`, `UPDATE_FEED_URL` and `UPDATE_PUBLIC_KEY`, plus the profile names for the enabled capabilities in `DS_HOST_PROFILE_NAME`, `DS_FILES_PROFILE_NAME` and `DS_CAMERA_PROFILE_NAME`. The matching Sparkle Ed25519 private key stays in the Keychain (`SPARKLE_KEY_ACCOUNT` picks the account). `UPDATE_CHANNEL` accepts stable or beta, `UPDATE_HISTORY_DIR` can supply earlier release assets, and `FIRST_RELEASE=1` is for creating a new feed only. See `Tools/package-mac.sh`. The bundle identifiers are `net.dualscreen.*`: change them to ones you own before you distribute a build. The macOS virtual display uses a CoreGraphics interface found at runtime, so every new macOS version needs a test.

## Remote sessions

Remote access is in the source and was not tested for this release. A public port mapping, when you ask for one, uses the local gateway's DNS-SD NAT mapping service. For a relay session run `node Relay/server.mjs` from a checkout with the relay dependencies installed; it listens on loopback by default, and a public listener needs `RELAY_HOST`, `RELAY_PORT`, `RELAY_CERT` and `RELAY_KEY` (paths to the TLS certificate and key, kept outside the project). On Computer, use **Remote access** to create a room against the relay's base WSS URL and share the invitation with the display; both ends still verify the pairing code. File service discovery needs a local network. Automatic migration between a direct session and a relay is not done.

## Security

- **Pairing:** both devices show an eight-digit code to compare. Identities are kept in the Keychain. Control traffic uses encrypted KCP over UDP.
- **5K video uses TLS by default**, including on Thunderbolt. To send unencrypted pixels, select **Video encryption → Allow clear video on direct Thunderbolt** on both Macs before connecting. This option requires a verified direct Thunderbolt route with link-local addresses. Other routes use TLS. The host menu shows the active transport.
- **Control from the viewer is off by default** and needs both the host setting and macOS Accessibility.
- **Builds are ad hoc signed.** macOS will ask you to confirm them. A re-signed build gets a new Keychain and privacy-permission identity unless it keeps the designated requirement that `Tools/stage-5k-host.sh` sets.
- No security audit has been done.

## Repository layout

```
Apps/      macOS app, Legacy Display, extensions, entitlements, artwork
Sources/   Wire, Transport (KCP), Media (codecs, 5K pipeline, GPU decode), DesktopCapture,
           SharedFiles, VirtualDisplay, RetinaLoop (loopback bench)
Tests/     Wire, Transport, Media and Files tests, frozen wire fixtures
Tools/     packaging, wire generator, checks
Relay/     optional WebSocket relay
docs/      the 5K pipeline, in English and Portuguese
```

The wire format is in [Tools/wire-v1.txt](Tools/wire-v1.txt) and [Tools/wire-values.md](Tools/wire-values.md), with frozen byte fixtures in [Tests/WireTests/Fixtures/v1.hex](Tests/WireTests/Fixtures/v1.hex).

## Credits

Parts of the design and code were drafted with Gemini and Claude and then reviewed, measured and adapted; source comments say so where it applies. Third-party components are listed in [NOTICE.md](NOTICE.md).
