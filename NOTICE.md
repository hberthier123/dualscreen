# Third-party notices / Avisos de terceiros

These components are **not** covered by the repository's [LICENSE](LICENSE). Each
keeps its own license, and its license file stays next to it.
Estes componentes **não** são cobertos pela [LICENSE](LICENSE) do repositório.
Cada um mantém a própria licença, e o arquivo de licença fica ao lado dele.

| Component / Componente | Where / Onde | License / Licença | Copyright |
|---|---|---|---|
| KCP (reliable UDP / UDP confiável) | `Sources/CKCP` | MIT — [license](Sources/CKCP/LICENSE) | © 2017 Lin Wei (skywind3000) |
| Bitshuffle (used by the photo codec / usado pelo codec de foto) | `Sources/CRetinaPhoto/bitshuffle_*`, `iochain.*` | MIT — [license](Sources/CRetinaPhoto/LICENSE) | © 2014 Kiyoshi Masui |
| Virtual microphone driver, derived from BlackHole / driver de microfone virtual, derivado do BlackHole | `Apps/Extensions/DualScreenSound` | **GPL-3.0** — [license](Apps/Extensions/DualScreenSound/LICENSE) | © 2019–2026 Existential Audio Inc. |
| Sparkle (update framework / framework de atualização) | not vendored; resolved by Swift Package Manager when the Xcode project is built / não incluído; resolvido pelo Swift Package Manager ao compilar o projeto Xcode | Sparkle's own license / licença própria do Sparkle | © Sparkle Project |
| `ws` (WebSocket library for the optional relay / biblioteca WebSocket do relay opcional) | not vendored; installed by `npm ci` in `Relay/` / não incluído; instalado por `npm ci` em `Relay/` | MIT | © Einar Otto Stangvik and contributors |

## The GPL-3.0 folder / A pasta GPL-3.0

`Apps/Extensions/DualScreenSound` is a separate program, a Core Audio plug-in
loaded by macOS. It is built by `Tools/build-sound.sh` into its own installer and
shares no code with the rest of the repository. Anything you distribute that
contains it must follow GPL-3.0 for that component. The BlackHole name, logo and
branding are not licensed to this project and are not used: the driver is built
as `DualScreenSound` with the device name "DualScreen Microphone".

`Apps/Extensions/DualScreenSound` é um programa separado, um plug-in do Core
Audio carregado pelo macOS. É compilado por `Tools/build-sound.sh` em um
instalador próprio e não compartilha código com o resto do repositório. O que
você distribuir contendo-o deve seguir a GPL-3.0 para esse componente. O nome, o
logotipo e a marca BlackHole não são licenciados para este projeto e não são
usados: o driver é compilado como `DualScreenSound`, com o nome de dispositivo
"DualScreen Microphone".

## Test media / Mídia de teste

No video or image from third parties is stored in this repository. The test
fixture generates its own moving picture.
Nenhum vídeo ou imagem de terceiros está neste repositório. O teste gera a
própria imagem em movimento.
