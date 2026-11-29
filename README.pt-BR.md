# DualScreen

[English](README.md) · **Português (Brasil)**

O DualScreen transforma um segundo Mac, iPad ou iPhone em tela para um Mac. O recurso principal é um **caminho 5K nativo sem perdas** (5120 × 2880, Display P3 de 10 bits, byte a byte idêntico) para um iMac Retina 5K de 27 polegadas ligado a um MacBook por Thunderbolt Bridge. Também funciona por Wi-Fi com H.264/HEVC. Sem conta, sem assinatura e sem servidor no caminho normal. O host cria uma área de trabalho estendida por padrão; o espelhamento é uma opção.

> **Licença: código-fonte disponível, não é código aberto.** MIT + Commons Clause. Você pode usar, copiar, modificar e redistribuir, inclusive dentro de uma empresa, mas não pode vender o software nem um produto ou serviço cujo valor venha dele (inclusive hospedagem, consultoria e suporte cobrados). Veja [LICENSE](LICENSE) (texto oficial em inglês) e o [resumo em português](LICENSE.pt-BR.md). Componentes de terceiros mantêm as próprias licenças: [NOTICE.md](NOTICE.md).

## Versão atual

Instale o **DualScreen 5K Host 0.7.33 (build 69)** no Mac que compartilha a tela e o **Legacy Display 0.11.20 (build 59)** no iMac. Os dois ZIPs contêm apps universais para Macs com Intel ou Apple silicon. [Baixar os dois apps](https://github.com/hberthier123/dualscreen/releases/tag/host-0.7.33-viewer-0.11.20)

Com o iMac conectado, abra **Perfil de cor do iMac** no menu do host ou em **Ajustes → Tela remota**. Escolha um dos perfis ICC instalados no iMac ou selecione **Padrão da tela** para voltar ao perfil de fábrica do painel. O mesmo controle está na janela do Legacy Display.

No iMac 5K de 2017, o teste pelo menu do host alternou do sRGB para o perfil de fábrica e voltou ao sRGB. O ColorSync confirmou a restauração do perfil ICC original. O vídeo usou TLS sobre Thunderbolt Bridge. A suíte da versão teve 113 testes aprovados e três testes opcionais pulados.

## Situação

Desenvolvido e medido em **um único par de máquinas**: um MacBook Pro de 16 polegadas (M4 Pro, macOS 15) como host e um iMac 5K de 27 polegadas de 2017 (i5-7500, Radeon Pro 570, macOS 13) como visualizador, ligados por um cabo Thunderbolt. Nada além disso foi testado. O app iOS, as extensões do Finder e da câmera, as sessões remotas pelo relay e as atualizações de software estão no código, mas não foram exercitados no trabalho descrito abaixo.

### Medido: host 5K 0.7.10 + Legacy Display 0.11.6

Medido no par acima (MacBook Pro M4 Pro → iMac 5K 2017 via Thunderbolt Bridge, TCP simples, `RGB8`, `smart420LowBandwidth`, `present.vsync` desligado). Em uso real de área de trabalho (`Host.log` + `LegacyDisplay.log`), o atraso total fica em **6,3–6,6 ms p50** (2,5–2,6 ms no host + 3,9 ms no display, 0,2 ms na GPU do iMac, 2,4–3,5 ms ao acordar do ocioso).

Benchmarks com ritmo real no host (M4 Pro, `RETINA_GPU_MODE=adaptive`):

| Carga | Codificação host p50 / p95 | CPU do host (1 núcleo) | Caminho |
|---|---|---|---|
| Parado 60 Hz | 1,32 / 1,75 ms | 15,3% | Híbrido (CPU) |
| Digitação 60 Hz | 1,72 / 2,55 ms | 19,8% | Híbrido (CPU) |
| Digitação 2 Hz (acordando) | 1,71–4,48 ms | 1,5% | Híbrido (CPU) |
| Área de trabalho (9 faixas, 20 Hz) | 4,99 / 6,42 ms | 1,9% | Híbrido (GPU) |
| Rolagem em tela cheia 60 Hz | 4,87 / 7,63 ms | 11,2% | Híbrido (GPU) |
| Vídeo 1080p em janela 60 Hz | 4,21 / 8,87 ms | 4,7% | Híbrido (GPU, Tag 9 por tiles) |
| Vídeo 5K em tela cheia 60 Hz | 6,46 / 10,22 ms | 4,3% | Híbrido (GPU, Tag 9 4:2:0) |

Decodificação na GPU + apresentação por blit apenas de faixas alteradas no iMac 2017 (Radeon Pro 570, 2 superfícies `IOSurface` recicladas, leitura de volta bit a bit):

| Carga | Decodificação + Apresentação p50 / p95 | GPU Present p50 |
|---|---|---|
| Digitação 10 Hz (clocks ociosos) | 1,00 / 1,23 ms | 0,23 ms |
| Digitação 60 Hz | 0,22 / 1,74 ms | 0,06 ms |
| Área de trabalho 9 faixas 15 Hz (ocioso) | 2,96 / 5,05 ms | 0,75 ms |
| Área de trabalho 9 faixas 60 Hz | 1,95 / 2,38 ms | 0,55 ms |
| Rolagem em tela cheia 60 Hz | 4,74 ms | 2,49 ms |
| Vídeo 5K em tela cheia 60 Hz | 6,51 / 6,80 ms | 2,49 ms |

- **Exatidão bit a bit e nitidez de texto são verificadas, não supostas.** Todos os 57 testes de release (`swift test -c release`, 3 benchmarks opcionais ignorados, 0 falhas) validam paridade bit a bit entre `RetinaDecoder`, `RetinaFastDecoder`, `RetinaGPUDecoder` e `RetinaGPUPresenter`, preservação 4:4:4 sem perdas de texto/UI nos modos Smart (`smart422`, `smart420`, `smart420LowBandwidth`) e zero deriva entre trocas ao vivo de CPU↔GPU e modo de qualidade.
- **Nessas medições**, a vazão do cabo chegou a cerca de 14 Gbit/s com TCP simples e 9,6 Gbit/s com TLS.
- **Não medido:** outros Macs, sessões por Wi-Fi, iPad/iPhone, latência de ponta a ponta entre a tecla e o vidro.

Como o caminho 5K funciona e todas as opções que o alteram: [docs/5k-pipeline.pt-BR.md](docs/5k-pipeline.pt-BR.md).

## Componentes

| Parte | Onde | O que é |
|---|---|---|
| DualScreen | `Apps/DualScreen` | App para macOS 14+: compartilha uma área de trabalho ou recebe uma; controles na barra de menus, ferramentas de janela, gravador. |
| DualScreen 5K Host | `Tools/stage-5k-host.sh` | O mesmo app empacotado só na barra de menus, com entrada própria de permissão do macOS, para o uso em 5K. |
| Legacy Display | `Apps/LegacyDisplay`, `Tools/package-legacy.py` | Visualizador AppKit para Macs antigos: 5K nativo sem perdas RGB10/P3, H.264/HEVC, cursor independente, áudio do sistema. Alvo mínimo 10.15.7 (Intel) e 11.0 (Apple silicon). |
| Display iOS | `Tools/package-ios.py` | Tela para iPhone/iPad com toque, Pencil, teclado, câmera e microfone opcionais. Precisa de assinatura e perfil de provisionamento da Apple para instalar. |
| Extensões | `Apps/Extensions` | File Provider (Finder), câmera virtual, driver de microfone virtual ([GPL-3.0](Apps/Extensions/DualScreenSound)). |
| Relay | `Relay` | Relay WebSocket opcional em Node.js para sessões remotas. |

Os apps para Mac disponíveis para download têm assinatura ad hoc. A extensão de câmera e a integração com o Finder exigem uma compilação assinada por um time com os entitlements certos; o navegador de arquivos embutido funciona sem elas. O instalador opcional do microfone virtual reinicia o Core Audio quando instalado.

## Iniciar uma sessão local

1. No Mac que compartilha, escolha **Computer** e **Start sharing**. Ative **Mirror the main display** antes se quiser enviar a área de trabalho atual. O host precisa da permissão de Gravação de Tela.
2. No dispositivo receptor, escolha **Display** e **Find a computer**. No Legacy Display, selecione o host e clique em **Connect**. **Connect by address** aceita o endereço do host e a porta UDP mostrados no Mac que compartilha. Uma conexão por cabo precisa de uma interface IP, como o Thunderbolt Bridge.
3. Compare os oito dígitos nos dois dispositivos e clique em **Codes match** em cada um. Pares lembrados usam identidades guardadas no Keychain local.
4. **Stop session** libera a captura e a tela virtual. **Forget all devices** apaga a confiança e os diagnósticos guardados. Controle de teclado e mouse, área de transferência, pastas graváveis, câmera, microfone e sincronização da energia da tela são opcionais.

Para acesso a arquivos pelo Finder ou pelo app, escolha a pasta no dispositivo que serve os arquivos e use **Shared files** no outro lado para navegar e baixar. O Finder também cria, substitui, renomeia e remove itens quando o dono da pasta permite gravação. A transferência da área de transferência é explícita. Câmera e microfone vão do Display para o Computer; o áudio do sistema vai do Computer para o Display.

**Capture & windows** tem organização de janelas, salvar e restaurar espaços de trabalho, capturas de tela, anotação, OCR, gravação em MP4 e GIF, e uma janela flutuante picture-in-picture para a tela remota. **Connection statistics** mede quadros apresentados no display e o tempo de ida e volta com um único relógio local.

## O iMac 5K de 27 polegadas como tela

1. Ligue os Macs por um cabo Thunderbolt e ative o Thunderbolt Bridge nos dois. O Legacy Display pode encontrar o host pelo Bonjour.
2. Abra o **DualScreen 5K Host** no Mac que compartilha e ative-o em **Gravação de Tela e Áudio do Sistema**; ele tem entrada de permissão e preferências próprias.
3. Abra o Legacy Display no iMac, selecione **Receber 5K nativo** e conecte. No visualizador moderno para Mac a opção fica em Ajustes. O perfil cria uma área de trabalho estendida de 2560 × 1440 com imagem de 5120 × 2880 a 60 Hz. O modo padrão, **Texto Nítido · Vídeo 4:2:2**, pode reduzir a resolução de cor no vídeo. Para preservar toda a resolução de cor em cada faixa, escolha **Sem perdas 4:4:4** no menu do host. O modo de vídeo compatível continua disponível para hosts antigos.
4. O visualizador ocupa a tela. Pressione **I** para ver o tamanho do fluxo, o tamanho do drawable, o modo de cor de 10 bits, a rota, os quadros recebidos e apresentados por segundo e a vazão; uma sessão 1:1 mostra **5120 × 2880 → 5120 × 2880**. Se o Bonjour escolher outra interface, informe o endereço do Thunderbolt Bridge do host e a porta UDP que o host mostra. Uma imagem parada não envia quadros de vídeo.
5. O iMac desenha o ponteiro localmente. Para usar o teclado e o mouse dele no host, ative **Allow paired device to control this desktop** nos Ajustes do host e **Acessibilidade** para o host em **Privacidade e Segurança** do macOS, reconecte o visualizador, pressione **C** e clique numa janela do host para dar o foco do teclado a ela. Vale o layout de teclado do host. **Control–Option–Esc** libera o controle; voltar o foco para outro app do iMac também solta as teclas seguradas. **Esc** desconecta.

## Compilar

Requisitos: macOS com Xcode (compilado aqui com Xcode 26.3, Swift 6.2), Python 3 e Node.js para o relay. O pacote tem como alvo macOS 14 e iOS 17. A compilação do Mac resolve o pacote Sparkle fixado.

```sh
swift build -c release                        # bibliotecas e verificações de linha de comando
Tools/package-mac.sh                          # app para Mac, assinatura ad hoc se SIGN_IDENTITY não estiver definido
python3 Tools/package-legacy.py               # Legacy Display para Macs antigos
Tools/stage-5k-host.sh /tmp/dualscreen-stage   # host arm64 com a versão de Apps/Release.xcconfig, em uma nova pasta
python3 Tools/package-ios.py                  # arquivo iOS, sem assinatura
(cd Relay && npm ci && npm test)              # testes do relay
DUALSCREEN_NATIVE_CAPTURE=1 DUALSCREEN_RETINA_BENCH=1 DUALSCREEN_CABLE_BENCH=1 DUALSCREEN_GIGABYTE=1 swift test -c release
python3 Tools/check-link.py
python3 Tools/check-relay.py
python3 Tools/check-video.py --with-files
```

`Tools/stage-5k-host.sh` exige uma pasta de destino que ainda não exista. O teste gera a própria imagem em movimento em 1080p.

Numa cópia limpa deste repositório (23 nov 2026, Xcode 26.3): `swift build -c release`, `Tools/stage-5k-host.sh`, `Tools/package-legacy.py` e `npm ci && npm test` do relay terminaram sem erros; `swift test -c release` rodou os testes de Wire, Transport, Files e Media com 0 falhas (3 testes opcionais ignorados, um deles o benchmark 5K nativo com ritmo). As verificações com chaves (captura nativa, benchmarks de cabo e de gigabyte), `Tools/package-mac.sh`, `Tools/package-ios.py` e os três scripts `Tools/check-*.py` não foram executados na cópia limpa.

Uma versão com Developer ID exige `SIGN_IDENTITY`, `INSTALLER_IDENTITY`, `DEVELOPER_TEAM`, `NOTARY_PROFILE`, um `RELEASE_BUILD` numérico crescente, `UPDATE_FEED_URL` e `UPDATE_PUBLIC_KEY`, além dos nomes de perfil dos recursos habilitados em `DS_HOST_PROFILE_NAME`, `DS_FILES_PROFILE_NAME` e `DS_CAMERA_PROFILE_NAME`. A chave privada Ed25519 do Sparkle fica no Keychain (`SPARKLE_KEY_ACCOUNT` escolhe a conta). `UPDATE_CHANNEL` aceita stable ou beta, `UPDATE_HISTORY_DIR` pode fornecer arquivos de versões anteriores e `FIRST_RELEASE=1` serve só para criar um feed novo. Veja `Tools/package-mac.sh`. Os identificadores de bundle são `net.dualscreen.*`: troque-os por identificadores seus antes de distribuir uma compilação. A tela virtual do macOS usa uma interface do CoreGraphics encontrada em tempo de execução, então cada nova versão do macOS precisa de teste.

## Sessões remotas

O acesso remoto está no código e não foi testado para esta versão. Um mapeamento de porta pública, quando solicitado, usa o serviço DNS-SD de mapeamento NAT do gateway local. Para uma sessão por relay, execute `node Relay/server.mjs` a partir de um checkout com as dependências do relay instaladas; ele escuta só no loopback por padrão, e um listener público exige `RELAY_HOST`, `RELAY_PORT`, `RELAY_CERT` e `RELAY_KEY` (caminhos do certificado TLS e da chave, mantidos fora do projeto). No Computer, use **Remote access** para criar uma sala na URL WSS base do relay e compartilhe o convite com o display; as duas pontas ainda verificam o código de pareamento. A descoberta do serviço de arquivos precisa de rede local. A migração automática entre sessão direta e relay não está feita.

## Segurança

- **Pareamento:** os dois dispositivos mostram um código de oito dígitos para comparar. As identidades ficam no Keychain. O tráfego de controle usa KCP cifrado sobre UDP.
- **O vídeo 5K usa TLS por padrão**, inclusive no Thunderbolt. Para transmitir os pixels sem criptografia, selecione **Criptografia do vídeo → Permitir sem TLS no Thunderbolt direto** nos dois Macs antes de conectar. A opção exige uma rota Thunderbolt direta verificada com endereços locais ao enlace (link-local). As demais rotas usam TLS. O menu do host mostra o transporte ativo.
- **O controle a partir do visualizador vem desligado** e exige o ajuste do host e a Acessibilidade do macOS.
- **As compilações têm assinatura ad hoc.** O macOS pede confirmação. Uma compilação reassinada ganha nova identidade no Keychain e nas permissões de privacidade, a menos que mantenha o requisito designado que `Tools/stage-5k-host.sh` define.
- Nenhuma auditoria de segurança foi feita.

## Estrutura do repositório

```
Apps/      app macOS, Legacy Display, extensões, entitlements, arte
Sources/   Wire, Transport (KCP), Media (codecs, caminho 5K, decodificação na GPU), DesktopCapture,
           SharedFiles, VirtualDisplay, RetinaLoop (teste em loopback)
Tests/     testes de Wire, Transport, Media e Files, fixtures de bytes congeladas
Tools/     empacotamento, gerador do protocolo, verificações
Relay/     relay WebSocket opcional
docs/      o caminho 5K, em inglês e em português
```

O formato do protocolo está em [Tools/wire-v1.txt](Tools/wire-v1.txt) e [Tools/wire-values.md](Tools/wire-values.md), com fixtures de bytes congeladas em [Tests/WireTests/Fixtures/v1.hex](Tests/WireTests/Fixtures/v1.hex).

## Créditos

Partes do projeto e do código foram esboçadas com Gemini e Claude e depois revisadas, medidas e adaptadas; os comentários no código dizem isso onde se aplica. Os componentes de terceiros estão em [NOTICE.md](NOTICE.md).
