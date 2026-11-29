# O caminho 5K sem perdas

[English](5k-pipeline.md) · **Português (Brasil)**

Como um quadro de 5120 × 2880 em 10 bits vai de um MacBook para um iMac de 2017 sem perder nenhum bit. Tudo o que está abaixo trata do código deste repositório; os números medidos estão no [README](../README.pt-BR.md#situação) e foram obtidos em um único par de máquinas.

## O quadro

- 5120 × 2880 pixels, 4 bytes cada: RGB de 10 bits empacotado (`ARGB2101010`, Display P3) ou, numa sessão de 8 bits, `BGRA8`. Um quadro cru tem cerca de 59 MB; a 60 fps isso é muito mais do que o cabo carrega, então todo quadro é codificado.
- Um quadro tem 45 **faixas** de 64 linhas. Uma máscara de 64 bits tem um bit por faixa, e só as faixas que mudaram são enviadas. Onde um codec precisa, a faixa é cortada em 40 **tiles** de 128 pixels de largura.
- Na rede, um quadro é um cabeçalho de 20 bytes (o número mágico `DR20`, o número do quadro, a máscara de faixas), seguido, para cada faixa da máscara, de 4 bytes de tamanho e do registro dela. O visualizador responde a cada quadro com uma confirmação de 8 bytes. Quando o socket está ocupado, o host descarta capturas antigas e envia a mais nova.

## Host: da captura aos registros

1. **Captura.** ScreenCaptureKit, Display P3 de 10 ou 8 bits, fila de profundidade 3, `minimumFrameInterval` de três quartos do período de um quadro (com exatamente um período, o sistema descarta todo quadro que chega um pouco adiantado).
2. **Codificador híbrido adaptativo CPU/GPU (`retina.gpuEncodeMode`, padrão `adaptive`).**
   - **Caminho CPU com work interval (`os_workgroup`):** atualizações leves de área de trabalho, digitação, quadros sem mudança e quadros logo após pausa ociosa (`> 120 ms` desde o último uso da GPU) rodam na CPU com varredura limitada a 2 threads (`~1,1–2,5 ms`), evitando picos de 25–36 ms ao acordar a GPU.
   - **Caminho Metal em command buffer único (`RetinaGPUEncoder`):** vídeo, vídeo em janela, fotos e rolagem sustentada de alta CPU promovem automaticamente para o codificador Metal indireto na memória unificada do Apple Silicon (com diff vetorizado em textura `.rgba32Uint` `1280×2880` e empacotamento direto DR20 na GPU), mantendo a CPU do host abaixo de 20% até em vídeo 5K60. Uma verificação por amostragem contra `memcmp` protege o resultado da GPU.
3. **Um registro por faixa alterada**, escolhido por faixa:
   - **Cache de faixas** (`REUSE`/`STASH`, tags 5/6): reaproveita faixas que o visualizador já guarda em VRAM.
   - **Registro de movimento** (tag 4): copia tiles inalterados/rolados do quadro anterior e comprime com LZ4 apenas os tiles alterados.
   - **Registro de croma** (tag 9, `RetinaChroma`): YCoCg 4:2:2 ou 4:2:0 opcional (faixa inteira ou mascarado por tiles 128×64) para vídeo em tons contínuos nos modos Smart ou Chroma (`smart422`, `smart420`, `smart420LowBandwidth`, `chroma422`, `chroma420`). Nos modos Smart, o classificador por faixa e por tile mantém todo texto e UI nítidos em 4:4:4 bit a bit; trocar ao vivo para `lossless444` atualiza imediatamente todas as faixas.
   - **Registro de foto** (tag 8, `RetinaPhoto`): codec sem perdas de planos de bits para vídeo/fotos e modo 4:4:4 sem perdas.
   - **Faixa filtrada / em blocos** (tags 1–3, 7): filtro reversível + LZ4 (ou blocos decodificados na GPU), ou faixa crua.

## O codec de foto

Em imagens decodificadas de vídeo, a maior parte do detalhe está na luminância. Cada faixa é prevista a partir do pixel de cima, por campo de cor e sem empréstimo entre campos; as diferenças são codificadas em zigue-zague e transpostas em bits em blocos de 2048 pixels (bitshuffle), o que dá 32 planos de bits por bloco. Um plano é guardado como ausente, cru ou esparso; nada é procurado, então os dois sentidos rodam perto da velocidade de `memcpy`.

Layouts: o `2` divide cada diferença de 10 bits em um múltiplo de 4 e um resto, porque a tela virtual é de 8 bits e seus códigos de 10 bits ficam cerca de 4 unidades afastados. O `1` serve para quatro campos de 8 bits. Marcadores subtraem a diferença do verde de azul e vermelho, de modo que conteúdo cinza e dominado por luminância perde dois dos três campos. O **layout 3 (palavras de posto)** vale quando uma faixa usa no máximo 256 códigos por campo, o que ocorre em toda imagem desenhada por um caminho de 8 bits: cada código é trocado pelo seu índice entre os códigos que a faixa usa, com uma tabela pequena, e as palavras são codificadas como no layout 1. Faixas com mais códigos voltam ao layout 2. A implementação em C está em `Sources/CRetinaPhoto` (NEON no host, AVX2/BMI2 em Intel).

## Canal

Controle e pareamento usam KCP sobre UDP. O fluxo de pixels 5K usa TLS sobre TCP com uma chave pré-compartilhada da sessão pareada. Os dois Macs podem optar por TCP simples em uma rota Thunderbolt direta verificada com endereços locais ao enlace (link-local). O host oferece a conexão e o visualizador a autentica. [Criptografia do vídeo](../README.pt-BR.md#segurança)

## Visualizador: do socket ao vidro

1. **Leitura.** Com TLS, o `FrameReader`, sobre um `NWConnection`, entrega quadros inteiros e aponta as faixas direto para os bytes recebidos, copiando apenas as faixas que atravessam dois blocos. Com TCP simples, o `SocketReader` é uma thread com `recv` bloqueante num buffer reaproveitado do tamanho de um quadro, que analisa o conteúdo no lugar, de modo que cada faixa fica contígua e sem cópia no espaço do usuário.
2. **Decodificação.** Filas de trabalho executam a parte de CPU (LZ4, resíduos de movimento, desempacotamento dos planos Tag 8 foto e Tag 9 croma na memória de staging). Todos os estágios de GPU por lote (cópias VRAM carry/reuse/stash, reconstrução vetorizada `uint4`, foto Tag 8 e croma Tag 9 4:2:2/4:2:0/por tiles) rodam num único `MTLComputeCommandEncoder`.
3. **Apresentação.** Em 5K nativo (`5120×2880`, sem `framebufferOnly`), o `RetinaGPUPresenter` acompanha o último número de quadro e a máscara de faixas do HUD de cada `IOSurface` reciclado (`present.dirtyBlit`, ligado por padrão) e faz blit apenas das faixas contíguas alteradas direto da VRAM para o drawable — reduzindo a apresentação com GPU ociosa de ~5–9 ms para ~0,2–0,8 ms. Alvos escalonados usam o shader de triângulo em tela cheia. O overlay opcional de estatísticas (`RetinaHUD`) faz blit no mesmo command buffer, e o ponteiro é desenhado localmente por um fluxo separado de 1000 Hz.

## Opções

Defina com `defaults write <domínio> <chave> ...`. Domínio do host: `net.dualscreen.retina5k.host`; domínio do visualizador: `net.dualscreen.legacydisplay`. As chaves são lidas no início de uma sessão ou de um processo.

| Chave | Lado | Padrão | Efeito |
|---|---|---|---|
| `retina.allowDirectThunderbolt` | ambos | desligado | Permite vídeo sem criptografia numa conexão Thunderbolt direta verificada quando a opção está ativa nos dois Macs. |
| `retina.gpuEncodeMode` | host | `adaptive` | `adaptive` (CPU para quadros leves/ao acordar, GPU Metal para vídeo/pesado), `always` ou `off`. |
| `retina.qualityMode` | host | `lossless444` | `lossless444`, `smart422`, `smart420`, `smart420LowBandwidth`, `chroma422` ou `chroma420`. |
| `retina.photoFilter` | ambos | ligado | O codec de foto. |
| `retina.photoRank` | ambos | ligado | Palavras de posto (layout 3). |
| `retina.hud` / `hud` | host / visualizador | 0 | Overlay de estatísticas (`0` desligado, `1` resumo, `2` estágios). |
| `present.dirtyBlit` | visualizador | ligado | Apresentação por blit apenas das faixas alteradas em 5K nativo. |
| `present.vsync` | visualizador | desligado | Apresentação sem rasgo (relida a cada segundo; adiciona ~15–20 ms). |
| `retina.bitDepth` | host | 10 | Sessão de 10 ou de 8 bits (troca ao vivo). |
| `retina.encodeWorkers` | host | núcleos − 2, mínimo 4 | Threads do passe 2 na CPU (`retina.scanWorkers` limita o passe 1, padrão 2). |
| `capture.queueDepth` | host | 3 | Fila do ScreenCaptureKit, de 3 a 8. |
| `retina.socketReader` | visualizador | ligado | `SocketReader` para TCP simples. |
| `retina.frameReader` | visualizador | ligado | `FrameReader` para TLS. |
| `retina.gpuPhoto` | visualizador | ligado | Faixas de foto e croma terminadas na GPU. |
| `retina.decodeQoS` | visualizador | conforme o canal | `utility`, `default`, `initiated` ou `interactive`. |

Outras chaves (`retina.gpuBatches`, `retina.gpuWorkers`, `retina.gpuMirror`, `retina.chunkReader`, `retina.pipelinedAck`, `retina.earlyAck`, `retina.readPriority`, …) existem como interruptores de medição; procure `UserDefaults` em `Sources/Media`.

## O que foi tentado e abandonado

Medido no par descrito no README: várias conexões TCP em paralelo (sem ganho, 3 a 4 conexões perderam vazão), resíduo temporal sem perdas antes do LZ4 (sem ganho de tamanho), LZ4 decodificado na GPU do iMac (deixado desligado), fila de captura maior que 3, captura em 8 bits sob carga e um espelho da memória de staging na VRAM (mais lento que ler o staging diretamente).
