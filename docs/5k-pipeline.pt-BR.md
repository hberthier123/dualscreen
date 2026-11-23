# O caminho 5K sem perdas

[English](5k-pipeline.md) · **Português (Brasil)**

Como um quadro de 5120 × 2880 em 10 bits vai de um MacBook para um iMac de 2017 sem perder nenhum bit. Tudo o que está abaixo trata do código deste repositório; os números medidos estão no [README](../README.pt-BR.md#situação) e foram obtidos em um único par de máquinas.

## O quadro

- 5120 × 2880 pixels, 4 bytes cada: RGB de 10 bits empacotado (`ARGB2101010`, Display P3) ou, numa sessão de 8 bits, `BGRA8`. Um quadro cru tem cerca de 59 MB; a 60 fps isso é muito mais do que o cabo carrega, então todo quadro é codificado.
- Um quadro tem 45 **faixas** de 64 linhas. Uma máscara de 64 bits tem um bit por faixa, e só as faixas que mudaram são enviadas. Onde um codec precisa, a faixa é cortada em 40 **tiles** de 128 pixels de largura.
- Na rede, um quadro é um cabeçalho de 20 bytes (o número mágico `DR20`, o número do quadro, a máscara de faixas), seguido, para cada faixa da máscara, de 4 bytes de tamanho e do registro dela. O visualizador responde a cada quadro com uma confirmação de 8 bytes. Quando o socket está ocupado, o host descarta capturas antigas e envia a mais nova.

## Host: da captura aos registros

1. **Captura.** ScreenCaptureKit, Display P3 de 10 bits, fila de profundidade 3, `minimumFrameInterval` de três quartos do período de um quadro (com exatamente um período, o sistema descarta todo quadro que chega um pouco adiantado).
2. **Varredura de mudanças.** Quais faixas diferem do quadro anterior. Um passe Metal compara a captura com o quadro anterior e marca as faixas, ou a CPU compara com `memcmp` dentro do laço paralelo de codificação. O passe da GPU é tempo em série antes da codificação e a comparação da CPU não é; por isso a GPU só varre um quadro que vem depois de uma mudança de no máximo 8 faixas (`retina.gpuScanMaxStrips`), e uma política baseada em tempos escolhe entre as duas para esses quadros. Uma verificação por amostragem contra `memcmp` protege o resultado da GPU, e o caminho da GPU se desliga sozinho na sessão se algum dia divergir.
3. **Um registro por faixa alterada**, escolhido por faixa e sempre sem perdas:
   - **Cache de faixas** (`REUSE`/`STASH`, quando o visualizador anunciou suporte): a faixa é uma que o visualizador já tem.
   - **Registro de movimento** (tag 4): tiles que não mudaram são copiados do quadro anterior, opcionalmente deslocados por um vetor de rolagem achado por uma busca que vota entre faixas; os tiles alterados levam um resíduo comprimido com LZ4.
   - **Registro de foto** (tag 8): para vídeo e fotografias (abaixo). Escolhido quando uma amostra da faixa codifica menor que as alternativas por uma margem de um quarto. Se mais de 12 dos 40 tiles de uma faixa precisassem de resíduo e o registro de foto vencesse a amostra, o resíduo de movimento nem chega a ser calculado. Quando 16 ou mais faixas do quadro anterior foram registros de foto, uma faixa que era foto pula a busca de movimento, exceto cada quarta, cujos votos ainda alimentam a dica de rolagem.
   - **Faixa filtrada**: um filtro reversível de diferença (simples, horizontal ou temporal) e LZ4, ou a faixa crua se nada for menor.
4. **Codificação paralela** entre faixas, com `max(4, núcleos − 2)` threads (`retina.encodeWorkers`).

## O codec de foto

Em imagens decodificadas de vídeo, a maior parte do detalhe está na luminância. Cada faixa é prevista a partir do pixel de cima, por campo de cor e sem empréstimo entre campos; as diferenças são codificadas em zigue-zague e transpostas em bits em blocos de 2048 pixels (bitshuffle), o que dá 32 planos de bits por bloco. Um plano é guardado como ausente, cru ou esparso; nada é procurado, então os dois sentidos rodam perto da velocidade de `memcpy`.

Layouts: o `2` divide cada diferença de 10 bits em um múltiplo de 4 e um resto, porque a tela virtual é de 8 bits e seus códigos de 10 bits ficam cerca de 4 unidades afastados. O `1` serve para quatro campos de 8 bits. Marcadores subtraem a diferença do verde de azul e vermelho, de modo que conteúdo cinza e dominado por luminância perde dois dos três campos. O **layout 3 (palavras de posto)** vale quando uma faixa usa no máximo 256 códigos por campo, o que ocorre em toda imagem desenhada por um caminho de 8 bits: cada código é trocado pelo seu índice entre os códigos que a faixa usa, com uma tabela pequena, e as palavras são codificadas como no layout 1. Faixas com mais códigos voltam ao layout 2. A implementação em C está em `Sources/CRetinaPhoto` (NEON no host, AVX2/BMI2 em Intel).

## Canal

Controle e pareamento usam KCP sobre UDP. Os pixels usam uma conexão TCP separada: TLS com uma chave pré-compartilhada da sessão pareada, ou TCP simples quando as duas pontas estão num enlace com fio (veja [Segurança](../README.pt-BR.md#segurança)). O host faz a oferta da conexão; o visualizador conecta e apresenta um segredo.

## Visualizador: do socket ao vidro

1. **Leitura.** Com TLS, o `FrameReader`, sobre um `NWConnection`, entrega quadros inteiros e aponta as faixas direto para os bytes recebidos, copiando apenas as faixas que atravessam dois blocos. Com TCP simples, o `SocketReader` é uma thread com `recv` bloqueante num buffer reaproveitado do tamanho de um quadro, que analisa o conteúdo no lugar, de modo que cada faixa fica contígua e sem cópia no espaço do usuário.
2. **Decodificação.** Filas de trabalho executam a parte de CPU (LZ4, registros de movimento, desempacotamento dos registros de foto na memória de staging). As faixas de foto são terminadas por kernels Metal: um passe para quadros com 10 ou mais faixas de foto, dois passes (linhas e depois colunas) para menos, divididos em um command buffer a cada 15 faixas, no máximo 3. A prioridade da fila é *default* com TLS e *user-initiated* com TCP simples: user-initiated deixa sem CPU o caminho de recepção que decifra, e *default* deixa um iMac carregado decodificar atrasado.
3. **Apresentação.** As faixas decodificadas ficam numa textura que um apresentador desenha na taxa de atualização da tela. O ponteiro é desenhado localmente a partir de um fluxo separado de 1000 Hz.

## Opções

Defina com `defaults write <domínio> <chave> ...`. Domínio do host: `net.dualscreen.retina5k.host`; domínio do visualizador: `net.dualscreen.legacydisplay`. As chaves são lidas no início de uma sessão ou de um processo.

| Chave | Lado | Padrão | Efeito |
|---|---|---|---|
| `retina.plainTCP` | ambos | ligado | TCP simples em enlace com fio; `NO` força TLS. |
| `retina.photoFilter` | ambos | ligado | O codec de foto. |
| `retina.photoRank` | ambos | ligado | Palavras de posto (layout 3). |
| `retina.gpuDiff` | host | ligado | Permite a varredura de mudanças na GPU. |
| `retina.gpuScanMaxStrips` | host | 8 | Maior mudança anterior depois da qual a GPU varre; 45 permite sempre, 0 nunca. |
| `retina.encodeWorkers` | host | núcleos − 2, mínimo 4 | Threads de codificação. |
| `retina.singleSend` | host | desligado | Uma escrita por quadro em vez de uma por faixa. |
| `capture.queueDepth` | host | 3 | Fila do ScreenCaptureKit, de 3 a 8. |
| `retina.bitDepth` | host | 10 | Sessão de 10 ou de 8 bits. |
| `retina.socketReader` | visualizador | ligado | `SocketReader` para TCP simples. |
| `retina.frameReader` | visualizador | ligado | `FrameReader` para TLS. |
| `retina.gpuPhoto` | visualizador | ligado | Faixas de foto terminadas na GPU. |
| `retina.gpuPhotoStrips` | visualizador | 10 | Número de faixas de foto a partir do qual o kernel de um passe assume. |
| `retina.decodeQoS` | visualizador | conforme o canal | `utility`, `default`, `initiated` ou `interactive`. |

Outras chaves (`retina.gpuBatches`, `retina.gpuWorkers`, `retina.gpuMirror`, `retina.chunkReader`, `retina.pipelinedAck`, `retina.earlyAck`, `retina.readPriority`, …) existem como interruptores de medição; procure `UserDefaults` em `Sources/Media`.

## O que foi tentado e abandonado

Medido no par descrito no README: várias conexões TCP em paralelo (sem ganho, 3 a 4 conexões perderam vazão), resíduo temporal sem perdas antes do LZ4 (sem ganho de tamanho), LZ4 decodificado na GPU do iMac (deixado desligado), fila de captura maior que 3, captura em 8 bits sob carga e um espelho da memória de staging na VRAM (mais lento que ler o staging diretamente).
