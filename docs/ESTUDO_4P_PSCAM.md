# Estudo: 4 jogadores na PlayStation Camera com MediaPipe

Estudo de 23/12/2026: medições e um plano. O app usa hoje 2P na PlayStation Camera e 1P nas demais câmeras. O motor (`SkalitzTracker`) já aceita até 4 jogadores, com três peças:
- o escalonamento de recortes sobre 2 workers (divisão justa por crédito desde 24/12/2026; antes, pares fixos `[0, 2]` e `[1, 3]`);
- o modelo Lite nos recortes de 3P/4P;
- a silhueta geométrica automática (`auto_geometric_3p4p`).

**Máquina:** i5-1334U (2 P-cores + 8 E-cores, 12 threads, 15 W), Iris Xe, na tomada, sem o jogo aberto, salvo onde indicado.
**Software:** MediaPipe 1.5.0, modelos `pose_landmarker_full` e `pose_landmarker_lite` do app.
**Imagem de teste:** `messi5.jpg`, amostra pública do OpenCV. Nenhuma imagem da câmera foi usada ou guardada.

## 1. O que foi medido

### 1.1 Inferência: um worker por jogador (o desenho do 2P de hoje, estendido a 4)

Quatro landmarkers `num_poses=1` em paralelo, cada um seguindo o recorte (256x256) de um jogador, em modo VIDEO (detector só na primeira vez).

| Configuração | Poses/s no total | Por jogador em 4P |
|---|---|---|
| Full, 1 thread cada | 55 | 14 Hz |
| Full, 2 threads cada | 88 | 22 Hz |
| Full, 3 threads cada | 88 | 22 Hz |
| Lite, 1 thread cada | 81 | 20 Hz |
| Lite, 2 threads cada | 127 | 32 Hz |
| P1-P2 Full + P3-P4 Lite, 2 threads | 92 | 23 Hz |
| Full na GPU (Iris Xe), 4 em paralelo | 97 | 24 Hz |
| P1-P2 Full na CPU + P3-P4 Full na GPU | 97 | 24 Hz |

- Três threads por chamada não ganham nada sobre duas.
- **CPU e GPU juntas não somam.** O i5-1334U divide o mesmo limite de 15 W entre CPU e GPU. Além disso, a GPU é a mesma que desenha o jogo.

### 1.2 Com carga de CPU (processos ocupados, simulando o jogo)

| Processos ocupados | Full, 4 x 2 threads | Lite, 4 x 2 threads |
|---|---|---|
| 0 | 88/s (22 Hz por jogador) | 126/s (31 Hz) |
| 3 | 70/s (17 Hz) | 101/s (25 Hz) |
| 6 | 54/s (14 Hz) | 79/s (20 Hz) |

### 1.3 Um landmarker só com `num_poses=4` (a alternativa "um modelo para todos")

- O custo cresce em linha reta: ~37 ms por pessoa seguida. Enquanto faltar alguém, o detector roda de novo a cada quadro (+31 ms).
- **Ele detecta mal mais de 2 pessoas.** Numa grade 2x2 com 3 pessoas achou 2; com 4, achou 1.
- Com 4 dançarinos lado a lado num quadro 1280x800, reduzido para 480 px, **não achou nenhum**: cada pessoa fica pequena demais para o detector.
- Conclusão: para 4P, um landmarker por jogador.

### 1.4 Encontrar 4 pessoas

- Detector em **4 faixas verticais** (15% de sobreposição, `num_poses=1` em cada): **achou os 4**, por ~325 ms para uma varredura completa (~80 ms por faixa).
- Isso não cabe em todo quadro, mas cabe na sonda de novos jogadores que já existe: uma faixa a cada 0,3 s, cada canto revisto a cada ~1,2 s.

### 1.5 Custos do lado Python (o que disputa o GIL)

| Etapa | Custo sem carga |
|---|---|
| `PlayerSlotState.process_detection` (mono, sem estéreo) | 2,75 ms por jogador por pose |
| Silhueta neural (`_build_exact_player_mask`) | 3,4-5,5 ms por jogador por silhueta |
| Silhueta geométrica (`build_body_mask`) | 0,58 ms por jogador |
| Fluxo óptico LK, 33 pontos, 640x400 | 1,5 ms por jogador por quadro (OpenCV, libera o GIL) |

No jogo, as etapas em Python ficaram 3-4 vezes mais lentas que sem carga. Medido em 1P: depois do MediaPipe, 2-5 ms viram 14-16 ms; a silhueta, 5 ms vira 22 ms.

## 2. O orçamento de 4P

Estimativa por segundo, com 4 jogadores:

| | Sem jogo | No jogo (3-4x) |
|---|---|---|
| Pós-processamento, 4 x 20 Hz x 2,75 ms | 220 ms | 660-880 ms |
| Silhuetas neurais, 4 x 30 Hz x 4,5 ms | 540 ms | inviável |
| Silhuetas geométricas, 4 x 30 Hz x 0,58 ms | 70 ms | 210-280 ms |

- **O gargalo de 4P não é o MediaPipe. É o Python depois dele.** Com o GIL, todo esse trabalho divide um único núcleo, e no jogo ele já passa de 1 segundo por segundo.
- **Pelo MediaPipe:** 4P a 30 Hz por jogador precisa de ~120 poses/s. Nesta máquina, com o jogo, dá ~70 (Full) ou ~100 (Lite).

## 3. Plano proposto, em ordem de ganho

1. **Silhueta geométrica em 3P/4P** (feito). Ela custa 8x menos que a neural. A regra `auto_geometric_3p4p` não valia com `segmentation_mode: accurate`; agora vale com qualquer modo. Na PS4 Camera, a máscara de profundidade do estéreo ainda pode refinar o contorno.
2. **Cortar o Python por jogador em 3P/4P.** A meta é ~1 ms. Os itens mais caros no perfil eram:
   - estéreo (5% do tempo da thread);
   - histogramas de identidade (2,6%), que podem rodar a cada ~10 quadros em vez de todo quadro;
   - `arm_surgery` (2,9%);
   - resgate de braço estéreo.

   Nada disso é essencial a cada quadro quando há 4 pessoas.
3. **Inferência por jogador a 15-20 Hz, com saída a 30 Hz.** Entre uma inferência e outra:
   - a previsão do `UnifiedSkeletonEstimator`, que já existe;
   - ou fluxo óptico LK nos pontos (1,5 ms por jogador, sem GIL).

   As vagas de inferência vão primeiro para quem se mexe mais (o fluxo óptico mede isso), com um mínimo de ~10 Hz por jogador.
4. **Lite para P3 e P4, ou para todos em 4P.** Fica em 25-32 Hz por jogador, contra 17-22 Hz no Full. Uma medição anterior mostrou que o Lite perde ~4 pontos de PCK na dança, então vale usar só onde faltar orçamento.
5. **Achar quem entra por faixas.** A sonda de novos jogadores varre uma faixa vertical por vez. Na PS4 Camera, as manchas da máscara de profundidade dizem onde há gente, e assim indicam qual faixa olhar primeiro.
6. **Mais adiante: Python sem GIL** (3.14t/3.15t). O MediaPipe 1.5 é `py3-none` (ctypes) e em tese já funciona nele. O que falta são o OpenCV e o PySide6, que não têm pacotes para Python sem GIL. Quando tiverem, o teto do GIL some.

## 3.1 Feito para o 2P de hoje

- **Revezamento com dois dançarinos:** os recortes do quadro seguinte inferem enquanto o atual é finalizado. Em 2P real foi de 9-11 para 16-18 quadros/s sem carga e de 14 para 20 com carga.
- **Silhueta num processo filho:** o pós-processamento da pose com 2 jogadores e silhuetas a 30 Hz foi de 13,3-14,0 para 10,8-12,2 ms por quadro. Em 4P, o mesmo processo pode receber as 4 silhuetas.

- **Sonda mais barata:** esconde o dançarino seguido e procura 1 pose (33 ms contra 81 ms), só quando algo se mexe fora dele ou a cada 2 s.
- **Pós-processamento mais leve:** estéreo com busca estreita e `meanStdDev`, e clamps sem NumPy. De 10,5-11,0 para 8,9-9,1 ms por quadro com 1 dançarino, e de 25,0 para 20,6-21,9 ms com 2.

## 3.2 Medido com o jogo aberto (24/12/2026)

Pipeline real do app (`AsyncPoseWorker` + gravador de imagem + processo da silhueta, canais IPC de teste), 3 e 4 cópias de uma pessoa lado a lado, aquisição simulada por faixas no aquecimento.

**Com o Legacy Lab no menu:**

| 4P | Quadros/s | Poses reais por jogador | Os 4 rastreados | CPU do app |
|---|---|---|---|---|
| Recortes revezados (padrão) | 44-46 | 22-23 Hz | 100% | ~380-390% |
| Sem revezamento (`num_poses=4` no quadro inteiro) | 34-36 | — | 0% (acha 2) | ~250% |
| Recorte de 192 ou 160 px antes do MediaPipe | 42-43 | 21-22 Hz | 100% | ~340-350% |
| Silhueta para o jogo a 15 Hz | 44-45 | 22 Hz | 100% | ~370% |

- **Recorte menor não acelera:** o MediaPipe sempre leva a entrada a 256×256. O tempo por chamada fica em ~15 ms (Full) e ~11 ms (Lite) com qualquer largura. Só a precisão piora: no Full, as juntas se desviam 4,5 px (recorte 256) e 11,7 px (160), com picos de 63 px. Descartado.
- **Silhueta a 15 Hz:** ~0,1 núcleo em 4P, nada em 3P. A geométrica já é barata.
- **Lite treme mais:** na mesma imagem parada, 9,4 px de tremor por quadro contra 2,1 px no Full, por ~25% menos tempo.

**Com o Legacy Lab tocando músicas** (GPU integrada ~40% ocupada, mesmos 15 W): cada lote de 2 recortes leva ~32 ms contra ~13,5 ms no menu. O 4P cai para 18-19 quadros/s (9 Hz por jogador).

**3P:** os pares fixos `[0,1]`, `[1,2]`, `[2,0]` iam para a busca no quadro inteiro sempre que os recortes de um par se tocavam (IoU > 0,28). Com dois jogadores próximos, o par deles caía em 84% dos quadros: esses dois recebiam 10-12 poses/s e o terceiro 17-22, mais 7-10 buscas no quadro inteiro por segundo. A divisão justa (`SkalitzTracker._compute_checkerboard_crops`: cada jogador ganha 2/n de crédito por quadro e os dois com mais crédito são inferidos) deu, com o jogo tocando, 23-27 Hz para os três, nenhuma busca no quadro inteiro e 35-40 quadros/s, contra 26-33.

## 4. O que falta medir (precisa de gente na frente da câmera)

- Qualidade do Lite contra o Full na dança, em 3P/4P.
- Se a pontuação do Just Dance aguenta inferência a 15-20 Hz com previsão até 30 Hz.
- Os custos com o jogo aberto, porque a carga sintética não reproduz a disputa de GPU nem a de memória.
