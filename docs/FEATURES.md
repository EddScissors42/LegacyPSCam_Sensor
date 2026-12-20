# Catálogo de Funcionalidades — Legacy PSCam Sensor

Este documento descreve o estado atual das funcionalidades implementadas no **Legacy PSCam Sensor**.
Para o histórico cronológico de versões e mudanças anteriores, consulte [`CHANGELOG.md`](../CHANGELOG.md).

---

## Matriz de Funcionalidades

| Funcionalidade | Descrição Resumida | Status |
|---|---|---|
| **Emulação Unificada Kinect v2 (`Legacy20`)** | Proxy COM nativo open-source `tools/Legacy20.dll` (x86) e `tools/Legacy20_x64.dll` (x64) com 25 articulações Durango + quatérnios para **Legacy 2018 Offline** e **Legacy Lab / Offline**, sem substituir arquivos no disco. | Implementado |
| **Emulador PlayStation Move (ZCM2)** | Proxy HID in-memory `tools/LegacyMove.dll` (x86) e `tools/LegacyMove_x64.dll` (x64) alimentado pela IMU 6-eixos do DualShock 4 ou do Phone Controller com sincronia de cor RGB e vibração. | Implementado |
| **PlayStation 4 Camera (WinUSB Nativo)** | Backend próprio em espaço de usuário (`sensor/ps4_backend/`) com botão dedicado **Install / Repair PlayStation Camera Driver** na UI (`pnputil` + `wdi-simple` + fallback oficial Zadig/libwdi sob demanda), upload automático de firmware OV580, captura dual-eye a 1280×800 @ 60 FPS e Fast-Shutter ISP. | Implementado |
| **Pipeline Assíncrono Multi-Core (4 Threads)** | Desacoplamento paralelo em 4 threads (`LatestFrameCamera` → `AsyncPoseWorker` → `AsyncBridgeImageWorker` + `cv2.imshow` na thread principal) com locks isolados (`write_pose_only` < 0,1 ms vs `write_image_only` 1,3 MB), **FrameBufferPool Zero-Copy** (slots pré-alocados com refcount + ping-pong de máscara eliminando alocações por frame), **Async Mask Offload** e escala adaptativa de threads OpenCV por núcleo da CPU. | Implementado |
| **Visão Estéreo (PS4 Camera)** | Triangulação métrica sub-pixel (`PyrLK` com prior guiado por velocidade), **Hardware PTS Cadence Lock** (OV580), fusão Z responsiva nos braços/punhos em movimentos frontais, auto-pitch estéreo, Depth-Gated Silhouette em worker assíncrono (SGBM 10 Hz sem picos no loop 60 FPS) e resgate dual-eye de braços ocluídos. | Implementado |
| **Webcam USB / Integrada** | Captura assíncrona orientada a eventos (`wait_for_new_frame`), negociação explícita MSMF + MJPG com fallback automático para DirectShow, auto-recuperação de travamento USB (stall recovery) e pre-warming em standby. | Implementado |
| **Phone Camera (Wi-Fi WebApp)** | Qualquer celular Android ou iOS como câmera 30/60 FPS via QR Code, TLS X.509v3 único por instalação, WSS, **Cool Mode** térmico para Android e design padronizado com o PC/Phone Controller (Light & Dark Mode sincronizado ao vivo). | Implementado |
| **Phone Controller (1P–4P iOS / Android Motion)** | 5ª aba de dispositivo: transforma até **4 iPhones (Safari) ou Androids (Chrome)** em controles **PlayStation Move ZCM2** independentes via QR Code HTTPS/WSS (sem app ou sideloading no iOS), com QR Code inline na primeira conexão (igual ao Phone Camera), 4 slots (`P1`–`P4`) + modal `+ Add Player` para jogadores adicionais, reserva exclusiva de slot em desconexão temporária, touchpad 100% PS Move (`Hold T + Flick` + auto-repeat nas bordas + botões nativos, zero teclado), **Gold Move SFX** (`assets/sfx/gold_move.mp3` em Base64 + fallback Web Audio API no iOS Safari) quando o jogo envia rumble intenso, pílula *Ready to Dance* na cor do jogador e **Auto Dance Lock** individual via pulsação BPM do LED. | Implementado |
| **Unified Phone WebApp (Legacy Lab Bridge — Experimental)** | Servidor HTTPS/WSS de até **6 jogadores** (`sensor/phone_webapp.py` :8445 + `assets/webapp/phone_webapp.html`) com ponte WebSocket nativa para o protocolo oficial do `Legacy Lab.exe` (`sensor/legacylab_bridge.py`, sem injeção de DLL), unificando **Hand Tracking** (acelerômetro `JD_PhoneScoringData`, navegação exata, perfil/avatar e Dance Lock oficial) e **Camera Tracking** on-device (MediaPipe Pose WebGL → `JD_PhoneCameraData`, com filtro One-Euro que confirma saltos bruscos no quadro seguinte e usa o horário de captura do celular). O acelerômetro é normalizado para 60 Hz constantes. | Experimental |
| **DualShock 4 & Compatíveis (HID)** | Driver nativo USB/Bluetooth 500+ Hz para DS4 oficial, licenciados (Hori, Nacon, Razer, Astro, Scuf) e clones (ShanWan, DragonRise) com diagnóstico de IMU `0G`, navegação de menus nativa via D-Pad (`Hold T + Flick` sintético + auto-repeat ao segurar), botões frontais nativos de PS Move e ocultação automática do DS4 físico no DirectInput/HID do jogo enquanto o modo PS Move está ativo. | Implementado |
| **Rastreamento 1P & 2P Duo** | MediaPipe Pose **Full AI** embutido offline (`pose_landmarker_full.task`) com **Stage Focus ROI** estabilizado por histerese (1P HD, toggle na aba Tracking), **Parallel 2P Workers** (2× `num_poses=1` concorrentes com fallback automático para full-frame `num_poses=2` em cruzamentos), memória anti-swap Re-ID, Pose NMS, silhueta indexada `JMI2` e cores distintas (P1 Azul / P2 Laranja Claro). | Implementado |
| **Small Space Assist (opcional)** | Para dançar a cerca de 1,1–1,6 m da câmera (toggle na aba Tracking, desligado por padrão): completa braços e pernas que saem da imagem, aumenta o alcance lateral e usa o campo de visão inteiro. Validado só com movimento sintético. | Implementado |
| **Cinemática & Cirurgia de Braços** | `UnifiedSkeletonEstimator` (ossos fixos, incerteza por medição e previsão pela latência medida), `HandAnchorFilter`, `SessionBodyCache` (A-Pose auto-lock), `WristOpticalFlowTracker` (`PyrLK` com assistência anti-motion-blur propagada para as mãos); One-Euro 3D e `ArmTwoBoneIKSolver` na cadeia anterior, opcional. | Implementado |
| **Enquadramento Facial Durango Nativo** | Ancoragem nativa do rosto pelo UV exato da cabeça no esqueleto diretamente via `Legacy20.dll` / `Legacy20_x64.dll`. | Implementado |
| **Person Lock-In & Gestos** | Coasting inercial 3D/2D, assinatura HSV anti-impostor, gate anti-objetos e gesto de braço levantado (`[ENTER]`) em 1P/2P. | Implementado |
| **Interface Qt 6 (PySide6) + Dark Mode** | Painel estilo PlayStation com `SlidingStackedWidget`, Quality Presets 2×2, menu unificado **Settings** em janela inteira com 3 abas (**General**, **Experimental**, **About**) via botão único na sidebar (`dots.png`), **Dark Mode** completo com troca ao vivo e barra de título nativa escura no Windows, hotplug PnP `< 3 ms`, Picture-in-Picture (`[P]`) e tema sazonal de festas (`30/11`–`02/01`). | Implementado |
| **GPU Camera Assist (5ª Thread — Experimental)** | Thread auxiliar assíncrona em OpenCL (`AsyncGPUCameraWorker`) rodando em paralelo com a CPU para preparar frames `640×480 BGRA` do IPC sem bloquear a pose, com **Eco Cap** automático (`30 Hz` em iGPUs / `60 Hz` em dGPUs), **Contention Guard** (recua para `15 Hz` se o jogo saturar a GPU), protocolo `GPUPoseBackend` e telemetria `[GPU-AUX]` + CSV. | Experimental |
| **Auto-Update In-App (Stable / Latest)** | Verificador de releases estáveis (`/releases/latest`) com modal `UpdateDialog`, barra de progresso em MB + `%`, verificação obrigatória SHA-256 contra `SHA256SUMS.txt`, proteção anti-Zip-Slip e troca atômica + relançamento automático para `--onefile` (`LegacyPSCam.exe`) e `--onedir` portátil (preservando `config.json`, `portable.txt` e `logs/`). | Implementado |
| **Diagnóstico & Telemetria Local** | `session.log` rotativo com throttling (incluindo diagnósticos `[GPU]` e transições/pulsos `[RUMBLE]` de DualShock 4 e Phone Controller) e `session_telemetry.csv` assíncrono (`rumble_game`, `rumble_ctrl`, `gpu_backend`, `gpu_preproc_ms`, `infer_ms`) — 100% local, zero telemetria online. | Implementado |

---

## 1. Emulação em Memória Zero-File-Replacement (Kinect v2 & PlayStation Move)

### 1.1 Proxy Unificada `Legacy20` (`tools/legacy20_src/`)
- **Compatibilidade 32-bit e 64-bit Unificada:** Uma única base C++ compila tanto `tools/Legacy20.dll` (PE32 x86 para `Legacy.exe` / `JustDance.exe` — Just Dance Legacy 2018 Offline) quanto `tools/Legacy20_x64.dll` (PE32+ x64 para `Legacy Lab.exe` / `LegacyLab_Offline.exe`), exportando exatamente `GetDefaultKinectSensor`.
- **ABI COM Completa (Kinect SDK v2.0 / Durango):** Implementa `IKinectSensor`, `IMultiSourceFrameReader` e os 5 leitores nativos (`Color`, `Depth`, `BodyIndex`, `Body` 25 joints + `JointOrientations` em quatérnios, e `Infrared` 512×424 16-bit para o shader `ps_mumo_silhouette`), com pacer QPC de `30.000 Hz` (`TIMESPAN = tick * 333333`), suavização C++ anti-stutter (deadzone de repouso, extrapolação amortecida 3-tick com rigidez óssea ±10% e re-convergência suave anti-snap) e enquadramento facial nativo ancorado ao UV exato da cabeça do esqueleto (`+37,5%` de margem de zoom-out).
- **Injeção Seletiva e Segura (`sensor/kinect_emulator.py`):** Detecta processos via `Toolhelp32` (`< 0.5 ms`), realiza staging seguro em `%APPDATA%\LegacyPSCam_Sensor\tools\`, aplica patch na IAT e Delay-Import IAT usando estritamente `PAGE_READWRITE` e `PROCESS_INJECT_ACCESS`, com suporte a `SeDebugPrivilege` e diagnóstico claro de `ACCESS_DENIED`.

### 1.2 Emulação Nativa PlayStation Move ZCM2 (`tools/legacymove_src/`)
- **Proxy HID In-Process (`LegacyMove.dll` / `LegacyMove_x64.dll`):** Intercepta chamadas `SETUPAPI.dll`, `HID.DLL` e `KERNEL32.dll` no processo do jogo com passthrough transparente para dispositivos HID reais.
- **Invisibilidade em Modo Câmera:** Só é injetada quando `camera_mode in ("ds4", "phone_ctrl")`, garantindo que nunca apareça um sensor Kinect fantasma nos modos de controle nem um PS Move fantasma no modo câmera.
- **Feedback Bidirecional (`Local\LegacyPSMoveState`, `PSM1` 128B):** Envia IMU 6-eixos + botões 1:1 em relatórios ZCM2 de 49 bytes a 100 Hz e devolve a cor RGB da esfera e intensidade de vibração (ex.: *Gold Moves*) para a Light Bar e motores hápticos do DualShock 4.

---

## 2. Dispositivos de Captura Suportados

### 2.1 PlayStation 4 Camera (CUH-ZEY1 / CUH-ZEY2 — OV580 + Dual OV9713)
- **Backend Nativo WinUSB (`sensor/ps4_backend/`):** Captura isócrona direta em espaço de usuário a **1280×800 @ 60 FPS** (Olho Direito principal + Olho Esquerdo auxiliar estéreo), com botão integrado **Install / Repair PlayStation Camera Driver** no balão de status da interface (`assets/driver/legacy_pscam_device.inf` via `pnputil.exe` + `/scan-devices`, suporte local a `wdi-simple.exe` e download/abertura guiada do Zadig/libwdi oficial sob demanda caso o Windows Driver Signature Enforcement bloqueie INF sem catálogo), além de upload automático/offline do firmware OV580 verificado por SHA-1 e SHA-256.
- **Fast-Shutter Dance ISP:** Configura `CT_AE_PRIORITY_CONTROL = 0` (prioridade de framerate constante), AWB e Anti-Flicker 60 Hz para eliminar *motion blur* das mãos em ambientes pouco iluminados.
- **Visão Estéreo Integrada (`skalitz/vision/stereo_matcher.py`):** Ativa por padrão na PS4 Camera, combinando triangulação sub-pixel `PyrLK` (tronco + braços com fallback adaptativo de patch `13×13 → 19×19`), auto-pitch métrico, memória de bias Estéreo→Mono, resgate dual-eye de braços ocluídos e recorte de fundo confirmado via SGBM 10 Hz (`Depth-Gated Silhouette`).
- **Fallback PSCam4Win:** Mantém suporte opcional ao leitor `FrameBusReader` (`Global\PSCam4Win{slot}.FrameBus`) para usuários que prefiram o driver legado.

### 2.2 Webcams USB e Integradas
- Captura assíncrona dedicada (`LatestFrameCamera`) com despertar orientado a eventos (`wait_for_new_frame`, eliminando *polling jitter* de 1,5–3 ms), negociação explícita MSMF (`OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0`) + MJPG com log de backend/FourCC real e fallback automático para DirectShow se o MSMF travar sem entregar o 1º frame em 2 s, auto-recuperação automática de travamento USB no meio da sessão (`>= 20` leituras falhas ou `> 2,5 s` sem frames), pre-warming em standby (`~12 FPS`, `< 0.4%` CPU) e rotação em tempo real (`0°`, `90°`, `180°`, `270°` / tecla `[O]`).

- **Câmera travada:** após `0,75 s` sem frames novos, o jogo é avisado de que o jogador não está rastreado (em vez de manter o último corpo congelado) até a captura se recuperar. A exposição original da webcam é restaurada ao fechar, inclusive após recuperação USB. A última webcam escolhida é lembrada (`webcam_index`) mesmo depois de usar a PlayStation Camera.

### 2.3 Phone Camera via Wi-Fi WebApp (`sensor/phone_camera.py` & `assets/webapp/`)
- **Sem Aplicativo Externo:** Gera QR Code ISO/IEC 18004 puro em Python para emparelhamento instantâneo em navegadores Android e iOS via HTTPS/WSS local.
- **Segurança TLS por Instalação (`sensor/tls_manager.py`):** Gera chave RSA-2048 exclusiva em `%APPDATA%\LegacyPSCam_Sensor\tls\device_key.pem` e certificado X.509v3 multi-IP SAN (`TLSv1.2+`, 365 dias).
- **Resiliência de Rede & Firewall:** Prioriza adaptadores físicos Wi-Fi/Ethernet acima de VPNs/adapters virtuais, oferece seletor de IP no card do QR Code e botão `Allow Firewall` sob demanda.
- **Reconexão:** a página detecta link Wi-Fi morto (`10 s` sem resposta do PC) e reconecta ao voltar a ficar visível.
- **Cool Mode Térmico (Android):** Ativo por padrão no Android com teto de encode `480×360`, Auto-Dim após 15 s, governador térmico adaptativo (`24 → 20 → 15 FPS`), Standby Frio desligando o `MediaStream` após 25 s ociosos e aviso visual reativo de orientação horizontal.

### 2.4 DualShock 4 & Controles Compatíveis (`sensor/ds4_controller.py`)
- Driver HID nativo (USB e Bluetooth, reports `0x01` e `0x11` com CRC-32) compatível com Sony DS4, controles licenciados (Hori, Nacon, Razer, Astro, Scuf) e réplicas/clones (ShanWan, DragonRise).
- Pegada vertical ergonômica ("joinha") alinhada via rotação própria 3D `(move_x, move_y, move_z) = (+ds4_x, -ds4_z, +ds4_y)`, auto-calibração de zero-bias do giroscópio em repouso, travamento de escala IMU, alerta visual imediato de sensor IMU congelado (`0G`) e suporte automático exclusivo no **Legacy 2018** aos botões completos de face e menu (`X`, `○`, `△`, `□`, `Share`, `Options`, `PS`) no relatório PS Move ZCM2 (mantendo-os suprimidos no **Legacy Lab** para evitar duplo disparo com o controle físico).

- **Perda de sinal:** sem reports HID por `200 ms`, o giroscópio é zerado e os botões são soltos (o mesmo vale para o Phone Controller: giro zerado após `150 ms` sem pacotes). Se o controle cair durante a sessão, a reconexão é automática, com intervalo de 1 a 8 s.
- **DualSense (`0CE6` / `0DF2`):** movimento e botões usam o layout próprio do controle (USB `0x01` e Bluetooth `0x31`), validado apenas com dados sintéticos. Light bar e vibração não são suportados.

---

## 3. Motor de Rastreamento Corporal e Visão Computacional

- **Modelo MediaPipe Offline (Full AI) & Silhueta:** Empacota localmente `models/pose_landmarker_full.task` para todos os perfis (**Performance**, **Balanced**, **High** e **Custom**), com inferência sempre sobre o frame bruto não-espelhado e timestamps estritamente monotônicos (`capture_ts`). No modo **Body Silhouette = Fast**, gera a silhueta real do jogador em grade pixelada retrô (`80×60 → 320×240` `INTER_NEAREST`, `< 0,15 ms`); no modo **Accurate**, aplica o recorte neural refinado completo em `320×240`.
- **Cinemática de Alta Precisão (`skalitz/kinematics/pose_filters.py`, `arm_guards.py`, `landmarks.py`, `calibration.py`, `body_cache.py`):**
  - `HandAnchorFilter` com centro de palma (`INDEX + PINKY`) e guardas contra estiramento/colapso do punho, além de roll real de palma e estimativa de `HandState` (`Open`/`Closed`/`Lasso`/`Unknown`) no canal Durango `JDB2`.
  - **Small Space Assist (`small_space.py`, `small_space_assist_enabled`):**
    - *Braços:* se o punho ou o braço inteiro sai da imagem, é completado com os comprimentos aprendidos do jogador e a última dobra vista. Se o braço não alcançaria a borda, a mão está oculta, não cortada, e segue o tratamento normal.
    - *Pernas e quadril:* pernas cortadas pela borda inferior ou cobertas são sintetizadas sob o quadril e dobram nos agachamentos. A altura de corpo inteiro só é usada depois de ver as duas pernas por `1,5 s`.
    - *Lateral:* ganho de até `1,4x` longe do centro, sem alterar o meio; o limite de `1,20 m` continua.
    - *Câmera:* sem recorte do Stage Focus (1P) e, em câmeras sem estéreo, `depth_gain` cai gradualmente até `0,58` conforme o jogador se aproxima.
    - *Cenário:* silhueta geométrica (móveis próximos não vazam) e filtro de fantasmas estáticos sempre ativo. Um aviso discreto aparece no preview quando o corpo toca a borda.
  - `UnifiedSkeletonEstimator` (`skeleton_estimator.py`, padrão): um único ajuste do esqueleto com ossos de comprimento fixo, em que cada medição pesa conforme sua incerteza. Braços ocultos acompanham o giro do tronco dentro dos limites articulares, e a pose é projetada para o instante em que o jogo a lê.
  - **Profundidade estéreo gradual (PS4 Camera):** leituras ruins pesam menos em vez de ligar/desligar por limiar, e a distância do jogador acompanha passos para frente e para trás.
  - `AdaptiveSmoother` (cadeia anterior, usada com `unified_estimator_enabled: false`; One-Euro 3D contínuo em tempo com compensação de `dt`, damping desacoplado XY/Z, supressão de Z-flips monoculares de 1 frame, boost de ataque *jerk* em golpes secos, phase-lead adaptativo universal com **projeção angular em arco rígido** para eliminar *overshoot* tangencial em giros de braço, **3D Spin Continuity Solver** contra inversões `Left ↔ Right` em giros 360°, âncora de oclusão no referencial dos ombros e separação de camadas em cruzamentos frontais).
  - `SkeletonCalibrator` multi-tier (`full_body`, `flexible_torso`, `upper_body`) com `CameraSpaceXTracker`, `CameraSpaceYTracker` (Floor-Plane Lock + **compensação balística de saltos `9,81 m/s²`**), `apply_slot_snap` contínuo e **memória de sala fixa** (auto-save de `camera_pitch_deg` e `floor_y_norm` por câmera com re-adaptação automática caso a câmera mude de lugar).
  - **Recuperação de perdas:** após falhas curtas, os filtros recebem o tempo real decorrido; a referência de altura em pé sobrevive a perdas de até `3 s` e é reaprendida após `1,5 s` parado em pé; braços adquiridos com esquerda/direita trocadas se corrigem sozinhos.
  - **Profundidade sem estéreo:** a cabeça acompanha o corpo (diferença máxima de `0,12 m`) e curvar o tronco não é interpretado como afastar-se da câmera.
  - **Anti-Motion-Blur Shutter Lock & PLL de Timestamps (`sensor/camera_capture.py`, `sensor/ps4_backend/usb_device.py`):** Trava exposição rápida (`anti_motion_blur_enabled=True` por padrão, desativável na aba **Video** com restauração automática da exposição original ao fechar) e aplica filtro **PLL de 2ª ordem** (`TimestampPLL`) sobre os timestamps de captura para eliminar jitter de agendador do Windows (`±4 ms` → `< 0,3 ms`) preservando *frame drops* reais.
  - `SessionBodyCache` efêmero por sessão com A-Pose auto-lock, Soft Rigid-Limb Solver e assinatura HSV pele/camiseta continuamente revalidada.
- **Cirurgia de Braços Pós-MediaPipe (`skalitz/kinematics/arm_surgery.py`):**
  - `WristOpticalFlowTracker`: fluxo óptico `PyrLK` com validação forward-backward desfazendo trocas `Left ↔ Right` e sustentando pulsos sob *motion blur*.
  - `ArmTwoBoneIKSolver` (somente na cadeia anterior): reconstrução analítica 3D do cotovelo pela Lei dos Cossenos quando a confiança cai ou o plano articular falha.
- **Multi-Player (1P–4P) & Anti-Fantasmas (`skalitz/engine/player_slot.py`, `skalitz/vision/player_reid.py`):** Rastreamento simultâneo de **até 4 dançarinos (1P / 2P / 3P / 4P)** com `num_poses=max_players`, escalonamento **Checkerboard 2+2** em 3P/4P alternando pares espacialmente separados (`[0, 2]` / `[1, 3]`) sobre 2 workers paralelos, modelo `models/pose_landmarker_lite.task` exclusivo nos crops 3P/4P, silhueta geométrica automática (`auto_geometric_3p4p`), associador N×M via solver **Hungarian** puro em Python com `crowded_slots` individual por jogador e auditoria anti-swap N-way, `StaticBackgroundRejector` 4P-safe (protegendo colegas parados dentro de `max_players`), anti-swallow N-way, paletas P1 (Azul), P2 (Laranja), P3 (Verde Esmeralda) e P4 (Magenta) no overlay e canal Durango `JDB2` v2 de 6 slots (`4.976 B`) + `JMI2` (índices `1..6`) no `Legacy20*.dll`.
- **Person Lock-In & Gestos (`skalitz/vision/person_lock.py`, `skalitz/vision/gesture_detector.py`, `sensor/gesture_win32.py`):** Coasting inercial, gate multi-camada anti-objetos em sala vazia, auto-calibração de brilho/contraste por ROI do corpo em contraluz e gesto de braço levantado (`[ENTER]`) independente para P1/P2.

---

## 4. Interface Gráfica, Performance & Diagnóstico

- **Painel PlayStation em Qt 6 (`ui/`):** Arquitetura MVP (`ui/controllers/`, `ui/pages/`, `ui/mixins/`) com barra lateral agrupada em **Camera Devices** e **Hand Controllers**, cards modernos com cabeçalhos destacados (`CardSectionHeader`), linhas agrupadas (`SettingRow`), seletores em pílula segmentada (`SegmentedControl`), switches (`ToggleSwitch`), telas de pareamento limpas focadas em QR Code (sem URL exposta), grade 2×2 de **Quality Presets** (**Performance**, **Balanced [RECOMMENDED]**, **High**, **Custom**), menu unificado **Settings** com 3 abas (**General** com *Display Stats Overlay*, *Open Logs Folder* e *Check for Updates*; **Experimental** com **Dark Mode** ao vivo persistido em `config.json` e *GPU Assist*; **About** com créditos e versões) e tema festivo automático na inicialização entre `30/11` e `02/01`.
- **Teclado e avisos:** cards de dispositivo e de preset aceitam `Tab`, `Enter` e `Espaço`, com anel de foco visível; falhas ao salvar configurações, buscar ou aplicar atualizações e iniciar o servidor do celular são informadas na janela. Altura mínima: `540 px`.
- **Janela de Rastreamento & Atalhos (`skalitz/overlay.py`, `sensor/tracking_session.py`):**
  - Silhueta sombreada com contorno neon, esqueleto estilo Kinect v2 (incluindo nó de pescoço e indicadores sutis de detecção de pulso, palma e dedos/estado da mão), anel radial de progresso do gesto `[ENTER]` e cápsulas translúcidas de HUD.
  - Atalhos ao vivo: `[C]` Recalibrar, `[H]` Ciclar HUD, `[D]` Overlay Debug Espacial (com uso de CPU % e RAM MB em tempo real, preservado em layout compacto também no modo PiP), `[P]` Picture-in-Picture Always-On-Top, `[O]` Rotacionar câmera, `[Q/ESC]` Encerrar.
- **Desempenho Multi-Core em Gameplay (`skalitz/engine/async_pipeline.py`):** Pipeline assíncrono em 4 threads (`LatestFrameCamera`, `AsyncPoseWorker`, `AsyncBridgeImageWorker` de profundidade 1 e thread principal de preview/teclado OpenCV), locks separados no `KinectBridge` (`write_pose_only` < 0,1 ms sem aguardar BGRA 1,3 MB), escalonamento adaptativo de `cv2.setNumThreads()` conforme o número de núcleos da CPU, timer de alta resolução `1 ms` no Windows, proteção contra EcoQoS do Windows 11 (`HIGH_PRIORITY_CLASS` + `ProcessPowerThrottling` desativado) e pausa automática do overlay OpenCV quando minimizado.
- **Armazenamento & Diagnóstico Local:** Preferências e logs centralizados em `%APPDATA%\LegacyPSCam_Sensor\` (ou modo portátil via `portable.txt` / `--portable`), com rotação automática (`session.log` / `session_previous.log`) e telemetria CSV assíncrona local.

---

## Roadmap Futuro

1. **Modo Background / Headless (`--no-gui`):** Opção para desativar a janela de prévia OpenCV `cv2.imshow()`, dedicando 100% da CPU/GPU ao jogo em máquinas modestas.
2. **Controle Estético do LED Vermelho da PS4 Camera (`CUH-ZEY2` / OV580):** Acender o LED frontal vermelho durante sessões ativas via GPIO USB proprietário do OV580 (aguarda captura `usbmon` em console PS4/PS5 físico).
