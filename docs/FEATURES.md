# Catálogo de Funcionalidades — Legacy PSCam Sensor

Este documento descreve o estado atual das funcionalidades implementadas no **Legacy PSCam Sensor**.
Para o histórico cronológico de versões e mudanças anteriores, consulte [`CHANGELOG.md`](../CHANGELOG.md).

---

## Matriz de Funcionalidades

| Funcionalidade | Descrição Resumida | Status |
|---|---|---|
| **Emulação Unificada Kinect v2 (`Legacy20`)** | Proxy COM nativo open-source `tools/Legacy20.dll` (x86) e `tools/Legacy20_x64.dll` (x64) com 25 articulações Durango + quatérnios para **Legacy 2018 Offline** e **Legacy Lab / Offline**, sem substituir arquivos no disco. | Implementado |
| **Emulador PlayStation Move (ZCM2)** | Proxy HID in-memory `tools/LegacyMove.dll` (x86) e `tools/LegacyMove_x64.dll` (x64) alimentado pela IMU 6-eixos do DualShock 4 com sincronia de Light Bar RGB e vibração. | Implementado |
| **PlayStation 4 Camera (WinUSB Nativo)** | Backend próprio em espaço de usuário (`sensor/ps4_backend/`) com upload automático de firmware OV580, captura dual-eye a 1280×800 @ 60 FPS e Fast-Shutter ISP. | Implementado |
| **Visão Estéreo (PS4 Camera)** | Triangulação métrica sub-pixel (`PyrLK`), profundidade contínua nos braços, auto-pitch estéreo, Depth-Gated Silhouette em worker assíncrono (SGBM 10 Hz sem picos no loop 60 FPS) e resgate dual-eye de braços ocluídos. | Implementado |
| **Webcam USB / Integrada** | Captura assíncrona DirectShow (`LatestFrameCamera`) com pre-warming em standby e handoff instantâneo. | Implementado |
| **Phone Camera (Wi-Fi WebApp)** | Qualquer celular Android ou iOS como câmera 30/60 FPS via QR Code, TLS X.509v3 único por instalação, WSS e **Cool Mode** térmico para Android. | Implementado |
| **DualShock 4 & Compatíveis (HID)** | Driver nativo USB/Bluetooth 500+ Hz para DS4 oficial, licenciados (Hori, Nacon, Razer, Astro, Scuf) e clones (ShanWan, DragonRise) com diagnóstico de IMU `0G`. | Implementado |
| **Rastreamento 1P & 2P Duo** | MediaPipe Pose (`Lite` & `Full` embutidos offline) com memória anti-swap Re-ID, Pose NMS, silhueta indexada `JMI2` e cores distintas (P1 Azul / P2 Laranja Claro). | Implementado |
| **Cinemática & Cirurgia de Braços** | One-Euro 3D desacoplado XY/Z, `HandAnchorFilter`, `SessionBodyCache` (A-Pose auto-lock), `WristOpticalFlowTracker` (`PyrLK`) e `ArmTwoBoneIKSolver`. | Implementado |
| **Enquadramento Facial Durango Nativo** | Ancoragem nativa do rosto pelo UV exato da cabeça no esqueleto diretamente via `Legacy20.dll` / `Legacy20_x64.dll`. | Implementado |
| **Person Lock-In & Gestos** | Coasting inercial 3D/2D, assinatura HSV anti-impostor, gate anti-objetos e gesto de braço levantado (`[ENTER]`) em 1P/2P. | Implementado |
| **Interface Qt 6 (PySide6) + Dark Mode** | Painel estilo PlayStation com `SlidingStackedWidget`, Quality Presets 2×2, página `Experimental` e `Credits & Information` em janela inteira pela sidebar, **Dark Mode** completo com troca ao vivo e barra de título nativa escura no Windows, hotplug PnP `< 3 ms`, Picture-in-Picture (`[P]`) e tema sazonal de festas (`30/11`–`02/01`). | Implementado |
| **GPU Acceleration (Experimental)** | Descoberta OpenCL (NVIDIA/AMD/Intel), pipeline `UMat` fundido com **Auto-Benchmark Guard**, probe seguro de `MediaPipe Delegate.GPU`, protocolo `GPUPoseBackend` (preparado para DirectML) e telemetria `[GPU]`/`[GPU-TELEM]` + CSV. | Experimental |
| **Diagnóstico & Telemetria Local** | `session.log` rotativo com throttling (incluindo diagnósticos `[GPU]`) e `session_telemetry.csv` assíncrono (`gpu_backend`, `gpu_preproc_ms`, `infer_ms`) — 100% local, zero telemetria online. | Implementado |

---

## 1. Emulação em Memória Zero-File-Replacement (Kinect v2 & PlayStation Move)

### 1.1 Proxy Unificada `Legacy20` (`tools/legacy20_src/`)
- **Compatibilidade 32-bit e 64-bit Unificada:** Uma única base C++ compila tanto `tools/Legacy20.dll` (PE32 x86 para `Legacy.exe` / `JustDance.exe` — Just Dance Legacy 2018 Offline) quanto `tools/Legacy20_x64.dll` (PE32+ x64 para `Legacy Lab.exe` / `LegacyLab_Offline.exe`), exportando exatamente `GetDefaultKinectSensor`.
- **ABI COM Completa (Kinect SDK v2.0 / Durango):** Implementa `IKinectSensor`, `IMultiSourceFrameReader` e os 5 leitores nativos (`Color`, `Depth`, `BodyIndex`, `Body` 25 joints + `JointOrientations` em quatérnios, e `Infrared` 512×424 16-bit para o shader `ps_mumo_silhouette`), com pacer QPC de `30.000 Hz` (`TIMESPAN = tick * 333333`) e enquadramento facial nativo ancorado ao UV exato da cabeça do esqueleto (`+37,5%` de margem de zoom-out).
- **Injeção Seletiva e Segura (`sensor/kinect_emulator.py`):** Detecta processos via `Toolhelp32` (`< 0.5 ms`), realiza staging seguro em `%APPDATA%\LegacyPSCam_Sensor\tools\`, aplica patch na IAT e Delay-Import IAT usando estritamente `PAGE_READWRITE` e `PROCESS_INJECT_ACCESS`, com suporte a `SeDebugPrivilege` e diagnóstico claro de `ACCESS_DENIED`.

### 1.2 Emulação Nativa PlayStation Move ZCM2 (`tools/legacymove_src/`)
- **Proxy HID In-Process (`LegacyMove.dll` / `LegacyMove_x64.dll`):** Intercepta chamadas `SETUPAPI.dll`, `HID.DLL` e `KERNEL32.dll` no processo do jogo com passthrough transparente para dispositivos HID reais.
- **Invisibilidade em Modo Câmera:** Só é injetada quando `camera_mode == "ds4"`, garantindo que nunca apareça um sensor Kinect fantasma no modo DS4 nem um PS Move fantasma no modo câmera.
- **Feedback Bidirecional (`Local\LegacyPSMoveState`, `PSM1` 128B):** Envia IMU 6-eixos + botões 1:1 em relatórios ZCM2 de 49 bytes a 100 Hz e devolve a cor RGB da esfera e intensidade de vibração (ex.: *Gold Moves*) para a Light Bar e motores hápticos do DualShock 4.

---

## 2. Dispositivos de Captura Suportados

### 2.1 PlayStation 4 Camera (CUH-ZEY1 / CUH-ZEY2 — OV580 + Dual OV9713)
- **Backend Nativo WinUSB (`sensor/ps4_backend/`):** Captura isócrona direta em espaço de usuário a **1280×800 @ 60 FPS** (Olho Direito principal + Olho Esquerdo auxiliar estéreo), com associação guiada do INF `driver/legacy_pscam_device.inf` e upload automático/offline do firmware OV580 verificado por SHA-1 e SHA-256.
- **Fast-Shutter Dance ISP:** Configura `CT_AE_PRIORITY_CONTROL = 0` (prioridade de framerate constante), AWB e Anti-Flicker 60 Hz para eliminar *motion blur* das mãos em ambientes pouco iluminados.
- **Visão Estéreo Integrada (`sensor/stereo_matcher.py`):** Ativa por padrão na PS4 Camera, combinando triangulação sub-pixel `PyrLK` (tronco + braços com fallback adaptativo de patch `13×13 → 19×19`), auto-pitch métrico, memória de bias Estéreo→Mono, resgate dual-eye de braços ocluídos e recorte de fundo confirmado via SGBM 10 Hz (`Depth-Gated Silhouette`).
- **Fallback PSCam4Win:** Mantém suporte opcional ao leitor `FrameBusReader` (`Global\PSCam4Win{slot}.FrameBus`) para usuários que prefiram o driver legado.

### 2.2 Webcams USB e Integradas
- Captura assíncrona dedicada (`LatestFrameCamera`) com buffer atômico de profundidade 1 (`only_new=True`), negociação automática de MJPG para webcams >= 50 FPS (nunca forçado na PS4 Camera), pre-warming em standby (`~12 FPS`, `< 0.4%` CPU) e rotação em tempo real (`0°`, `90°`, `180°`, `270°` / tecla `[O]`).

### 2.3 Phone Camera via Wi-Fi WebApp (`sensor/phone_camera.py` & `assets/webapp/`)
- **Sem Aplicativo Externo:** Gera QR Code ISO/IEC 18004 puro em Python para emparelhamento instantâneo em navegadores Android e iOS via HTTPS/WSS local.
- **Segurança TLS por Instalação (`sensor/tls_manager.py`):** Gera chave RSA-2048 exclusiva em `%APPDATA%\LegacyPSCam_Sensor\tls\device_key.pem` e certificado X.509v3 multi-IP SAN (`TLSv1.2+`, 365 dias).
- **Resiliência de Rede & Firewall:** Prioriza adaptadores físicos Wi-Fi/Ethernet acima de VPNs/adapters virtuais, oferece seletor de IP no card do QR Code e botão `Allow Firewall` sob demanda.
- **Cool Mode Térmico (Android):** Ativo por padrão no Android com teto de encode `480×360`, Auto-Dim após 15 s, governador térmico adaptativo (`24 → 20 → 15 FPS`), Standby Frio desligando o `MediaStream` após 25 s ociosos e aviso visual reativo de orientação horizontal.

### 2.4 DualShock 4 & Controles Compatíveis (`sensor/ds4_controller.py`)
- Driver HID nativo (USB e Bluetooth, reports `0x01` e `0x11` com CRC-32) compatível com Sony DS4, controles licenciados (Hori, Nacon, Razer, Astro, Scuf) e réplicas/clones (ShanWan, DragonRise).
- Pegada vertical ergonômica ("joinha") alinhada via rotação própria 3D `(move_x, move_y, move_z) = (+ds4_x, -ds4_z, +ds4_y)`, auto-calibração de zero-bias do giroscópio em repouso, travamento de escala IMU e alerta visual imediato de sensor IMU congelado (`0G`).

---

## 3. Motor de Rastreamento Corporal e Visão Computacional

- **Modelos MediaPipe Offline:** Empacota localmente `models/pose_landmarker_lite.task` (perfis **Performance** e **Balanced**) e `models/pose_landmarker_full.task` (perfil **High**), com inferência sempre sobre o frame bruto não-espelhado e timestamps estritamente monotônicos (`capture_ts`).
- **Cinemática de Alta Precisão (`sensor/pose_filters.py`, `sensor/calibration.py`, `sensor/body_cache.py`):**
  - `HandAnchorFilter` com centro de palma (`INDEX + PINKY`) e guardas contra estiramento/colapso do punho, além de roll real de palma e estimativa de `HandState` (`Open`/`Closed`/`Lasso`/`Unknown`) no canal Durango `JDB2`.
  - `AdaptiveSmoother` (One-Euro 3D contínuo em tempo com compensação de `dt`, damping desacoplado XY/Z, supressão de Z-flips monoculares de 1 frame, boost de ataque *jerk* em golpes secos, phase-lead adaptativo universal por `capture_ts` em 30/60 FPS, continuidade de giros 360°, âncora de oclusão no referencial dos ombros e separação de camadas em cruzamentos frontais).
  - `SkeletonCalibrator` multi-tier (`full_body`, `flexible_torso`, `upper_body`) com `CameraSpaceXTracker`, `CameraSpaceYTracker` (Floor-Plane Lock para saltos e agachamentos), `apply_slot_snap` contínuo e **memória de sala fixa** (auto-save de `camera_pitch_deg` e `floor_y_norm` por câmera com re-adaptação automática caso a câmera mude de lugar).
  - `SessionBodyCache` efêmero por sessão com A-Pose auto-lock, Soft Rigid-Limb Solver e assinatura HSV pele/camiseta continuamente revalidada.
- **Cirurgia de Braços Pós-MediaPipe (`sensor/arm_surgery.py`):**
  - `WristOpticalFlowTracker`: fluxo óptico `PyrLK` com validação forward-backward desfazendo trocas `Left ↔ Right` e sustentando pulsos sob *motion blur*.
  - `ArmTwoBoneIKSolver`: reconstrução analítica 3D do cotovelo pela Lei dos Cossenos quando a confiança cai ou o plano articular falha.
- **2 Players Duo & Anti-Fantasmas (`sensor/player_slot.py`, `sensor/player_reid.py`):** Rastreamento simultâneo de 2 dançarinos com `num_poses=3`, Pose NMS anti-duplicatas, `StaticBackgroundRejector` (supressão de reflexos/TV/pôsteres congelados e zonas de exclusão configuráveis sem jamais derrubar P1 solo parado), associação por memória de aparência/trajetória anti-swap, coasting de aglomeração (`650 ms`), isolamento de silhueta anti-engolimento e canais `JDP2`/`JDB2`/`JMI2`.
- **Person Lock-In & Gestos (`sensor/person_lock.py`, `sensor/gesture_detector.py`):** Coasting inercial, gate multi-camada anti-objetos em sala vazia, auto-calibração de brilho/contraste por ROI do corpo em contraluz e gesto de braço levantado (`[ENTER]`) independente para P1/P2.

---

## 4. Interface Gráfica, Performance & Diagnóstico

- **Painel PlayStation em Qt 6 (`ui/`):** Arquitetura MVP (`ui/controllers/`, `ui/pages/`, `ui/mixins/`) com barra lateral de dispositivos, grade 2×2 de **Quality Presets** (**Performance**, **Balanced [RECOMMENDED]**, **High**, **Custom**) e controles manuais (`Tracking Model`, `Tracking Detail`, `Body Silhouette`, `Dancer Lock`), botão **Experimental** na barra lateral (tela em janela inteira com **Dark Mode** ao vivo persistido em `config.json`), página **Credits & Information** e tema festivo automático na inicialização entre `30/11` e `02/01`.
- **Janela de Rastreamento & Atalhos (`sensor/tracking_overlay.py`, `sensor/tracking_session.py`):**
  - Silhueta sombreada com contorno neon, esqueleto estilo Kinect v2 (incluindo nó de pescoço e indicadores sutis de detecção de pulso, palma e dedos/estado da mão), anel radial de progresso do gesto `[ENTER]` e cápsulas translúcidas de HUD.
  - Atalhos ao vivo: `[C]` Recalibrar, `[H]` Ciclar HUD, `[D]` Overlay Debug Espacial, `[P]` Picture-in-Picture Always-On-Top, `[O]` Rotacionar câmera, `[Q/ESC]` Encerrar.
- **Desempenho em Gameplay:** Timer de alta resolução `1 ms` no Windows, proteção contra EcoQoS do Windows 11 (`HIGH_PRIORITY_CLASS` + `ProcessPowerThrottling` desativado), pausa automática do overlay OpenCV quando minimizado e buffers pré-alocados para manter 60 FPS estáveis.
- **Armazenamento & Diagnóstico Local:** Preferências e logs centralizados em `%APPDATA%\LegacyPSCam_Sensor\` (ou modo portátil via `portable.txt` / `--portable`), com rotação automática (`session.log` / `session_previous.log`) e telemetria CSV assíncrona local.

---

## Roadmap Futuro

1. **Modo Background / Headless (`--no-gui`):** Opção para desativar a janela de prévia OpenCV `cv2.imshow()`, dedicando 100% da CPU/GPU ao jogo em máquinas modestas.
2. **Controle Estético do LED Vermelho da PS4 Camera (`CUH-ZEY2` / OV580):** Acender o LED frontal vermelho durante sessões ativas via GPIO USB proprietário do OV580 (aguarda captura `usbmon` em console PS4/PS5 físico).
