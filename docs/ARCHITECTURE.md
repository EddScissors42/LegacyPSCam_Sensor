# 🏛️ Arquitetura do Sistema — Legacy PSCam Sensor

Este documento descreve detalhadamente a arquitetura do **Legacy PSCam Sensor**, a separação de responsabilidades entre seus módulos, o fluxo de dados em tempo real e o relacionamento com o hardware da **PlayStation 4 Camera** e com o processo do **Just Dance PC**.

---

## 🧩 Visão Geral da Arquitetura

O sistema é baseado em uma **arquitetura modular em pacotes**, onde cada etapa do processamento de vídeo, inteligência artificial, cinemática, interface de usuário e comunicação entre processos opera de forma isolada e desacoplada:

```
LegacyPSCam_Sensor/
├── main.py                     # Ponto de entrada (CLI dispatcher e inicializador)
├── test_suite.py               # Suíte de testes automatizados isolados (19/19 suítes integradas + tests/; --only, --module, --list)
├── tests/                      # 85 suítes modulares unittest (tests/test_*.py: tracking_math, controllers_and_cli, audit_fixes, lan_wss, skalitz_isolation, critical_audit_fixes, hardening_and_debt_fixes, ...)
├── config.json                 # Template local de configurações (persistência real em %APPDATA%)
├── packaging/                  # Empacotamento PyInstaller (--onefile / --onedir)
│   ├── legacy_pscam_sensor.spec
│   └── rthook_mediapipe.py
├── docs/                       # Documentação técnica e THIRD_PARTY_NOTICES.md
├── assets/                     # Recursos visuais, fontes, templates WebApp e driver INF
│   └── driver/
│       └── legacy_pscam_device.inf # Pacote INF associando o WinUSB.sys nativo da Microsoft à PS4 Camera
├── skalitz/                    # Pacote Autônomo do Skalitz Tracking Engine (0 mediapipe, 0 pose_backends, 0 PySide6/ui, 0 sensor, 0 Win32)
│   ├── __init__.py             # API pública com PEP 562 lazy-loading (re-exporta ENGINE_VERSION de version.py)
│   ├── types.py                # Contratos neutros: RawPoseDetection, PoseBackend, PoseBackendFactory, protocolos opcionais de capacidades e helpers de sondagem
│   ├── logging_bridge.py       # Ponte de logs injetável (set_logger_sink, log_event, log_throttled)
│   ├── overlay.py              # Prévia no visual do Kinect Studio (fundo cinza, esqueleto colorido pelo TrackingState publicado), silhueta e HUD
│   ├── engine/                 # Orquestração interna do motor de rastreamento
│   │   ├── tracker.py          # SkalitzTracker / PoseTracker (orquestração 1P–4P, exige backend= ou backend_factory=, warm re-acquire, relay FIFO e diagnósticos)
│   │   ├── crop_scheduler.py   # Mixin de recortes 2P/3P/4P, partner rescue, close-dancer padding e remapeamento de crops
│   │   ├── game_slots.py       # Mixin de admissão no jogo (2P–4P), liberação de duplicatas e mapeamento estável de slots Kinect v2
│   │   ├── second_player_probe.py # Mixin da sonda de novo dançarino (2P–4P), memória de fantasmas parados e modo idle
│   │   ├── player_slot.py      # Estado por jogador (PlayerSlotState), MaskBuildJob / compose_mask_jobs, 25 joints Durango e JMI2
│   │   ├── async_pipeline.py   # Pipeline multi-core (FrameBufferPool Zero-Copy, AsyncPoseWorker c/ Relay FIFO de N workers (1P e 2P com um dançarino), AsyncBridgeImageWorker c/ Mask Offload & Ping-Pong, AsyncGPUCameraWorker)
│   │   ├── silhouette_process.py # Processo filho opcional para silhuetas "accurate" fora do GIL usando SilhouetteMaskBuilder
│   │   └── gpu_accelerator.py  # GPU Camera Assist (5ª thread OpenCL auxiliar leve com Eco Cap iGPU, Contention Guard e hook GPUPoseBackend)
│   ├── kinematics/             # Cinemática, Durango 25-joint, calibração métrica, guardas de braço e filtros anti-jitter
│   │   ├── durango_body25.py   # Construtor Kinect v2 / Durango 25 joints, quatérnios de palma e HandState
│   │   ├── confidence_hold.py  # Segura a confiança publicada das articulações em quedas curtas (último passo antes do jogo)
│   │   ├── landmarks.py        # Índices canônicos dos 33 landmarks MediaPipe, KINECT_CONNECTIONS e helpers avg/lerp
│   │   ├── arm_guards.py       # Mixin de guardas de braço (torso frame, giros 360°, anti-emaranhamento, oclusão traseira e spikes)
│   │   ├── pose_filters.py     # HandAnchorFilter e classe base AdaptiveSmoother (guardas de braço e preview 2D; apply 3D legado fora do app)
│   │   ├── small_space.py        # Small Space Assist: completa braços, quadril e pernas cortados pela borda da imagem
│   │   ├── skeleton_estimator.py # Estimador único sempre ativo (UnifiedSkeletonEstimator): incerteza, ossos, limites e previsão
│   │   ├── calibration.py      # Calibração métrica 3-tier (SkeletonCalibrator + fusão estéreo por incerteza), CameraSpaceX/YTracker e SlotSnap
│   │   ├── arm_surgery.py      # Cirurgia de braços pós-detecção (PyrLK Optical Flow c/ Motion-Blur Hand Assist + utilitário ArmTwoBoneIKSolver)
│   │   ├── body_cache.py       # Aprendizado contínuo efêmero de proporções ósseas e Soft Rigid-Limb Solver
│   │   └── tuner_flow.py       # Motor puro/isolado do Skalitz Tuner v2 (parede passiva ~body_mask, Canto→Centro estilo Kinect e Varredura Livre 11x7)
│   └── vision/                 # Visão computacional, estéreo, Re-ID e gestos (puro, sem Win32)
│       ├── body_mask.py        # SilhouetteMaskBuilder, geometria pura da máscara anatômica 320x240 e projeção 2D de 25 joints
│       ├── stereo_matcher.py   # Motor de Visão Estéreo (Retificação, Triangulação Esparsa 3D e Máscara Densa)
│       ├── person_lock.py      # Subsistema modular Person Lock-In (InertialCoastingFilter, DancerIdentityLock)
│       ├── player_reid.py      # Memória de identidade anti-swap (AppearanceSignature, MultiPlayerAssociator), StaticBackgroundRejector e Pose NMS
│       └── gesture_detector.py # FSM pura do gesto de braço levantado (ENTER em 1P e 2P, callbacks Win32 injetáveis)
├── pose_backends/              # Camada Pluggável de Backends de Inferência de Pose
│   ├── __init__.py             # Factory create_pose_backend() (MediaPipe Pose Landmarker)
│   └── mediapipe/              # ÚNICO pacote autorizado a importar o SDK mediapipe
│       ├── __init__.py         # Exports do backend MediaPipe
│       ├── backend.py          # MediaPipePoseBackend (VIDEO num_poses=1/2 + Parallel 2P crop workers -> RawPoseDetection; landmarkers extras criados em segundo plano)
│       └── model_manager.py    # Gerenciador persistente de modelos .task em %APPDATA%\models (SHA-256 + download sob demanda)
├── sensor/                     # Camada de Hardware, IPC, Sessão e Rede (enxuta)
│   ├── __init__.py             # Exports unificados da API (inclui re-exports PEP 562 de skalitz/ e pose_backends/)
│   ├── session_logger.py       # Subsistema de log de sessão e telemetria de dança (CSV thread-safe e diagnóstico)
│   ├── single_instance.py      # Trava de instância única (mutex nomeado) + evento que traz a cópia aberta para frente
│   ├── ps4_backend/            # Backend Próprio em Espaço de Usuário (WinUSB) para PlayStation 4 Camera
│   │   ├── __init__.py         # Exports públicos do backend nativo
│   │   ├── constants.py        # IDs USB (0580/058A/058B), hashes SHA-1/SHA-256 e geometrias ISP
│   │   ├── winusb_bindings.py  # Bindings ctypes para winusb.dll, cfgmgr32.dll e Overlapped I/O
│   │   ├── firmware_manager.py # Cache, download HTTPS, validação SHA-1/SHA-256 e upload USB de 512B
│   │   ├── usb_device.py       # Ciclo de vida USB (Interfaces 0 e 1, Probe/Commit UVC, Auto-Exposure)
│   │   ├── frame_streamer.py   # Anel isócrono de 8 URBs (EP 0x81), depacketizer, demux de olhos e reconexão com espera crescente (0,4–5 s)
│   │   ├── diag.py             # ps4_log: mensagens do backend no console e no session.log (repetidas limitadas)
│   │   └── driver_installer.py # Verificação PnP, assinatura local PKI + pnputil /scan-devices, wdi-simple e download sob demanda do Zadig
│   ├── camera_manager.py       # Descoberta, máquina de estados PS4 Camera e fachada de re-export
│   ├── camera_devices_win32.py # Listas de câmeras do Media Foundation e do DirectShow (ctypes/COM, sem abrir câmera) e chaves de privacidade
│   ├── camera_win32.py         # Interop Win32 ctypes (CfgMgr32 PnP <3ms, SetupAPI ~3ms, Toolhelp32 e UAC)
│   ├── gesture_win32.py        # Callbacks Win32 isolados para gesto de braço levantado (SendInput ENTER e detecção de janela/processo)
│   ├── framebus_reader.py      # Leitor IPC seqlock de memória compartilhada PSCam4Win (FrameBus YUY2 -> BGR)
│   ├── camera_capture.py       # LatestFrameCamera: captura assíncrona multi-backend com event-wakeup, MSMF->DSHOW fallback e USB stall recovery
│   ├── lan_wss.py              # Primitivas compartilhadas de transporte LAN HTTPS/WSS, validação de Origin e codec RFC 6455 (usado por phone_camera, phone_controller, webapp/server e webapp/legacylab_bridge)
│   ├── phone_camera.py         # Servidor WebApp HTTPS/WSS para câmera de smartphone via Wi-Fi (:8443)
│   ├── phone_controller.py     # Servidor WebApp HTTPS/WSS para Phone Controller (IMU iOS/Android -> PS Move ZCM2, :8444)
│   ├── qr_encoder.py           # Codificador QR Code ISO/IEC 18004 puro em Python (GF(256) + Pillow)
│   ├── tls_manager.py          # Gerador de certificados TLS X.509v3 autoassinados em ASN.1 DER puro (chaves 0o600 em POSIX)
│   ├── psmove_shared_memory.py # Ponte IPC seqlock (Local\LegacyPSMoveState, PSM1 128B) e codificador ZCM2 49B
│   ├── telemetry_benchmark.py  # Utilitários de benchmark comparativo de telemetria CSV e alinhamento temporal
│   ├── ds4_controller.py       # Driver Bluetooth/USB HID nativo DualShock 4 (500+ Hz, IMU -> PS Move ZCM2, RGB & vibração)
│   ├── kinect_emulator.py      # Emulador in-memory de Kinect v2 / Durango (Legacy20*.dll) e PS Move (LegacyMove*.dll) com revalidação SHA-256 antes do LoadLibraryW
│   ├── kinect_shared_memory.py # Driver IPC singleton KinectBridge com locks isolados pose/imagem (JDB2, JMI1/2, JXC1)
│   ├── ipc_names.py            # Nome efetivo de cada canal: o do contrato, ou com sufixo de teste (LEGACYPSCAM_IPC_NAMESPACE)
│   ├── cpu_scheduler.py        # Escalonador anti-contenção Windows (detecção P/E-cores, prioridade por thread e afinidade de threads auxiliares)
│   ├── tracking_session.py     # Orquestrador da sessão de câmera multi-thread (_CameraTrackingSession + SkalitzTracker + workers IPC/GPU)
│   ├── preview_window.py       # Janela de preview OpenCV/Win32 (PiP HWND_TOPMOST, ícones multi-resolução, visibilidade e timer 1ms/QoS)
│   ├── session_telemetry.py    # Telemetria de sessão, referência passiva IMU do celular (energy_scale) e persistência de calibração de sala
│   ├── controller_sessions.py  # Sessões dedicadas de controle de movimento (DualShock 4 HID e Phone Controller -> PS Move ZCM2)
│   ├── update_checker.py       # Verificador assíncrono de releases estáveis no GitHub (/releases/latest, extração de assets & changelog)
│   ├── auto_updater.py         # Motor de Auto-Update in-app (SHA-256 obrigatório, anti-Zip-Slip, swap atômico .bak + relançamento onefile/onedir)
│   └── config_manager.py       # Gerenciamento de configurações e resolução de caminhos (%APPDATA% / logs / portable)
├── ui/                         # Pacote da Interface Gráfica
│   ├── __init__.py             # Exporta LegacySensorGUI, UIPagesMixin, widgets reutilizáveis e launch_app
│   ├── gui_qt.py               # Casca principal da janela em PySide6 / Qt 6 (sinais, layout base, pixmaps e ciclo de vida)
│   ├── loading_window.py       # Janela de carregamento (primeira a abrir; não importa nada pesado)
│   ├── update_dialog.py        # Modal limpo de Auto-Update (notas da versão, barra de progresso MB/% e Download & Install)
│   ├── pages/                  # Pacote declarativo das 5 telas Qt 6 (UIPagesMixin + ExperimentalPage)
│   │   ├── __init__.py         # Combina os 4 mixins de aba + exporta ExperimentalPage e helpers (_create_scroll_page, _create_reload_button)
│   │   ├── video_page.py       # Página 0: Video Settings (PS4 Camera, Webcam, Phone Camera QR e Display Options)
│   │   ├── tracking_page.py    # Página 1: Quality Presets (Performance/Balanced/High/Custom) e controles manuais de Tracking e o seletor **Webcam Players** 1P/2P (só com a webcam; PS4 Camera até 4P, Phone Camera 1P)
│   │   ├── ds4_page.py         # Página 2: DualShock 4 Controller Settings (com cartão PlayStation Move Emulator ZCM2)
│   │   ├── phone_ctrl_page.py  # Página 3: Phone Controller Settings (QR Code HTTPS/WSS, sensibilidade, feedback e acelerômetro 3D)
│   │   ├── experimental_page.py# Aba Experimental embutida em Settings (Dark Mode & GPU Acceleration)
│   │   └── settings_page.py    # Tela unificada Settings em janela inteira (root_stack índice 1: General, Experimental, About)
│   ├── styles.py               # Construtor centralizado da folha de estilos QSS (Light & Dark Mode)
│   ├── mixins/                 # 6 mixins modulares de apresentação e handlers de eventos da janela Qt 6
│   │   ├── __init__.py         # Exports unificados dos 6 mixins da interface
│   │   ├── device_readout.py   # UIDeviceReadoutMixin (readouts ao vivo de DS4, PS Move Emulator, Phone Camera e Phone Controller)
│   │   ├── camera_handlers.py  # UICameraHandlersMixin (modos, abas, PS4 Camera state, Webcam e presets)
│   │   ├── phone_handlers.py   # UIPhoneHandlersMixin (Phone Camera QR, IP LAN, Firewall e desconexão)
│   │   ├── phone_ctrl_handlers.py # UIPhoneCtrlHandlersMixin (Phone Controller QR, IP LAN, Firewall, sensibilidade e status via DeviceController)
│   │   ├── ds4_handlers.py     # UIDS4HandlersMixin (DualShock 4, sincronia Light Bar/Rumble PS Move e Logs)
│   │   └── tracking_handlers.py   # UITrackingHandlersMixin (calibração, 2P, download de modelos AI e Start/Stop)
│   ├── widgets.py              # Componentes Qt 6 reutilizáveis (SlidingStackedWidget, DeviceNavCard, CalibPresetCard, SettingBlock)
│   ├── theme.py                # Paleta de cores, tipografia e Quality Presets (Performance, Balanced [RECOMMENDED], High, Custom)
│   ├── icons.py                # Gerador e renderizador de ícones vetoriais e supersampled
│   ├── tray.py                 # Ícone da bandeja do Background Mode (Idle/Tracking, Open/Start/Stop/Quit)
│   └── controllers/            # Camada de Controle Desacoplada (MVP / Controller Facade)
│       ├── __init__.py         # Exports unificados da camada de controle
│       ├── app_controller.py   # SensorAppController (fachada central QObject que coordena a aplicação)
│       ├── camera_controller.py# CameraController (descoberta PnP, warm-up assíncrono, standby throttling)
│       ├── device_controller.py# DeviceController (Phone Camera HTTPS/WSS, Phone Controller HTTPS/WSS, DS4 HID/Bluetooth e readout PS Move ZCM2)
│       └── session_controller.py# SessionController (orquestrador do loop de rastreamento, Kinect/PS Move daemon e IPC)
├── assets/                     # Recursos visuais e mídias
│   ├── icons/                  # Ícones SVG/PNG, app_icon.ico, loading.png (janela de carregamento) e splash.png (a mesma imagem para o .exe)
│   ├── fonts/                  # Fontes TTF (Kanit, InterTight, NationalPark)
│   ├── sfx/                    # SFX funcional de gameplay (`gold_move.mp3`, servido em Base64 para cue de Gold Move no iOS Safari)
│   └── webapp/                 # Templates HTML5/CSS/JS dos WebApps antigos (`mobile_webapp.html`, `phone_controller.html`, `expired_session.html`)
├── webapp/                     # WebApp novo (WebApp Controller do Legacy Lab), isolado do resto: usa sensor/, sensor/ nunca o importa
│   ├── __init__.py             # STATIC_DIR, load_static() e exports preguiçosos (PhoneWebAppServer, get_phone_webapp_server, ...)
│   ├── server.py               # Servidor HTTPS/WSS unificado 6 slots (:8445), embute a Skalitz JS na página, gravador de pose
│   ├── legacylab_bridge.py     # Descoberta UDP :6000 e cliente WebSocket nativo para Legacy Lab.exe (sem injeção de DLL)
│   └── static/
│       ├── phone_webapp.html   # Página do celular (Hand Tracking + Camera Tracking)
│       └── skalitz_js/         # Skalitz JS (Lite): core.js, imm.js, body.js, guards.js, engine.js (embutidos na página pelo servidor)
├── models/
│   └── pose_landmarker_full.task  # Modelo MediaPipe Pose Full AI (embutido offline para todos os perfis)
└── tools/
    ├── build_dlls.py              # Script unificado de compilação C++ (ziglang) e verificação PE/exports (x86 + x64)
    ├── replay_kinematics.py       # CLI offline de regressão cinemática (30/60 FPS) e análise de session_telemetry.csv
    ├── skalitz_studio.py          # Skalitz Studio: núcleo do visualizador local de desenvolvimento (RGB+esqueleto, profundidade, ambiente 3D girável, radar, telemetria, estabilizador do ambiente); fora do build
    ├── skalitz_studio_qt.py       # Interface PySide6 do Skalitz Studio no layout do Kinect Studio 2.0 (câmera e tracker numa thread de trabalho)
    ├── skalitz_studio_launcher.cs # Lançador C#/.NET 4 compilado em "SkalitzStudio.exe" na raiz (abre o Studio sem console)
    ├── build_studio_launcher.py   # Recompila SkalitzStudio.exe com o csc.exe do Windows
    ├── skalitz_tuner.py           # Skalitz Tuner (standalone, exclusivo PS4 Camera): fluxo sem Sala Vazia (parede passiva ~body_mask, Canto→Centro estilo Kinect e Varredura Livre 11x7 "Pinte o Chão"); fora do build
    ├── tuner_home.py              # Telas de abertura do Tuner: início com dois cartões, tutorial, aviso de câmera, linha de progresso e FadeStack (não conhecem câmera nem calibrador)
    ├── tuner_walk_stage.py        # Etapa canto -> centro do Tuner, desenhada sobre a cena 3D
    ├── tuner_scene.py             # Toca as imagens prontas da cena (sala, TV e boneco) com cache pequeno e transições
    ├── tuner_avatar/              # Gerador offline da cena (model, pose, clips, scene, render, build) e tuner_scene.zip
    ├── skalitz_tuner_launcher.cs  # Lançador C#/.NET 4 compilado em "SkalitzTuner.exe" na raiz (abre o Tuner sem console)
    ├── build_tuner_launcher.py    # Recompila SkalitzTuner.exe com o csc.exe do Windows
    ├── Legacy20.dll               # DLL proxy Kinect v2 / Durango de 32 bits injetada em memória (Legacy.exe / Legacy 2018)
    ├── Legacy20_x64.dll           # DLL proxy Kinect v2 / Durango de 64 bits injetada em memória (Legacy Lab / Offline)
    ├── legacy20_src/              # Código-fonte C++ unificado, kinect20_abi.h e legacy20.def (Kinect SDK v2.0 x86 + x64)
    ├── LegacyMove.dll             # DLL proxy PlayStation Move ZCM2 de 32 bits injetada em memória (Legacy.exe)
    ├── LegacyMove_x64.dll         # DLL proxy PlayStation Move ZCM2 de 64 bits injetada em memória (Legacy Lab / Offline)
    ├── legacymove_src/            # Código-fonte C++ e legacymove.def da LegacyMove.dll / LegacyMove_x64.dll
    └── get_cameras.ps1            # Script PowerShell auxiliar para enumeração de câmeras WinRT
```

```mermaid
flowchart TD
    subgraph HARDWARE_LAYER["Camada de Entrada (Hardware)"]
        PS4CAM["PlayStation 4 Camera\n(OV580 Stereo @ 60 FPS)"]
        WEBCAM["Webcam USB / Integrada\n(UVC DirectShow)"]
        NATIVE_BACKEND["sensor.ps4_backend\n(Native WinUSB User-Space Engine)"]
        PS4CAM -->|USB 3.0 Isoch EP 0x81| NATIVE_BACKEND
    end

    subgraph INGESTION_LAYER["Camada de Ingestão e Captura (sensor/camera_manager.py)"]
        CAM_MGR["sensor.CameraManager\n(LatestFrameCamera)"]
        NATIVE_BACKEND -->|YUY2 -> BGR (Olho Direito Padrão)| CAM_MGR
        WEBCAM -->|BGR / DirectShow| CAM_MGR
    end

    subgraph BACKEND_LAYER["Camada de Inferência (pose_backends/mediapipe/)"]
        MP_BACKEND["pose_backends.mediapipe.MediaPipePoseBackend\n(Único consumidor do SDK MediaPipe)"]
        CAM_MGR -->|Frame BGR Bruto| MP_BACKEND
    end

    subgraph VISION_LAYER["Skalitz Tracking Engine (skalitz/)"]
        POSE_ENGINE["skalitz.engine.SkalitzTracker\n(Backend-Agnostic via PoseBackend)"]
        ANCHOR["HandAnchorFilter\n(Extrapolação de Antebraço)"]
        CALIBRATOR["SkeletonCalibrator\n(Inversão X + Normalização + Fusão Estéreo)"]
        SMOOTHER["UnifiedSkeletonEstimator\n(Kalman multi-modelo + Ossos + Previsão)"]
        MASK_GEN["build_body_mask\n(Segmentação Anatômica)"]
        
        MP_BACKEND -->|RawPoseDetection| POSE_ENGINE
        POSE_ENGINE --> ANCHOR
        ANCHOR --> CALIBRATOR
        CALIBRATOR --> SMOOTHER
        POSE_ENGINE --> MASK_GEN
    end

    subgraph IPC_LAYER["Camada de IPC (sensor/kinect_shared_memory.py)"]
        BRIDGE["sensor.KinectBridge"]
        MEM_POSE["Local\\LegacyWebcamKinectBody25\n(4976B / JDB2)"]
        MEM_IMG["Local\\LegacyWebcamKinectImage\n(1.3MB / JMI1 & JMI2)"]
        MEM_COACH["Local\\LegacyWebcamKinectCoachX\n(28B / JXC1)"]
        
        SMOOTHER -->|25 Joints Kinect v2| BRIDGE
        MASK_GEN -->|Máscara do Jogador| BRIDGE
        CAM_MGR -.->|Frame BGRA| BRIDGE
        
        BRIDGE --- MEM_POSE
        BRIDGE --- MEM_IMG
        BRIDGE --- MEM_COACH
    end

    subgraph GAME_LAYER["Camada do Jogo"]
        DLL["Kinect20.dll -> Legacy20*.dll\n(Proxy COM Durango x86/x64 no jogo)"]
        GAME["Just Dance PC\n(Legacy 2018 & Legacy Lab)"]
        MEM_POSE -->|IBodyFrameReader / JDB2| DLL
        MEM_IMG -->|IColor / IBodyIndex / IInfrared| DLL
        DLL --> GAME
    end

    subgraph UI_LAYER["Camada de Apresentação (ui/ e assets/)"]
        GUI["ui.LegacySensorQtGUI\n(PySide6 / Qt 6 PlayStation Theme)"]
        OVERLAY["skalitz.overlay.TrackingOverlay\n(Silhueta, Contorno e HUD)"]
        ASSETS["assets/icons/\n(Ícones Vetoriais)"]
        CAM_MGR -.->|Frame Espelhado| OVERLAY
        MASK_GEN -.->|Máscara Espelhada| OVERLAY
        CALIBRATOR -.->|Coordenadas 2D| OVERLAY
        ASSETS -.-> GUI
    end
```

---

## 📦 Responsabilidades dos Módulos

### 1. `main.py` — Despachante e Ponto de Entrada
- **Responsabilidade:** Inicialização da aplicação, parsing de parâmetros da linha de comando (`--version`, `--portable`, `--start`, `--mode`, `--camera`) e carregamento da GUI (com aplicação de `cli_overrides`) ou da sessão de rastreamento direto.
- **Relações:** Instancia `ConfigManager` e aciona `ui.launch_app(cli_overrides=...)` ou `tracking_session.py`.

### 2. `gui_qt.py`, `ui/mixins/` e `ui/pages/` — Interface do Usuário (Painel de Controle PlayStation em Qt 6)
- **Responsabilidade:** Interface visual moderna desenvolvida em **PySide6 (Qt 6)**, dividida entre a casca principal da janela (`gui_qt.py`), os 6 mixins de eventos e readouts (`ui/mixins/`), o pacote declarativo de páginas (`ui/pages/`: `video_page.py`, `tracking_page.py`, `ds4_page.py` e `phone_ctrl_page.py` expostos via `UIPagesMixin`, além de `settings_page.py` em janela inteira no `root_stack` unificando as 3 abas **General**, **Experimental** via `experimental_page.py` e **About** via `credits_dialog.py`) e os componentes reutilizáveis (`widgets.py`, incluindo `SettingBlock`). Conta com animações fluidas de transição (`SlidingStackedWidget`), layout dividido com barra lateral estilizada de seleção dos 5 dispositivos (PlayStation 4 Camera, Webcam Padrão, DualShock 4, Phone Camera e Phone Controller), abas superiores centralizadas ("Video Settings", "Tracking", "Controller Settings"), paleta PlayStation com **Light Mode e Dark Mode ao vivo** (incluindo barra de título nativa escura via DWM no Windows 10/11), cards com bordas sutis e ícones vetoriais anti-aliased. Permite selecionar entre os 4 Quality Presets de rastreamento (**Performance**, **Balanced [RECOMMENDED]**, **High** e **Custom** ativado automaticamente ao alterar qualquer controle manual de `Tracking Detail`, `Body Silhouette` ou `Dancer Lock`), conta com calibração automática, cartão **Just Dance Motion Link (PlayStation Move ZCM2)** integrado para DualShock 4 e Phone Controller, e botão único **Settings** (ícone `dots.png`) no rodapé da barra lateral abrindo a janela cheia de configurações com 3 abas (**General** com *Display Stats Overlay*, *Open Logs Folder* e *Check for Updates*; **Experimental** com *Dark Mode* e *GPU Assist*; e **About** com créditos e versões de runtime).
- **Guardas de Plataforma & Carregamento Preguiçoso (`PlatformCapabilities` / `_ensure_play_space_wizard`):** A janela lê dinamicamente `sensor.platform_support.CAPABILITIES` para ocultar recursos exclusivos do Windows (cards de PS4 Camera, DualShock 4 e o cartão de manutenção de driver WinUSB em *Settings → General*) e fazer fallback automático do modo inicial em plataformas como macOS. Além disso, `PlaySpaceWizardPage` só é importada e instanciada sob demanda quando `play_space_calibration_enabled()` está ativo, mantendo o startup enxuto.
- **Ciclo de Vida do Driver e Hotplug Reativo:** Monitora a cada 1.0 segundo o hardware PnP e o ciclo de vida da PS4 Camera (`NOT_INSTALLED`, `DISCONNECTED`, `DRIVER_STOPPED`, `BOOTLOADER_UPLOADING`, `WAITING_VCAM`, `READY`).
- **Threading Não-Bloqueante:** Tanto a enumeração de câmeras do OpenCV quanto o desligamento de câmeras pré-aquecidas em standby (`CameraController.cancel_warmup(sync=False)` com thread `CameraPrewarmCloser` serializada) e a sessão de rastreamento executam em threads assíncronas dedicadas, mantendo a janela do Qt 6 totalmente fluida a 60 FPS e sem congelamentos ao trocar de modo (ex.: `Webcam → DualShock 4` ou `Phone Camera`).

- **Abertura (`ui/loading_window.py`, `launch_app`):** a primeira coisa na tela é uma janela branca, no tamanho e lugar da janela principal, com a logo cinza e `Loading...`. Para isso `sensor/__init__.py` e `ui/__init__.py` carregam tudo sob demanda (PEP 562): `cv2`, `numpy`, PIL e o menu só entram depois que ela aparece. `_load_engine` importa a camada de sensores e grava o cabeçalho do log numa thread auxiliar, com a janela respondendo; depois `LoadingWindow.reveal` põe o menu exatamente no mesmo lugar, com a mesma imagem por cima, que some em 220 ms. Fechar a janela durante o carregamento encerra o app. No `.exe` de arquivo único, a splash do PyInstaller desenha essa mesma janela enquanto descompacta (`LoadingWindowSplash` no `.spec`) e a do app abre por cima. No Modo Segundo Plano aparece só o ícone da bandeja. As duas imagens vêm de `tools/generate_splash.py`.

### 3. `camera_manager.py`, `camera_win32.py`, `framebus_reader.py` e `camera_capture.py` — Subsistema de Câmera e Captura Assíncrona
- **Classe `LatestFrameCamera` (`camera_capture.py`, re-exportada por `camera_manager.py`):** Executa um loop contínuo de captura de quadros em thread separada com um buffer atômico de profundidade 1 e contador monotônico de sequência (`frame_seq`). Com `read(only_new=True)`, o loop de rastreamento consome apenas quadros de hardware inéditos, eliminando 100% do reprocessamento de frames duplicados quando o loop roda mais rápido que a câmera.
- **Despertar do Relay e Silêncio da Câmera (`wake_waiters()`, `AsyncPoseWorker.CAMERA_STALL_S`):** o término de uma inferência acorda a espera por novo frame, e a pose é publicada sem aguardar o próximo quadro. Após `0,75 s` sem frames, o worker publica uma única vez "não rastreado", pois a DLL não verifica a idade do último corpo.
- **Leitura Direta do FrameBus com Bypass DirectShow (`FrameBusReader` em `framebus_reader.py`):** Conecta-se diretamente à memória compartilhada `Global\PSCam4Win{slot}.FrameBus` para ler frames `YUY2` sem cópias intermediárias. Quando o `FrameBus` já está ativo e transmitindo, o `LatestFrameCamera._open_and_negotiate()` ignora a negociação de 1 a 2 segundos da câmera virtual DirectShow (`cv2.VideoCapture`) e inicia a captura imediatamente, mantendo o DirectShow apenas como fallback preguiçoso (*lazy fallback*).
- **Snapshot Rápido de Hardware PnP (`get_hardware_snapshot` em `camera_win32.py`):** Utiliza diretamente a DLL nativa `cfgmgr32.dll` (`CM_Get_Device_ID_ListW`) com filtro de dispositivos presentes, retornando uma assinatura de hardware em menos de **3 milissegundos**, sem a sobrecarga de subprocessos como `pnputil`.
- **Máquina de Estados da PS4 Camera (`get_ps4_camera_state`):** Rastreia os IDs de hardware USB (`VID_05A9&PID_0580` do bootloader e `VID_05A9&PID_058B` do sensor ativo) e a contagem de câmeras virtuais (`SWD\VCAMDEVAPI`) para determinar o status exato da câmera.
- **Negociação de Formatos (FourCC):** Identifica a PlayStation 4 Camera (`is_pscam=True`) e preserva o stream nativo em **YUY2 / NV12**, evitando a definição forçada de `'MJPG'` que corrompe a negociação com a câmera virtual do driver.
- **Câmera Certa em Cada Backend (`camera_devices_win32.py`):** O OpenCV abre a câmera pela posição na lista do próprio backend, e MSMF, DirectShow e SetupAPI podem ter ordens diferentes. Na primeira abertura, `LatestFrameCamera` guarda qual dispositivo o índice do app representa e procura esse dispositivo (id PnP, depois nome) na lista do MSMF e na do DirectShow. Se um backend não tem a câmera, ele é pulado (o outro continua como último recurso, inclusive na recuperação); `CAP_ANY` só é usado quando a câmera não pôde ser identificada. A lista do DirectShow leva ~0,5 s e só é lida quando o MSMF não serve. `first_frame_overdue()` indica a webcam que abriu e não enviou nenhuma imagem (8 s no DirectShow, 30 s no Media Foundation ou no total), e a sessão termina com esse motivo.
- **Enumeração de Dispositivos:** Cruza os índices do OpenCV com a lista de dispositivos PnP do Windows via SetupAPI (`camera_win32.py`, ~3ms) com fallback WinRT/PowerShell para exibir nomes amigáveis na interface.
- **Câmera travada ou trocada:** a PS4 Camera é reaberta depois de 3 s sem um quadro inteiro, com o LED e o anti-borrão que estavam ativos. Uma webcam nunca entra no lugar da PS4 Camera. Se a câmera não abre, o motivo aparece na janela (`take_last_failure`).

### 4. `skalitz/` & `pose_backends/mediapipe/` — Skalitz Tracking Engine e Backend de Pose Desacoplado
- **Isolamento Estrito (Verificado via AST em `tests/test_skalitz_isolation.py`):** Todo o motor de rastreamento, cinemática, visão estéreo, Re-ID e overlay vive no pacote autônomo `skalitz/` com **zero dependências** de `mediapipe`, `pose_backends`, `PySide6`/`ui`, `sensor` ou `ctypes.windll`. Todo o código específico do Google MediaPipe (`PoseLandmarker`, `RunningMode.VIDEO`, resolução de arquivos `.task`) fica confinado exclusivamente em `pose_backends/mediapipe/`. O `SkalitzTracker` não escolhe backend por conta própria: todo chamador deve injetar explicitamente `backend=` ou `backend_factory=` (ex.: `backend_factory=pose_backends.create_pose_backend`), lançando `TypeError` se ambos forem omitidos. Capacidades opcionais do backend (`CropPoseBackend`, `PipelinedCropBackend`, `RelayPoseBackend`, `SecondPlayerProbeBackend`, `LowFpsTrackingBackend`) e helpers de sondagem residem em `skalitz/types.py`.
- **`SkalitzTracker` (`skalitz/engine/tracker.py`, alias `PoseTracker`) & `MediaPipePoseBackend` (`pose_backends/mediapipe/backend.py`):** O backend MediaPipe executa a rede neural `vision.PoseLandmarker` em modo contínuo de vídeo (`RunningMode.VIDEO`) e converte a saída em `RawPoseDetection` (estruturas NumPy neutras), enquanto o `SkalitzTracker` orquestra o escalonamento de resolução, despacho 1P–4P, Re-ID e cinemática. Os mixins do tracker (`crop_scheduler.py`, `game_slots.py`, `second_player_probe.py`) declaram seu contrato de host por anotações verificadas em teste.
- **Pré-Downscaling In-Place & Largura Fixa de Inferência (`auto` = `480 px`):** Para streams HD como `1280x800` (PS4 Camera) ou `1920x1080` (Webcams Full HD), redimensiona in-place em buffers pré-alocados (`_infer_bgr` e `_infer_rgb`) antes de enviar ao MediaPipe, mantendo os quadros originais em resolução total para a triangulação estéreo sub-pixel (`StereoDepthEngine`). A qualidade `auto` usa sempre `480 px` de largura (`INFER_AUTO_W`), `low` `320 px`, `high` `640 px` e o Modo Eco `256 px`. Não há mais largura adaptativa: o detector e o modelo de landmarks do MediaPipe redimensionam a entrada para `224`/`256 px` por conta própria, então diminuir a imagem não economiza tempo (medido num i5-1334U: `640 px` 69,4 ms, `480 px` 69,0 ms, `320 px` 68,7 ms por pose). A média de CPU por quadro (`_infer_ms_ema`, via `report_loop_cpu_ms`) continua sendo medida para os slots dos jogadores.
- **Silhueta e ossos no chão:** `MediaPipePoseBackend._main_detector_params` pede a máscara neural na busca da imagem inteira com qualquer número de jogadores (antes só até 2P). Ela sai da mesma rede dos pontos: 41 ms com ela e 44 ms sem, na busca 4P com um dançarino. Com 3+ dançarinos rastreados, `SkalitzTracker._effective_segmentation_mode` continua escolhendo a silhueta anatômica. `SkalitzTracker._release_duplicate_slots` também trata como pose duplicada uma pose menor dentro do contorno de outra (`_partial_pose_inside`: 80% da caixa dentro e menos de 80% da altura; com estéreo, até 0,5 m de diferença de profundidade), e o corpo inteiro fica com o slot. `_probe_newcomers` ignora essas poses. `SessionBodyCache._check_dancer_switch` só conta quadros em pé (`_is_standing`: coluna a até ~20° da vertical e joelhos visíveis 25 cm ou mais abaixo do quadril), porque agachado o tronco encolhe mais que os 22% do limite.
- **Modelos extras criados em segundo plano (`MediaPipePoseBackend(background_warmup=True)`, `_warm`):** cada `PoseLandmarker` leva de 0,4 a 0,9 s para ser criado; os 4 recortes do 4P levam 1,6 s. Os recortes do 2P–4P (`_slots_available` / `crops_ready`), as pistas do 2P (`ensure_crop_lanes`), o revezamento (`_ensure_relay_detectors`), a sonda do 2º jogador (`_probe_available`) e o modelo principal na troca do modo de FPS baixo (`set_low_fps_tracking`) são criados numa thread daemon `MPWarm-<chave>`. Enquanto isso, a thread de pose segue pelo caminho que já existe: `SkalitzTracker._crops_ready()` manda o quadro para a busca na imagem inteira, `submit_video_relay` devolve `None` (inferência síncrona) e o modelo principal antigo continua até o novo ficar pronto. Ele vai para `_retired_detectors` e é fechado na próxima chamada de `detect_video`, na própria thread de pose. Em 2P–4P os recortes e a sonda começam a ser criados no construtor e no `reconfigure`. `close()` invalida os builds em andamento (o resultado é descartado). Uma falha só é tentada de novo depois de 10 s. Sem a opção (padrão da classe, usado nos testes antigos), tudo continua sendo criado na hora, na thread que chama. `create_pose_backend` liga a opção, e `background_model_warmup: false` desliga.
- **Revezamento de N workers e 2P com um dançarino (`submit_video_relay`, `prepare_relay_job`, `submit_second_player_probe`):** o revezamento roda chamadas `num_poses=1` em paralelo, cada uma no seu `PoseLandmarker` e thread (`MP1PRelay0..3`), e o `AsyncPoseWorker` publica em ordem FIFO com até N jobs em andamento. São sempre 2 workers (`tracking_session.relay_worker_count`), e cada chamada usa 2 threads de CPU em CPUs com 8+ threads (`default_pose_cpu_threads`, opção `cpu_num_threads` do MediaPipe 1.4+; antes cada chamada rodava numa thread só). Medido num i5-1334U com MediaPipe 1.5: 1 thread 68 ms e 2 threads 37 ms por pose; 2 workers × 2 threads = 72 poses/s contra 46 com 1 thread cada, e um 3º worker de 1 thread não ganhou nada (43 poses/s). O Modo Eco fica com 1 thread; `mediapipe_cpu_threads` (1–4) força outro valor. Com MediaPipe < 1.4 a opção é ignorada.
- **GPU no Windows (MediaPipe 1.5):** o delegate GPU do MediaPipe passou a funcionar no Windows (WebGPU; na Iris Xe, 18 ms por pose, com o mesmo resultado da CPU a 1e-6). Com `gpu_acceleration_enabled`, o landmarker principal sai na GPU; o revezamento e a sonda do 2P continuam na CPU. Na 1.2 o teste falhava e caía para a CPU. No 2P da PS4 Camera, enquanto só um dançarino é rastreado, o quadro vai pelo revezamento em vez do `num_poses=2` na imagem inteira (que custava ~125 ms contra ~69 ms), e uma sonda `num_poses=2` numa thread própria (`MP2PProbe`) procura o segundo dançarino a cada `0,3 s`. Quando ela vê alguém afastado do dançarino atual (ombros a `0,12` da largura um do outro, ou `0,20` do dançarino seguido), o caminho 2P completo volta por `3 s`, e continua enquanto o segundo slot estiver rastreado, mais `1,5 s`. Um slot só conta como dançarino na imagem com uma detecção real nos últimos `0,3 s` (`SOLO_2P_FRESH_S`): inércia ou identidade travada não contam, para que um dançarino reencontrado no segundo slot não pareça dois. A cada 15 s, uma linha `TRACK-PATH` no `session.log` mostra quantos quadros foram pelo revezamento e pelo caminho síncrono, por que o rápido foi recusado e o estado de cada slot. A sonda só liga o 2P completo quando vê o segundo dançarino em duas sondas seguidas (`SOLO_2P_PROBE_CONFIRM`) e com pelo menos 60% da altura do maior corpo na imagem (`SOLO_2P_MIN_HEIGHT_RATIO`). A linha `TRACK-PATH` também traz `relay_wait`/`post` (espera pelo MediaPipe e trabalho depois dele, por quadro) e `img_writes`/`img_dropped`/`img_lag`/`img_job` (gravações e descartes da silhueta, espera até o gravador pegar o quadro e tempo de gravação). A chave `solo_relay_2p_enabled: false` desliga isso.
- **Garantia de Monotonicidade:** Força que `timestamp_ms` seja estritamente incremental a cada frame (`timestamp_ms = max(now_ms, last_ms + 1)`), prevenindo quebras em 60 FPS estáveis.
- **Sintetizador Independente de Membros Inferiores (Por Perna & Segmento):** Quando o jogador está diante de uma mesa ou executa chutes/giros com oclusão temporária de um único tornozelo, cada perna é avaliada de forma independente (mantendo a perna visível e joelhos visíveis intactos e sintetizando apenas o segmento oculto com confiança `0.35` / `INFERRED`, e quadris com confiança >= 0.48 / `TRACKED`).
- **`HandAnchorFilter` + Centro de Palma (`INDEX + PINKY`):** Sintetiza `HandLeft`/`HandRight` no ponto médio ponderado por confiança entre `INDEX` e `PINKY` (alinhado ao centro da palma do motor (eixo Y com origem no chão)) e aplica proteção anatômica contra distensão (>16 cm), colapso (<4 cm) ou dobramento invertido do punho, extrapolando ao longo do vetor `cotovelo -> pulso` quando a confiança dos dedos cai.
- **`SmallSpaceAssist` (`skalitz/kinematics/small_space.py`, opcional; `small_space_assist_enabled`):** Primeiro passo de `PlayerSlotState.process_detection`. Recebe os landmarks brutos e devolve uma cópia com os membros cortados pela borda completados nos dois espaços (mundo e imagem), de modo que calibração, estimador e preview usam o mesmo corpo; a silhueta usa os landmarks originais, para mostrar só o que a câmera vê. Landmarks visíveis nunca são alterados, e os membros completados têm confiança de 0,40 a 0,50, abaixo do exigido para calibrar. `last_norm_landmarks` (associação, ROI) continua com os landmarks originais.
- **`LimbEnergyScaler` (`skalitz/kinematics/energy_scale.py`, opcional; `energy_scale`, `energy_z_scale`, `energy_deadzone_deg`):** logo depois do estimador em `PlayerSlotState`, suporta escala global (`energy_scale`), escala seletiva de profundidade Z (`energy_z_scale`, preservando amplitude XY) e deadzone angular suave quadro-a-quadro (`energy_deadzone_deg`) mantendo comprimentos de osso e posição do corpo. Com `1.0 / 1.0 / 0.0` (padrão) não faz nada.
- **`ArticulationEnergyMeter` (`skalitz/kinematics/energy_meter.py`, exibido no overlay `[D]`):** mede a velocidade angular nas mesmas 8 articulações lidas pelo Legacy Lab (`SL`, `EL`, `SR`, `ER`, `HL`, `KL`, `HR`, `KR`: velocidade 3D no referencial do tronco para ombros/quadris e flexão para cotovelos/joelhos), com filtro de quadros duplicados (preview 60 Hz sobre IA a 30 Hz), divisão Braços/Pernas, barra com marcador em `0.30` e leitura paralela da mão direita (`m/s` e `g`). 100% = todas as articulações a 6 rad/s (`REF_OMEGA_RAD_S`; eram 4,5 e o marcador ficava em `0.40`, o mesmo movimento de 1,8 rad/s). Articulações com confiança abaixo de `0.38` não contam, então as pernas completadas (0,35) não somam energia. Numa gravação de uma pessoa na PS4 Camera (30/12/2026) movimentos leves dos braços dão ~27% e rápidos ~53% (antes 36% e 68%). É só leitura: não muda o que o jogo recebe.
- **`UnifiedSkeletonEstimator` (`skalitz/kinematics/skeleton_estimator.py`, sempre ativo):** Substituiu definitivamente o ramo do suavizador legado (`SessionBodyCache.constrain` → `ArmTwoBoneIKSolver` → `AdaptiveSmoother.apply`), que foi removido do `PlayerSlotState` junto com a chave `unified_estimator_enabled` e o filtro `LimbAngleTremorFilter` (`limb_angle_filter_enabled`):
  - **Três modelos de movimento por articulação** (parado, dançando, brusco) em filtros de Kalman de posição e velocidade; o peso de cada um vem de quão bem explica as medições.
  - **Incerteza por coordenada:** confiança do landmark, profundidade monocular ou estéreo, e o ruído real da câmera, aprendido pela terceira diferença das posições (mediana do corpo, para que dançar não conte como ruído). A profundidade de cada articulação tem um ruído próprio, aprendido em 2 s pela terceira diferença do z comparada à do x/y da mesma articulação: o excesso sobre a razão de uma câmera boa (`SIGMA_Z / SIGMA_XY`) aumenta a incerteza do z daquela articulação até 5× (`z_noise_scale`, `Z_NOISE_MAX`). Esse aumento some conforme a articulação anda na imagem (metade a 0,5 m/s, `Z_TRUST_SPEED`), porque um alcance real também a move em x/y. Numa sessão 4P da PS Camera, o z do pulso tremia 2,4–3× mais que o x/y, e nos trechos calmos 68% da velocidade do pulso enviada ao jogo vinha desse tremor. Num teste sintético, a velocidade falsa de um pulso parado cai de 0,36 para 0,19 m/s, e o z de um alcance de 0,3 s chega a 90% em 253 ms (207 ms antes). Com estéreo (PS Camera), a leitura do cotovelo e do pulso pode reduzir essa incerteza, mas nunca abaixo do ruído do próprio quadro: o `limb_depth_sigma` mede quão bem se conhece o desvio entre o estéreo e a profundidade da rede, e o z entregue ao estimador é a profundidade da rede mais esse desvio, com o tremor dela. Por isso `_measurement_sigma` usa `hypot(limb_depth_sigma, ruído do quadro × z_noise_scale)`; antes o tremor passava direto. Além disso, o `SkeletonCalibrator._fuse_limb_depth` estima o ruído real das leituras de cada articulação pela terceira diferença do z relativo ao tronco (`_learn_limb_scatter`, ruído branco: E|d3| = 3,57σ). O excesso sobre `stereo_sigma` multiplica a variância da leitura, até 100× (`limb_scatter`). Um pulso borrado que casa 2–3 px fora gera saltos de 15–20 cm a 2 m, e antes eles eram aceitos como medida de ~3 cm. Uma medição absurda de 1 frame perde peso; se a seguinte a confirma, o movimento é aceito.
  - **Ossos e limites articulares:** os comprimentos aprendidos pelo `SessionBodyCache` corrigem primeiro a direção menos certa (normalmente a profundidade). Joelhos não dobram para trás; em braços ocultos valem ainda a extensão do ombro, a flexão do cotovelo e o volume do tronco.
  - **Braço e perna ocultos** acompanham a posição do ombro/quadril e o giro do tronco enquanto seu movimento próprio se extingue (`≈ 140 ms`), em vez de congelar; além de `_rest_arm_depth`, `_rest_leg_depth` segura a deriva lenta de profundidade Z de joelhos/tornozelos/pés relativos ao quadril em repouso (`5,5 cm`, soltando em agachamentos, passos e chutes), e `_resolve_leg` decai suavemente por `dt` quando o tornozelo ou joelho sai de vista.
  - **Previsão pela latência medida:** latência do pipeline + processamento do slot + espera média até a leitura do jogo (meio intervalo entre poses), com teto de `60 ms` e proporcional à certeza da velocidade. Saltos que a velocidade estimada não explica são distribuídos em `≈ 30 ms`.
- **Fusão Estéreo por Incerteza (`SkeletonCalibrator.uncertainty_fusion`, ligada junto com o estimador):** o desvio-padrão de cada profundidade cresce com o quadrado da distância e com a má qualidade do casamento. Corrige a profundidade de cotovelos/punhos e rastreia a distância do jogador com um modelo de velocidade constante, sem limiares de liga/desliga.
- **Suavização na `Legacy20*.dll`:** poses novas passam sem filtro a partir de 30 FPS; a mistura com a pose anterior só ocorre após um frame repetido (inferência abaixo de 30 FPS).
- **`AdaptiveSmoother` (`skalitz/kinematics/pose_filters.py`, classe base do estimador):** Herda as guardas de braço de `_AdaptiveSmootherArmGuardsMixin` (`skalitz/kinematics/arm_guards.py`: frame do tronco, giros 360°, anti-emaranhamento, oclusão traseira e cruzamentos) e é a classe base do `UnifiedSkeletonEstimator`, que reaproveita parte dessas guardas (continuidade de giro, frame do tronco, anti-emaranhamento, trajetória e camadas de cruzamento) e a suavização 2D de preview (`apply_pixel`). Seu método legado 3D `apply()` não roda mais nas sessões ao vivo do aplicativo (substituído pelo `UnifiedSkeletonEstimator`); a classe continua usada pelos testes, por `sensor/telemetry_benchmark.py` e por `tools/replay_kinematics.py`.
- **Profundidade da cabeça relativa ao quadril (`SkeletonCalibrator._head_dz_ema`):** o amortecimento que evita o "zoom" da caixa de rosto do jogo vale para a diferença cabeça–quadril. Presa a uma distância fixa da sala, a cabeça recebia o balanço do corpo ao contrário assim que o `RootSwayFilter` firmava o corpo: até 18 cm para frente e para trás do quadril só mexendo os braços, e ~10% da energia dos movimentos leves na réplica da fórmula do jogo (gravação de uma pessoa, 30/12/2026; não confirmado no jogo).
- **`SkeletonCalibrator` Multi-Tier com Refinamento Progressivo & Estéreo Coerente de Tronco:** Opera em 3 níveis adaptativos (`full_body`, `flexible_torso`, `upper_body`) com refinamento progressivo suave da escala nos primeiros ~30 frames eretos em corpo inteiro. Quando a Visão Estéreo da PS4 Camera está ativa, triangula exclusivamente os **8 joints de tronco** (`0, 1, 2, 3, 4, 8, 12, 16`, ~4× menor custo de CPU) para ancorar a distância métrica de sala (`stereo_baseline_z`), preservando a profundidade relativa dos membros 100% coerente com o esqueleto 3D do MediaPipe (eliminando *Z-popping* frame a frame em punhos/mãos/cotovelos).
- **Person Lock-In & Blindagem no Chão (`skalitz/vision/person_lock.py`, `skalitz/vision/player_reid.py`, `skalitz/engine/tracker.py`):**
  - `is_plausible_human_dancer` mantém o portão de sala vazia (`acquiring=True`) rígido contra objetos, mas reconhece posturas humanas horizontais no chão durante rastreamento ativo (`aspect >= 0,08`, `bbox_h >= 0,08`, ponte/flexão/rolamento).
  - `DancerIdentityLock` amostra o histograma HSV ao longo do eixo real do tronco (`ombro → quadril`), congela a cor de referência e `locked_sh_w` durante posturas no chão, tolera rolamentos laterais (`1,45×`) sem rejeitar por perfil de ombro e desliga automaticamente o escurecimento periférico `apply_roi_focus` quando o corpo está baixo/horizontal.
  - `InertialCoastingFilter` amortece a velocidade descendente perto do piso (sem empurrar a espinha para fora da borda inferior) e estende o coasting no chão para `900 ms` (`FLOOR_COAST_MS`).
  - **Warm Re-acquire anisotrópico (1P–4P):** ativo tanto em 1P quanto em 2P–4P (`_warm_anchors_mp`), usando distância vertical suavizada (`dy * 0,35`) e reconexão no 1º frame em 1P (`bypass_entry_confirm=True`), enquanto `MultiPlayerAssociator` usa `dy * 0,45` para evitar P2 fantasma em quedas rápidas pro chão.
- **Admissão no jogo (`SkalitzTracker._admit_for_game`, 2P–4P):** roda no fim de `_finalize_detections`, antes de `tracked_mask`, do gancho `on_pose_ready` e da máscara de silhueta. Um dançarino ainda não admitido sai do resultado como `PlayerFrame(tracked=False)`, então o `KinectBridge` (JDB2/JMI1/JMI2) e o preview não o recebem. O estado dos slots e o rastreamento não mudam. A atividade de cada slot fica em `_admission`: `_Swing` guarda até onde cada pulso e tornozelo foi desde a última amostra (em alturas da imagem, com `aspect` no eixo X), e a cada `ACTIVITY_SAMPLE_S` esse vaivém, dividido pela unidade do corpo, vai para as janelas. Ninguém entra enquanto está a mais de `ADMIT_MAX_DRIFT` unidades de onde estava `WALK_S` antes (`away`; quem dança de um lado para o outro volta ao lugar). `walked` marca a última vez em que a pessoa andou (mais de `ADMIT_MAX_DRIFT` unidades por segundo) ou ficou `WALK_NEARER` vezes maior ou menor em `WALK_S` (`_body_scale`: alturas da imagem por metro do corpo, que não muda ao agachar); o que veio antes disso não conta como dança. Quando um slot que estava no jogo perde o dançarino, a última posição dos ombros vai para `_admit_ghosts` por 3 s. Um slot fora do jogo que aparece ali (`_take_admission_handover`) entra na hora. Um slot fora do jogo que esteve a até 1,5 largura de ombro de um jogador no jogo no último 1 s (`shadow_t`) também assume, onde quer que esteja, então a troca de slot de uma mesma pessoa não apaga o corpo nem a silhueta.
- **Slots do jogo (`SkalitzTracker._to_game_slots`, 2P–4P):** roda logo depois da admissão. A DLL dá a cada slot do JDB2 o `TrackingId` 1001 + slot, então mudar de slot é, para o jogo, outro corpo. `_game_slot_of` liga cada slot do motor que está no jogo a um slot do jogo: o primeiro jogador de um jogo vazio fica com o P1, os outros com o menor slot livre, e a passagem de vaga da admissão leva junto o slot do jogo (guardado no fantasma, que o reserva por 3 s). Um jogador perdido continua sendo enviado, congelado, por 0,8 s (`GAME_HOLD_S`). Tudo o que vem depois (`tracked_mask`, `on_pose_ready`, máscaras JMI2, `MultiPoseFrame.players`) usa a ordem do jogo; os `PlayerFrame` remapeados recebem o `slot_index` do jogo.
- **Pose duplicada (`_release_duplicate_slots`, 2P–4P):** antes da admissão, dois slots com os centros dos ombros a menos de 0,6 largura de ombro por 0,3 s são uma pessoa só. Fica o slot com a pose viva (com duas vivas, o que está no jogo, senão o mais antigo); o outro recebe `reset()`.
- **Dançarino perto demais (`_close_pad_box` / `_pad_into_border`, relay 1P):** com o dançarino mais alto que 1,15 da imagem por 3 quadros, o relay reduz a imagem dentro de uma borda cinza de 25% por lado, no mesmo tamanho de buffer, e o `roi_box` (-0,25, -0,25, 1,25, 1,25) leva os pontos de volta às coordenadas do quadro (`_remap_crop_detection` também remapeia a máscara de segmentação para caixas além da imagem). Desliga abaixo de 0,95; depois de uma perda fica ligado por 1,5 s. A sonda de segundo jogador não roda nesses quadros. Fica ligado ao menos 1 s (`CLOSE_PAD_MIN_ON_S`). Desligado por padrão: só roda com `close_dancer_padding: true`.
- **Liberação de pose duplicada com troca de vaga:** quando o slot liberado estava no jogo e o que fica não, a vaga e o slot do jogo passam na hora para o que fica (sem depender da passagem por posição, que falha quando o slot congelado já ficou longe da pessoa).
- **4P elástico na PS4 Camera (`SkalitzTracker`, `max_players=4`):** o caminho de cada quadro segue quantos dançarinos estão rastreados agora, não o máximo.
  - **0–1:** o revezamento de 1 pose do 1P (`prepare_relay_job`). A sonda de 1 pose (`_maybe_probe_second_player`, numa thread própria) procura um segundo com o primeiro pintado de cinza; dois acertos a até 1 s um do outro confirmam o segundo, e a detecção da sonda entra como candidata dos próximos quadros.
  - **2:** os recortes em paralelo do 2P (`_prepare_duo_crop_job`), nas faixas de detectores Full (`MediaPipePoseBackend.duo_lane_offset` = 1, porque no 3P/4P os detectores dos slots são os Lite do revezamento de recortes). A sonda pinta os dois e procura um terceiro. Dois acertos a até 1 s um do outro guardam a detecção da própria sonda (`_squad_seed`) e a somam aos candidatos dos próximos 8 quadros (`_take_squad_seed`). A busca no quadro inteiro com 4 poses costuma não achar uma terceira pessoa ao lado das outras.
  - **3+:** o revezamento de recortes de 3P/4P (`_compute_checkerboard_crops`, síncrono), silhueta geométrica (`_effective_segmentation_mode`) e, com vaga sobrando, a mesma sonda (3 pintados) para o quarto. Os quadros com semente vão ao quadro inteiro para a semente entrar como candidato.
  - **Guardas:** uma pose dada a um slot vazio sobre um dançarino rastreado que ficou sem pose nesse quadro volta para ele (`_keep_newcomers_off_tracked`). Assim uma pessoa não ocupa dois slots e trava o caminho no modo síncrono. No NMS de poses (`suppress_duplicate_poses(expected_players=...)`), candidatos além dos dançarinos vistos agora passam pelo teste rígido de mesmo tronco.
- **Modo idle (`SkalitzTracker._idle_skip_search`):** com a sala vazia há 6 s e a imagem parada, `process_frame_multi` termina o quadro como sala vazia sem chamar o backend, exceto 4 vezes por segundo ou quando a miniatura de 64 px mudou desde a última busca. No caminho de relay do 1P, `prepare_relay_job` devolve `None` para esses quadros e o caminho síncrono os termina; a decisão de cada quadro é guardada por 4 ms para os dois caminhos concordarem. Enquanto uma pose achada pela última busca espera a confirmação de entrada (quadros seguidos), a busca roda em todo quadro, então quem entra e fica parado é rastreado; um acerto falso isolado volta às 4 buscas por segundo.
- **Recortes do 2P (`SkalitzTracker._compute_parallel_2p_crops` + `_split_duo_boxes`):** com dois dançarinos, cada um tem seu recorte, cortado na linha entre os dois (`DUO_SPLIT_MARGIN = 0,03` de folga, sem cortar os landmarks do próprio dançarino; com as mãos dos dois se sobrepondo, os recortes ficam como estavam). O limite de cruzamento é o mesmo do 3P/4P (`CB_CROSSOVER_IOU = 0,45`; antes `0,24`). Recortes acima desse limite vão para a busca no quadro inteiro.
- **Entrada de um dançarino novo por recortes (`SkalitzTracker._seed_crop_plan`):** quando a sonda confirma alguém novo (2P, 3P ou 4P), os próximos quadros (`SQUAD_SEED_FRAMES`) inferem um recorte por dançarino seguido e um para o recém-chegado, cada um no landmarker do seu slot. Antes, o 1→2 ia para a busca no quadro inteiro, e o 2→3 também (só a detecção da sonda entrava nos candidatos). Essa busca não acha quem está longe: o MediaPipe não achou ninguém abaixo de ~40% da altura de um quadro 1280x800. Cada recorte acaba um pouco depois do meio do caminho até a próxima pessoa: com duas no mesmo recorte, a mesma era achada duas vezes e a nova tomava o slot do vizinho.
- **Recortes de 3P/4P com divisão justa (`SkalitzTracker._compute_checkerboard_crops`):** 2 recortes por quadro; cada jogador rastreado ganha `2/n` de crédito por quadro e os dois com mais crédito são inferidos (custo de 1 cada). Recortes com IoU > `0,45` entre dois jogadores rastreados contam como cruzamento e vão para a busca no quadro inteiro.
- **2P com dois dançarinos em revezamento (`SkalitzTracker._prepare_duo_crop_job`, `MediaPipePoseBackend.submit_video_crops`):** com os dois dançarinos rastreados e afastados (os mesmos critérios dos recortes paralelos: ombros a `0,20` um do outro, recortes sem sobreposição, sem falha recente), os dois recortes do quadro N+1 vão para uma "pista" de landmarkers `num_poses=1` por jogador enquanto o quadro N é finalizado. Há uma pista por worker do revezamento: a pista 0 é a dos recortes síncronos, e as demais têm seus próprios landmarkers e threads (`MP2PLane1..`). Cada thread corta, redimensiona e converte o próprio recorte, então a thread da pose só entrega o quadro. Um recorte sem detecção, ou que achou a mesma pessoa que o outro (`_remap_crop_pairs`), faz os próximos quadros irem pelo caminho síncrono (`_parallel_2p_miss_cooldown = 4`). O `TRACK-PATH` conta esses quadros como `duo=`. A chave `pipelined_2p_enabled: false` desliga isso.
- **Quem não foi achado é procurado no próprio lugar (`SkalitzTracker._rescue_lost_partner`, 2P–4P):** a busca na imagem inteira e os workers do revezamento (`num_poses=1`, cada um se agarra a quem achou) podem devolver só uma de duas pessoas próximas, ora uma, ora outra. Quando falta um dançarino seguido (`_dancers_found` diz de quem é cada pose achada, pela distância), todos os que foram achados são pintados de cinza numa cópia (`_paint_over`) e um recorte onde ele estava é inferido no landmarker do slot dele, um por quadro, o que está há mais tempo sem ser visto primeiro (`_search_where_last_seen`). Uma pessoa nova achada enquanto ainda falta alguém visto há menos de `RESCUE_WAIT_S = 0,12 s` espera o próximo quadro: ela ficaria com o slot de quem falta. Com um só dançarino seguido e outra pessoa achada longe dele (`_newcomer_gap`), isso separa duas situações: se ele continua no lugar, são duas pessoas, as duas viram candidatas e a outra entra como segundo dançarino (`_seed_second_dancer`); se não há ninguém lá, ele só mudou de lugar. Antes, o slot do jogador 1 pulava de uma pessoa para a outra e a segunda nunca entrava. O `TRACK-PATH` mostra `rescue=`. A chave `partner_rescue_enabled: false` desliga isso.
- **Limite físico na escolha de quem é quem (`MultiPlayerAssociator`, `LEAP_*`):** um dançarino visto há até `LEAP_S = 0,30 s` é esperado a até `LEAP_WIDTHS + LEAP_SPEED × tempo` larguras de ombro do último lugar (0,3 mais 3,75 por segundo, cerca de 1,5 m/s; no mínimo `LEAP_MIN = 0,025` da imagem). Mais longe que isso a pose custa cada vez mais, até `LEAP_PENALTY = 1,0` no triplo da distância (`LEAP_FULL`): acima de qualquer semelhança de roupa e abaixo de um slot vazio. Assim os números não trocam entre duas pessoas lado a lado quando uma some por um instante.
- **Sonda do segundo dançarino mais barata (`SkalitzTracker._maybe_probe_second_player`):** sem ninguém seguido, não há sonda (o próprio quadro do revezamento já procura na imagem inteira). Com um dançarino seguido, a faixa vertical dele (landmarks com folga de 15% da largura, no mínimo `0,04`; nada é escondido se passar de 70% da largura) é pintada de cinza numa cópia, e a sonda roda `num_poses=1` nela. Ela só roda se uma miniatura de 64 px fora dessa faixa mudou desde a última sonda (`SOLO_2P_PROBE_MOTION_LEVEL = 18` níveis em pelo menos `0,4%` dos pixels), enquanto um acerto espera a confirmação, ou no mínimo a cada `SOLO_2P_PROBE_FORCE_S = 2 s`. Dois acertos a até `SOLO_2P_PROBE_WITHIN_S = 1 s` um do outro confirmam a pessoa nova; não precisam ser seguidos. O `TRACK-PATH` mostra `probes=rodadas/devidas`.
- **Estéreo esparso mais leve (`StereoDepthEngine.triangulate_sparse_joints`):** o contraste do recorte é medido com `cv2.meanStdDev` (mesmo valor do `np.std`). Uma articulação com disparidade medida nos últimos `0,12 s` é procurada primeiro só em ±16 px em torno da disparidade prevista; se o pico ficar abaixo de `0,60` ou na borda dessa faixa, a busca volta à faixa inteira. Os contadores `narrow_hits`/`narrow_misses` mostram quantas vezes cada caso aconteceu.
- **Silhueta num processo filho (`skalitz/engine/silhouette_process.py` & `SilhouetteMaskBuilder` em `skalitz/vision/body_mask.py`):** as silhuetas "accurate" são montadas num processo filho (`spawn`, nome `LegacySilhouette`), fora do GIL da thread da pose. A construção de máscara vive de forma autônoma em `SilhouetteMaskBuilder` (sem instanciar `PlayerSlotState` completo no processo filho), e seu estado temporal acompanha trocas de Re-ID e resets de slot. O `compose_mask_jobs` copia o mapa de probabilidade de cada jogador (320x240 `float32`) e a máscara de fundo do estéreo para memória compartilhada, e manda os landmarks por um pipe; o resultado é idêntico ao da thread. O processo sobe numa thread auxiliar quando o gravador de imagem começa; enquanto ele sobe, se não responder em `0,5 s` ou se morrer, a silhueta é montada na thread como antes. Os modos `fast` e `geometric` continuam na thread. O `TRACK-PATH` mostra `sil_proc=ready|starting|failed`. A chave `silhouette_process_enabled: false` desliga isso, e o `main.py` chama `multiprocessing.freeze_support()` para o executável empacotado poder abrir o filho.
- **Trava de 30 quadros/s no rastreamento (`AsyncPoseWorker._take_capped_frame`, `tracking_fps_cap`):** a câmera continua capturando no ritmo dela (a PS4 Camera a 60, então o estéreo e a exposição não mudam), e o laço da pose pega um quadro por horário de uma grade regular de 30 Hz (com a PS4 Camera, um quadro sim, um não). O revezamento de 1P/2P continua ligado, porque a câmera segue a 60. Um quadro pulado pela trava conta como "sem quadro novo": uma pose que ficou pronta nesse meio-tempo é publicada na hora, sem esperar o próximo quadro. Uma pose até um quarto de período adiantada ainda pega o horário, e um laço mais lento que 30 nunca é segurado.
- **Silhueta no ritmo do jogo (`AsyncPoseWorker._take_silhouette_slot`):** com alguém rastreado, a silhueta e a imagem da câmera para o jogo são montadas numa grade regular de 30 Hz (`ipc_silhouette_hz`, padrão `30`; `0` = a cada pose), o ritmo do body index do Kinect v2, e não depois de cada pose. Uma pose até um quarto de período adiantada ainda pega o horário, e depois de um travamento a grade se realinha sem rajada. Cada quadro da grade leva a imagem da câmera (o limite `ipc_bgra_fps_cap` é desligado quando já está igual ou acima do ritmo da silhueta). O gravador da silhueta (`ipc_image`) não é mais fixado nos E-cores de CPUs híbridas, e o assistente de GPU (`opencl_aux`) só liga se o teste medir a GPU pelo menos tão rápida quanto a CPU (`AUX_MIN_SPEEDUP = 1.0`).
- **Recorte fixo da silhueta para o Kinect v2 (`project_mask_to_kinect_v2_aspect` em `skalitz/vision/body_mask.py`):** câmeras mais largas que o `512:424` do Kinect v2 (PlayStation Camera 16:10, webcams 16:9) têm a máscara 320x240 recortada numa faixa central fixa antes de ir para o `JMI1`/`JMI2`. A faixa não segue o dançarino nem alarga com o corpo, então a silhueta no jogo nunca "anda" nem muda de zoom; partes do corpo fora dela saem da silhueta, e o esqueleto continua usando a imagem inteira.
- **Proporções do Kinect v2 na saída (`to_kinect_v2_proportions` em `skalitz/kinematics/durango_body25.py`):** `PlayerSlotState._published_pose` ajusta quadril, `SpineMid` e `Head` numa cópia do esqueleto final, logo antes de `build_durango_body25`. Filtros, coasting e `SessionBodyCache` só veem o esqueleto original, então o ajuste nunca é aplicado duas vezes. O `Neck` sai de `NECK_FRACTION` (0,315) em `refresh_derived_joints`.
- **Cache Efêmero Corporal por Sessão (`SessionBodyCache` em `skalitz/kinematics/body_cache.py`):** Aprende passivamente em RAM (< 0,2 ms/frame) os comprimentos reais dos ossos do dançarino (`upper_arm`, `forearm`, `thigh`, `calf`, `torso`, `shoulder_width`) e o contexto da sala (`room_baseline_z`, `floor_y_norm`) a partir de frames limpos de alta confiança (`>= 0.72`). Os comprimentos aprendidos fixam os ossos do `UnifiedSkeletonEstimator` (o **Restritor Cinemático Suave de Ossos**, `SessionBodyCache.constrain`, só rodava no ramo legado e não é mais chamado no app) e alimentam a síntese de pernas ocluídas com as proporções reais do jogador. O cache sobrevive a perdas temporárias na mesma sessão (`reset_transient()`) e é apagado automaticamente ao recalibrar (`[C]`), ao iniciar uma nova sessão ou quando entra outro dançarino. A troca só é aceita depois de uma perda (`note_absence()`, chamado por `reset_transient()` ou quando a trava de identidade desiste do dançarino conhecido): quem nunca saiu da imagem é a mesma pessoa, mesmo que o tamanho lido mude ao voltar do PC. 30 quadros iguais confirmam o mesmo dançarino; 30 quadros com tronco ou ombros mais de 22% diferentes apagam o cache e recomeçam a escala de altura (`SkeletonCalibrator.restart_height()`).
- **Escala de altura travada sem os pés:** a escala do `SkeletonCalibrator` é medida de corpo inteiro (cabeça ao tornozelo) nos primeiros ~30 quadros limpos. Com os tornozelos fora da imagem ela fica como está. Não a corrija pelos ossos aprendidos: eles são medidos no esqueleto já escalado, e esse laço encolhia o corpo ~20% em 30 s perto do PC, sem voltar. Quando a escala muda (ex.: calibrou sentado e depois apareceu inteiro), `SessionBodyCache.rescale_bones()` leva os ossos aprendidos junto (`tests/test_body_scale_stability.py`).
- **Ancoragem Métrica de Altura do Quadril & Rastreamento Vertical de Agachamento/Salto (`CameraSpaceYTracker`):** Mantém a convenção nativa do motor (eixo Y com origem no chão) (`hip_height_m: 1.0`) enquanto rastreia dinamicamente deslocamentos verticais de agachamentos, *bounces* e saltos (`[-0.42m, +0.30m]`) relativos a uma linha de base ereta de adaptação lenta normalizada pelo tronco, preservando `dy = 0` em enquadramentos de mesa.
- **Rastreador de Espaço de Câmera (`CameraSpaceXTracker` & `apply_slot_snap` Contínuo):** Mapeia o deslocamento horizontal do jogador na sala (com suavização compensada por `dt`) para a faixa lateral do palco de $\pm 1.4\text{m}$ e aplica `apply_slot_snap` com curva linear por partes $C^0$-contínua na zona morta (eliminando saltos discretos ao cruzar $\pm 6\text{cm}$).
- **Ordem Ótima do Pipeline:** O esqueleto anatômico é suavizado pelo estimador *antes* da translação lateral de sala e do encaixe de slots. Isso assegura que a suavização não restrinja nem atrase a seleção dinâmica de dançarinos.
- **`build_body_mask` Nativo em `320x240`:** Gera e aplica o fechamento morfológico da máscara de segmentação anatômica diretamente na resolução nativa do Kinect (`320x240`), reduzindo em 13x o custo de CPU em câmeras `1280x800` e fundindo via bitwise-OR com a segmentação neural do MediaPipe.

### 5. `tracking_session.py`, `preview_window.py`, `session_telemetry.py` e `controller_sessions.py` — Orquestração Modular de Sessões
- **Responsabilidade:** Conecta todos os módulos durante o jogo de forma modular (mantendo re-exports 100% retrocompatíveis em `sensor.tracking_session`), garantindo liberação determinística de câmera, workers, telemetria e ponte IPC mesmo se a inicialização ou o encerramento falharem:
  - **`tracking_session.py` (`_CameraTrackingSession` / `run_tracking_session`):** Orquestra exclusivamente o ciclo de vida da sessão óptica (câmera, `SkalitzTracker` com `backend_factory=create_pose_backend`, `CpuScheduler`, `AsyncPoseWorker` / `AsyncBridgeImageWorker` / `AsyncGPUCameraWorker` e loop de renderização/hotkeys `[C]`/`[O]`/`[H]`/`[D]`/`[P]`/`[Q/ESC]`).
  - **`preview_window.py`:** Isola o gerenciamento de janela OpenCV/Win32 (`fit_window_size`, `apply_pip_window_state`, `apply_window_icon`, `is_window_minimized`, `is_window_background`, timer de 1 ms e QoS de processo).
  - **`session_telemetry.py`:** Isola o rastreamento de falhas (`take_last_failure`), a referência passiva de energia IMU pelo celular (`attach_phone_reference`, `get_energy_calibration_status`), os resumos de telemetria CSV e a persistência segura da geometria da sala (`save_room_calibration`, preservando perfis do Skalitz Tuner).
  - **`controller_sessions.py`:** Isola os loops dedicados de emulação PlayStation Move ZCM2 para **DualShock 4** (`run_ds4_tracking_session`, `_DS4AutoReconnect`) e **Phone Controller** (`run_phone_controller_session`).
- **Garantias de encerramento:** cada recurso adquirido (câmera, tracker, ponte, emulador, janela de preview, telemetria, QoS, timer de alta resolução, escalonador de threads) tem uma flag de posse; `_release_once` limpa a flag antes de liberar e uma falha nunca pula os passos seguintes, então tudo o que foi adquirido é liberado exatamente uma vez, tanto no encerramento normal (`_teardown`) quanto numa falha da inicialização (`_abort_setup`). A telemetria sempre é parada: se o resumo da sessão falhar antes de `stop_telemetry_tracking(summary)`, `_teardown` a para mesmo assim, sem resumo. Numa falha da inicialização, o erro original é relançado mesmo se o `on_close_callback` também lançar (essa falha só vira um aviso).
- **Erros do tracker no laço da pose (`AsyncPoseWorker._process_frame_multi_compat`):** a chamada de `process_frame_multi` só cai para as assinaturas antigas quando o próprio `TypeError` recusa as palavras-chave `offload_mask` / `on_pose_ready`; qualquer outro `TypeError` lançado dentro do tracker não é tentado de novo (o quadro nunca é processado duas vezes), vai para `last_error` e para o laço da pose como qualquer outra exceção do tracker.

### 5.1 `sensor/lan_wss.py` — Transporte LAN HTTPS/WSS Compartilhado
- **Responsabilidade:** Concentra as primitivas de rede e codec RFC 6455 usadas em comum pelos 3 servidores LAN (`sensor/phone_camera.py` `:8443`, `sensor/phone_controller.py` `:8444`, `webapp/server.py` `:8445`) e pelo cliente WebSocket de `webapp/legacylab_bridge.py` (somente biblioteca padrão + NumPy; zero dependência de Qt, `webapp` ou logger).
- **Garantias uniformes:** `fallback_ports` impede que um servidor com porta ocupada roube a porta padrão de outro servidor irmão (`8443`/`8444`/`8445`); `run_accept_loop` impõe semáforo com liberação segura em falha de thread; `sniff_tls`, `read_request_head` e `parse_request_head` aplicam timeout uniforme de `5 s`, teto de `16 KiB` e decodificação `latin-1`; `https_redirect` só monta o `302` sem cache para o IP de LAN do próprio servidor, nunca refletindo o header `Host`; a recusa de cleartext fica em cada servidor, que responde `426 Upgrade Required` a pares fora do loopback quando o TLS não está disponível e a *upgrades* WebSocket sem TLS (que não seguem redirecionamento); `AuthFailureLimiter` limita o histórico a 256 IPs; `token_matches` compara tokens como bytes UTF-8 em tempo constante; `read_client_frame` rejeita frames do cliente sem máscara RFC 6455 (com `check_mask_first`, já antes de ler o comprimento estendido); `MessageAssembler` remonta mensagens fragmentadas e fecha a conexão numa continuação sem início; `WsOutbox` garante que o frame `Close` seja sempre o último enviado. O cliente do Legacy Lab (`LegacyLabPhoneClient` em `webapp/legacylab_bridge.py`) reaproveita só o codec de frames (incluindo `MessageAssembler`), o teto de `16 KiB` e `ws_accept`, com o qual confere o `Sec-WebSocket-Accept` da resposta `101`.

### 6. `skalitz/overlay.py` — Renderizador de HUD, Silhueta, Esqueleto e Efeitos Gamificados
- **Responsabilidade:** 
  1. `draw_rounded_glass_pill`: Desenho ultra-otimizado (< 0.05ms) de cápsulas flutuantes translúcidas ("Glass Pills") com cantos arredondados e bordas anti-aliasing sobre ROIs restritos.
  2. `draw_player_silhouette`: Extrai os contornos da máscara anatômica `320x240`, escala os vértices para o frame de preview e renderiza a silhueta semitransparente ("sombrinha") com contorno neon duplo (glow suave colorido de 3px + linha branca nítida de 1px com `cv2.LINE_AA`).
  3. `draw_skeleton`: Desenha articulações e ossos coloridos por jogador (P1 Azul / P2 Laranja Claro).
  4. `draw_gesture_feedback`: Anel radial neon de progresso (0° a 360°) posicionado dinamicamente ao redor da mão erguida do jogador (`hand_pos`), com ponto luminoso orbitante e ondas expansivas verdes ao disparar o comando de `[ENTER]`.
  5. `draw_hud` e `draw_controller_hud`: Interface moderna dividida em cápsulas flutuantes (modo câmera: Branding, FPS & IPC, Status dos Dançarinos e Atalhos; modo DualShock 4: Branding, Telemetria Hz/Bateria/PS Move, Orbe RGB da esfera sincronizada, Motion Force 3D e mapa de botões PS Move). Suporta 3 modos cicláveis com a tecla `[H]` (Modo 0: Completo, Modo 1: Minimalista, Modo 2: Desligado/Espelho Puro).

### 7. `kinect_shared_memory.py` — Ponte IPC Multi-Canal (`KinectBridge`)
- **Responsabilidade:** Gerencia os canais de memória mapeada consumidos pelas proxies unificadas `Legacy20.dll` / `Legacy20_x64.dll`:
  1. `KinectBody25SharedMemory` (`Local\LegacyWebcamKinectBody25`, 4.976 bytes, `JDB2` v2, 6 slots): 25 articulações Kinect v2 / Durango + orientações ósseas em quatérnios + UV exato da cabeça (1P/2P).
  2. `KinectImageSharedMemory` (`Local\LegacyWebcamKinectImage` `JMI1` e `Local\LegacyWebcamKinectImageV2` `JMI2`, 1.305.632 bytes): Frame de vídeo BGRA 640x480 e máscara de jogador 320x240 (player index mask) para a silhueta no HUD do jogo e seleção de dançarinos.
  3. `KinectCoachXSharedMemory` (`Local\LegacyWebcamKinectCoachX`, 28 bytes, `JXC1`): Posição horizontal do coach.
- **Protocolo Seqlock:** Todos os canais implementam escrita atômica lockless (ímpar durante escrita, par ao finalizar), garantindo leituras consistentes pelo Just Dance PC sem travar threads.

### 8. `config_manager.py` — Persistência de Configurações
- **Responsabilidade:** Lê, valida e grava as preferências do usuário no arquivo `config.json`. Oferece fallbacks robustos caso o arquivo seja corrompido ou inacessível.

### 9. `ds4_controller.py` — Driver Nativo DualShock 4 & Controles Compatíveis (Nível A) Bluetooth/USB HID
- **Responsabilidade:** Comunicação direta de ultra-alta frequência via Win32 SetupAPI e HID com controles Sony DualShock 4, controles licenciados de terceiros (Hori, Nacon, Razer, Astro, Scuf) e réplicas/clones com chipsets comuns (ShanWan, DragonRise) conectados por Bluetooth ou USB:
  1. Suporta nativamente relatórios padrão `0x01` (64 bytes) e relatórios estendidos `0x11` (78 bytes), incluindo leitura analógica do gatilho `R2` (`0..255`).
  2. Suporte adaptativo de Output Report para vibração háptica (rumble) e lightbar RGB (`32 bytes` report `0x05` ou `78 bytes` report `0x11` com CRC-32).
  3. Calibração automática de zero-bias do giroscópio em repouso (primeiras 50 amostras estáveis) e streaming em tempo real dos 6 eixos IMU + botões 1:1 para o `PSMoveSharedMemory`.
  4. Polling de feedback a ~30 Hz lendo a cor RGB da esfera do PS Move e o rumble enviados pelo Just Dance (`0x06`/`0x02`) e espelhando-os na Light Bar e motores hápticos do DualShock 4 (restaurando PlayStation Blue `(0, 67, 156)` ao encerrar).
  5. Desacoplamento total de hardware de câmera durante o modo de controle.
  6. Modo Permissivo com identificação amigável do modelo (`detect_controller_name`), bloqueio preventivo de gamepads Xbox e diagnóstico contínuo de sensor IMU congelado (`imu_frozen`).

### 10. `psmove_shared_memory.py` & `tools/LegacyMove*.dll` — Emulador Nativo de PlayStation Move (ZCM2)
- **Responsabilidade:** Emula um controle **PlayStation Move Motion Controller ZCM2** (`VID 0x054C / PID 0x0C5E`) diretamente na memória RAM do Just Dance PC (`Legacy.exe` x86, `Legacy Lab.exe` x64 e `LegacyLab_Offline.exe` x64), sem depender de servidor WebSocket ou drivers de kernel:
  1. **Memória Compartilhada Seqlock (`Local\LegacyPSMoveState`, 128 bytes, `PSM1`):** Bloco bidirecional com 64 bytes Sensor→Jogo (acelerômetro 3D, giroscópio 3D, máscara de botões PS Move, gatilho `T`, nível de bateria e flag `active`) e 64 bytes Jogo→Sensor (RGB da esfera e rumble).
  2. **Alinhamento Ergonômico da Pegada Vertical ("Joinha"):** Aplica rotação própria 3D ($\det = +1$) mapeando `(move_x, move_y, move_z) = (+ds4_x, -ds4_z, +ds4_y)` para que a barra de luz do DualShock 4 apontando para cima coincida com a esfera do PS Move (`+Y_move = +4400` counts em repouso) e o touchpad frontal coincida com os botões frontais do PS Move (`+Z_move`).
  3. **Proxy IAT In-Process (`LegacyMove.dll` / `LegacyMove_x64.dll`):** Intercepta funções `SETUPAPI.dll`, `HID.DLL` e `KERNEL32.dll` dentro do processo do jogo com 100% de passthrough para dispositivos HID reais. Quando `active == 0` (modos de câmera), o PS Move virtual fica 100% invisível ao jogo. Quando `active == 1`, sintetiza relatórios ZCM2 de 49 bytes (`0x01`) a 100 Hz via `ReadFile` overlapped e grava os comandos `0x06`/`0x02` de `WriteFile` no canal de feedback.
- **App como administrador:** os canais IPC são criados com permissão para um jogo que roda sem elevação (`sensor/ipc_names.py`). Quando o jogo fecha, a vibração e o estado de conexão são zerados (`clear_psmove_feedback`).

### 11. `telemetry_benchmark.py` — Utilitários de Análise de Telemetria CSV
- **Responsabilidade:** Módulo utilitário de backend para análise de séries temporais de aceleração gravadas em `logs/`:
  1. Parsing de arquivos CSV de telemetria nos formatos legado (10 colunas) e estendido (13 colunas).
  2. Alinhamento temporal via correlação cruzada (*cross-correlation*) e reamostragem a 60 Hz.
  3. Cálculo de métricas comparativas: correlação de Pearson, atraso/latência média em milissegundos, picos G e P95.

### 12. `session_logger.py` — Subsistema de Log de Sessão e Telemetria de Dança (Diagnóstico de Suporte)
- **Responsabilidade:** Coordena o ciclo de vida de diagnóstico e o streaming de telemetria contínua da dança em tempo real.
  1. **Ciclo de Vida na Inicialização (Startup Reset & Arquivo de 5 Sessões):** Mantém soltos em `logs/` apenas os arquivos da sessão atual (`session.log` e CSVs ativos) e arquiva atomicamente até as **5 sessões anteriores** em subpastas datadas dentro de `logs/previous_sessions.zip` (`ZIP_DEFLATED`), migrando automaticamente eventuais arquivos legados `*_previous.*` e evitando perda de logs quando o usuário reabre o app várias vezes antes de pedir suporte.
  2. **Cabeçalho Diagnóstico Completo de Sistema:** Registra metadados do Windows (Build/Versão), modelo de CPU, contagem de núcleos, memória RAM física total e disponível via API Win32 `GlobalMemoryStatusEx`, runtime Python (PE compilado vs script) e versão do aplicativo.
  3. **Mapeamento Ativo de Controles:** Detecta e registra o dispositivo de controle em uso (DualShock 4 Bluetooth/USB em modo PS Move ZCM2 ou Câmera Óptica), atualizações de bateria e modo de conexão.
  4. **Streaming de Telemetria de Dança (CSV Assíncrono):** A partir do momento do `START TRACKING`, grava em buffer assíncrono em lote (batching) todas as métricas de movimento ($a_x, a_y, a_z, |G|$, velocidade da mão, coordenadas dos joints e FPS) com impacto computacional nulo (<0,1% CPU).
  5. **Resiliência a Falhas (Crash Diagnostics):** Instala interceptores globais para `sys.excepthook` e `threading.excepthook`, garantindo que qualquer encerramento inesperado grave o stack trace completo e feche os arquivos de forma limpa.
- **Início rápido e seguro:** as sessões antigas são compactadas em segundo plano (`archive_async`), e um `previous_sessions.zip` danificado não impede o app de abrir.

### 13. `kinect_emulator.py` — Emulador Zero-File Seletivo em Memória (Kinect OU PlayStation Move — 32-bit Legacy & 64-bit Legacy Lab)
- **Responsabilidade:** Detecção instantânea do processo do Just Dance Legacy (32-bit `Legacy.exe`) e **Legacy Lab / Legacy Lab Offline (64-bit `Legacy Lab.exe`, `LegacyLab_Offline.exe`)** com injeção seletiva por modo diretamente na memória RAM, sem injeção dupla desnecessária e sem modificar arquivos no disco:
  1. **Detecção Leve via Toolhelp32:** Varredura em tempo real (< 0.5 ms) identificando processos 32-bit (`Legacy.exe`, `JustDance.exe`) e 64-bit (`Legacy Lab.exe`, `LegacyLab_Offline.exe`), rejeitando launchers (`legacylab-launcher.exe`).
  2. **Injeção Seletiva por Modo (Zero Injeção Dupla):**
     - **Modos de Câmera (`pscam`, `webcam`, `phone_cam`):** Injeta exclusivamente `tools/Legacy20.dll` (32 bits — Legacy 2018) ou `tools/Legacy20_x64.dll` (64 bits — Legacy Lab / Offline), ambas compiladas a partir de `tools/legacy20_src/` (proxy COM nativo Kinect v2 / Durango com 25 joints, pool double-buffered e leitura única de `JMI2` por tick), aplicando patch atômico na IAT e Delay-Import IAT de `Kinect20.dll` (`GetDefaultKinectSensor`).
     - **Modos de Controle de Movimento (`ds4`, `phone_ctrl`):** Injeta exclusivamente `tools/LegacyMove.dll` (32 bits) ou `tools/LegacyMove_x64.dll` (64 bits) para emulação nativa de PlayStation Move ZCM2 (`Local\LegacyPSMoveState`), mantendo o Kinect totalmente fora do processo para evitar conflito de sensores.
     - Se o usuário trocar de modo com o jogo já aberto, o daemon anexa a DLL correspondente sob demanda.
  3. **Hardening & Diagnóstico:** Staging seguro em `%APPDATA%\LegacyPSCam_Sensor\tools\`, `PAGE_READWRITE`, diagnóstico explícito de `ERROR_ACCESS_DENIED (5)` e exposição de `kinect_hooked` e `psmove_hooked` em `get_status()`.

### 14. `player_slot.py` e `player_reid.py` — Pipeline Multi-Jogador (1P/2P), Memória Re-ID Anti-Swap & Anti-Fantasmas
- **Responsabilidade:** Separação modular entre o estado cinemático/máscara por slot (`player_slot.py`: `PlayerSlotState`, `PlayerFrame`, `MultiPoseFrame`, `build_durango_body25` com roll real de palma + `HandState`, `compose_player_index_mask`) e o motor de re-identificação/plausibilidade (`player_reid.py`: `AppearanceSignature`, `LongTermIdentityProfile`, `MultiPlayerAssociator`, `StaticBackgroundRejector`, `is_plausible_human_dancer`, `suppress_duplicate_poses`):
  0. **Tempo por Slot:** cada slot acumula o `dt` desde a sua última detecção real (`elapsed_dt`). Nos ticks de espera do Checkerboard, `InertialCoastingFilter.peek()` projeta a pose sem alterar o estado de *coasting*.
  1. **Isolamento de Slots & Pose-First IPC:** Cada dançarino opera seu próprio pipeline desacoplado com `HandAnchorFilter`, `UnifiedSkeletonEstimator`, `LimbEnergyScaler`, `RootSwayFilter`, `SkeletonCalibrator`, `CameraSpaceXTracker`, `PersonLockController` e `SilhouetteMaskBuilder`. Em sessões ao vivo (`AsyncPoseWorker`), o esqueleto (`write_pose_only()`) é publicado imediatamente via callback `on_pose_ready` **antes** da geração da máscara 320×240 (`finalize_deferred_mask`), do `resize`/`flip` de preview e do detector de gestos, reduzindo em 3–7 ms a latência pose-para-jogo. Durante frames de coasting (`handle_missing`), o slot também emite `body25` completo para continuidade nativa na `Legacy20.dll` / `Legacy20_x64.dll`.
  2. **Stereo Compartilhado 2P, Z-Buffer & Resgate de Braço Ocluído:** No modo PS4 Camera, o par estéreo é retificado uma única vez por frame em `SkalitzTracker`, o SGBM assíncrono armazena o mapa de profundidade bruto `160x100` com warping **Z-buffered** (`np.maximum.at`) para que P1 e P2 em profundidades distintas derivem máscaras independentes sem se recortarem, e `rescue_occluded_arm_depth()` usa um cache de templates limpos de braço (`conf >= 0.72`) para evitar travamento no tronco durante oclusões.
  2. **Detecção Dinâmica (`num_poses=3` em 2P) com Filtro Anatômico Unificado (`is_plausible_human_dancer`) e Pose NMS (`suppress_duplicate_poses`):** Em modo 2P, o MediaPipe opera com `num_poses=3`. Todos os candidatos passam pela validação anatômica unificada e por supressão de duplicatas baseada em geometria de tronco antes da atribuição de slots, eliminando falsos-positivos e propostas duplicadas.
  3. **Resolução de Inferência Otimizada (640px):** Buffer de inferência pré-redimensionado em 640px de largura, garantindo alta densidade de amostragem e estabilidade nas articulações periféricas (punhos e pés) para ambos os dançarinos.
  4. **Inércia Espacial de Slot & Trava de Aglomeração:** Aplica bônus de continuidade espacial (`CURRENT_SLOT_INERTIA_BONUS = 0.22`) e congela atualizações de assinatura visual durante sobreposições (`is_crowded`), impedindo contaminação de cor ou trocas impulsivas durante valsas e cruzamentos.
  5. **Momentum Cinemático Direcional:** Recompensa o vetor de deslocamento $(\vec{v} \cdot \vec{d})$ alinhado com a velocidade física dos dançarinos durante cruzamentos.
  6. **Auditoria de Separação:** Compara as assinaturas visuais multi-região contra as âncoras permanentes (`anchor_sig`) após o término do contato corporal, corrigindo qualquer inversão involuntária. A troca (`MultiPlayerAssociator._swap_slot_kinematics`) leva junto, além da posição e velocidade do perfil de identidade, todo o estado que lembra o dançarino: estimador, calibrador, cache corporal, rastreadores de câmera X/Y, fluxo óptico do punho, `arm_ik`, `LimbEnergyScaler`, `RootSwayFilter`, `HandQuaternionSmoother`, `SmallSpaceAssist`, a trava de pessoa e o `SilhouetteMaskBuilder` inteiro (com o `state_key` pelo qual o processo filho da silhueta guarda sua EMA temporal; o reset do slot renova esse `state_key`). Assim, um slot trocado entrega a mesma saída que um slot que seguiu o dançarino desde o início; o `HandAnchorFilter` não guarda estado por dançarino e fica onde está.

### 15. `camera_manager.py` — Pipeline de Câmera com Warm-Up em Standby & Lazy Loading PEP 562
- **Responsabilidade:** Pré-negociação do sensor de vídeo em segundo plano e transferência atômica com latência zero para o loop de rastreamento:
  1. **Background Camera Pre-Warming:** Instancia `LatestFrameCamera` 400ms após a renderização da interface gráfica em modo standby (`is_prewarming=True`), negociando DirectShow e WinUSB antecipadamente sem travar a interface.
  2. **Standby Throttling (<0.4% CPU):** Reduz a taxa de polling em idle para ~12 FPS no menu, eliminando consumo desnecessário de CPU antes do início da dança.
  3. **Handoff Atômico e Ativação Instantânea (`activate_live()`):** Ao clicar em "START TRACKING", a instância pré-aquecida é adotada instantaneamente pelo `tracking_session.py` com latência de ~0.3s (redução de 84% frente aos ~2.3s de negociação DirectShow fria).
  4. **Verificação de Compatibilidade (`is_compatible()`):** Se o usuário alterar resolução, preset, orientação ou olho da PS4 Camera, a instância anterior é reciclada com debounce de 300ms.
  5. **Lazy Loading PEP 562:** Submódulos secundários (`phone_camera`, `psmove_shared_memory`, `ds4_controller`, `telemetry_benchmark`) são carregados sob demanda apenas quando ativados pelo usuário, acelerando a inicialização da aplicação.

### 16. `ui/controllers/` — Camada de Controle Desacoplada (MVP / Controller Facade)
- **Responsabilidade:** Isola completamente a camada visual (`gui_qt.py`) da lógica de baixo nível, hardware, sockets e threads IPC:
  1. **`app_controller.py` (`SensorAppController`):** Fachada central (`QObject`) que atua como ponto único de coordenação entre os subcontroladores e a interface gráfica. Expõe sinais Qt thread-safe (`cameras_refreshed`, `pscam_state_changed`, `tracking_finished`), validação unificada pré-rastreamento (`validate_pre_tracking`) e limpeza determinística (`cleanup`).
  2. **`camera_controller.py` (`CameraController`):** Gerencia a descoberta de hardware PnP em tempo real (cada descoberta grava o snapshot PnP que viu; a checagem periódica e o fim de uma sessão só descobrem de novo se um dispositivo foi conectado ou removido), monitoramento da máquina de estados da PS4 Camera, thread pool de warm-up em standby com throttling adaptativo, compatibilidade de presets e transição atômica de câmera.
  3. **`device_controller.py` (`DeviceController`):** Orquestra o ciclo de vida dos servidores **Phone Camera** e **Phone Controller** (HTTPS/WSS, seleção de IP LAN, regras de Firewall, geração PIL de QR Code e desconexão), DualShock 4 (descoberta HID/Bluetooth, rumble, verificação de IMU congelada, leitura contínua de acelerômetro e preferência de sincronia da Light Bar) e readout em tempo real da emulação PlayStation Move (`get_psmove_readout`). Opera inteiramente sob demanda via PEP 562.
  4. **`session_controller.py` (`SessionController`):** Gerencia a thread de execução do rastreamento corporal/controle em background (`tracking_session.py`), a instância do emulador em memória (`KinectEmulatorDaemon`) e o fechamento seguro dos canais de memória compartilhada Windows (`KinectBridge` e `close_psmove_bridge`).

---

### 17. `webapp/` — WebApp novo (Legacy Lab) e Skalitz JS (Lite) no celular
- **Pacote:** `webapp/server.py` (servidor :8445), `webapp/legacylab_bridge.py` (protocolo do Legacy Lab), `webapp/static/phone_webapp.html` e `webapp/static/skalitz_js/`. Depende de `sensor/` (TLS, IPs da LAN, config, logs); `sensor/` nunca importa `webapp/` (verificado em `ModularProjectStructure`). No executável, `webapp/static/` vai como dado em `webapp/static`.
- **Responsabilidade:** port do núcleo de `skalitz/kinematics/skeleton_estimator.py` (`UnifiedSkeletonEstimator`) para os 33 pontos do BlazePose, rodando no navegador do celular no WebApp novo (`webapp/static/phone_webapp.html`).
- **Módulos:** scripts clássicos (IIFE que escrevem em `globalThis.SkalitzJS`), sem build. O servidor (`skalitz_js_bundle()` em `webapp/server.py`) os embute, em ordem, no lugar de `<!--__SKALITZ_JS__-->`. Os mesmos arquivos rodam no Node para os testes.
  - `core.js`: índices do BlazePose, ossos, eixos. Internamente y para cima e z para longe da câmera, como no motor Python.
  - `imm.js`: `IMMFilter` (mistura de modelos, predição com o braço escondido carregado pelo tronco, atualização com outlier confirmado no 2º quadro, ruído pela 3ª diferença, publicação com encolhimento de Wiener e absorção de trancos). Typed arrays, sem alocação por quadro.
  - `body.js`: `BodyModel` (eixos do tronco, ossos aprendidos, `fitBone`, `limitArm`, `limitKnee`, `zThrust`).
  - `guards.js`: `SideGuard` (troca esquerda/direita por membro).
  - `engine.js`: `Engine.process(world99, vis33, frameMs, latencyMs)`.
- **Ficou de fora:** silhueta, estéreo, multi-jogador/ReID, calibrador do play space, cirurgia de braço com fluxo óptico, conversão para 25 articulações e quatérnios.
- **Fluxo:** quadro da câmera (`requestVideoFrameCallback`) → MediaPipe → `Engine.process` → `cam_pose` com `sk: 1` → o PC repassa `w` sem o `_WebAppPoseFilter` → `JD_PhoneCameraData`. Com `webapp_pose_record`, o celular manda também o bruto (`wr`) e o PC grava `logs/webapp_pose_*.jsonl` (só pontos) para ajuste offline.

### 18. `platform_support.py` — Camada de Plataforma (Windows / macOS)
- **Responsabilidade:** é o único lugar que decide o que existe em cada sistema. Fornece `IS_WINDOWS` / `IS_MACOS`, a tabela `CAPABILITIES` (`PlatformCapabilities`), a pasta de dados (`user_data_root()`), a pasta dos canais em arquivo (`ipc_dir()`) e `open_in_shell()` (Explorer / Finder).
- **Capacidades:**

  | Capacidade | Windows | macOS |
  |---|---|---|
  | `game_hook` (injeção no Just Dance) | sim | não: o `KinectEmulatorDaemon` fica inerte (`available=False`, `last_error_code="platform_unsupported"`) |
  | `named_shared_memory` (`mmap` com `tagname`) | sim | não: os canais viram arquivos (abaixo) |
  | `ps4_camera`, `ds4_hid`, `framebus`, `gesture_input` | sim | não |
  | `webcam`, `phone`, `system_tray` | sim | sim |
  | `opencv_window_thread` (janela OpenCV fora da thread principal) | sim | não: a sessão roda sem janela de prévia e o botão do menu vira **STOP TRACKING** |

- **Canais IPC:** todo canal é aberto por `sensor.ipc_names.open_shared_channel(nome, tamanho)`. No Windows é o mesmo `mmap(-1, tamanho, tagname=...)` de sempre. Fora dele é um arquivo de mesmo tamanho em `ipc_dir()`, com o nome do canal sem `Local\` (`LegacyWebcamKinectBody25.bin`), o formato `filemap` do kit macOS, para um processo dentro do Wine mapear os mesmos bytes. O contrato binário e o seqlock não mudam.
- **Câmera e inferência no macOS:** webcam só por AVFoundation (`open_non_windows_capture`; o fallback FFmpeg do OpenCV derruba o processo quando a permissão de câmera é negada), nomes pelo `system_profiler SPCameraDataType` na mesma ordem do OpenCV, e MediaPipe no delegate GPU (Metal) por padrão (`wants_mediapipe_gpu_delegate`, chave `macos_gpu_delegate`).
- **Estado:** no macOS o app abre, rastreia e grava os canais em arquivo; o jogo só os recebe com a ponte do lado Wine do kit (`tools/macos_test_kit/`), ainda não testada num Mac.

## 🎮 Integração de Hardware: PlayStation 4 Camera (OV580 — Backend Nativo WinUSB)

A PlayStation 4 Camera (incluindo a versão **PlayStation 4 Camera Slim** CUH-ZEY2 e CUH-ZEY1) utiliza o controlador **OmniVision OV580** acoplado a dois sensores estéreo **OmniVision OV9713**.

```
[ PS4 Camera (USB 3.0) ]
        │
        ▼ (VID: 0x05A9, PID: 0x0580 - Bootloader sem firmware)
[ sensor.ps4_backend.PS4FirmwareManager ]
        │  1. Valida SHA-1/SHA-256 (%ProgramData%\LegacySensor\Firmware\firmware.bin)
        │  2. Envia 68.032 bytes em blocos de 512B via WinUsb_ControlTransfer + Reboot (0x5B)
        ▼ (VID: 0x05A9, PID: 0x058B - Composite Video MI_00)
[ sensor.ps4_backend.PS4UsbDevice + PS4CameraBackend ]
        │  3. Abre Interfaces 0 (VideoControl) e 1 (VideoStreaming Alt 1)
        │  4. Executa UVC Probe/Commit (YUY2 1280x800 @ 60 FPS) + Auto-Exposure (CT_AE_MODE=0x02)
        │  5. Mantém anel isócrono de 8 URBs (WinUsb_ReadIsochPipeAsap) no Endpoint 0x81
        │  6. Desempacota linhas de 3448 px e separa Olho Esquerdo (@96B) e Olho Direito (@2656B)
        ▼
[ LatestFrameCamera (sensor/camera_manager.py) ]
        │  7. Entrega o Olho Direito por padrão (ou Olho Esquerdo) em BGR ao PoseTracker
```

1. **Autossuficiência em Espaço de Usuário:** O `LegacyPSCam_Sensor` gerencia todo o ciclo de vida da câmera diretamente sobre o driver oficial `WinUSB.sys` da Microsoft via `winusb.dll`, sem depender de processos externos, aplicativos de bandeja ou câmeras virtuais.
2. **Gerenciamento Criptográfico de Firmware:** O arquivo `firmware.bin` (68.032 bytes, SHA-1 `8b8a6621d358f6782c2e3b31aac2cdfb25102c00`) é armazenado em `%ProgramData%\LegacySensor\Firmware\` e carregado automaticamente a cada nova conexão física.
3. **Seleção de Olho e Preparação Estéreo Atômica:** Ambos os sensores OV9713 (Esquerdo e Direito) são extraídos do mesmo `_demuxed_seq` via `read_synced_pair()` / `LatestFrameCamera.read_synced()` com despertar event-driven (`_new_frame_event`, zero polling sleep) e timestamp preciso de chegada USB (`_last_frame_perf`), eliminando defasagem de 1 frame entre olho primário e secundário em movimentos rápidos.
