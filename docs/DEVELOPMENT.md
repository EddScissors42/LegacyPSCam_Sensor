# 💻 Guia do Desenvolvedor — Legacy PSCam Sensor

Este documento é o guia técnico para desenvolvedores que desejam manter, refatorar ou adicionar novos recursos ao **Legacy PSCam Sensor**. Ele define as convenções de código, diretrizes de segurança arquitetural, procedimentos de teste e boas práticas de engenharia.

---

## 📐 Padrões de Código e Convenções

O projeto segue estritamente as convenções padrão do ecossistema Python (PEP 8) com adaptações específicas para visão computacional de alta performance:

- **Nomenclatura:**
  - Classes: `PascalCase` (`CameraManager`, `AdaptiveSmoother`, `PoseTracker`).
  - Funções e Métodos: `snake_case` (`run_tracking_session`, `write_pose`, `_setup_styles`).
  - Constantes Globais: `UPPER_SNAKE_CASE` (`SHARED_NAME`, `JOINT_COUNT`, `THEME`).
  - Variáveis Privadas ou Internas: prefixo com sublinhado (`_capture_loop`, `_is_running`).
- **Manipulação de Caminhos:** Utilize exclusivamente `pathlib.Path` em vez de manipulação manual de strings com `os.path.join`.
- **Tipagem e Documentação:** Todas as novas classes e métodos públicos devem conter docstrings concisas e tipagem de argumentos e retorno quando aplicável.
- **Isolamento de SO:** Qualquer chamada a subprocessos ou comandos de sistema deve tratar `os.name == 'nt'` de forma segura, suprimindo janelas de prompt indesejadas via `subprocess.CREATE_NO_WINDOW`.

---

## 🏷️ Padrão Oficial de Versionamento e Título da Aplicação

O projeto adota uma convenção estrita de versionamento semântico pragmático centralizada em `version.py`:

```python
__version__ = "0.14.2"
STAGE = "Alpha"
VERSION_STRING = f"v{__version__} ({STAGE})"
APP_NAME = "Legacy PSCam Sensor"
WINDOW_TITLE = f"{APP_NAME} {VERSION_STRING}"
ENGINE_NAME = "Skalitz Tracking Engine"
ENGINE_VERSION = "0.1.1"
```

### Regras de Versionamento e Release:
1. **Mudanças Pequenas (Bugfixes, ajustes de UI, novos assets/ícones):** Altere estritamente o **terceiro dígito** (`0.14.0` ➔ `0.14.1`).
2. **Grandes Mudanças / Refatorações Significativas:** Altere o **segundo dígito** (`0.14.x` ➔ `0.15.0`).
3. **Altera-se apenas ao preparar release:** Alterações em `version.py` e criação de tags `vX.Y.Z` são feitas somente ao preparar uma release explícita.
4. **Título da Janela e Rodapé:** O título da janela principal (Qt 6) exibe o número da versão acompanhado do estágio (ex.: `"Legacy PSCam Sensor v0.14.0 (Alpha)"`).

---

## 🛡️ Regras Inegociáveis de Segurança e Estabilidade

Qualquer desenvolvedor ou agente deve respeitar quatro regras de ouro para não quebrar a pontuação do jogo nem causar travamentos:

### 1. Preservação do Frame Bruto na Inferência
```python
# CORRETO: MediaPipe sempre recebe o frame como a câmera capturou
results = self.landmarker.detect_for_video(mp_image, timestamp_ms)

# ERRADO: Nunca inverta o frame antes da IA!
# frame_flip = cv2.flip(frame, 1)
# results = self.landmarker.detect_for_video(frame_flip, timestamp_ms)
# (Isso inverte braço esquerdo e direito, zerando a pontuação no jogo!)
```

### 2. Timestamps Estritamente Crescentes
O MediaPipe Tasks API em modo `RunningMode.VIDEO` lança `ValueError` fatal se receber dois frames com o mesmo timestamp em milissegundos. Sempre garanta:
```python
timestamp_ms = max(now_ms, self.frame_index)
if timestamp_ms <= self.last_timestamp_ms:
    timestamp_ms = self.last_timestamp_ms + 1
self.last_timestamp_ms = timestamp_ms
```

### 3. Preservação de FourCC para a PlayStation 4 Camera
O driver da PS4 Camera (OV580) expõe vídeo em YUY2/NV12. Forçar `'MJPG'` em câmeras PS Camera quebra a negociação DirectShow do Windows. Use a flag `is_pscam`:
```python
if target_fps >= 50 and not is_pscam:
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
```

### 4. Contratos Binários da Memória Compartilhada
O arquivo mapeado `Local\LegacyWebcamKinectBody25` deve ter exatamente **4.976 bytes** (25 articulações Kinect v2 por slot) e o protocolo seqlock deve alternar entre ímpar durante escrita e par ao finalizar.

### 5. Desacoplamento Estrito entre UI e Backend (Padrão MVP / Controllers)
Toda lógica de hardware (câmeras, DirectShow, WinUSB), rede (servidores HTTPS/WSS Phone Camera e Phone Controller), dispositivos (DualShock 4 HID e ponte IPC PlayStation Move) e ciclo de vida de sessões de tracking DEVE residir exclusivamente nos controladores em `ui/controllers/` (`CameraController`, `DeviceController`, `SessionController`, unificados por `SensorAppController`). A classe `LegacySensorQtGUI` em `ui/gui_qt.py` deve atuar puramente como camada View de apresentação visual, delegando operações para `self.controller` e reagindo a sinais Qt thread-safe.

### 6. Templates Estáticos WebApp, Rastreabilidade de Exceções, Lint Ruff e Dependências Limitadas
- **Templates HTML5 Externos:** Os templates HTML/CSS/JS dos WebApps antigos residem em `assets/webapp/` (`mobile_webapp.html`, `phone_controller.html` e `expired_session.html`) e são carregados por `sensor/phone_camera.py` e `sensor/phone_controller.py`; o WebApp novo tem o próprio pacote `webapp/` (página e Skalitz JS em `webapp/static/`, lidos por `webapp.load_static`), evitando strings HTML/JS gigantes hardcoded no código Python.
- **Análise Estática (`pyproject.toml` / Ruff):** O projeto impõe `select = ["E9", "F", "B"]` (erros de sintaxe, Pyflakes e flake8-bugbear) com **0 erros** em `main.py`, `version.py`, `test_suite.py`, `sensor/`, `ui/`, `skalitz/`, `pose_backends/` e `tests/`.
- **Isolamento do Skalitz Tracking Engine (`tests/test_skalitz_isolation.py`):** O pacote `skalitz/` não pode importar `mediapipe`, `pose_backends`, `PySide6`, `ui`, `sensor` ou `ctypes.windll`. Todo acesso ao MediaPipe fica confinado em `pose_backends/mediapipe/`, e todo `SkalitzTracker`/`PoseTracker` exige explicitamente `backend=` ou `backend_factory=` (ex.: `backend_factory=pose_backends.create_pose_backend`), lançando `TypeError` se ambos forem omitidos. Capacidades opcionais e helpers de sondagem vivem em `skalitz/types.py`.
- **Logging Estruturado com Throttling (Zero `except Exception: pass` Silencioso):** Em loops de alta frequência e nos módulos centrais de runtime (`sensor/tracking_session.py`, `sensor/preview_window.py`, `sensor/session_telemetry.py`, `sensor/controller_sessions.py`, `skalitz/engine/async_pipeline.py`, `pose_backends/mediapipe/backend.py`, `sensor/kinect_shared_memory.py`, `sensor/phone_camera.py`, `sensor/phone_controller.py`, `webapp/server.py` e `ui/controllers/`), é proibido engolir exceções amplas com `except Exception: pass` (verificado via AST em `tests/test_session_split_and_observability.py`); restrinja às exceções esperadas de I/O (`OSError`, `ssl.SSLError`, `ValueError`) ou utilize `log_throttled(key, level, category, message)` para registrar falhas em `session.log` sem inundar o disco.
- **Limites de Versão no `requirements.txt`:** Todas as dependências externas possuem limites inferiores e superiores (`>=X.Y.Z,<MAJOR`) para prevenir quebras por atualizações major incompatíveis.
- **Blindagem de Segurança & Anti-Falso-Positivo (Emulador Kinect, TLS, WebSockets & PyInstaller):** O patch da IAT em `sensor/kinect_emulator.py` deve usar exclusivamente `PAGE_READWRITE` (`0x04`) e permissões mínimas `PROCESS_INJECT_ACCESS` (nunca `PAGE_EXECUTE_READWRITE` ou `PROCESS_ALL_ACCESS`), revalidando o SHA-256 da DLL proxy em disco antes de `LoadLibraryW` (`_verify_staged_dll_integrity`); chaves privadas TLS (`sensor/tls_manager.py`) recebem permissão `0o600` em POSIX; upgrades WebSocket `/ws` nos 3 servidores LAN validam o header `Origin` via `ws_origin_allowed()` (`sensor/lan_wss.py`); e `packaging/legacy_pscam_sensor.spec` embute metadados PE oficiais via `VSVersionInfo`.

---

## 🧪 Procedimento de Testes e Validação Obrigatória

Antes de aprovar qualquer modificação de código, execute a suíte de testes integrada (que executa com isolamento hermético de `%APPDATA%`, bloqueia warm-up de câmera por timer e inicialização física da PS4 Camera, usa porta efêmera `0` e encerra singletons de servidores de telefone ao final — nunca modificando as configurações reais do usuário nem ocupando as portas `8443`/`8444`/`8445`):

```powershell
# Execução completa padrão (19/19 suítes integradas + todos os 89 módulos em tests/)
python LegacyPSCam_Sensor/test_suite.py

# Listar nomes das 20 entradas (19 integradas + ModularUnitTests)
python LegacyPSCam_Sensor/test_suite.py --list

# Rodar apenas suítes específicas (vírgula ou repetível, case-insensitive)
python LegacyPSCam_Sensor/test_suite.py --only ConfigManager,KinectSharedMemory

# Rodar apenas módulos/classes/testes específicos em tests/ (-m / --module, repetível)
python LegacyPSCam_Sensor/test_suite.py --module test_lan_wss -m tests/test_skalitz_isolation.py

# Habilitar captura física ao vivo da PS4 Camera no PS4NativeBackend (opt-in)
$env:LEGACYPSCAM_HW_TESTS = "1"; python LegacyPSCam_Sensor/test_suite.py --only PS4NativeBackend

# Incluir os testes de tempo do heartbeat WebSocket em test_lan_wss (opt-in, cerca de 1 min)
$env:LEGACYPSCAM_SLOW_TESTS = "1"; python LegacyPSCam_Sensor/test_suite.py --module test_lan_wss
```

Variáveis dos testes de caracterização (golden). Use as de regravação **só para uma mudança de comportamento intencional**, e diga isso no commit:

- `LEGACYPSCAM_REGEN_GOLDEN=1` (`tests/test_player_slot_characterization.py`): regrava `tests/fixtures/player_slot_golden.json` a partir do código atual antes de comparar.
- `LEGACYPSCAM_GOLDEN_STRICT=1` (`tests/test_player_slot_characterization.py`): compara também o sha1 dos registros em precisão total de cada cenário (bit a bit, bytes da máscara incluídos), que só bate na máquina onde o fixture foi gravado; sem ela, a comparação usa floats arredondados com tolerância `1e-6` e contagem de pixels da máscara.
- `LEGACYPSCAM_PRINT_GOLDEN=1` (`tests/test_refactor_characterization.py`): imprime os digests SHA-256 novos dos traços do `SkalitzTracker` e da admissão no jogo (`GOLDEN ...`); o teste continua falhando até os valores serem copiados para `_GOLDEN` / `_ADMISSION_GOLDEN` no próprio arquivo.

Você também pode executar diretamente a suíte modular `unittest` (compatível com `unittest discover` e `pytest`):

```powershell
python -m unittest discover -s LegacyPSCam_Sensor/tests -v
```

A suíte cobre 19 áreas integradas (`19/19 PASSED`) mais os **94 módulos** `unittest` em `tests/test_*.py` (incluindo `test_webcam_device_match.py`, `test_tuner_flow.py`, `test_tuner_home.py`, `test_tuner_scene.py`, `test_lan_wss.py`, `test_critical_audit_fixes.py`, `test_hardening_and_debt_fixes.py`, `test_backend_warm_races.py`, `test_crop_lane_thresholds.py`, `test_legacy20_com_identity.py`, `test_legacymove_dll.py`, `test_tracker_race_fixes.py`, testes de caracterização de `SkalitzTracker`, `PlayerSlotState`, `AsyncPoseWorker`, `_CameraTrackingSession` e UI, além de `test_tracking_math.py`, `test_controllers_and_cli.py`, `test_audit_fixes.py`, `test_session_and_ps4_backend.py`, `test_tracking_phase5.py`, `test_gpu_accelerator.py`, `test_async_pipeline_and_webcam.py`, `test_auto_updater.py`, `test_level1_optimizations.py`, `test_phone_controller.py`, `test_phone_webapp_and_legacylab.py`, `test_ps4_camera_enhancements.py`, `test_relay_and_cpu_scheduler.py`, `test_smooth_dll_and_zero_copy.py`, `test_mediapipe_turbo.py`, `test_skalitz_isolation.py`, `test_priority1_fixes.py`, `test_priority2_fixes.py`, `test_priority3_contracts.py`, `test_p0_audit_fixes.py`, `test_p1_audit_fixes.py`, `test_capture_resilience.py` (relógio PTS, exposição, despertar do relay e câmera travada), `test_reliability_fixes.py` (recuperação do rastreamento, controles, celular, atualizador e interface), `test_skeleton_estimator.py` (estimador único e fusão estéreo contra movimento sintético de posição conhecida), `test_small_space.py` (Small Space Assist: braços e pernas fora da imagem, ganho lateral, silhueta e aviso), `test_ipc_isolation.py` (canais de teste separados dos reais e emulador sem conectar ao jogo), `test_camera_discovery_dedupe.py` (descoberta de câmeras sem repetição), `test_dll_writer_liveness.py` (a `Legacy20_x64.dll` larga o corpo e a silhueta quando o app para de escrever), `test_firewall_scope.py` (regra do firewall restrita à rede local), `test_ps4_stream_shutdown.py` (parar a PS4 Camera durante uma abertura lenta não deixa o handle WinUSB preso; reconexão com espera crescente; erros no `session.log`), `test_webcam_release.py` (a webcam é liberada mesmo se a thread de captura estiver presa numa reabertura), `test_tracking_continuity.py` (inércia de 650 ms para quedas no meio da imagem e 250 ms na borda, atenuação lateral desligada depois que o rastreamento cai, colunas `coasting` e `missing_joints` da telemetria), `test_relay_workers_and_solo_2p.py` (revezamento com N workers, 2P com um dançarino pelo revezamento e sonda do segundo dançarino, largura fixa de 480 px, 2P com dois dançarinos em pistas de recortes alternadas, sonda que esconde o dançarino seguido e só roda com movimento ou a cada 2 s), `test_post_processing_trims.py` (estéreo com busca estreita igual à larga e volta à faixa inteira, `_clamp` igual ao `np.clip`), `test_silhouette_process.py` (silhuetas no processo filho iguais às da thread, volta para a thread se o filho morrer, ligação no gravador de imagem e `freeze_support()` no `main.py`), `test_background_mode.py` (Background Mode na bandeja; inclui a webcam selecionada mantida aberta em espera (aberta já no início do processo e adotada pelo controlador), a chave para desligar e a volta ao "tudo desligado" ao trocar para a PS4 Camera), `test_floor_posture.py` (agachado ou curvado não conta como troca de dançarino e mantém os ossos, uma pessoa menor em pé ainda conta; a busca na imagem inteira mantém a silhueta da IA também no 4P; uma pose menor dentro do corpo de quem está no chão é liberada, e o corpo inteiro fica com o slot e o lugar no jogo, sem virar "segundo dançarino" na sonda; com o estéreo, alguém menor 1,2 m atrás continua sendo outra pessoa; blindagem de movimentos no chão: corpo deitado horizontal/prancha em 16:10 e 4:3 passa em rastreamento e falha em sala vazia, Dance Lock aceita queda + rolamento lateral sem poluir cor/ombro e desliga ROI lateral no chão, coasting no chão amortece descida e sustenta 900 ms, warm re-acquire anisotrópico recupera no 1º frame em 1P e em 4P, e `MultiPlayerAssociator` mantém P1 no slot 0 em quedas rápidas), `test_energy_scale.py` (com 1.0 o esqueleto não muda; abaixo de 1 o ângulo do cotovelo anda proporcionalmente menos, com ossos, tronco e pose média iguais; `z_scale` reduz o balanço em profundidade Z preservando amplitude XY; `deadzone_rad` suprime micro-tremor angular mantendo movimentos amplos; calibrador pelo celular e slider live na aba Experimental), `test_energy_meter.py` (medidor `EnergyFactor` das 8 articulações: parado perto de zero, isolamento braço direito vs agachamento nas pernas, invariância a translação/giro rígido, quadros duplicados a 60 Hz sobre IA 30 Hz, integração com `energy_scale` e renderização normal/PiP do overlay `[D]`), `test_session_log_archive.py` (rotação compactada de logs em `logs/previous_sessions.zip`: somente sessão atual solta, retenção FIFO das últimas 5 sessões com `session.log` e CSVs, migração de legados `*_previous.*`, recuperação de zip corrompido e proteção de `--version`), `test_static_ghosts.py` (pose parada onde já houve um fantasma é ignorada pela sonda; quem se mexe no mesmo lugar ou fica parado em outro lugar ainda conta; quem dançou não deixa fantasma), `test_depth_noise.py` (inclui a profundidade do braço e da perna em repouso: o vai-e-vem lento do z de braços e pernas some — derrubando a energia falsa das pernas — enquanto socos frontais, agachamentos e chutes saindo do repouso são seguidos, pernas ocultas acompanham o quadril e `_resolve_leg` decai suavemente sem salto de 1 quadro; o raio de tremor: pulso parado para de tremer, ondas lentas e rápidas mantêm velocidade e posição; o ajuste dos ossos: ruído da imagem não vira movimento de profundidade e um alcance para a frente não atrasa; o braço com profundidade do estéreo: o tremor do quadro continua contando; tremor da profundidade do antebraço aprendido por articulação: pulso parado deixa de parecer agitado, ombro mantém a confiança no z, alcance real para a frente continua sendo seguido; leituras estéreo espalhadas do pulso perdem peso, as nítidas mantêm a confiança total), `test_background_warmup.py` (modelos extras do MediaPipe criados fora da thread que chama: recortes do 4P, pistas, revezamento, sonda e troca do modo de FPS baixo sem pausa; `close()` no meio de um build; falha só tentada de novo depois de 10 s; o rastreador pula os recortes enquanto não ficam prontos), `test_fps_cap.py` (trava de 30 quadros/s: câmera de 60 Hz dá 30 constantes, webcam de 30 mantém todo quadro, laço lento nunca é segurado, `0` desliga), `test_game_slots.py` (slot fixo no jogo para cada jogador, P1 para quem joga sozinho, jogador perdido segurado por 0,8 s, segunda pose em cima de um dançarino liberada, imagem com borda para quem chega perto da câmera), `test_duo_crops.py` (recortes do 2P cortados na linha entre os dois dançarinos sem cortar o próprio corpo, mãos sobrepostas deixam os recortes para o limite de sobreposição; o recém-chegado da sonda ganha um recorte ao lado de quem já é seguido, no primeiro slot vazio), `test_game_admission.py` (quem assiste, filma, passa andando ou dança longe atrás não entra no jogo; quem dança no lugar entra; quem fica parado enquanto outro dança sai e volta dançando; quem o app perde num slot e acha em outro continua jogando, e um espectador em outro lugar não herda a vaga), `test_idle_and_crop_schedule.py` (4P elástico: pose sobre um dançarino rastreado não abre slot novo, semente da sonda entra nos candidatos sem duplicar, jogadores por câmera; modo idle: 4 buscas por segundo com a sala vazia e parada, busca no mesmo quadro quando a imagem muda, nunca com alguém rastreado; divisão justa dos recortes de 3P/4P com jogadores próximos e cruzamento indo ao quadro inteiro), `test_kinect25_layout.py` (as 25 articulações Kinect v2 em ordem `JointType` no motor inteiro: nomes, árvore de 24 ossos, `Neck` / `HandTip` / `Thumb` recalculados por `refresh_derived_joints` e `body25_from_joints` recusando listas de 20), `test_skalitz_studio.py` (mapa de profundidade do Skalitz Studio alinhado ao olho principal, calibração estéreo do app, abas, ambiente 3D com mouse, estabilizador do ambiente e corte de flying pixels, pessoa em branco fora da memória, fluxo em threads, janela Qt offscreen, lançador `SkalitzStudio.exe`, exportação `.ply` e ferramenta fora do build)):

| Teste | Módulo Testado | Critério de Sucesso |
|---|---|---|
| `test_project_structure` | `skalitz/`, `pose_backends/`, `sensor/`, `ui/`, `assets/` | Integridade da estrutura modular, interface Qt 6 (`LegacySensorQtGUI`, `UIPagesMixin`), `launch_app`, assets e instanciação offscreen Qt6. |
| `test_config` | `sensor/config_manager.py` | Leitura, escrita, persistência e parsing de presets de resolução/FPS. |
| `test_shared_memory` | `sensor/kinect_shared_memory.py` | Tamanho exato de 4.976 bytes (`JDB2`, 25 articulações Kinect v2 com `Neck` derivado entre `SpineShoulder` e `Head`), paridade seqlock, máscara `JMI1`/`JMI2`, isolamento por `tagname` customizado e verificação PE32/PE32+ + export exato `GetDefaultKinectSensor` de `Legacy20.dll` e `Legacy20_x64.dll`. |
| `test_hand_anchor` | `skalitz/kinematics/pose_filters.py` | Extrapolação correta do antebraço em 3D/2D e guarda anatômica contra estiramento excessivo e dobramento invertido do punho. |
| `test_adaptive_smoother` | `skalitz/kinematics/pose_filters.py` & `arm_guards.py` | Filtro One-Euro 3D contínuo em tempo com derivada filtrada desacoplada XY/Z, raio de histerese suave em repouso (`15 mm XY / 20 mm Z`), guarda dedicado contra Z-flips monoculares de 1 frame (`2,35 m/s`), anti-whiplash, limitador físico de aceleração de saída para `Legacy Lab` (`CurrentEnergyFactor`), supressão >60% de jitter alternado `±2.5 cm` a 22 FPS, rampa lenta contínua `0.30 m/s` sem inversões/pulsações, resposta instantânea em golpes rápidos, proteção contra saltos >35 cm, One-Euro 1D no `CameraSpaceXTracker` e invariância exata de constante de tempo em 30/60/120 FPS. |
| `test_calibrator` | `skalitz/kinematics/calibration.py` | Validação de eixos do Kinect nos 3 tiers, refinamento progressivo de escala ereta, ausência de *Z-popping* estéreo por membro, `apply_slot_snap` $C^0$-contínuo e `CameraSpaceYTracker` (agachamentos/saltos). |
| `test_pose_tracker` | `skalitz/engine/tracker.py`, `pose_backends/mediapipe/` & `skalitz/vision/body_mask.py` | Rajada de frames com intervalo < 1ms sem disparar exceção de timestamp, máscara anatômica 320x240 e cache `%APPDATA%` de modelos. |
| `test_overlay` | `skalitz/overlay.py` | Renderização do HUD, silhueta ROI e esqueleto sem falhas numpy. |
| `test_camera_manager` | `sensor/camera_manager.py`, `camera_win32.py`, `framebus_reader.py` & `camera_capture.py` | Snapshot PnP ultrarrápido (< 3ms via `cfgmgr32.dll`), máquina de estados da PS4 Camera, enumeração OpenCV/SetupAPI, leitor `FrameBusReader`, detecção rápida de quadro preto e auto-crop de stereo Side-by-Side. |
| `test_telemetry_and_adaptive_benchmark` | `sensor/telemetry_benchmark.py` & `sensor/psmove_shared_memory.py` | Correlação cruzada de telemetria CSV, contrato binário `Local\LegacyPSMoveState` (`PSM1` 128B), rotação 3D da pegada vertical ("joinha"), relatório ZCM2 de 49 bytes, bitmask de botões anti-duplo-clique (`R1 = Move`, `R2 = Trigger` sem duplicar botões faciais de menu no DS4 físico), retorno RGB/rumble e integridade binária PE32/PE32+ de `LegacyMove.dll` / `LegacyMove_x64.dll`. |
| `test_ps4_native_backend` | `sensor/ps4_backend/` | Verificação de pacote INF, validação SHA-1/SHA-256 do firmware OV580, depacketizer UVC, demultiplexação independente dos dois sensores (Olho Direito e Esquerdo) e captura ao vivo em hardware físico a 60 FPS (opt-in via `LEGACYPSCAM_HW_TESTS=1`). |
| `test_stereo_vision_engine` | `skalitz/vision/stereo_matcher.py` | Calibração de fábrica rígida ($B=85.2\text{ mm}$), sinal correto de `stereoRectify`, triangulação sub-pixel `PyrLK` (curta ~1m em 1280x800 e longa >3.2m no olho direito) + auto-calibração vertical epipolar, máscara de profundidade densa (320x240) e integração com `SkeletonCalibrator`. |
| `test_ds4_controller` | `sensor/ds4_controller.py` | Identificação de VID/PID oficiais e clones (ShanWan, DragonRise), filtro permissivo, pontuação de interface HID, CRC-32 de Output Report `0x11`, gatilho analógico `R2`, streaming PS Move (`set_psmove_streaming`), sincronia Light Bar/rumble, travamento de escala IMU em repouso e trava permanente de offset IMU contra queda livre 0G no Report `0x11` (coberto também em `tests/test_tracking_math.py`). |
| `test_kinect_emulator` | `sensor/kinect_emulator.py` & `tools/Legacy20*.dll` | Ciclo de vida do daemon em segundo plano para Just Dance Legacy 2018 (32-bit) e Legacy Lab / Legacy Lab Offline (64-bit), match exato de executável (anti-substring), validação PE32/PE32+, integridade binária de `Legacy20.dll`, `Legacy20_x64.dll`, `LegacyMove.dll` e `LegacyMove_x64.dll`, pipeline COM Durango ao vivo + pacer QPC 30.000 Hz, chave `psmove_hooked` e roteamento de callbacks de status. |
| `test_session_logger` | `sensor/session_logger.py` | Rotação/limpeza automática de sessão anterior, diagnóstico de sistema (SO, CPU, RAM), mapeamento de controles, streaming CSV assíncrono com escaping `csv.writer`, drenagem sem perda de linhas e restauração de exception hooks. |
| `test_person_lock_subsystem` | `skalitz/vision/person_lock.py`, `player_reid.py`, `skalitz/engine/player_slot.py` & `skalitz/kinematics/pose_filters.py` | Predição inercial em micro-quedas (coasting 3D/2D + translação de máscara + LERP de reentrada), trava de identidade por histograma HSV do tronco e continuidade espacial, gate multi-camada anti-objetos na aquisição em sala vazia (cabeça/escala + segmentação neural do tronco + confirmação temporal de 4 frames), estabilidade de `Head.z` no `SkeletonCalibrator` e chaves modulares de bypass. |
| `test_arm_raise_gesture` | `skalitz/vision/gesture_detector.py` & `sensor/gesture_win32.py` | Máquina de estados do gesto de braço levantado (`[ENTER]`), progresso percentual, disparo e cooldown. |
| `test_phone_camera_webapp` | `sensor/phone_camera.py` & `tls_manager.py` | Gerador QR Code ISO/IEC 18004 puro em Python, chave RSA-2048 única por instalação + certificado TLS X.509v3 (`TLSv1.2+`, 365 dias), ranking inteligente de interfaces LAN, diagnóstico de Windows Firewall, autenticação de token, fragmentação WebSocket RFC 6455, resiliência a JSON malformado, streaming JPEG, Cool Mode térmico Android e Standby Frio. |
| `test_multi_player_tracking` | `skalitz/engine/player_slot.py`, `skalitz/vision/player_reid.py` & `skalitz/engine/tracker.py` | Rastreamento de 2 jogadores (2P Duo), contrato binário `JDB2` (slots 0 e 1) e `JMI2` (máscara indexada 1 e 2), singleton `get_kinect_bridge()`, memória de identidade anti-swap em valsas/cruzamentos, gesto `[ENTER]` de P2, cores P1 Azul / P2 Laranja Claro e controles 2P na UI Qt 6. |

### Testes da Skalitz JS (JavaScript)
A Skalitz JS (Lite) (`webapp/static/skalitz_js/`) tem testes em `tests/js/skalitz_js.test.js` (`node:test`), rodados com `node --test tests/js/skalitz_js.test.js` (no Windows, passe o arquivo, não a pasta). `tests/test_skalitz_js.py` roda essa suíte dentro do `test_suite.py` quando há Node.js instalado (sem Node, esse teste é pulado). Ele também confere a página servida com os módulos embutidos, cada `<script>` passando no `node --check`, o `sk: 1` pulando o filtro do PC e o gravador `webapp_pose_record`.

### Rodando os Testes com o App ou o Jogo Abertos
Os testes usam cópias próprias dos canais de memória compartilhada: `tests/__init__.py` e `test_suite.py` definem `LEGACYPSCAM_IPC_NAMESPACE=Test<pid>`, e todo canal é aberto como `<nome real>_Test<pid>` (`sensor/ipc_names.py`). Nesse modo o `KinectEmulatorDaemon` também nunca procura nem conecta ao jogo. Assim a suíte não escreve um corpo falso no jogo, e os dados do app não quebram os testes.

As exceções são os 4 testes que carregam `tools/Legacy20_x64.dll`, cujos nomes de canal estão compilados na DLL. Eles usam os nomes reais via `tests/_real_ipc.py` e são pulados com aviso quando algum canal real já existe (app ou jogo aberto). Para cobertura completa, rode a suíte com os dois fechados.

### Calibração Guiada do Play Space (Skalitz Tuner) em Desenvolvimento
A aba **Calibration**, o assistente **Play Space Calibration** e o uso do perfil gravado pelo motor ficam desligados nas releases (`PLAY_SPACE_CALIBRATION_ENABLED = False` em `skalitz/kinematics/play_space_calibrator.py`, lido por `play_space_calibration_enabled()`). Para trabalhar nela sem mudar a constante, abra o app com `LEGACYPSCAM_DEV_PLAY_SPACE=1`. `tests/test_play_space_calibration.py` liga essa variável para os testes da própria calibração e verifica, com ela desligada, que a aba some, o assistente não abre e o motor ignora o perfil. Para lançar a função, troque a constante para `True`.

Para testar a nova geração do assistente de forma isolada diretamente na **PlayStation 4 Camera** (em **tela cheia**, sem abrir o app inteiro e **sem etapa de Sala Vazia**), use o executável standalone **`SkalitzTuner.exe`** na raiz (`tools/skalitz_tuner.py` + `skalitz/kinematics/tuner_flow.py`, compilado via `py LegacyPSCam_Sensor/tools/build_tuner_launcher.py` a partir de `tools/skalitz_tuner_launcher.cs`):
- **Tela inicial (`tools/tuner_home.py`):** o Tuner abre com a câmera desligada e dois cartões grandes no estilo dos botões laterais do app (`DeviceNavCard`): **Calibração de Espaço** e **Verificar Câmera**. Mouse, `Tab`, setas, `Enter` e `Espaço` funcionam; o cartão atual fica azul e o foco do teclado ganha um contorno branco. `Esc` volta ao início (e fecha o app quando já está nele); voltar ao início desliga a câmera.
- **Tutorial (Calibração de Espaço):** quatro telas com texto grande e fino (`TUTORIAL_SCREENS`), que mudam sozinhas depois do tempo de leitura (`reading_time_ms`) ou com clique, `Espaço`, `Enter` e seta para a direita; a seta para a esquerda volta e **Pular** vai direto ao fim. A câmera liga em segundo plano assim que o tutorial começa. Ele só entra no Passo 2 depois da primeira imagem: antes disso mostra "Só um instante", e se a câmera falhar mostra uma explicação simples (`CAMERA_TROUBLES`) com **Tentar de novo**. A mesma tela aparece quando a imagem para de chegar durante uma etapa.
- **Molduras das etapas:** uma linha fina de progresso (`StepProgress`) e só os botões da etapa atual. O FPS e o botão **Reconectar** aparecem apenas em **Verificar Câmera**. As trocas de tela usam `FadeStack`, que desenha as fotos das duas páginas por cima delas, sem `QGraphicsEffect`.
- **Passo 1 — Câmera & Ângulo (cartão Verificar Câmera):** preview PS-Blue estéreo HD suavizado (`320×200` SGBM + EMA temporal + bilateral) / RGB, margem superior para mãos levantadas, setas de inclinação da câmera, medição passiva da parede de fundo (`estimate_background_wall_z` usando profundidade estéreo fora da `body_mask` dilatada) e avanço mãos-livres levantando o braço.
- **Passo 2 — Canto → Centro (cena 3D):** sala vista de cima, com a TV e a PS4 Camera no canto do fundo e um boneco de massinha, de costas para o jogador e olhando para a TV. O boneco é um guia com três posições fixas (esperando no canto, um pé no círculo, dentro do círculo) ligadas por uma caminhada; ele não imita o corpo do jogador. O canto padrão é o esquerdo; se o jogador for detectado no direito, a cena inteira é espelhada. No centro o contorno do círculo se completa em verde enquanto o texto diz **"Fique aí!"**. A etapa fica em `tools/tuner_walk_stage.py` e a reprodução das imagens em `tools/tuner_scene.py`.
  - **Imagens da cena:** nada é renderizado em 3D em tempo de execução. `py -m tools.tuner_avatar.build` (rodado na pasta `LegacyPSCam_Sensor`, cerca de 6 minutos, usa OpenGL 3.3 em uma superfície oculta) modela, anima e renderiza tudo e grava `tools/tuner_avatar/tuner_scene.zip` (cerca de 6 MB, versionado). Para refazer só uma parte: `--only room` ou `--only wait,hold`. Poses em `scene.py` e `clips.py`, formas do boneco e dos móveis em `model.py`. Coberto por `tests/test_tuner_scene.py`.
- **Passo 3 — Pintar Espaço (Varredura Livre 11×7):** caminhada livre pela área de dança pintando ladrilhos luminosos em tempo real; após 10 segundos surge o **sticker de braço levantado `"AVANÇAR"`** aguardando levantar o braço.
- **Passo 4 — Esquerda / Direita com o Boneco:** validação guiada de limite esquerdo e depois direito com o boneco (+ auto-aceite inteligente de parede para quartos compactos).
- **Passo 5 — Resumo:** tela limpa centralizada com Play Space Score (0–100), Auto-Tune (`Small Space Assist`) e gravação opcional em `room_calibration_cache`. Usa efeitos sonoros reais de `assets/sfx/` (`tuner_confirmation.mp3`, `tuner_selected.mp3`, `tuner_error.mp3`). Aceita `--eye left|right`, `--orientation`, `--windowed` e `--demo`. Coberto por `tests/test_tuner_flow.py`; a tela inicial, o tutorial, as falhas da câmera e os botões de cada etapa, por `tests/test_tuner_home.py`.

### Adicionando Novos Testes
Para testes unitários focados em módulos específicos, adicione casos `unittest.TestCase` em `tests/test_<modulo>.py` (versionado automaticamente via `!tests/test_*.py` no `.gitignore` e executado tanto pelo `test_suite.py` quanto pelo CI). Para novos subsistemas ponta a ponta, adicione também uma função `test_<funcionalidade>()` em `test_suite.py`.

---

## 🚀 Como Implementar Novas Funcionalidades com Segurança

### Exemplo: Adicionar um Novo Preset de Resolução para a PS4 Camera
1. Abra `config_manager.py`.
2. Adicione a nova resolução na lista `PRESETS_PSCAM`:
   ```python
   PRESETS_PSCAM = [
       "1280x800 @ 60 FPS",
       "640x400 @ 120 FPS",  # Novo preset de altíssima velocidade
       ...
   ]
   ```
3. A função `parse_preset()` fará o parsing automático para `(640, 400, 120)`.
4. O `camera_manager.py` tentará negociar essa taxa com o DirectShow do PSCam4Win.
5. Atualize o arquivo `docs/FEATURES.md` documentando o novo preset.
6. Execute `python LegacyPSCam_Sensor/test_suite.py` para validar.

---

## 🔨 Compilação Reprodutível das DLLs Proxy C++ (`tools/build_dlls.py`), Launchers & Benchmark Cinemático (`tools/replay_kinematics.py`)

As 4 DLLs proxy nativas (`Legacy20.dll`, `Legacy20_x64.dll`, `LegacyMove.dll` e `LegacyMove_x64.dll`) são compiladas de forma reprodutível a partir de `tools/legacy20_src/` e `tools/legacymove_src/` usando `ziglang==0.17.1` (`pip install ziglang==0.17.1`). O workflow de release (`release.yml`) recompila todas as 4 DLLs antes do empacotamento para garantir 100% de paridade com o código C++ da tag:

```powershell
# Recompilar todas as 4 DLLs (x86 + x64) em tools/ e validar cabeçalhos PE + exports exatos
python LegacyPSCam_Sensor/tools/build_dlls.py

# Modo verificação de CI (compila em diretório temporário sem sobrescrever tools/*.dll)
python LegacyPSCam_Sensor/tools/build_dlls.py --check

# Recompilar ou verificar o lançador open-source LPSSkalitz.exe (C#/.NET 4 via csc.exe)
python LegacyPSCam_Sensor/tools/build_lps_launcher.py
python LegacyPSCam_Sensor/tools/build_lps_launcher.py --check

# Executar suíte offline de regressão cinemática (30/60 FPS) ou analisar um session_telemetry.csv real
python LegacyPSCam_Sensor/tools/replay_kinematics.py
python LegacyPSCam_Sensor/tools/replay_kinematics.py --csv "%APPDATA%\LegacyPSCam_Sensor\logs\session_telemetry.csv"
```

## 🔬 Skalitz Studio (`tools/skalitz_studio.py`) — Visualizador Local de Desenvolvimento

Ferramenta só de desenvolvimento, inspirada no Kinect Studio, para ver ao vivo como a PS4 Camera (ou uma webcam) enxerga o ambiente e o esqueleto do `SkalitzTracker`. **Não faz parte do app:** não entra em `packaging/legacy_pscam_sensor.spec`, não é importada por `skalitz/`, `sensor/`, `ui/` ou `pose_backends/` (garantido por `tests/test_skalitz_studio.py`), não grava na memória compartilhada do jogo e só **lê** as configurações do app, nunca as salva.

```powershell
# Executável na raiz do projeto (abre sem console; usa a câmera, o olho e a rotação salvos no app)
"LegacyPSCam_Sensor\SkalitzStudio.exe"

# Ou pelo terminal, escolhendo a fonte
py LegacyPSCam_Sensor/tools/skalitz_studio.py --mode pscam --camera 1
py LegacyPSCam_Sensor/tools/skalitz_studio.py --mode webcam --camera 0
py LegacyPSCam_Sensor/tools/skalitz_studio.py --classic     # janela OpenCV antiga
```

**`SkalitzStudio.exe`** é só um lançador (no mesmo padrão open-source de `LPSSkalitz.exe`, construído a partir de `tools/lpsskalitz_launcher.cs` via `python tools/build_lps_launcher.py`): um stub C#/.NET 4 (`tools/skalitz_studio_launcher.cs`, refeito com `python tools/build_studio_launcher.py`, que usa o `csc.exe` do Windows) que abre `tools\skalitz_studio.py` com `pyw -3` ou, sem ele, com o `pythonw` do `where` (pulando o atalho da Microsoft Store em `WindowsApps`). Se o Studio fechar nos primeiros 4 s com erro, mostra o erro gravado em `%TEMP%\skalitz_studio_error.log`.

### Interface (`tools/skalitz_studio_qt.py`, PySide6)

Layout baseado no Kinect Studio 2.0, em tema claro com o azul do app:
- **Abas do topo:** botão **SKALITZ** (menu: salvar snapshot, abrir a pasta de snapshots, sair), **MONITOR** e **LOG** (tudo que o Studio, o tracker e a câmera escrevem).
- **Painel lateral:** conectar/desconectar, estado da conexão ("Not connected", "Connecting…", "Connected: PS4 Camera"), fonte (PS4 Camera ou Webcam 0–3) e olho; lista de **streams** com caixas de marcar (esqueleto, silhueta, profundidade estéreo, memória do ambiente, superfícies planas); telemetria atualizada 4×/s.
- **Área do monitor:** **Monitor 2D View** (`MONITOR: COLOR/DEPTH`, zoom "Zoom to fit"/50–300% com `−`/`+` e roda, clique mede a profundidade, botão direito arrasta), **Monitor 3D View** (vista inicial, tom do cinza, profundidade HQ; mouse gira/arrasta/zoom) e **Room Radar**. Botões comuns: Freeze, Snapshot, Recalibrate, Rotate 90°, Full screen.
- **Atalhos:** `Space` congela · `S` snapshot · `C` recalibra · `O` gira · `R` HQ · `M` silhueta · `A` memória · `W` superfícies planas · `B` esqueleto · `T` tom · `1`/`2`/`3` vistas · `F11` tela cheia.
- **Threads:** câmera e tracker são criados e rodam numa thread própria (`StudioWorker`: lê → calcula → publica sob um lock); a profundidade estéreo roda em paralelo ao tracker numa segunda thread (por frame, ~33 ms medidos na PS4 Camera em 1280×800: tracker ~13 ms e estéreo ~14 ms); a thread do Qt só desenha a vista a ~30 FPS. Ações que mexem na câmera ou no tracker (recalibrar, girar, HQ, snapshot) entram numa fila que a thread de trabalho executa entre frames. Trocar de fonte libera a câmera antes de abrir a nova.

### Visores (as mesmas vistas da janela clássica `--classic`)

A janela clássica tem **abas** no topo (clique ou teclas `1`–`6`; `Tab` alterna): **Overview** (grade 2×2 com RGB, profundidade, radar e telemetria) e cada visor em tela cheia (1280×800):
1. **RGB + esqueleto** (vista espelhada; o tracker sempre recebe o frame bruto): 25 juntas Kinect v2 em tons de cinza pela confiança, Z da cabeça e dos ombros, Z dos punhos com `ΔZ` em relação ao ombro (branco quando a mão está mais de 25 cm à frente) e silhueta opcional (`M`).
2. **Mapa de profundidade estéreo** (SGBM HQ 640×400, padrão, ou rápido 320×200, `R`; a PS4 Camera abre na resolução nativa 1280×800 por olho) em `COLORMAP_TURBO` de 0,70 a 3,80 m, preto onde não há medida, com legenda. O mapa fica alinhado ao olho principal seja qual for o lado dele no par (`geometric_stereo_eye`). **Clique para medir:** pixel, disparidade na escala 1280 e Z (mediana de 7×7). Na webcam mostra a máscara do jogador.
3. **Ambiente 3D** (estilo Kinect Studio), todo em **preto e branco**: o ambiente em cinza médio (até 165 de 255; brilho da câmera escurecendo com a distância, `T` troca para tom só pela distância) e a **pessoa rastreada em branco quase puro** (215–255) e com pontos maiores: são os pontos da silhueta do tracker (ou de uma silhueta desenhada pelo esqueleto, se não houver) que ficam a até 0,6 m da profundidade mediana do corpo, para a silhueta não vazar na parede atrás. **Estabilidade do ambiente:** pixels de borda que misturam a profundidade do corpo com a da parede ("flying pixels", vizinhança 3×3 variando mais de ~8% da distância) são descartados, e o ambiente passa por um estabilizador por pixel (`DepthStabilizer`): um ponto só aparece depois de 4 frames concordando (tolerância 2 cm + 2 cm·Z², porque o erro do estéreo cresce com o quadrado da distância), entra numa média acumulada enquanto concorda e é trocado quando o ambiente muda de verdade; a pessoa nunca é aprendida, então não deixa rastro. **Superfícies planas** (`RoomPlanes`, `W` liga/desliga): até 6 planos (paredes, chão, teto, tampo de móvel) encontrados por RANSAC no ambiente estável, com o erro medido ao longo do raio da câmera; os planos já conhecidos são reajustados a cada 8 frames por mínimos quadrados nos próprios pontos (sem sorteio, então não tremem), planos a menos de 35 cm da câmera são descartados, e os pontos dentro do erro de um plano vão exatamente para ele (com histerese por pixel), além de buracos pequenos dentro do plano serem preenchidos (nada é colado onde o plano é visto quase de lado). **Medido na PS4 Camera** (sala parada, 90 frames reais reproduzidos no pipeline): a parede atrás do jogador oscilava 11,6 cm na mediana e 55 cm nos 10% piores com o matcher antigo (captura 640×400, SGBM 160×100); com SGBM HQ (bloco 9, uniqueness 18) cai para 4,9 / 8,7 cm, com o estabilizador para 0,9 / 1,7 cm, e na parede colada ao plano para 0,3 / 4,5 cm (com 77% do ambiente sobre planos). Esqueleto em **cinza** no 3D (e cinza claro/escuro pela confiança no 2D), montado com a posição de cada junta na imagem e o Z dela (fica alinhado com a nuvem), chão em grade de 0,5 m na altura dos pés, a câmera com o campo de visão na origem e o ponto medido. **Mouse:** botão esquerdo gira, botão direito arrasta a vista, roda dá zoom, duplo clique volta à vista inicial. Com a **memória** ligada (`A`), o que o estabilizador já confirmou do ambiente continua na cena, mais escuro, onde o frame atual não tem profundidade; desligada, só aparece o que está sendo visto agora. Ela recomeça com `C`, `R` ou `O`. Congelado (`Space`), dá para girar a cena parada. Na webcam mostra só o esqueleto. A nuvem usa uma grade de 320×200 (a profundidade HQ é média 2×2); desenhar a vista 3D custa ~11 ms.
4. **Radar visto de cima (X × Z):** grade de 0,5 m, cone de visão (~76,3° na PS4 Camera, pela focal calibrada; 62° na webcam), linha da distância de base do estéreo, ombros, mãos, quadril, cabeça e o ponto clicado.
5. **Telemetria:** FPS de captura e de tracking, tempo do SGBM, cobertura estéreo, Z de base/tronco/cabeça, óptica (`f·B`, `d0`, deslocamento vertical, olho), inclinação da câmera, chão, tier de calibração, ossos aprendidos e o olho secundário em miniatura.

Teclas: `1`–`6`/`Tab` abas · `Q`/`Esc` sai · `Space`/`P` congela · `R` SGBM rápido/HQ · `M` silhueta · `T` tom do cinza (brilho/distância) · `A` memória do 3D · `W` superfícies planas · `C` recalibra · `O` gira 90° · `S` salva RGB, olho secundário, profundidade (colorida e em mm, PNG 16 bits), a vista 3D, a nuvem de pontos em `.ply` (abre no Blender/MeshLab) e um JSON em `%TEMP%\lpscam_studio_snapshots\`. `--tab 3d` abre direto numa aba.

A profundidade usa a calibração estéreo do app (`skalitz/vision/stereo_matcher.py`, CUH-ZEY2: f = 815 px, B = 80,4 mm, `f·B = 65,53` na escala 1280) e `STEREO_D0_PX = 0` (deslocamento fixo medido ≈ 0): `Z = f·B / (disparidade − d0)`.

---

## 🖥️ Código Multiplataforma (Windows / macOS)

Quase ninguém do projeto tem Mac à mão, então o macOS é mantido por regras fixas e pelo CI (que roda a suíte inteira num runner Apple Silicon), não por testes manuais:

1. **Pergunte à camada de plataforma, nunca ao sistema direto.** Para saber se algo existe, use `sensor.platform_support.CAPABILITIES` (`game_hook`, `ps4_camera`, `ds4_hid`, `opencv_window_thread`, ...). `sys.platform` e `os.name` só aparecem em código que já é de um sistema só (Win32, AVFoundation).
2. **Canais IPC só por `open_shared_channel(nome, tamanho)`** (`sensor/ipc_names.py`), nunca `mmap.mmap(-1, ..., tagname=...)`: no macOS o canal vira arquivo, com o mesmo contrato binário.
3. **Pastas só por `user_data_root()` / `ipc_dir()`**, nunca `%APPDATA%` direto. Para abrir uma pasta no Explorer / Finder, `open_in_shell()`.
4. **Recurso só de Windows não quebra o import:** `ctypes.windll` / `ctypes.WinDLL` ficam atrás de `sys.platform == "win32"` (ou num `try`), e a função devolve "indisponível" (`[]`, `False`) em vez de lançar. Um recurso novo assim ganha um campo em `PlatformCapabilities`.
5. **Janela OpenCV só onde `opencv_window_thread` é verdadeiro.** No macOS o HighGUI exige a thread principal, e a sessão roda em thread própria: sem `cv2.imshow` / `waitKey` lá.
6. **Testes:** um teste que usa API do Windows recebe `@windows_only("motivo")` (`tests/_platform.py`) e aparece como pulado no macOS. O comportamento do macOS é testado em qualquer sistema em `tests/test_platform_support.py`, trocando `CAPABILITIES` por `dataclasses.replace(...)`; código novo para o Mac ganha um teste lá.
7. **Build:** o mesmo `packaging/legacy_pscam_sensor.spec` gera o `.exe` no Windows e o `LegacyPSCam.app` no macOS; módulo novo entra nos `hiddenimports` uma vez só.

## 🍎 Kit de Teste macOS (`tools/macos_test_kit/`)

Kit para uma pessoa com Mac (e o agente de IA dela) descobrir se o app pode funcionar com o Legacy Lab para Mac, que embrulha um Wine. Fica fora do build e do app; as instruções e a ordem dos testes estão em `tools/macos_test_kit/README.md`, e o relatório de volta segue `tools/macos_test_kit/REPORT_TEMPLATE.md`.

- **Lado Wine (Python de Windows portátil, só biblioteca padrão):**
  - `wine/lpsc_wine_inject.py` roda o `sensor/kinect_emulator.py` original para a injeção;
  - `wine/lpsc_wine_bridge.py` cria os canais `Local\...` em arquivos compartilhados com o Mac (`filemap`) ou recebidos por TCP `127.0.0.1:47820` (`relay`, com o retorno do PS Move); o modo `probe` lê os canais como a DLL.
- **Lado Mac:**
  - `mac/lpsc_mac_ipc.py` troca os `mmap(tagname=...)` dos módulos do app pelo transporte escolhido, sem mudar o contrato binário;
  - `mac/fake_dancer.py` (boneco sintético) e `mac/webcam_tracker.py` (webcam + MediaPipe + Skalitz) escrevem pelo `KinectBridge` real;
  - `mac/ps4cam_probe.py` (opcional) testa firmware, descritores e LED da PS4 Camera via `libusb`.
- **Testado no Windows:** a ponte (`relay` e `filemap`), o boneco sintético, a webcam e a reconexão foram testados num namespace de IPC de teste. No macOS/Wine nada foi testado ainda: é o que o kit serve para descobrir.

## 📦 Integração Contínua (CI) e Publicação Automática de Releases (GitHub Actions)

O projeto conta com dois workflows dedicados no GitHub Actions:

1. **CI Contínuo ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)):**
   - Disparado automaticamente em todo `push` (`main`/`master`) e `pull_request` no runner Windows (`QT_QPA_PLATFORM=offscreen`), executando análise estática (`ruff check` configurado em `pyproject.toml`), validação de bytecode (`compileall`), compilação e verificação de exports C++ (`python tools/build_dlls.py --check`), `python -u test_suite.py` (incluindo todos os módulos em `tests/`) e smoke test CLI (`--version` / `--help`).
   - O job `test-macos` (runner `macos-latest`, Apple Silicon) roda `ruff`, a mesma suíte (testes `@windows_only` aparecem como pulados), o smoke test CLI e gera e testa o `LegacyPSCam.app`.
2. **Build & Release ([`.github/workflows/release.yml`](../.github/workflows/release.yml) + [`packaging/legacy_pscam_sensor.spec`](../packaging/legacy_pscam_sensor.spec)):**
   - Valida automaticamente que a tag git coincide com `__version__` em `version.py` e lê `STAGE` dinamicamente (publicando `prerelease: true` quando `STAGE != 'Stable'`).
   - Utiliza `pyinstaller==6.22.3` fixado para builds reprodutíveis, executa toda a suíte de testes (`test_suite.py` + `tests/`), gera o splash temporário em `build/splash.png` (sem sujar o repositório), compila os pacotes com `--clean` em `--onefile` (`LegacyPSCam.exe`) e `--onedir` (`LegacyPSCam-Portable-Windows.zip`), executa smoke test (`--version`, `--help` e verificação de `Legacy20.dll`, `Legacy20_x64.dll`, `LegacyMove.dll`, `LegacyMove_x64.dll` e modelos embutidos) e publica `SHA256SUMS.txt` junto aos artefatos com release notes geradas automaticamente.
   - O job `build-macos` (depois do Windows) roda a suíte no macOS, gera o `LegacyPSCam.app` pelo mesmo spec, assina ad-hoc, testa (`--version`, `--help`, `Info.plist` e arquivos embutidos) e gera `LegacyPSCam-macOS-arm64.zip` + `SHA256SUMS-macOS.txt`. Ficam sempre como artefato do workflow; só vão para a release quando a variável de repositório `PUBLISH_MACOS` vale `true`.

### Como disparar uma nova Release:
1. **Sincronizar a branch `release` com a `main` e criar a Git Tag (Obrigatório):**
   Antes de gerar qualquer tag, atualize `version.py` na `main`, valide os testes (`19/19 PASSED`), envie para `origin/main` e faça merge de tudo da `main` na branch `release`:
   ```powershell
   git checkout release
   git merge main
   git push origin release
   git tag -a vX.Y.Z -m "Release vX.Y.Z"
   git push origin vX.Y.Z
   git checkout main
   ```
   O GitHub Actions validará a tag contra `version.py`, rodará os testes, compilará e testará os executáveis e publicará `LegacyPSCam.exe`, `LegacyPSCam-Portable-Windows.zip` e `SHA256SUMS.txt` na página de Releases.

2. **Manual para Testes (Workflow Dispatch):**
   - Acesse a aba **Actions** no GitHub, selecione **"Build & Release Legacy PSCam Sensor"** e clique em **"Run workflow"**.
   - Se desejar publicar a GitHub Release manualmente, marque `create_release = true` (a tag `v<__version__>` é atribuída automaticamente a partir de `version.py`).
