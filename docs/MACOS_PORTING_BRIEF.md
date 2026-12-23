# Briefing Técnico para Agente de IA — Porte do Legacy PSCam Sensor para macOS

> **Destinatário:** Agente de IA responsável por investigar, prototipar e/ou implementar o funcionamento do **Legacy PSCam Sensor** no **macOS** (Apple Silicon e/ou Intel) integrado ao **Just Dance PC** (`Legacy.exe` 32-bit / `Legacy Lab.exe` 64-bit).
>
> **Idioma de saída esperado:** Português (ou inglês técnico compatível com o código), com foco em precisão factual e evidências verificáveis.
>
> **Kit de teste pronto:** [`tools/macos_test_kit/`](../tools/macos_test_kit/README.md) já traz os scripts e a ordem dos testes deste briefing (injeção original dentro do Wine, ponte `filemap`/`relay`, webcam, PS4 Camera opcional) e o modelo do relatório. Comece por ele.

---

## 1. Missão e Contexto do Projeto

O **Legacy PSCam Sensor** é um sensor de movimento corporal e de controle em Python + PySide6 + OpenCV + MediaPipe + DLLs proxy C++ (Kinect v2 / Durango e PlayStation Move ZCM2) criado para o **Just Dance PC (Legacy 2018 Offline e Legacy Lab / Offline)**.

Seu objetivo ao trabalhar neste repositório no **macOS** é:
1. Fazer o aplicativo **Legacy PSCam Sensor** rodar nativamente no macOS (UI Qt 6, tracking corporal via MediaPipe/Skalitz, Webcam nativa, Phone Camera, Phone Controller e, se possível, DualShock 4).
2. Estabelecer a **injeção das DLLs proxy (`Legacy20*.dll` e `LegacyMove*.dll`)** e o **canal de memória compartilhada (IPC)** com o jogo Windows rodando no macOS (via **CrossOver / Wine / Whisky / Game Porting Toolkit**, ou camada equivalente).
3. **(Recomendado, mas opcional)** Avaliar e, se viável, habilitar o funcionamento da **PlayStation 4 Camera (OV580)** no macOS.
4. **Gerar obrigatoriamente um relatório técnico detalhado em arquivo (`docs/MACOS_PORT_REPORT.md`)** documentando tudo o que foi possível, tudo o que **não** foi possível, causas raiz e todos os fatores do macOS que afetam o funcionamento do projeto.

### Princípios Invioláveis do Repositório
Antes de alterar qualquer arquivo, respeite integralmente as regras de `AGENTS.md`:
- **Zero Bloatware:** Não adicione telemetria, áudio de fundo, animações supérfluas ou dependências desnecessárias.
- **Identidade Visual Limpa:** Nunca use termos como "simulador kinect" na UI ou textos voltados ao usuário — sempre **Legacy PSCam Sensor**.
- **Nunca espelhe o frame antes da inferência do MediaPipe:** O espelhamento (`cv2.flip(frame, 1)`) é aplicado **apenas** no preview visual / HUD 2D. Espelhar antes do MediaPipe inverte braço esquerdo/direito e faz o Just Dance marcar 0 pontos.
- **Timestamps estritamente monotônicos:** Em `RunningMode.VIDEO`, sempre garanta `timestamp_ms = max(now_ms, last_timestamp_ms + 1)`.
- **Isolamento do motor `skalitz/`:** `skalitz/` já é **100% independente de SO** (0 `mediapipe`, 0 `PySide6`, 0 `sensor`, 0 `ctypes.windll`). **Nunca** importe bibliotecas específicas de plataforma dentro de `skalitz/`.
- **Não quebre o Windows:** Toda adaptação para macOS deve ser feita via abstração de plataforma (`sys.platform == "darwin"` / `"win32"`) mantendo **100% de compatibilidade** com o Windows e passando a suíte `python test_suite.py` (19/19 suítes).
- **Não delete** `models/pose_landmarker_full.task` nem os binários `tools/Legacy20*.dll` / `tools/LegacyMove*.dll`.
- **Não altere `version.py` nem crie releases/tags** sem autorização explícita do usuário.

---

## 2. DIRETRIZ OBRIGATÓRIA — Prioridade Absoluta ao Método Original de Injeção do Windows

> [!CAUTION]
> **REGRA OBRIGATÓRIA:** Você **DEVE** sempre priorizar reproduzir o **método original de injeção do Windows** de alguma forma antes de considerar qualquer alternativa (como substituir DLLs na pasta do jogo, overrides estáticos ou hooks alternativos).

### Como Funciona o Método Original no Windows (`sensor/kinect_emulator.py`)
No Windows, o Legacy PSCam Sensor **não modifica nem substitui arquivos no diretório do jogo**. Tudo ocorre **puramente em RAM**:
1. **Monitoramento de processo:** Varre processos em busca de executáveis alvo (`legacy.exe`, `legacy lab.exe`, `justdance.exe` e aliases em `TARGET_PROCESS_ALIASES`, excluindo binários próprios do sensor) e detecta arquitetura **32-bit (PE32 / WoW64)** vs **64-bit (PE32+)**.
2. **Abertura do processo alvo:** `OpenProcess` com privilégios mínimos necessários (`PROCESS_CREATE_THREAD | PROCESS_QUERY_INFORMATION | PROCESS_VM_OPERATION | PROCESS_VM_READ | PROCESS_VM_WRITE` — nunca `PROCESS_ALL_ACCESS`).
3. **Injeção da DLL em RAM:**
   - Aloca caminho da DLL no processo remoto com `VirtualAllocEx(..., PAGE_READWRITE)` (sem páginas `RWX`).
   - Escreve o caminho com `WriteProcessMemory`.
   - Dispara `CreateRemoteThread` chamando `kernel32!LoadLibraryW` para carregar:
     - **Kinect v2 / Durango:** `tools/Legacy20.dll` (x86) ou `tools/Legacy20_x64.dll` (x64) — exporta `GetDefaultKinectSensor`.
     - **PS Move ZCM2:** `tools/LegacyMove.dll` (x86) ou `tools/LegacyMove_x64.dll` (x64) — exporta `LegacyMove_GetHookCount`.
4. **Hot-Patch de IAT em RAM:**
   - Para **Kinect**, `kinect_emulator.py` lê o cabeçalho PE remoto (`ReadProcessMemory`), localiza os descritores de **IAT** e **Delay-Import IAT** de `Kinect20.dll` no executável do jogo e redireciona `GetDefaultKinectSensor` para o endereço da função exportada em `Legacy20*.dll` usando `VirtualProtectEx` temporário (`PAGE_READWRITE`).
   - Para **PS Move**, o próprio `DllMain` de `LegacyMove*.dll` faz hot-patch da IAT do jogo em RAM para funções de `SETUPAPI.dll`, `HID.DLL` e `KERNEL32.dll`, expondo até 4 controles virtuais PlayStation Move ZCM2 (`VID 0x054C / PID 0x0C5E`) e opcionalmente ocultando o DualShock 4 físico quando `PSMOVE_FLAG_HIDE_DS4` (`0x0001`) estiver ativo.

### Hierarquia Obrigatória de Estratégias no macOS

Como `Legacy.exe` (x86) e `Legacy Lab.exe` (x64) são executáveis **Windows PE**, no macOS eles executam sob uma camada de compatibilidade Windows (**CrossOver / Wine / Whisky / GPTK**). Um processo Python nativo do macOS (Mach-O) não consegue chamar `OpenProcess`/`CreateRemoteThread` diretamente. Portanto, siga estritamente esta ordem:

#### Prioridade 1 (OBRIGATÓRIA tentar primeiro): Reproduzir o Método Original Windows dentro do mesmo `WINEPREFIX`
- Crie/compile um **micro-helper nativo Windows PE** (em C/C++ compilado via `tools/build_dlls.py` com `ziglang` para `x86_64-windows-gnu` e/ou `x86-windows-gnu`, ou um script executado no mesmo `WINEPREFIX`/`wineserver` do jogo).
- Esse helper executa **dentro do mesmo `WINEPREFIX` e `wineserver`** que o jogo e realiza **exatamente o fluxo original do `kinect_emulator.py`**:
  `CreateToolhelp32Snapshot` → `OpenProcess` → `VirtualAllocEx(PAGE_READWRITE)` → `WriteProcessMemory` → `CreateRemoteThread(LoadLibraryW)` → patch da IAT / Delay-Import IAT em RAM para `Legacy20*.dll` e carregamento de `LegacyMove*.dll`.
- **Vantagem dupla (IPC Zero-Copy preservando 100% do contrato das DLLs):**
  - Esse **mesmo helper** dentro do `WINEPREFIX` pode abrir arquivos reais no disco compartilhado (`$WINEPREFIX/drive_c/users/Public/LegacyPSCam/ipc/*.bin`) com `CreateFileW` + `CreateFileMappingW(hFile, NULL, PAGE_READWRITE, 0, size, L"Local\\<NomeDoCanal>")` e mantê-los abertos.
  - O **Legacy PSCam Sensor nativo do macOS** faz `mmap.mmap(fd, size, access=mmap.ACCESS_WRITE)` nos **mesmos arquivos físicos** do macOS.
  - As DLLs originais `Legacy20*.dll` e `LegacyMove*.dll` continuam chamando **exatamente** `OpenFileMappingW(L"Local\\...")` **sem alterar 1 byte do contrato binário**.
  - **Teste obrigatório:** Validar empiricamente se a coerência de memória (`MAP_SHARED` entre processo Mach-O macOS e `CreateFileMappingW` backed-by-file no `wineserver` do Wine/CrossOver) entrega atualizações em tempo real com integridade do seqlock; se houver atraso de flush ou falta de coerência de páginas no Wine, testar cópia/ponte via socket local (TCP loopback `127.0.0.1` / UNIX socket) entre o macOS e o helper PE, que então grava na memória compartilhada `Local\...` do `wineserver`.

#### Prioridade 2 (Fallback — SOMENTE se a Prioridade 1 falhar comprovadamente)
Somente passe para esta etapa depois de testar e **registrar com provas** por que a Prioridade 1 não funcionou (ex.: `CreateRemoteThread` falhando em WoW64/Rosetta 2, limitação de `NtProtectVirtualMemory`/IAT patching no Wine/CrossOver específico, erro de permissão/entitlement, etc.):
- Investigar mecanismos oficiais do Wine/CrossOver sem violar o contrato binário das DLLs, como:
  - `WINEDLLOVERRIDES` com shim/proxy `Kinect20.dll` → `Legacy20*.dll` (e proxy carregador como `version.dll` / `dinput8.dll` ou `AppInit_DLLs` no registro do prefixo para `LegacyMove*.dll`).
  - Documentar claramente qualquer limitação de segurança, portabilidade ou impacto em arquivos do jogo/prefixo.

#### Obrigação de Exaustão de Alternativas e Diagnóstico em Caso de Impossibilidade
- **Tente TODOS os meios possíveis antes de desistir:** Não pare no primeiro erro. Esgote as variações viáveis dentro da Prioridade 1 (ex.: helper PE x86 vs x64, `LoadLibraryW` vs `LoadLibraryA`, `CreateRemoteThread` vs `NtCreateThreadEx` / APC / hook de thread suspensa no lançamento do processo, ajuste de staging de caminho `Z:\` vs `C:\`, modo WoW64 vs Wine64, IPC via arquivo `MAP_SHARED` vs pipe/socket loopback) antes de cair para a Prioridade 2, e esgote também a Prioridade 2 antes de declarar impossibilidade.
- **Classificação obrigatória de cada bloqueio no relatório (`docs/MACOS_PORT_REPORT.md`):** Se **qualquer parte** do método original de injeção Windows (ou de qualquer outro subsistema) não puder ser executada no macOS, **NÃO oculte nem dê respostas genéricas**. Documente em detalhes:
  1. **O que foi tentado** (cada abordagem testada, comandos e erros exatos retornados).
  2. **Natureza da causa raiz:** Deixe explícito se o bloqueio é uma **limitação do próprio sistema operacional / camada de compatibilidade** (ex.: kernel XNU, SIP, TCC, AppKit/Cocoa, DriverKit, Rosetta 2, Wine/CrossOver/WoW64) **ou outro motivo** (ex.: bug/acoplamento no nosso código, limitação de wheel Python/biblioteca de terceiros, erro de ABI/arquitetura, problema de permissão configurável).
  3. **Se dá para contornar com alterações:** Informe claramente **SIM / PARCIAL / NÃO** e descreva **exatamente quais alterações** permitiriam contornar o problema (no código do Legacy PSCam, nas DLLs proxy, na arquitetura de helper/bridge, na configuração do prefixo Wine/CrossOver ou em permissões/entitlements do macOS), incluindo esforço estimado e trade-offs.

---

## 3. Contratos Binários da Memória Compartilhada (Imutáveis)

As DLLs `tools/Legacy20.dll`, `tools/Legacy20_x64.dll`, `tools/LegacyMove.dll` e `tools/LegacyMove_x64.dll` (fontes em `tools/legacy20_src/` e `tools/legacymove_src/`, compiláveis com `python tools/build_dlls.py` via `ziglang`) consomem os canais abaixo usando **protocolo seqlock** (`seq` ímpar durante gravação, par quando consistente, little-endian):

| Canal Windows (`OpenFileMappingW`) | Magic | Tamanho | Produtor / Consumidor | Estrutura |
| :--- | :--- | ---: | :--- | :--- |
| `Local\LegacyWebcamKinectBody25` | `JDB2` (`0x3242444A`) | **4.976 B** | `kinect_shared_memory.py` → `Legacy20*.dll` | Header 32B (`<IIIIQfI`) + 6 slots × 824B (`BODY_COUNT = 6` do Kinect v2; o app preenche de 1 a 4) (25 joints `<ffff`, 25 quatérnios `<ffff`, meta 24B `<ffIIII`) |
| `Local\LegacyWebcamKinectPose` | `JDP1` (`0x3150444A`) | **344 B** | `kinect_shared_memory.py` (legado 1P) | Header 24B (`<IIIIQ`) + 20 joints × 16B |
| `Local\LegacyWebcamKinectPoseV2` | `JDP2` (`0x3250444A`) | **664 B** | `kinect_shared_memory.py` (legado 2P) | Header 24B (`<IIIIQ`) + 2 × 20 joints × 16B |
| `Local\LegacyWebcamKinectImage` | `JMI1` | **1.305.632 B** | `kinect_shared_memory.py` → `Legacy20*.dll` | Header 32B (`<IIIIIIQ`) + frame 640×480 BGRA (1.228.800 B) + máscara 320×240 (76.800 B, `255`=jogador) |
| `Local\LegacyWebcamKinectImageV2` | `JMI2` | **1.305.632 B** | `kinect_shared_memory.py` → `Legacy20*.dll` | Header 32B + frame 640×480 BGRA + máscara indexada 320×240 (`1`=P1, `2`=P2, `0`=fundo) |
| `Local\LegacyWebcamKinectCoachX` | `JXC1` | **28 B** | `kinect_shared_memory.py` | Posição horizontal do coach |
| `Local\LegacyPSMoveState` (e `_1`, `_2`, `_3`) | `PSM1` (`0x314D5350`) | **128 B** × 4 | **Bidirecional:** `psmove_shared_memory.py` ↔ `LegacyMove*.dll` | Offsets `0..63`: Sensor→Jogo (seqlock `seq`, IMU `4400 counts/G` e `1015 counts/(rad/s)`, botões, `flags`/`hide_vid`/`hide_pid`); Offsets `64..127`: Jogo→Sensor (`fb_seq`, `game_connected`, `led_r/g/b`, `rumble`, `game_pid`, contadores) |

> [!IMPORTANT]
> Em `sensor/kinect_shared_memory.py` e `sensor/psmove_shared_memory.py`, o código atual usa `mmap.mmap(-1, size, tagname=...)`. **No Python do macOS/POSIX, o argumento `tagname` NÃO existe e lança `TypeError`.** Essa camada precisa de um backend de transporte/IPC específico para macOS que preserve byte-a-byte os layouts acima.

---

## 4. Mapa de Dependências Windows & Pontos Críticos que Afetam o macOS

Abaixo estão **todos os pontos reais do código atual que dependem do Windows** e **peculiaridades críticas do macOS** que você deve auditar, adaptar e detalhar no relatório:

### 4.1. Arquitetura do Jogo no macOS (32-bit vs 64-bit / Apple Silicon)
- O **macOS 10.15+ não executa binários Mach-O 32-bit**, mas **CrossOver / Wine (modo WoW64 novo)** consegue rodar jogos Windows x86 (`Legacy.exe`) e x64 (`Legacy Lab.exe`) sobre **Rosetta 2** no Apple Silicon.
- **Avalie e relate:**
  - Diferenças entre `Legacy.exe` (32-bit) e `Legacy Lab.exe` (64-bit) sob CrossOver / Wine / Whisky / GPTK.
  - Se o processo Python do Legacy PSCam deve rodar em **arm64 nativo** (melhor desempenho para MediaPipe/OpenCV/Qt) enquanto o Wine/helper roda sob Rosetta 2 / WoW64.
  - Descoberta automática (ou seleção manual na UI) do `WINEPREFIX` ativo e do binário `wine` / `wine64` (CrossOver bottles em `~/Library/Application Support/CrossOver/Bottles/`, Whisky em `~/Library/Containers/com.isaacmarovitz.Whisky/`, Wine padrão em `~/.wine`).

### 4.2. Thread Principal de GUI no macOS (`cv2.imshow` vs PySide6 — CRÍTICO!)
- **Armadilha clássica do macOS (AppKit/Cocoa):** No Windows, `sensor/tracking_session.py` pode abrir a janela `cv2.imshow` em uma thread secundária enquanto o `PySide6` roda na thread principal. **No macOS, Cocoa exige que TODA criação/atualização de janela (`cv2.imshow`, `cv2.waitKey`, `QWidget`) ocorra exclusivamente na Main Thread** — chamar `cv2.imshow` em uma `threading.Thread` causa crash imediato (`NSInternalInconsistencyException` / `SIGABRT`)!
- **Ação esperada:** No macOS, substituir a janela `cv2.imshow` por uma janela `QWidget`/`QLabel` (ou `QOpenGLWidget`) alimentada via `Signal(QImage)` na thread principal do Qt, **ou** isolar o preview em subprocesso dedicado se necessário — mantendo o comportamento original intacto no Windows.

### 4.3. Captura e Descoberta de Câmeras (`sensor/camera_capture.py`, `sensor/camera_manager.py`, `sensor/camera_win32.py`)
- `CAP_DSHOW`, `CAP_MSMF`, `CfgMgr32`, `SetupAPI`, `Toolhelp32` e `tools/get_cameras.ps1` são **exclusivos do Windows**.
- No macOS:
  - Backend OpenCV: `cv2.CAP_AVFOUNDATION`.
  - Enumeração de câmeras: `PySide6.QtMultimedia.QMediaDevices.videoInputs()` (já presente no Qt 6!), `AVFoundation` via `pyobjc` ou fallback `system_profiler SPCameraDataType -json`.
  - **Permissões TCC:** O macOS bloqueia a câmera silenciosamente (ou encerra o app com `SIGABRT`) sem permissão concedida ao Terminal/Python/`.app` (`NSCameraUsageDescription` no `Info.plist`).
  - **Continuity Camera (iPhone nativo do macOS):** Documente se câmeras virtuais/Continuity Camera aparecem no índice AVFoundation e se afetam FPS ou orientação.

### 4.4. DualShock 4 (`sensor/ds4_controller.py`)
- Hoje usa `hid.dll` + `setupapi.dll` + `CreateFileW`/`ReadFile` overlapped (Windows-only).
- No macOS:
  - Avaliar substituição da camada de I/O HID por **`IOKit` (`IOHIDManager` via `ctypes` sobre `/System/Library/Frameworks/IOKit.framework/IOKit`)** ou `hidapi` (respeitando a política de dependências mínimas).
  - Atenção ao **Report `0x11` Bluetooth** (CRC-32 + ativação do IMU 6-eixos e Lightbar) e a possíveis conflitos com o driver nativo `GameController.framework` do macOS ou com o passthrough HID do próprio Wine/CrossOver (que pode expor o DS4 físico ao jogo, exigindo que `PSMOVE_FLAG_HIDE_DS4` funcione dentro do Wine!).
  - Verificar permissões macOS de **Bluetooth** e **Input Monitoring**.

### 4.5. Entrada de Teclado, Timers e Janela (`sensor/gesture_win32.py`, `sensor/tracking_session.py`, `sensor/session_logger.py`)
- `sensor/gesture_win32.py` (`SendInput` ENTER para gesto de braço levantado) e `sensor/tracking_session.py` (`user32.GetAsyncKeyState`, `winmm.timeBeginPeriod(1)`, `ntdll.NtSetTimerResolution`, `kernel32`) exigem guards `sys.platform == "win32"`.
- No macOS, enviar teclas globais (`Quartz.CGEventPost`) requer permissão **Accessibility (TCC)** — e pode não focar a janela Wine corretamente se ela não estiver em primeiro plano. Avalie alternativas (ex.: envio via helper Wine ou `CGEventPost` com aviso de permissão).
- `sensor/session_logger.py`: `GlobalMemoryStatusEx` e `shell32.IsUserAnAdmin` → equivalentes POSIX (`os.geteuid()`, `sysctl hw.memsize`).

### 4.6. Rede, Phone Camera & Phone Controller (`sensor/phone_camera.py`, `sensor/phone_controller.py`, `sensor/tls_manager.py`)
- **Boas notícias:** `qr_encoder.py`, `tls_manager.py` (ASN.1 DER puro) e os WebApps HTML5 (`assets/webapp/`) são quase 100% multiplataforma!
- **Pontos Windows-only a proteger/adaptar em `sensor/phone_camera.py`:**
  - `ctypes.windll.iphlpapi` (descoberta de IP LAN) → usar `socket` UDP probe / `ifconfig` / `scutil` no macOS.
  - `winreg` e `shell32.IsUserAnAdmin` (regras de Windows Firewall) → no macOS, o firewall de aplicação (ALF) e a permissão **Local Network (macOS 15 Sequoia+)** podem bloquear conexões entrantes na porta HTTPS/WSS (`8443`/`8444` ou efêmera). Documente isso claramente!

### 4.7. Diretórios, Fontes, Tema Qt, Empacotamento e Auto-Updater
- `sensor/config_manager.py`: `%APPDATA%\LegacyPSCam_Sensor` → no macOS usar `~/Library/Application Support/LegacyPSCam_Sensor` (mantendo `--portable`).
- `ui/theme.py`: `gdi32.AddFontResourceExW` e `dwmapi` (barra de título escura no Windows) → no macOS, usar apenas `QFontDatabase.addApplicationFont` e estilo nativo macOS; aplicar guards `sys.platform == "win32"`.
- `ui/__init__.py`: `shell32.SetCurrentProcessExplicitAppUserModelID` → guard Windows-only.
- `sensor/auto_updater.py`: usa PowerShell para trocar `.exe` — no macOS deve ser protegido/adaptado (ex.: notificar release `.dmg`/`.app` ou atualizar bundle `.app`, nunca rodar PowerShell).
- **Empacotamento:** `packaging/legacy_pscam_sensor.spec` gera bundle Windows (`LegacyPSCam.exe`); avaliar requisitos de `.app` bundle macOS (`Info.plist` com `NSCameraUsageDescription`, `NSLocalNetworkUsageDescription`, `NSBluetoothAlwaysUsageDescription`, assinatura ad-hoc `codesign`, Gatekeeper/quarentena).

### 4.8. Performance, Dependências Python e GPU no macOS
- **Compatibilidade de Wheels (`requirements.txt`):** Verificar quais versões de Python no macOS Apple Silicon (arm64) e Intel (x86_64) têm wheels oficiais para `mediapipe`, `opencv-python`, `numpy`, `Pillow` e `PySide6` (ex.: MediaPipe costuma ter suporte estável em Python 3.10–3.12 no macOS, podendo não ter wheel para versões mais recentes como 3.13/3.14+).
- **OpenCL / UMat (`skalitz/engine/gpu_accelerator.py`):** OpenCL é **deprecado pela Apple** no macOS e frequentemente causa instabilidade ou lentidão com `cv2.UMat`. Teste e documente se `gpu_accelerator` deve fazer fallback automático para CPU/Accelerate no macOS.
- **MediaPipe Delegate:** Avaliar se o MediaPipe Tasks API (`pose_backends/mediapipe/backend.py`) entrega 60 FPS estáveis em CPU no Apple Silicon ou se o delegate GPU/Metal do MediaPipe traz ganho ou limitações no macOS.

---

## 5. PlayStation 4 Camera (OV580) no macOS — Aconselhável, Mas Opcional

> [!NOTE]
> **Escopo:** Foco **exclusivo** na **PlayStation 4 Camera** (chip OmniVision **OV580** + sensores estéreo duplos **OV9713**, USB 3.0). Ignore completamente PS3 Eye.
> **Prioridade:** **Aconselhável investigar e suportar se viável, mas NÃO obrigatório** se restrições de kernel/USB do macOS impedirem. Não bloqueie o restante do porte por causa da PS4 Camera.

### Como o Hardware Funciona Hoje (`sensor/ps4_backend/`)
Toda a lógica de protocolo já está limpa e isolada em `sensor/ps4_backend/`:
- `constants.py`:
  - **Estado Bootloader:** `VID 0x05A9`, `PID 0x0580`.
  - **Firmware:** `firmware.bin` (**68.032 bytes**, SHA-256 `09513d1068b9b5e23b09e03bca5640ed4d01830b034b9802395006b14a927b01`, baixado/verificado por `firmware_manager.py`).
  - **Upload USB Control Transfer:** `bmRequestType=0x40` (Vendor OUT), `bRequest=0x00`, `wIndex` a partir de `0x0014`, chunks de `512` bytes; seguido pelo pacote de reboot (`wValue=0x2200`, `wIndex=0x8018`, payload `0x5B`).
  - **Estado Streaming (após re-enumeração):** `VID 0x05A9`, `PID 0x058B` (final) ou `0x058A` (legado).
  - **Streaming UVC Isócrono:** Endpoint `0x81`, `ISO_MAX_PAYLOAD_TRANSFER_SIZE = 49152` (48 KB/intervalo SuperSpeed), 32 pacotes/URB, 8 URBs concorrentes, linhas com `ROW_HEADER_BYTES = 32` e `ROW_AUDIO_BYTES = 64` (demux estéreo olho esquerdo/direito/SBS em `frame_streamer.py`).
- Os únicos arquivos acoplados ao Windows são `winusb_bindings.py`, `driver_installer.py` (Zadig/WinUSB INF) e partes de `usb_device.py`.

### O Que Avaliar no macOS para a PS4 Camera
1. **Upload de firmware (`05A9:0580` → `05A9:058B`) via `libusb-1.0` (`ctypes` ou `pyusb`) / `IOKit`:**
   - Em teoria, o upload do firmware via Control Transfer `0x40` é simples em `libusb` no macOS (sem precisar de Zadig nem driver customizado, pois o bootloader `0580` não tem driver de classe do macOS brigando por ele).
2. **Captura de vídeo pós-firmware (`05A9:058B`):**
   - **Teste A (UVC nativo via AVFoundation):** Após o reboot em `058B`, verificar se o driver `AppleUSBVideo` do macOS captura a câmera como webcam UVC (e se a imagem vem íntegra ou corrompida por causa do header proprietário de 32B/64B por linha e formato estéreo SBS).
   - **Teste B (Transferências Isócronas USB 3.0 via `libusb` / `IOUSBHost`):** Verificar se o macOS permite reivindicar a interface UVC sem `sudo`/DriverKit (o driver UVC nativo do macOS costuma travar a interface de streaming com `kIOReturnExclusiveAccess` — `libusb_detach_kernel_driver` frequentemente falha no macOS sem entitlement `com.apple.vm.device-access` ou codeless kext/DriverKit!).
3. **Se funcionar:** Abstraia o transporte USB (`usb_device_macos.py`) reaproveitando `constants.py`, `firmware_manager.py` e o depacketizer/demux de `frame_streamer.py`.
4. **Se NÃO for viável:** Tente todas as rotas razoáveis (upload via `libusb`/`IOKit` + captura via `AVFoundation`, captura isócrona via `libusb` com/sem `detach_kernel_driver`, checagem de interfaces UVC). Se ainda assim falhar, deixe a PS4 Camera graciosamente marcada como indisponível/experimental no macOS e **documente detalhadamente no relatório** se o impedimento é restrição do sistema (kernel/SIP/`AppleUSBVideo`/DriverKit) ou outro motivo, e se dá para contornar com alterações (ex.: extensão DriverKit, codeless kext, proxy de vídeo, etc.).

---

## 6. Fluxo de Trabalho Recomendado para o Agente no macOS

1. **Auditoria inicial do ambiente macOS:** Registrar versão do macOS, CPU (Apple Silicon/Intel), Python, versões de `PySide6`/`opencv-python`/`mediapipe`, e qual camada Windows está instalada (CrossOver / Wine / Whisky / GPTK).
2. **Fase 1 — Bootstrap nativo do app no macOS:**
   - Isolar todas as chamadas `windll`/`winreg`/`CAP_DSHOW`/`APPDATA`/`cv2.imshow` em thread secundária para que a UI Qt 6 abra limpa, a webcam (`AVFoundation`) capture a 30/60 FPS, o MediaPipe + `skalitz/` rastreie corretamente e Phone Camera / Phone Controller funcionem.
3. **Fase 2 — Prova de conceito da Injeção Original Windows + Bridge IPC (PRIORIDADE MÁXIMA):**
   - Compilar/testar o helper PE dentro do `WINEPREFIX` do jogo aplicando o **método original do `kinect_emulator.py`** (`OpenProcess` → `VirtualAllocEx` → `WriteProcessMemory` → `CreateRemoteThread(LoadLibraryW)` → IAT/Delay-IAT patch para `Legacy20*.dll` + `LegacyMove*.dll`).
   - Validar o canal IPC zero-copy (arquivo compartilhado `mmap` ↔ `CreateFileMappingW("Local\\...")`) ou bridge loopback de baixa latência para todos os canais (`JDB2`, `JMI1`/`JMI2`, `PSM1` × 4).
   - Apenas se a Fase 2 falhar comprovadamente em algum ponto, documentar a evidência completa e testar a Prioridade 2 (fallback Wine).
4. **Fase 3 — DualShock 4 (`IOKit`/`hidapi`) e Polimento macOS** (permissões TCC, `Info.plist`, ergonomia).
5. **Fase 4 — Investigação best-effort da PS4 Camera (OV580)** via `libusb` / `AVFoundation`.
6. **Fase 5 — Validação & Relatório Obrigatório:**
   - Rodar `python test_suite.py` e `ruff check`.
   - Escrever o relatório final completo em `docs/MACOS_PORT_REPORT.md`.

---

## 7. RELATÓRIO OBRIGATÓRIO EM ARQUIVO (`docs/MACOS_PORT_REPORT.md`)

Ao concluir sua investigação e/ou implementação, você **DEVE obrigatoriamente criar e preencher** o arquivo **`docs/MACOS_PORT_REPORT.md`** com todas as seções abaixo (sem omitir falhas ou limitações):

```markdown
# Relatório de Porte macOS — Legacy PSCam Sensor

## 1. Ambiente Testado
- macOS (versão e arquitetura: Apple Silicon / Intel / Rosetta 2)
- Camada de execução do Just Dance PC (CrossOver / Wine / Whisky / GPTK + versão)
- Jogo(s) testado(s) (`Legacy.exe` x86 / `Legacy Lab.exe` x64)
- Versão do Python, PySide6, OpenCV, MediaPipe e ferramentas de build (`ziglang`, `libusb`, etc.)

## 2. Resultado da Injeção de DLL (Prioridade ao Método Original Windows)
- **Status do Método Original Windows (RAM-only: OpenProcess + VirtualAllocEx + CreateRemoteThread + IAT Patch):** [FUNCIONOU / PARCIAL / NÃO FUNCIONOU]
- **Como foi implementado/testado:** (detalhes do helper PE no WINEPREFIX, arquiteturas x86/x64, `Legacy20*.dll` e `LegacyMove*.dll`)
- **Se NÃO funcionou (ou funcionou apenas parcialmente):**
  - Erro exato retornado (código Win32 / Wine / macOS / logs)
  - Causa raiz técnica confirmada
  - Alternativa adotada (ex.: `WINEDLLOVERRIDES`, proxy DLL, etc.) e trade-offs

## 3. Resultado do Canal IPC (Memória Compartilhada `Local\...`)
- **Método usado:** (arquivo compartilhado `mmap` ↔ `CreateFileMappingW` zero-copy vs socket loopback + helper)
- **Latência observada e estabilidade do seqlock:** (`JDB2`, `JMI1`/`JMI2`, `PSM1` 1–4P)
- **Problemas encontrados** (coerência de cache, sincronização, feedback LED/rumble)

## 4. Matriz de Funcionalidades (O que FOI possível vs O que NÃO foi possível)
| Funcionalidade | Status | Observações / Limitações |
| :--- | :--- | :--- |
| UI PySide6 (Qt 6) + Preview sem crash Cocoa | | |
| Tracking MediaPipe + Skalitz (1P / 2P, 60 FPS) | | |
| Webcam nativa (AVFoundation) | | |
| Phone Camera (HTTPS/WSS + QR Code) | | |
| Phone Controller (1P–4P + Auto-Lock) | | |
| Injeção `Legacy20*.dll` (Kinect v2 / Durango) | | |
| Injeção `LegacyMove*.dll` (PS Move ZCM2) | | |
| DualShock 4 (USB / Bluetooth HID + IMU) | | |
| Gesto de braço levantado / atalhos | | |
| PlayStation 4 Camera (OV580 — opcional) | | |

## 5. Detalhamento do que NÃO Foi Possível Fazer (Obrigatório)
Para **cada** item que não pôde ser concluído ou precisou fugir do método original, preencha todos os campos abaixo:
- **Item / Subsistema:** (ex.: Injeção RAM-only via `CreateRemoteThread`, IPC zero-copy, PS4 Camera isócrona, DS4 Bluetooth, etc.)
- **Todos os meios tentados:** (lista completa das tentativas realizadas antes de concluir que não era viável, com erros/códigos exatos)
- **Origem do bloqueio:** `[Sistema Operacional / Kernel / SIP / TCC]` ou `[Camada Wine / CrossOver / Rosetta 2]` ou `[Biblioteca / Dependência]` ou `[Código / Arquitetura do Legacy PSCam]` — acompanhado da explicação técnica detalhada da causa raiz
- **Dá para contornar com alterações?** `[SIM / PARCIAL / NÃO]`
  - **Se SIM ou PARCIAL:** Descreva exatamente quais alterações (no código, nas DLLs, no empacotamento/entitlements ou no prefixo Wine) contornam o problema e quais são os trade-offs/riscos.
  - **Se NÃO:** Explique por que nenhuma alteração em espaço de usuário resolve o bloqueio.

## 6. Outros Fatores que Afetam o Legacy PSCam no macOS
- Permissões TCC (Câmera, Rede Local, Bluetooth, Acessibilidade, Input Monitoring)
- Restrições de SIP / Gatekeeper / Assinatura de código / Hardened Runtime
- Problemas de performance, Metal/OpenCL, threads Cocoa, Rosetta 2, WoW64, versões de Python/wheels
- Diferenças de comportamento entre macOS e Windows observadas durante os testes

## 7. PlayStation 4 Camera (OV580) — Diagnóstico (Opcional)
- Resultado do upload de firmware (`05A9:0580` → `05A9:058B`)
- Resultado da captura (AVFoundation vs `libusb` isócrono / `kIOReturnExclusiveAccess`)
- Viabilidade prática sem desabilitar SIP ou DriverKit

## 8. Arquivos Modificados/Criados, Testes e Próximos Passos
- Lista de arquivos tocados + resultado de `test_suite.py` e `ruff check`
- Próximos passos recomendados
```

---

## 8. Referência Rápida dos Arquivos Mais Importantes do Repositório

- `AGENTS.md` — Regras gerais, arquitetura e validação obrigatória.
- `sensor/kinect_emulator.py` — Implementação original Windows da injeção em RAM e hot-patch IAT/Delay-IAT (PE32 e PE32+).
- `sensor/kinect_shared_memory.py` — Contratos `JDB2`, `JDP1`, `JDP2`, `JMI1`, `JMI2`, `JXC1`.
- `sensor/psmove_shared_memory.py` — Contrato bidirecional `PSM1` (4 slots) e mapeamento ZCM2.
- `tools/legacy20_src/legacy20.cpp` & `tools/legacymove_src/legacymove.cpp` — Fontes C++ das DLLs proxy.
- `tools/build_dlls.py` — Cross-compiler `ziglang` (gera PE x86/x64 em qualquer SO, inclusive macOS!).
- `sensor/camera_capture.py`, `sensor/camera_manager.py`, `sensor/camera_win32.py` — Captura e descoberta de câmeras.
- `sensor/ds4_controller.py` — Driver HID DualShock 4.
- `sensor/gesture_win32.py`, `sensor/tracking_session.py` — Loop principal, preview, timers e eventos de entrada.
- `sensor/phone_camera.py`, `sensor/phone_controller.py`, `sensor/tls_manager.py` — WebApps HTTPS/WSS.
- `sensor/config_manager.py`, `sensor/session_logger.py`, `sensor/auto_updater.py` — Paths, logs e updater.
- `sensor/ps4_backend/` — Constantes, firmware e streaming isócrono UVC da PS4 Camera (OV580).
- `skalitz/` — Motor de tracking autônomo (já 100% OS-agnostic; **não quebre o isolamento**).
- `pose_backends/mediapipe/` — Único pacote autorizado a importar `mediapipe`.
- `ui/` — Interface PySide6 / Qt 6 (`theme.py`, `__init__.py`, `gui_qt.py`, `pages/`, `mixins/`).
