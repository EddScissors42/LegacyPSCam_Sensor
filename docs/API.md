# 🔌 Especificação da API e Protocolos IPC — Legacy PSCam Sensor

Como o **Legacy PSCam Sensor** opera como um sensor de movimento corporal em tempo real para o jogo **Just Dance PC**, sua API principal consiste no **contrato binário de comunicação entre processos (IPC)** via memória compartilhada do Windows, na **interface da DLL proxy do Kinect** e na **interface de linha de comando (CLI)**.

---

## 1. Interface de Memória Compartilhada (Kinect Shared Memory IPC)

O jogo Just Dance PC (Legacy 2018 e Legacy Lab, ambos via Kinect v2) lê continuamente o esqueleto, a imagem e a silhueta através de arquivos mapeados na memória virtual do Windows com nomes fixos. As proxies `tools/Legacy20.dll` / `tools/Legacy20_x64.dll` abrem apenas três canais: o corpo (`JDB2`) e as imagens (`JMI2`, com recuo para `JMI1`). Os antigos canais de 20 articulações do Kinect v1 (`Local\LegacyWebcamKinectPose` `JDP1` e `Local\LegacyWebcamKinectPoseV2` `JDP2`) foram removidos: nenhuma DLL os lia.

### Metadados Comuns
- **Mecanismo:** Windows Paging File Anonymous Mapped Memory (`mmap.mmap(-1, tamanho, tagname=...)`)
- **Endianness:** Little-Endian (padrão x86 / x64 do Windows)
- **Modo de teste:** com a variável de ambiente `LEGACYPSCAM_IPC_NAMESPACE` definida, todos os canais (`Local\LegacyWebcamKinect*` e `Local\LegacyPSMove*`) são abertos com o sufixo `_<valor>` (`sensor/ipc_names.py`) e o emulador não conecta ao jogo. Só a suíte de testes define essa variável; sem ela, os nomes são exatamente os do contrato.

---

### 1.1 Canal do Corpo Kinect v2 / Durango 25 Joints (`Local\LegacyWebcamKinectBody25` — 4.976 Bytes)

Canal nativo em memória compartilhada para o motor **GestureDetectorDurango** (25 articulações + orientações em quatérnios + UV exato da cabeça) do **Just Dance Legacy 2018 Offline (32-bit)** e **Legacy Lab / Offline (64-bit)**, consumido pelas proxies COM unificadas `tools/Legacy20.dll` (x86) e `tools/Legacy20_x64.dll` (x64) via `Kinect20.dll!GetDefaultKinectSensor`:

- **Identificador (Tag):** `Local\LegacyWebcamKinectBody25`
- **Tamanho Total:** Exatamente **4.976 bytes** (`32 + 6 × 824`, compatível com `BODY_COUNT = 6` do Kinect v2)
- **Cabeçalho (32 bytes, `<IIIIQfI`):**
  - `magic` (uint32): `0x3242444A` (`'JDB2'`)
  - `version` (uint32): `2` (6 slots)
  - `seq` (uint32): Sequência seqlock (ímpar durante escrita, par após conclusão)
  - `tracked_mask` (uint32): Máscara de bits de jogadores ativos (`bit i` = Player `i+1`, até 6 slots)
  - `timestamp_ms` (uint64): Timestamp Unix em milissegundos
  - `floor_y` (float32): Altura do plano de chão (m)
  - `head_uv_packed` (uint32): Coordenadas UV normalizadas `(v_q16 << 16) | u_q16` da cabeça do primeiro slot no jogo (o primeiro bit de `tracked_mask`, o mesmo slot em que a DLL ancora o rosto; `0` = desativado)
- **Slots de Corpo (6 × 824 bytes):**
  - **25 Articulação (`<ffff`, 400 bytes):** Índices oficiais `JointType` 0..24 do Microsoft Kinect SDK v2.0 (`SpineBase`, `SpineMid`, `Neck`, `Head`, `Shoulder..Hand`, `Hip..Foot`, `SpineShoulder` [20], `HandTipLeft` [21], `ThumbLeft` [22], `HandTipRight` [23], `ThumbRight` [24]).
  - **25 Orientações Ósseas (`<ffff`, 400 bytes):** Quatérnios unitários canônicos `(x, y, z, w)` por osso (`JointOrientations`).
  - **Metadados (24 bytes, `<ffIIII`):** `lean_x`, `lean_y` (`[-1, +1]`), `hand_left_state`, `hand_right_state`, `hand_left_conf`, `hand_right_conf`.

#### Tabela das 25 Articulações (`JointType` do Kinect v2, mesma ordem usada por todo o motor Skalitz)
| Índice | Nome | Origem no Skalitz |
|:---:|---|---|
| **0** | `SpineBase` | Centro da bacia (medido) |
| **1** | `SpineMid` | Meio da coluna (medido) |
| **2** | `Neck` | Derivado: 52% do caminho de `SpineShoulder` até `Head` |
| **3** | `Head` | Cabeça (medido) |
| **4–7** | `ShoulderLeft`, `ElbowLeft`, `WristLeft`, `HandLeft` | Braço esquerdo (medido) |
| **8–11** | `ShoulderRight`, `ElbowRight`, `WristRight`, `HandRight` | Braço direito (medido) |
| **12–15** | `HipLeft`, `KneeLeft`, `AnkleLeft`, `FootLeft` | Perna esquerda (medido) |
| **16–19** | `HipRight`, `KneeRight`, `AnkleRight`, `FootRight` | Perna direita (medido) |
| **20** | `SpineShoulder` | Centro das clavículas (medido) |
| **21** | `HandTipLeft` | Derivado da mão / pulso esquerdos (e dos dedos do MediaPipe) |
| **22** | `ThumbLeft` | Derivado do polegar do MediaPipe |
| **23** | `HandTipRight` | Derivado da mão / pulso direitos (e dos dedos do MediaPipe) |
| **24** | `ThumbRight` | Derivado do polegar do MediaPipe |

As articulações derivadas (`DERIVED_JOINTS = {2, 21, 22, 23, 24}` em `skalitz/kinematics/landmarks.py`) acompanham o pipeline como estimativas e são recalculadas a partir dos pais no fim de cada quadro (`refresh_derived_joints` em `skalitz/kinematics/durango_body25.py`). O eixo Y interno do motor tem origem no chão (quadril a ~1,0 m); a DLL converte para o espaço de câmera do Kinect v2.

---

### 1.2 Canais de Imagem e Silhueta (`JMI1` e `JMI2` — 1.305.632 Bytes cada)

O jogo Just Dance PC consome a imagem da câmera e a máscara de profundidade do jogador através de canais de memória mapeada do Windows para compor o HUD da dança e a silhueta ("sombrinha") do jogador no canto inferior da tela e na seleção de dançarinos.

As proxies `Legacy20.dll` / `Legacy20_x64.dll` buscam primeiro o canal **V2 (`JMI2`)**, retrocedendo para o canal **V1 (`JMI1`)** se V2 não existir. O `LegacyPSCam_Sensor` alimenta ambos simultaneamente:

#### Canal V1: `Local\LegacyWebcamKinectImage` (JMI1)
- **Identificador (Tag):** `Local\LegacyWebcamKinectImage`
- **Tamanho Total:** Exatamente **1.305.632 bytes** (`0x13EC20`)
- **Estrutura do Cabeçalho (32 bytes):** `<IIIIIIQ`
  - `magic` (uint32): `0x31494D4A` (`'JMI1'`)
  - `version` (uint32): `1`
  - `seq` (uint32): Sequência seqlock (ímpar durante escrita, par após conclusão)
  - `tracked` (uint32): `1` se dançarino presente, `0` se ausente
  - `width` (uint32): `640`
  - `height` (uint32): `480`
  - `timestamp_ms` (uint64): Timestamp Unix em milissegundos
- **Payload 1 — Frame BGRA (1.228.800 bytes):**
  - Matriz de 640x480 pixels em formato `BGRA` (4 bytes por pixel), sempre espelhado horizontalmente após a inferência bruta do MediaPipe para alinhamento 1:1 com o esqueleto 3D Kinect.
- **Payload 2 — Máscara de Jogador (76.800 bytes):**
  - Matriz de 320x240 pixels em formato `uint8`. Pixels do corpo utilizam valor **`255`** (`>= 0x40` para compatibilidade com leitores V1); fundo contém valor **`0`**.

#### Canal V2: `Local\LegacyWebcamKinectImageV2` (JMI2)
- **Identificador (Tag):** `Local\LegacyWebcamKinectImageV2`
- **Tamanho Total:** Exatamente **1.305.632 bytes** (`0x13EC20`)
- **Estrutura do Cabeçalho (32 bytes):** `<IIIIIIQ`
  - `magic` (uint32): `0x32494D4A` (`'JMI2'`)
  - `version` (uint32): `2`
  - `seq` (uint32): Sequência seqlock
  - `tracked_mask` (uint32): Máscara de bits de jogadores ativos (bit 0 = Jogador 1 ativo)
  - `width` (uint32): `640`
  - `height` (uint32): `480`
  - `timestamp_ms` (uint64): Timestamp Unix em milissegundos
- **Payload 1 — Frame BGRA (1.228.800 bytes):** Idêntico ao canal V1.
- **Payload 2 — Player Index Mask (76.800 bytes):**
  - Matriz de 320x240 pixels em formato `uint8`. Pixels do Jogador 1 contêm valor `1`, pixels do Jogador 2 contêm valor `2` (com resolução de sobreposição pela menor profundidade $Z$), e o fundo contém valor `0`.
- **Cabeçalho `tracked_mask` (uint32):** Máscara de bits dos jogadores ativos (`1` = P1 ativo, `2` = P2 ativo, `3` = P1 e P2 ativos simultaneamente).


---

### 1.3 Canal de Posição do Coach (`Local\LegacyWebcamKinectCoachX` — 28 Bytes)

- **Identificador (Tag):** `Local\LegacyWebcamKinectCoachX`
- **Tamanho Total:** **28 bytes**
- **Estrutura do Cabeçalho:** `<IIIIfQ`
  - `magic` (uint32): `0x3143584A` (`'JXC1'`)
  - `version` (uint32): `1`
  - `seq` (uint32): Sequência seqlock
  - `enabled` (uint32): `1` se ativo, `0` se desligado
  - `coachX` (float32): Coordenada horizontal relativa do coach
  - `timestamp_ms` (uint64): Timestamp Unix em milissegundos

> [!NOTE]
> No modo de rastreamento ao vivo, o campo `enabled` é mantido como `0` (`False`) porque o esqueleto gravado em `JDB2` já contém o deslocamento lateral $X$ de seleção de dançarino, evitando duplicar o deslocamento lateral do jogador.

---

### 1.4 Canais fora do Windows (macOS) — arquivos em vez de nomes `Local\`

O macOS não tem mapeamento nomeado (`mmap` com `tagname`). Lá, `sensor.ipc_names.open_shared_channel(nome, tamanho)` abre cada canal como um arquivo de exatamente `tamanho` bytes, com o mesmo layout, magic e seqlock descritos aqui:

- **Pasta:** `LEGACYPSCAM_IPC_DIR`, se definida; senão `ipc/` dentro da pasta de dados (`~/Library/Application Support/LegacyPSCam_Sensor/ipc/`).
- **Nome do arquivo:** o nome efetivo do canal sem `Local\`, mais `.bin` (`LegacyWebcamKinectBody25.bin`, `LegacyPSMoveState.bin`; com `LEGACYPSCAM_IPC_NAMESPACE`, `LegacyWebcamKinectBody25_<ns>.bin`). É o formato `filemap` do kit macOS (`tools/macos_test_kit/`), para um processo no Wine mapear os mesmos bytes.
- No Windows nada muda: os canais continuam sendo os nomes `Local\...` acima.

### Protocolo de Sincronização Seqlock (Lockless)

Para eliminar travamentos e deadlocks entre o Python (produtor dos dados) e o jogo Just Dance (consumidor dos dados), a comunicação utiliza a técnica de **Seqlock**:

1. **Escrita (Python):**
   ```python
   # 1. Torna a sequência ímpar antes de modificar os dados
   seq = (self.seq + 2) | 1
   shared_memory.seek(8)
   shared_memory.write(struct.pack('<I', seq))

   # 2. Escreve cabeçalho + os 6 slots de 824 bytes (25 joints + 25 quatérnios + metadados) em lote único
   shared_memory.seek(0)
   shared_memory.write(struct.pack('<IIIIQfI', BODY25_MAGIC, BODY25_VERSION, seq, tracked_mask, ts_ms, floor_y, head_uv) + slots)
   
   # 3. Torna a sequência par após concluir a gravação
   seq += 1
   shared_memory.seek(8)
   shared_memory.write(struct.pack('<I', seq))
   shared_memory.flush()
   ```
2. **Leitura (`Legacy20.dll` / `Legacy20_x64.dll` no jogo):**
   - O jogo lê o valor de `seq` no offset 8.
   - Se `seq & 1 == 1` (ímpar), significa que o Python está gravando naquele instante. A DLL descarta a leitura e repete.
   - A DLL copia os slots de corpo para um buffer local.
   - A DLL lê novamente o valor de `seq`. Se o valor for idêntico ao lido no início, os dados são 100% consistentes e são repassados ao motor de pontuação do Just Dance.
3. **Escritor parado:** se o app travar ou fechar com o jogo aberto, o mapeamento continua existindo e o último quadro continuaria válido. Por isso as DLLs vigiam se `seq` muda: sem mudança por mais de **1,5 s** (`Legacy20*.dll`: corpo `JDB2` e silhueta `JMI1/JMI2`) ou **2 s** (`LegacyMove*.dll`: `PSM1`), o corpo e a silhueta passam a ser entregues como não rastreados e o PS Move virtual fica inativo (o DS4 físico deixa de ser escondido). O app sempre muda `seq` antes disso numa sessão viva (com a câmera parada ele grava "não rastreado" em 0,75 s; o celular mantém escrita a cada 45 ms e o DS4 a 500 Hz).

---

## 2. Emulador de Kinect em Memória e Ponte IPC (`sensor.kinect_emulator`)

O projeto opera através dos canais da Ponte de Memória Compartilhada do Windows (`get_kinect_bridge()`: `JDB2`, `JMI1`, `JMI2` e `JXC1`) em conjunto com o `KinectEmulatorDaemon`, que injeta em memória RAM:
- **Processos 64-bit (`Legacy Lab.exe` / `Legacy Lab Offline.exe`):** Exclusivamente `tools/Legacy20_x64.dll` (proxy COM completo de `Kinect20.dll!GetDefaultKinectSensor` com 25 articulações Durango na origem canônica Kinect v2 `Y_câmera = Y_motor - 1.0m` + `FloorClipPlane = (0, 1, 0, +1.05)`, `JointOrientations`, `BodyIndexFrame` 512×424, `InfraredFrame` 512×424 16-bit para o shader `ps_mumo_silhouette`, `ColorFrame` `1920×1080` BGRA/RGBA/YUY2, `MultiSourceFrame` e `CoordinateMapper` calibrado para 1080p com enquadramento facial ancorado no UV da cabeça, pacer QPC de 30.000 Hz e `TIMESPAN = tick * 333333`).
- **Processos 32-bit (`Legacy.exe` / `JustDance.exe`):** Exclusivamente `tools/Legacy20.dll` (mesma base C++ unificada de `tools/legacy20_src/` compilada em PE32 x86, injetada via IAT e Delay-Import IAT de `Kinect20.dll`).
- **Modos de Controle (`ds4` e `phone_ctrl`):** `tools/LegacyMove.dll` (x86) ou `tools/LegacyMove_x64.dll` (x64) — sem modificar arquivos no disco do jogo.
- **Integridade antes da injeção (`_stage_proxy_dll` / `_verify_staged_dll_integrity`):** O daemon registra o digest SHA-256 de cada DLL proxy resolvida/copiada para `%APPDATA%\LegacyPSCam_Sensor\tools\` e revalida o arquivo em disco imediatamente antes de chamar `LoadLibraryW`, abortando com `DLL_INTEGRITY_MISMATCH` se houver adulteração.

### 2.1 Sincronização de Timer de Alta Resolução (1 ms) no Python
- O agendador padrão do Windows possui resolução de tick de 15,625 ms, o que pode degradar sleeps de 33 ms (~30 FPS) para 3 ticks (46,875 ms = **21,33 FPS**).
- Ao ativar `winmm.timeBeginPeriod(1)` e `ntdll.NtSetTimerResolution(10000, 1, ...)` em `sensor/tracking_session.py`, a precisão global do agendador durante a sessão vai para 1,0 ms (e é restaurada simetricamente com `NtSetTimerResolution(10000, 0, ...)` e `timeEndPeriod(1)` ao encerrar ou falhar a inicialização), garantindo cadência estável de 30/60 FPS sem tocar em binários do jogo.

---

## 3. Interface de Linha de Comando (CLI API)

O arquivo `main.py` aceita os seguintes parâmetros de execução:

```powershell
python main.py [--version] [--portable] [--start] [--mode {pscam,webcam,phone_cam,ds4,phone_ctrl}] [--camera <int>]
```

### Argumentos:
- `--version`: Exibe o nome e a versão atual do aplicativo e encerra.
- `--portable`: Ativa o modo portátil, armazenando `config.json` e `logs/` ao lado do executável/script em vez de `%APPDATA%\LegacyPSCam_Sensor\`.
- `--start`: Pula a exibição da interface gráfica Qt 6 e inicia o rastreamento imediatamente com a última configuração salva.
- `--mode {pscam,webcam,phone_cam,ds4,phone_ctrl}`: Força o modo de entrada (aplicado tanto no modo `--start` quanto ao abrir a GUI):
  - `pscam`: Seleciona as otimizações para a PlayStation 4 Camera (60 FPS, YUY2/NV12, Stereo Vision padrão).
  - `webcam`: Seleciona as otimizações para webcams convencionais (30/60 FPS DirectShow/MSMF).
  - `phone_cam`: Seleciona o modo Smartphone Camera via Wi-Fi WebApp (QR Code + TLS/WSS).
  - `ds4`: Inicia o modo de controle sem fio/USB DualShock 4 emulando um PlayStation Move nativo (ZCM2 via `Local\LegacyPSMoveState`).
  - `phone_ctrl`: Inicia o modo **Phone Controller** (iOS/Android Wi-Fi IMU via HTTPS/WSS → PlayStation Move nativo ZCM2 via `Local\LegacyPSMoveState`, regra de firewall dedicada `"Legacy PSCam Sensor (Phone Controller)"`).
- `--camera <int>`: Define o índice numérico do dispositivo de vídeo a ser aberto pelo OpenCV (`0`, `1`, etc.), aplicado tanto no modo `--start` quanto na GUI.

---

## 4. API Programática dos Módulos Python

Para desenvolvedores que importam os módulos internamente:

### `camera_manager.CameraManager` & `LatestFrameCamera`
- `CameraManager.is_pscam_installed() -> bool`: Retorna se o driver WinUSB da PS4 Camera está instalado/ativo (ou fallback legado).
- `CameraManager.is_pscam_running() -> bool`: Retorna se o backend nativo WinUSB está operacional.
- `CameraManager.initialize_ps4_camera() -> Tuple[bool, str]`: Verifica/instala o pacote INF WinUSB e faz o upload automático do firmware OV580 caso a câmera esteja em modo bootloader (`05A9:0580`).
- `CameraManager.get_windows_camera_names() -> List[str]`: Enumera os nomes amigáveis das câmeras ativas via Win32 `setupapi.dll` (`KSCATEGORY_VIDEO_CAMERA` e `GUID_DEVCLASS_CAMERA` com `DIGCF_PRESENT`) em ~3-5ms in-process (com fallback para WinRT/PowerShell apenas se necessário).
- `CameraManager.enumerate_cameras(max_probe: Optional[int] = None, probe_hardware: bool = False) -> List[CameraInfo]`: Retorna a lista de câmeras conectadas cruzando dispositivos PnP ativos e interfaces WinUSB em ~4ms sem ligar fisicamente o sensor da webcam durante a listagem da UI (`probe_hardware=False`).
- `LatestFrameCamera(camera_index, target_w=640, target_h=480, target_fps=30, mirror=True, is_pscam=False, orientation=0, ps4_eye="right", ps4_backend_mode="native")`: Capturador assíncrono que utiliza `PS4CameraBackend` nativo quando `is_pscam=True`.
- `LatestFrameCamera.set_eye(eye: str)`: Alterna em tempo real entre `"right"` (Olho Direito, padrão) e `"left"` (Olho Esquerdo).
- `LatestFrameCamera.read_left_mono() -> Optional[np.ndarray]`: Retorna o plano de luminância monocromática de 8 bits (H, W) do Olho Esquerdo em <0.08ms diretamente da memória YUY2, eliminando o overhead de conversão YUY2->BGR.
- `LatestFrameCamera.read_left_eye(mono: bool = False) -> Optional[np.ndarray]`: Retorna o frame sincronizado do Olho Esquerdo (com rotação de orientação aplicada). Se `mono=True`, retorna luminância direta sem reconversão BGR.
- `LatestFrameCamera.read_stereo(only_new: bool = False) -> Optional[dict]`: Retorna simultaneamente os frames BGR e YUY2 de ambos os olhos (`right_bgr`, `left_bgr`, `right_yuy2`, `left_yuy2`, `pts`, `timestamp_ms`, `seq`), reutilizando o buffer BGR já convertido do olho ativo.

### `sensor.ps4_backend` — Backend Nativo WinUSB para PlayStation 4 Camera
- `PS4FirmwareManager`:
  - `locate_valid_firmware() -> Optional[bytes]`: Localiza e valida criptograficamente `firmware.bin` (`68.032` bytes, SHA-1 `8b8a6621d358f6782c2e3b31aac2cdfb25102c00`, SHA-256 `09513d10...`) em `%ProgramData%\LegacySensor\Firmware\`.
  - `ensure_firmware(allow_download: bool = True) -> Optional[bytes]`: Garante a presença do firmware validado em disco, baixando via HTTPS caso ausente.
  - `upload_to_bootloader_device(allow_download: bool = True, wait_reenumerate_s: float = 6.0) -> Tuple[bool, str]`: Envia o firmware em blocos de 512B ao dispositivo `05A9:0580`, dispara o comando de reboot (`0x5B`) e aguarda a re-enumeração como `05A9:058B`.
- `PS4UsbDevice`:
  - `probe_hardware_status() -> dict`: Inspeciona o estado PnP e WinUSB da câmera (`READY`, `BOOTLOADER_UPLOADING`, `DRIVER_MISSING`, `DISCONNECTED`).
  - `open(target_w=1280, target_h=800, target_fps=60) -> bool`: Abre as interfaces WinUSB 0 (VideoControl) e 1 (VideoStreaming Alt 1), negocia Probe/Commit UVC YUY2 e ativa Auto-Exposure (`CT_AE_MODE_CONTROL = 0x02`) e Anti-Flicker 60Hz. Ao abrir com sucesso, acende o LED frontal.
  - `set_led(on: bool) -> bool`: Acende ou apaga o LED frontal escrevendo o registrador `0x2706` do OV580 (`bmRequestType 0x40`, `bRequest 0xa4`, 12 bytes: `[0]=0x03`, `[8..9]=0x2706` little-endian, `[10]=1/0`, `[11]=0xff`). Retorna `True` se a câmera aceitou; o estado fica em `led_on`.
  - `close() -> None`: Apaga o LED (se estiver aceso) e libera as interfaces 1 e 0 e o handle do dispositivo.
- `PS4CameraBackend`:
  - `start() -> bool` / `stop() -> None`: Inicia e encerra o anel isócrono de 8 URBs Overlapped (`WinUsb_ReadIsochPipeAsap`) no endpoint `0x81`.
  - `read_frame(only_new: bool = False) -> Optional[np.ndarray]`: Retorna o frame BGR do olho selecionado (`"right"` por padrão).
  - `read_left_mono() -> Optional[np.ndarray]`: Extrai diretamente em <0.08ms o plano de luminância de 8 bits a partir do buffer `_left_yuy2[:, :, 0]`, com latência zero de conversão de cor.
  - `read_left_frame(mono: bool = False) -> Optional[np.ndarray]`: Retorna o frame do olho esquerdo (luminância uint8 se `mono=True`, ou convertido para BGR).
  - `read_stereo_frames(only_new: bool = False) -> Optional[dict]`: Retorna ambos os fluxos ópticos sincronizados reutilizando o buffer `_selected_bgr` do olho ativo.
- `PS4DriverInstaller`:
  - `has_driver_store_package_fast(use_cache: bool = True) -> bool`: Consulta em ~1.0ms (e ~0.001ms em cache) o `DriverStore\FileRepository` via Win32 `FindFirstFileW` (busca prefixada B-tree no NTFS) sem invocar `pnputil.exe`.
  - `invalidate_cache() -> None`: Invalida o cache em memória do DriverStore e de pacotes `oemXX.inf` publicados.
  - `verify_driver_status() -> dict`: Verifica sem elevação UAC se `legacy_pscam_device.inf` está instalado e associado ao `WinUSB.sys`.
  - `install_or_repair_driver(force_reinstall: bool = False) -> Tuple[bool, str]`: Assina localmente o catálogo INF via PKI temporária + `pnputil.exe /add-driver /install` + `/scan-devices` (com fallback opcional para `wdi-simple.exe` / download verificado por SHA-256 do Zadig 2.9 oficial em `%APPDATA%\LegacyPSCam_Sensor\tools\`).

### `skalitz.vision.gesture_detector` & `sensor.gesture_win32` — Reconhecimento de Gestos Corporais
- `check_arm_raised(px_joints) -> bool`: Avalia os 25 joints 2D do jogador (`px_joints`), retornando `True` caso o pulso e a mão esquerda ou direita estejam confortavelmente elevados acima do nível da cabeça ou ombros.
- `dispatch_enter_keystroke() -> None` (`sensor/gesture_win32.py`): Dispara de forma assíncrona o evento físico de teclado `VK_RETURN` (`0x0D`, scan code `0x1C`) para o processo do Just Dance PC via Win32 `SendInput`.
- `ArmRaiseGestureDetector(enabled=True, hold_seconds=2.0, cooldown_seconds=2.5, dispatch_keystroke=True)`:
  - `update(px_joints, is_tracked, now=None) -> dict` / `update_multi(players_px_joints, is_tracked=True, now=None) -> dict`: Gerencia a máquina de estados pura do gesto em 1P e 2P (com callbacks Win32 injetáveis), retorna schema consistente incluindo `"hand_pos"`, aciona `Enter` ao completar `hold_seconds` e aplica cooldown.

### `skalitz.engine.tracker.SkalitzTracker` (alias `PoseTracker`) & `pose_backends.mediapipe`
- `SkalitzTracker(model_path=None, detection_confidence=0.45, smoothing_alpha=0.75, target_height_m=1.75, cfg=None, model_variant=None, max_players=None, backend=None, backend_factory=None)`: Construtor do motor de rastreamento **Skalitz** operando com o modelo **Full AI** (`models/pose_landmarker_full.task`, embutido offline). `model_variant=None` usa `cfg["pose_model"]` (padrão `"full"`); qualquer outro valor é normalizado para `"full"`. **Exige obrigatoriamente `backend=` ou `backend_factory=`** (ex.: `backend_factory=pose_backends.create_pose_backend`): o pacote `skalitz/` não importa `pose_backends` em lugar nenhum e lança `TypeError` se ambos forem `None`. O mesmo `TypeError` aparece num tracker criado só com `backend=` quando, depois de `close()` (que fecha e descarta o backend), `update_settings(...)` pede uma reinicialização do detector: sem fábrica, não há como criar outro backend.
- `skalitz.types`: Define `RawPoseDetection`, `PoseBackend`, `PoseBackendFactory`, os protocolos opcionais de capacidades (`CropPoseBackend`, `PipelinedCropBackend`, `RelayPoseBackend`, `SecondPlayerProbeBackend`, `LowFpsTrackingBackend`) e os helpers de sondagem (`backend_detector_handle`, `backend_takes_bgr_crops`, etc.).
- `SkalitzTracker.process_frame(frame_bgr, frame_left=None, primary_eye="right") -> Tuple[bool, Optional[list], Optional[list], Optional[np.ndarray]]`: API 1P sobre `process_frame_multi` (o quadro bruto, nunca espelhado; `frame_left` é o olho esquerdo da PS4 Camera para o estéreo). Executa Hand Anchor, `SkeletonCalibrator`, `UnifiedSkeletonEstimator`, `LimbEnergyScaler`, `RootSwayFilter` e gera a máscara de segmentação via `SilhouetteMaskBuilder`. Retorna `(True, kinect_joints, pixel_joints, body_mask)`, ou `(False, None, None, None)` quando o jogador principal não está rastreado.
- `SkalitzTracker.build_body_mask(norm_landmarks, width, height) -> np.ndarray`: Gera a máscara binária 2D do corpo do jogador a partir dos landmarks.
- Reset de filtros por jogador (`skalitz/engine/player_slot.py`, via `tracker.slots[i]`): `PlayerSlotState.reset(reset_identity=True)` zera calibrador, cache do corpo, estimador, filtros e a máscara (`mask_builder.reset()`; o perfil de identidade só com `reset_identity=True`), e `reset_transient()` zera os filtros cinemáticos e a máscara após uma perda, mas preserva calibrador, cache do corpo e identidade.

### `sensor.lan_wss` — Transporte LAN HTTPS/WSS & Codec RFC 6455 Compartilhado
Módulo de primitivas reutilizadas por `sensor/phone_camera.py` (`:8443`), `sensor/phone_controller.py` (`:8444`) e `webapp/server.py` (`:8445`); `webapp/legacylab_bridge.py` usa só o codec de frames, `MessageAssembler`, `ws_accept` e o teto `MAX_HEADER_BYTES` (exposto via lazy-load em `sensor.lan_wss`; apenas biblioteca padrão + NumPy):
- **Escuta & TLS:** `fallback_ports(preferred, extra=())` (a preferida, depois cada `extra` que não seja porta padrão de outro servidor, `LAN_SERVER_PORTS = (8443, 8444, 8445)`, e por fim `0` = efêmera; `[0]` se `preferred <= 0`), `run_accept_loop(...)` (semáforo com liberação segura em falha de thread), `sniff_tls(...)`, `HANDSHAKE_TIMEOUT_S = 5.0`, `HEAD_DEADLINE_S = 5.0`, `MAX_HEADER_BYTES = 16384`.
- **HTTP & Segurança:** `read_request_head(...)`, `parse_request_head(...)` (decodificação `latin-1`), `https_redirect(...)` (nunca reflete header `Host` e aplica `Cache-Control: no-store`), `http_response(...)`, `AuthFailureLimiter` (teto de 256 IPs com poda por janela), `token_matches(...)` (comparação em tempo constante em bytes UTF-8) e `ws_origin_allowed(origin, allowed_hosts=..., expected_port=..., require_https=...)` (valida o header `Origin` no upgrade `/ws` contra esquema, porta esperada e hosts locais/LAN permitidos; clientes sem `Origin` continuam aceitos e origens cross-site são recusadas com `403 Forbidden`).
- **WebSocket RFC 6455:** `ws_accept(...)`, `ws_switching_protocols(...)`, `parse_frame_header(...)`, `read_client_frame(...)`, `BufferedWsReader`, `MessageAssembler`, `WsOutbox` (garante que nenhum frame seja enviado após `Close`), `encode_frame(...)`, `close_payload(...)`, `pong_payload(...)`.

### Servidores LAN (`PhoneCameraServer`, `PhoneControllerServer`, `PhoneWebAppServer`): escuta e respostas
- **Início:** `PhoneCameraServer.start(port=None, bind_host="0.0.0.0")`, `PhoneControllerServer.start(*, bind_host="0.0.0.0")` e `PhoneWebAppServer.start(*, bind_host="0.0.0.0")`. `bind_host="127.0.0.1"` mantém o servidor fora da LAN (os testes usam loopback, a câmera com `port=0`).
- **Porta ocupada (ordem de tentativa):** Phone Camera: `phone_cam_port` (`8443`), depois efêmera. Phone Controller: `phone_ctrl_port` (`8444`), depois `8446` (`+1` = `8445` é pulada por ser do WebApp), depois efêmera. Phone WebApp: `8445`, depois efêmera (não usa `fallback_ports`). Nenhum servidor toma a porta padrão de outro; a porta realmente usada fica em `actual_port`, e a regra de firewall precisa apontar para ela.
- **Antes do HTTP:** `HANDSHAKE_TIMEOUT_S` e `HEAD_DEADLINE_S` (5 s) nos três; o cabeçalho é decodificado em `latin-1` e a linha de requisição é estrita.

| Situação | Phone Camera (`:8443`) | Phone Controller (`:8444`) | Phone WebApp (`:8445`) |
|---|---|---|---|
| Cabeçalho passa de 16 KiB (`MAX_HEADER_BYTES`) sem terminar | `431` | `431` | `431` |
| Tempo esgotado ou EOF antes do fim do cabeçalho; linha de requisição malformada | fecha sem resposta | fecha sem resposta | fecha sem resposta |
| HTTP sem TLS de um IP da LAN (não loopback), TLS disponível | `302` para `https://<IP LAN>:<porta><caminho>` (sem refletir `Host`, `Cache-Control: no-store`) | `302` (idem) | `302` (idem; também em loopback) |
| *Upgrade* WebSocket (ou caminho `/ws`) sem TLS de um IP da LAN, TLS disponível | `426` | `426` | `426` (também em loopback) |
| Sem TLS disponível, requisição de um IP da LAN | `426` | `426` | `426` |
| Página com token ausente, inválido ou não-ASCII | `403` (`expired_session.html`) | `403` (`/` e `/index.html`; `/sfx/gold-move.mp3` também `403`) | `403` (`expired_session.html`) |
| `/ws` com *upgrade* e token inválido | `403` | `101` seguido de Close `4403` ("Session expired"), sem ocupar slot (origem desconhecida: `403`; sem `Sec-WebSocket-Key`: `400`) | `101` seguido de Close `4403`, sem ocupar slot (`403` se faltar `Sec-WebSocket-Key`) |
| Token válido, `Sec-WebSocket-Key` ausente ou não-ASCII | `400` | `400` | `400` |
| Token válido | `101` só para `/ws` com `Upgrade: websocket`; qualquer outro pedido recebe a página `200` | `200` em `/` e `/index.html`; `/sfx/gold-move.mp3` `200` (`404` se o arquivo faltar); `101` em `/ws` com *upgrade*; outro caminho `404` | `101` em `/ws` com *upgrade*; `/models/pose_landmarker_full.task` e `/models/pose_landmarker_lite.task` servem o modelo (o lite cai no full se faltar; `404` se nenhum existir); `/ll-asset/...` serve o recurso do Legacy Lab (`404` se não vier); `/favicon.ico` `404` (antes do token); qualquer outro caminho recebe a página `200` |
| Limitador de tokens inválidos (`AuthFailureLimiter`, por IP, teto de 256 IPs) | janela de 30 s: `429` + `Retry-After: 30` na 16ª falha; tentativas bloqueadas também contam (checado antes do `302`/`426`) | janela de 30 s: `429` + `Retry-After: 30` na 16ª falha; tentativas bloqueadas também contam | janela de 60 s: `429` enquanto houver 10 falhas na janela (a partir da 11ª tentativa); tentativas bloqueadas não contam |
| Códigos de Close enviados pelo PC | `4001` (`disconnect_client`, depois de `{"type": "disconnect"}`; sempre o último frame) | `4401` em `remove_slot`; `4409` com os 4 slots ocupados | `4401` em `disconnect_slot` (depois de `{"t": "kicked"}`) e em `disconnect_all`; `4409` com os 6 slots ocupados |

Nos três, uma página cujo lugar foi tomado por outra recebe Close `4410` ("Opened on another page") e não tenta voltar. Phone Controller e Phone WebApp respondem cada `{"t": "ping"}` com `{"t": "pong"}`: a página reconecta depois de 10 s sem ouvir nada. No Phone WebApp, um celular ausente por 60 s sai do jogo, e depois de 10 min o número de jogador fica livre (`PhoneWebAppSlot.expire`).

Um token válido nunca é limitado. No Phone WebApp, se a sessão falhar entre ocupar o slot e entrar no laço de leitura (cliente Legacy Lab, `welcome`), o slot é liberado (`slot.clear()`: sem socket, desconectado, sem reserva) e o cliente Legacy Lab, talvez incompleto, é parado; uma sessão que chegou ao laço de leitura mantém a reserva para reconectar.

### `kinect_shared_memory.KinectBridge`
- `KinectBridge()`: Inicializa e unifica os canais IPC (`Local\LegacyWebcamKinectBody25`, `Local\LegacyWebcamKinectImage` / `ImageV2` e `Local\LegacyWebcamKinectCoachX`).
- `KinectBridge.write(joints, frame_bgr, mask_binary, tracked=True, body25=None) -> bool`: Grava as 25 articulações no canal `JDB2` (montando orientações e metadados com `body25_from_joints` quando `body25` não vem pronto) e o frame BGRA + máscara nos canais `JMI1`/`JMI2`.
- `KinectBridge.write_pose_only(players_joints, tracked_mask=None, players_body25=None, floor_y=0.90, head_uv=None) -> bool` / `write_image_only(...)` / `write_multi(...)`: Caminhos com locks separados para o esqueleto (`JDB2` + `JXC1`) e para a imagem (`JMI1`/`JMI2`).
- `KinectBridge.write_empty() -> bool`: Notifica o jogo de que não há jogador rastreado.
- `KinectBridge.close()`: Fecha e desaloca todos os blocos de memória mapeada com segurança.

### `kinect_shared_memory.KinectBody25SharedMemory` & `body25_from_joints`
- `KinectBody25SharedMemory(tagname: str = "Local\\LegacyWebcamKinectBody25")`: Inicializa o buffer `JDB2` de 4.976 bytes (6 slots).
- `KinectBody25SharedMemory.write_bodies(bodies, tracked=True, floor_y=0.90, head_uv=None)`: Grava até 6 corpos (`dict` com `joints`, `orientations`, `lean`, estados das mãos) com seqlock.
- `body25_from_joints(joints) -> Optional[dict]`: Monta o corpo `JDB2` a partir de 25 articulações Kinect v2 (recalcula as derivadas e os quatérnios); retorna `None` para listas com menos de 25 articulações.

### `kinect_shared_memory.KinectImageSharedMemory`
- `KinectImageSharedMemory(tagname: str = "Local\\LegacyWebcamKinectImage", tagname_v2: Optional[str] = None)`: Inicializa os buffers de imagem/máscara `JMI1` e `JMI2` (1.305.632 bytes cada), respeitando `tagname` customizados para isolamento em testes e protegidos por `threading.RLock`.
- `KinectImageSharedMemory.write_image_and_mask(frame_bgr, mask_binary, tracked: bool = True)`: Converte e grava o frame BGRA 640x480 e a máscara de profundidade 320x240 para o HUD do jogo.

---

## 5. Esquema de Configuração (`config.json`)

As preferências do usuário são persistidas em `config.json` via `ConfigManager`:

```json
{
  "camera_mode": "pscam",
  "camera_index": 0,
  "webcam_index": -1,
  "ps4_camera_backend": "native",
  "ps4_eye": "right",
  "pscam_preset": "1280x800 @ 60 FPS",
  "webcam_preset": "640x480 @ 30 FPS",
  "phone_cam_preset": "640x480 @ 30 FPS",
  "tracking_preset": "balanced",
  "pose_model": "full",
  "infer_quality_mode": "auto",
  "segmentation_mode": "fast",
  "smoothing_alpha": 0.75,
  "detection_confidence": 0.5,
  "max_players": 1,
  "webcam_players": 1,
  "depth_gain": 0.78,
  "coach_assist_enabled": false,
  "slot_snap_enabled": false,
  "tracking_tuning_version": 6,
  "target_height_m": 1.75,
  "auto_check_updates": true,
  "show_hud": true
}
```

- `ps4_camera_backend`: Backend de captura para a PlayStation 4 Camera (`"native"` para WinUSB direto, `"pscam4win"` para fallback legado).
- `ps4_eye`: Sensor óptico ativo da PlayStation 4 Camera (`"right"` como padrão para o Olho Direito, `"left"` para o Olho Esquerdo).
- `tracking_preset`: Preset ativo selecionado no menu (`"performance"`, `"balanced"`, `"high"` ou `"custom"`).
- `smoothing_alpha`: Coeficiente de suavização EMA (0.20 a 0.85).
- `detection_confidence`: Limiar mínimo de confiança da IA MediaPipe (0.30 a 0.80).
- `depth_gain`: Ganho de profundidade Z monocular calibrado (`0.78` padrão).
- `energy_scale`: Escala de energia (`1.0` padrão = desligado, faixa `0.30`–`1.00`). Abaixo de 1, ombros, cotovelos, quadris e joelhos balançam essa fração em torno da média dos últimos 0,8 s (`LimbEnergyScaler`), baixando a energia que o jogo lê; abaixo do fator 0,4 o jogo tira o Perfect.
- `energy_z_scale`: Escala seletiva de energia no eixo Z (`1.0` padrão = desligado, faixa `0.30`–`1.00`). Atenua apenas o balanço em profundidade Z dos membros mantendo a amplitude XY intacta e preservando comprimentos de osso.
- `energy_deadzone_deg`: Deadzone angular suave quadro-a-quadro por osso em graus (`0.0` padrão = desligado, faixa `0.0`–`12.0`). Suprime micro-tremores angulares em repouso sem reduzir movimentos amplos reais.
- `root_sway_filter_enabled`: Firma o balanço lento do corpo inteiro (`true` padrão; `RootSwayFilter`), com uma etapa mais lenta só na distância até a câmera. A pose não muda; passos e pulos passam. `false` desliga as duas etapas.
- `confidence_hold_enabled`: Segura a confiança publicada de cada articulação durante quedas curtas (`true` padrão; `JointConfidenceHold`, 0,25 s + descida de 0,12 s). Só muda a confiança enviada ao jogo, nunca as posições. `false` publica o valor direto da IA.
- `kinect_proportions_enabled`: Publica o corpo com as proporções de um Kinect v2 (`true` padrão; `to_kinect_v2_proportions`): quadril a 65 % da largura, `SpineMid` e `Head` um pouco mais altos. `false` publica as proporções da IA (o pescoço continua na altura do Kinect).
- `target_height_m`: Escala métrica alvo interna (1.75m) mantida constante pelo `SkeletonCalibrator`.
- `webcam_index`: última webcam escolhida pelo usuário (`-1` = nenhuma, `0`–`64`). `camera_index` é compartilhado com o modo PlayStation Camera; `--camera` na linha de comando tem precedência sobre `webcam_index` na execução atual.
- WebSocket do Phone WebApp (`:8445/ws`): token inválido ou expirado conclui o *upgrade* e fecha com o código `4403`, sem ocupar slot; requisições HTTP recebem `403`, e `429` após 10 falhas por minuto do mesmo IP (um token válido nunca é limitado).
- `UnifiedSkeletonEstimator` sempre ativo: o ramo legado (`AdaptiveSmoother.apply` + `ArmTwoBoneIKSolver`) e o `LimbAngleTremorFilter` foram removidos do aplicativo em tempo de execução.
- **Chaves aposentadas (descartadas automaticamente em `ConfigManager._sanitize_loaded_config` ao carregar `config.json` antigos):** `unified_estimator_enabled`, `limb_angle_filter_enabled`, `phone_cam_processing_mode`, `auto_calibrate`, `launch_pscam_tray`, `camera_x_smoothing` (além das antigas `stage_zone_roi_enabled`, `stage_focus_enabled`, `dynamic_body_roi_enabled`, `face_follow_zoom`, `face_follow_adaptive_zoom`, `anti_motion_blur_enabled` e `shutter_exposure_ev`).
- `small_space_assist_enabled` (padrão `false`): liga o Small Space Assist (dança a 1,1–1,6 m da câmera). `small_space_lateral_boost` (padrão `1.40`, de `1.0` a `1.8`): ganho lateral máximo do modo, atingido a 12% da largura da imagem além da zona morta; ignorado se `coach_assist_enabled` estiver ligado. Ambas valem a partir da próxima sessão de rastreamento.
- `max_players` continua aceito no arquivo (1–4), mas a sessão não o usa: o número de jogadores vem da câmera (`sensor.config_manager.players_for_camera_mode(camera_mode, cfg)`: PS4 Camera = até 4, webcam = `webcam_players`, Phone Camera = 1).
- `webcam_players` (1–2, padrão 1): dançarinos rastreados pela webcam, escolhido no seletor **Webcam Players** (1P / 2P) da aba Tracking, que só aparece com a webcam selecionada.
- `tracking_fps_cap` (padrão `30`, de `0` a `120`): ritmo máximo do rastreamento, em quadros/s. A câmera continua no ritmo dela (PS4 Camera a 60). `0` rastreia todo quadro da câmera.
- `game_admission_enabled` (padrão `true`): 2P–4P, só quem dança vai para o jogo (ver `docs/FEATURES.md`).
- `close_dancer_padding` (padrão `false`, em teste): relay 1P, mostra ao MediaPipe uma imagem reduzida dentro de uma borda quando o dançarino passa de 1,15 da altura da imagem.
- Slots do JDB2 em 2P–4P: cada jogador fica num slot fixo do jogo enquanto joga (o primeiro de um jogo vazio no slot 0); a máscara JMI2 usa o mesmo índice (`slot + 1`).
- `idle_mode_enabled` (padrão `true`), `idle_after_s` (6,0) e `idle_detect_hz` (4,0): modo idle da sala vazia (ver `docs/FEATURES.md`).
- Chaves adicionais suportadas (sincronizadas automaticamente com `DEFAULT_CONFIG` em `sensor/config_manager.py` e validadas em `tests/test_priority3_contracts.py`): `dark_mode`, `gpu_acceleration_enabled`, `macos_gpu_delegate` (padrão `true`; só no macOS: MediaPipe no delegate GPU/Metal mesmo com `gpu_acceleration_enabled` desligado), `webapp_controller_enabled`, `auto_check_updates` (padrão `true`: consulta anônima ao GitHub Releases API na inicialização; defina `false` para desativar), `background_mode_enabled` (Background Mode na bandeja; substitui `insta_open_enabled`, migrado uma vez no load), `webcam_hold_in_background` (padrão `true`: no Background Mode, a webcam selecionada fica aberta em espera para o Legacy Lab não a pegar antes da sessão), `phone_cam_port`, `phone_ctrl_port`, `phone_ctrl_sensitivity`, `phone_ctrl_sync_feedback`, `relay_1p_enabled`, `low_fps_tracking_assist` (1P: limites do MediaPipe para poucas poses/s, padrão ligado), `warm_reacquire_enabled` (1P: volta perto da última posição após uma perda, padrão ligado), `background_model_warmup` (cria os modelos extras do MediaPipe em segundo plano, padrão ligado; fora do `DEFAULT_CONFIG`, só para desligar em caso de problema), `room_memory_enabled`, `room_calibration_cache`, `exclusion_zones`, `stereo_mode`, `ds4_permissive_mode`, `ds4_sync_lightbar`.

---

### WebApp novo (`webapp/static/phone_webapp.html` ↔ `webapp/server.py`)
- `welcome` (PC → celular) leva `skalitz` (bool, liga a Skalitz JS) e `rec` (bool, manda o bruto para gravação).
- `cam_pose` (celular → PC): `seq`, `ts`, `procMs`, `w` (99), `v` (33), `n` (66), `sk` (`1` = `w` já refinado pela Skalitz JS: o PC não filtra de novo) e, com `rec`, `wr` (99, `w` bruto).
- `webapp_skalitz_js` (padrão `true`): liga a Skalitz JS (Lite) no celular.
- `webapp_pose_record` (padrão `false`): grava os pontos de cada `cam_pose` (sem imagem) em `logs/webapp_pose_<data>.jsonl`.

## 6. Resumo de Argumentos CLI (`main.py`)

```powershell
python main.py [-h] [--version] [--portable] [--start] [--mode {pscam,webcam,phone_cam,ds4,phone_ctrl}] [--camera CAMERA]
```

| Argumento | Opções | Padrão | Descrição |
|---|---|---|---|
| `--version` | Flag booleana | `False` | Imprime a versão atual do aplicativo e encerra. |
| `--portable` | Flag booleana | `False` | Armazena `config.json` e `logs/` ao lado do executável em vez de `%APPDATA%`. |
| `--start` | Flag booleana | `False` | Inicia a sessão de rastreamento diretamente sem abrir a interface gráfica. |
| `--mode` | `pscam`, `webcam`, `phone_cam`, `ds4`, `phone_ctrl` | Configurado em `config.json` | Força o modo de sensor/controle (aplicado em `--start` e na GUI). |
| `--camera` | Inteiro (`0`, `1`, ...) | Configurado em `config.json` | Força o índice da câmera de captura no OpenCV (aplicado em `--start` e na GUI). |

**Variáveis de ambiente de plataforma e testes (`sensor/platform_support.py`, `sensor/ipc_names.py`, `skalitz/kinematics/play_space_calibrator.py`, `test_suite.py`, `tests/`):** `LEGACYPSCAM_DATA_DIR` troca a pasta de dados (prioridade sobre `%APPDATA%`; não vale com `--portable`); `LEGACYPSCAM_IPC_DIR` troca a pasta dos canais em arquivo fora do Windows; `LEGACYPSCAM_IPC_NAMESPACE` (lida por `sensor/ipc_names.py`, definida por `test_suite.py` e `tests/__init__.py`) adiciona sufixo de isolamento aos canais IPC nos testes e, via `ipc_name`, aos nomes de `sensor/single_instance.py`; `LEGACYPSCAM_DEV_PLAY_SPACE=1` liga a Play Space Calibration guiada, ainda em desenvolvimento (`skalitz/kinematics/play_space_calibrator.py`); `LEGACYPSCAM_HW_TESTS=1` habilita explicitamente a captura física ao vivo da PS4 Camera em `test_suite.py` (opt-in; desligada por padrão); `LEGACYPSCAM_SLOW_TESTS=1` roda os testes de tempo de heartbeat de `tests/test_lan_wss.py` (cerca de 1 min); `LEGACYPSCAM_REGEN_GOLDEN=1` regenera `tests/fixtures/player_slot_golden.json` e `LEGACYPSCAM_GOLDEN_STRICT=1` compara esse golden bit a bit (só vale na máquina que o gravou); `LEGACYPSCAM_PRINT_GOLDEN=1` imprime os novos digests dos traces de `tests/test_refactor_characterization.py`. Regenere goldens só para uma mudança de comportamento intencional.

### Argumentos CLI da Suíte de Testes (`test_suite.py`)

```powershell
python test_suite.py [--list] [--only SUITE1,SUITE2] [--module NAME | -m NAME]
```

| Argumento | Descrição |
|---|---|
| `--list` | Lista os nomes das 20 entradas (`19` suítes integradas + `ModularUnitTests`) na ordem canônica e encerra. |
| `--only SUITES` | Executa apenas as suítes informadas (separadas por vírgula, repetível, case-insensitive). Nomes desconhecidos encerram com código `2`. |
| `--module NAME` / `-m NAME` | Restringe `ModularUnitTests` ao módulo, classe ou método sob `tests/` (aceita `test_x`, `tests/test_x.py` ou `tests.test_x.Classe.metodo`; repetível). Inclui `ModularUnitTests` automaticamente mesmo se `--only` não o citar. |

**Instância única (`sensor/single_instance.py`):** duas cópias do Legacy PSCam Sensor são proibidas, na GUI e em `--start`. Depois de ler os argumentos (então `--version`/`--help` sempre funcionam) e antes de iniciar o logger, `main.py` pega o mutex nomeado `Local\LegacyPSCamSensor.SingleInstance` (tenta por até 3 s, para cobrir o relançamento do auto-updater). Se outra cópia o detém, a nova mostra um aviso, sinaliza o evento `Local\LegacyPSCamSensor.Activate` (a cópia aberta mostra a janela, mesmo escondida na bandeja) e sai com código `1`. Sob `LEGACYPSCAM_IPC_NAMESPACE` os dois nomes recebem o sufixo de teste.

---

## 7. Pacote de Interface Gráfica (`ui`)

O pacote `ui` expõe uma interface modular baseada exclusivamente em **PySide6 (Qt 6)**:

- `ui.launch_app(cli_overrides=None) -> int`: Inicializador principal da interface gráfica Qt 6 (`PySide6`).
- `ui.LegacySensorQtGUI`: Janela principal baseada em PySide6 / Qt 6, com detecção de hotplug por sinais Qt e balão contextual de estado de hardware.
- `ui.LegacySensorGUI`: Alias padrão para `LegacySensorQtGUI`.
- `ui.pages`: Exporta `UIPagesMixin` com os construtores declarativos das abas (`_build_video_view`, `_build_calib_view`, `_build_ds4_view`, `_build_phone_ctrl_view`), `SettingsPage` (tela unificada de configurações no `root_stack` índice 1) e `ExperimentalPage` (aba Experimental embutida em `SettingsPage`).
- `ui.widgets`: Exporta `pil_to_qpixmap`, `SlidingStackedWidget`, `DeviceNavCard`, `CalibPresetCard` e `SettingBlock`.
- `ui.HAS_QT -> bool`: Booleano que indica se o PySide6 está instalado e operacional.

---

## 8. Driver Bluetooth/USB HID do DualShock 4 e Compatíveis (`sensor.ds4_controller`)

Módulo nativo Windows HID (zero dependências) para leitura de alta taxa (500+ Hz) do controle DualShock 4 e gamepads compatíveis (Nível A) via Bluetooth ou cabo USB.

### Constantes e Estruturas de Descoberta
- `KNOWN_DS4_TARGETS: Dict[str, Tuple[str, ...]]`: Mapeamento de VIDs e PIDs conhecidos:
  - Sony (`054c`): `05c4` (V1), `09cc` (V2), `0ba0` (Dongle USB sem fio).
  - Hori (`0f0d`): `005e`, `0066`, `00ee`, `011c`.
  - Nacon (`146b`): `06cd`, `06e5`, `0d01`, `0d02`.
  - Razer (`1532`): `1000`, `1004`, `1007`, `1008`, `1009`, `100a` (Raiju Ultimate/Tournament).
  - Astro (`9886`): `0025` (C40 TR).
  - Scuf (`2e95`): `7725`, `9925` (Vantage / Impact).
  - Qanba (`2c22`): `2000`, `2300`, `2500`.
  - Mad Catz (`0738`): `5252`, `8250`, `8384`.
  - ShanWan (`2563`): `0575`, `0555`, `0523` (clones sem fio).
  - DragonRise (`0079`): `181b`, `181c`, `181d` (clones sem fio).
- `BLACKLISTED_DEVICE_VENDORS = ("045e",)`: Dispositivos explicitamente bloqueados (controles Microsoft Xbox sem giroscópio/acelerômetro).

### Funções e Classes Principais
- `find_ds4_devices(permissive: bool = True) -> List[str]`: Enumera as interfaces HID PnP do Windows sob a GUID `{4d1e55b2-f16f-11cf-88cb-001111000030}`. No modo estrito filtra por Sony (`0x054C`), e no modo permissivo aceita os alvos conhecidos e qualquer controle HID compatível (exceto Xbox).
- `is_compatible_ds4_path(path: str, permissive: bool = True) -> bool`: Valida se o caminho HID pertence a um dispositivo compatível.
- `detect_controller_name(path: str) -> str`: Identifica e retorna o nome amigável do modelo (ex.: `"Razer Raiju (PS4)"`, `"ShanWan DS4 Clone"` ou `"Generic / Clone DS4"`).
- `get_ds4_controller() -> DS4Controller`: Retorna a instância singleton do controlador.
- `DS4Controller.connect(device_path=None, permissive=None) -> bool`: Abre o handle Win32, realiza o handshake do Relatório Estendido 0x11 (se aplicável), detecta o nome do periférico, aciona vibração háptica de boas-vindas e inicia a thread de amostragem.
- `DS4Controller.disconnect() -> None`: Desativa a barra de luz e fecha o handle Win32 de forma segura.
- `DS4Controller.trigger_rumble(small, large, duration_sec) -> None`: Dispara um pulso háptico assíncrono.
- `DS4Controller.set_lightbar(r, g, b) -> None`: Altera a cor RGB da barra de luz LED.
- `DS4Controller.set_psmove_streaming(enabled: bool) -> None`: Ativa ou desativa a alimentação contínua da memória compartilhada `Local\LegacyPSMoveState` e o loop de retorno (30 Hz) da esfera RGB e rumble do jogo para o DualShock 4.
- `DS4Controller.set_sync_lightbar(enabled: bool) -> None`: Controla se a Light Bar e os motores de vibração do DualShock 4 espelham os relatórios `0x06`/`0x02` do PlayStation Move enviados pelo Just Dance.
- `DS4State`: Dataclass contendo:
  - `connected: bool`
  - `is_usb: bool`
  - `battery_pct: int`
  - `is_charging: bool`
  - `accel_g: Tuple[float, float, float]`
  - `gyro: Tuple[float, float, float]`
  - `buttons: Dict[str, bool]`
  - `trigger_r2: int`: Valor analógico do gatilho `R2` (`0..255`), mapeado 1:1 para o gatilho `T` do PS Move.
  - `sample_rate_hz: float`
  - `imu_frozen: bool`: Flag booleana que acusa quando a magnitude do acelerômetro é $< 0.05G$ por 50 leituras seguidas (sensor ausente ou sem envio pelo Bluetooth).
  - `controller_name: str`: Nome legível do controle conectado.
  - `psmove_streaming: bool`: Indica se o controle está transmitindo ativamente para o emulador PlayStation Move ZCM2.

### Estrutura do Pacote Bluetooth Output Report 0x11 (78 Bytes)
- **Byte 0:** `0x11` (Report ID)
- **Byte 1:** `0xC0` (Streaming & flags)
- **Byte 3:** `0x07` (Habilita motores de rumble e LED lightbar)
- **Byte 6:** Motor pequeno de alta frequência (0..255)
- **Byte 7:** Motor grande de baixa frequência (0..255)
- **Bytes 8–10:** RGB da barra de luz LED
- **Bytes 74–77:** Checksum CRC-32 (IEEE 802.3) little-endian calculado sobre `bytes([0xA2]) + out_rep[0:74]`.

---

## 9. Emulação Nativa de PlayStation Move ZCM2 (`sensor.psmove_shared_memory` & `tools/LegacyMove*.dll`)

O módulo `sensor.psmove_shared_memory` e as bibliotecas proxy in-process `tools/LegacyMove.dll` (32-bit) e `tools/LegacyMove_x64.dll` (64-bit) emulam um **PlayStation Move Motion Controller ZCM2** (`VID 0x054C / PID 0x0C5E`) diretamente na memória do Just Dance PC (`Legacy.exe`, `Legacy Lab.exe` e `LegacyLab_Offline.exe`).

### 9.1 Contrato Binário da Memória Compartilhada (`Local\LegacyPSMoveState` — 128 Bytes)
- **Identificador (Tag):** `Local\LegacyPSMoveState`
- **Tamanho Total:** Exatamente **128 bytes** (Little-Endian), divididos em dois blocos independentes de 64 bytes:

#### Bloco Sensor → Jogo (`0x00 - 0x3F`, 64 bytes — Seqlock `<IIIIQIBBHhhhhhhHH16s`)
| Offset | Campo | Tipo | Descrição |
|---|---|---|---|
| `0x00 - 0x03` | `magic` | `uint32` | `0x314D5350` (`'PSM1'`). |
| `0x04 - 0x07` | `version` | `uint32` | `1`. |
| `0x08 - 0x0B` | `seq` | `uint32` | Contador seqlock (ímpar durante gravação, par ao concluir). |
| `0x0C - 0x0F` | `active` | `uint32` | `1` com o PS Move virtual presente e transmitindo; `0` o torna invisível ao jogo. |
| `0x10 - 0x17` | `timestamp_ms` | `uint64` | Timestamp em milissegundos. |
| `0x18 - 0x1B` | `buttons_mask` | `uint32` | Bytes 1–4 dos botões ZCM2 (`Move`, `T`, `Cross`, `Circle`, `Square`, `Triangle`, `Start`, `Select`, `PS`). |
| `0x1C` | `trigger_analog` | `uint8` | Gatilho `T` analógico (`0..255`). |
| `0x1D` | `battery_code` | `uint8` | Bateria PS Move (`0..5`, `0xEE` carregando, `0xEF` cheia). |
| `0x1E - 0x1F` | `flags` | `uint16` | Bit `0x0001`: esconder o DS4 físico do jogo (DirectInput/HID). |
| `0x20 - 0x25` | `accel_x/y/z` | `3 × int16` | Contagens ZCM2 já no referencial do PS Move (`4400` = 1 G). |
| `0x26 - 0x2B` | `gyro_x/y/z` | `3 × int16` | Contagens ZCM2 (`1015` = 1 rad/s). |
| `0x2C - 0x2D` | `hide_vid` | `uint16` | VID do DS4 físico a esconder quando `flags & 0x0001`. |
| `0x2E - 0x2F` | `hide_pid` | `uint16` | PID do DS4 físico a esconder. |
| `0x30 - 0x3F` | `reserved1` | `16 × uint8` | Reservado (`0`). |

#### Bloco Jogo → Sensor (`0x40 - 0x7F`, 64 bytes — Feedback `<IIBBBBIII40s`, escrito só pela `LegacyMove*.dll`)
| Offset | Campo | Tipo | Descrição |
|---|---|---|---|
| `0x40 - 0x43` | `fb_seq` | `uint32` | Incrementado a cada relatório de saída, conexão ou desconexão do jogo. |
| `0x44 - 0x47` | `game_connected` | `uint32` | `1` enquanto o jogo mantém o handle de streaming aberto. |
| `0x48 - 0x4A` | `led_r/g/b` | `3 × uint8` | Cor RGB da esfera pedida pelo jogo. |
| `0x4B` | `rumble` | `uint8` | Intensidade de vibração pedida pelo jogo (`0..255`, ex.: Gold Moves). |
| `0x4C - 0x4F` | `game_pid` | `uint32` | PID do processo do jogo. |
| `0x50 - 0x53` | `input_reports` | `uint32` | Total de relatórios `0x01` entregues ao jogo. |
| `0x54 - 0x57` | `output_reports` | `uint32` | Total de relatórios `0x06`/`0x02` recebidos do jogo. |
| `0x58 - 0x7F` | `reserved2` | `40 × uint8` | Reservado. |

### 9.2 Rotação 3D da Pegada Vertical ("Joinha") & Relatório HID ZCM2 (49 Bytes)
- **Transformação Própria ($\det = +1$):** `ds4_to_psmove_imu(accel_g, gyro_dps)` aplica `(move_x, move_y, move_z) = (+ds4_x, -ds4_z, +ds4_y)`, alinhando a barra de luz do DualShock 4 apontando para cima (`-Z_ds4`) com a esfera do PS Move (`+Y_move` = `+4400` counts/G em repouso) e o touchpad (`+Y_ds4`) com a face dos botões frontais (`+Z_move`).
- **Escalas Lineares Nativas ZCM2:** Com `FeatureReportByteLength = 0` em `HidP_GetCaps`, os três binários do Just Dance aplicam exatamente **`4400.0 counts/G`** (acelerômetro) e **`1015.0 counts/(rad/s)`** (giroscópio) no relatório HID `0x01` de 49 bytes (`buf[1..4]` botões + `buf[4]&0x0F` seq, `buf[5]` gatilho `T`, `buf[11]`/`buf[43]` timestamp 16-bit, `buf[12]` bateria, `buf[13..18]` accel int16 LE, `buf[25..30]` gyro int16 LE).
- **Ocultação do DualShock 4 Físico & Navegação D-Pad (`PSMOVE_FLAG_HIDE_DS4`):** Quando o modo DualShock 4 transmite para o Slot 0 com `flags = 0x0001` (`hide_vid`, `hide_pid` nos bytes reservados do cabeçalho `'PSM1'` de 128B), a `LegacyMove*.dll` intercepta `DINPUT8.dll!DirectInput8Create` (`IDirectInput8::EnumDevices`) e `CreateFileW` para ocultar o DS4 físico do jogo — fazendo o `Legacy Lab` enxergar exclusivamente o PS Move virtual (com navegação nativa no D-Pad via `DS4DpadFlickController` + `compute_psmove_flick_counts` e todos os botões frontais sem disparo duplo).
- **API Python (`sensor.psmove_shared_memory`):** `PSMOVE_MAX_SLOTS = 4`, `get_psmove_slot_name(slot_idx)` (`Local\LegacyPSMoveState`, `_1`, `_2`, `_3`), `get_psmove_slot_bridge(slot_idx)`, `close_all_psmove_bridges()`, `get_psmove_bridge()`, `close_psmove_bridge()`, `PSMoveSharedMemory.write_state(...)`, `write_inactive()`, `read_feedback()`, `ds4_to_psmove_imu(...)`, `buttons_dict_to_psmove_mask(...)`, `encode_zcm2_input_report(...)`, `encode_psmove_battery(...)`.
- **Multi-Player 1P–4P, Navegação Nativa & Auto Dance Lock (`sensor.phone_controller`):** `PhoneControllerServer` gerencia 4 `PhoneControllerSlot` independentes (alocação automática no próximo slot vazio, reserva exclusiva por `cid` persistente em desconexões temporárias e remoção explícita via `remove_slot()`), com `LegacyMove.dll` / `LegacyMove_x64.dll` enumerando dinamicamente até 4 dispositivos HID ZCM2 virtuais (`legacypscam_vpmove_0..3`). Traduz gestos do touchpad (`nav` `up`/`down`/`left`/`right` + edge-hold auto-repeat) em pulsos sintéticos 3D consistentes `Hold T + Flick` (`compute_synthetic_flick_frame`, ~78 ms) e ações (`select`, `back`, `filters`, `friends`, `start`) diretamente em bits nativos ZCM2 (`CROSS|MOVE`, `CIRCLE`, `TRIANGLE`, `SQUARE`, `START`), sem injeção de teclado Win32. O detector `_SongBeatDetector` monitora por slot a pulsação BPM do feedback RGB (`fb["led_rgb"]`) e envia `{"cmd": "song_state", "in_song": true/false}` para travar automaticamente a tela durante a música (mantendo apenas `Start / Pause`) e destravar ao pausar/encerrar.

---

## 10. Motor de Visão Estéreo (`skalitz.vision.stereo_matcher`)

O pacote `skalitz.vision.stereo_matcher` implementa o pipeline óptico de visão estéreo para a PlayStation 4 Camera (sensores dual OV9713 e ponte OV580):

### 10.1 Constantes Ópticas
- `PS4_STEREO_BASELINE_M = 0.0804`: Baseline efetivo calibrado (80,4 mm; calibrado em 20/12/2026 em CUH-ZEY2 1280×800 contra alvo 200×275 mm em 3 distâncias: 1,10 m / 1,59 m / 2,29 m, erro < 2%, `d0 ≈ 0`).
- `NOMINAL_FOCAL_AT_1280 = 815.0`: Distância focal calibrada em pixels a 1280×800 (`HFOV ~76,3°`, `f·B = 65,53 px·m`).
- `geometric_stereo_eye(eye_label, orientation=0)`: Mapeia o rótulo da lente da PS4 Camera (`"right"` → `"left"` geométrico, invertido a 180°, `None` em 90°/270°).
- `STEREO_MODES`: `("disabled", "sparse_metric", "full_depth")`.

### 10.2 Classes Principais
- `StereoCalibrator(baseline_m=0.0804)`:
  - `update_resolution(w, h)`: Computa matrizes intrínsecas $K_1, K_2$, rotação $R$, translação $T = [-B, 0, 0]^T$ e look-up tables `cv2.initUndistortRectifyMap`.
  - `rectify(left, right, force_remap=False) -> (rect_left, rect_right)`: Em geometria rígida de fábrica sem distorção (`is_identity=True`), retorna os frames diretamente em $<0.001\text{ ms}$ (zero-copy), eliminando remapeamento bilinear redundante. Quando calibração customizada estiver presente ou `force_remap=True`, executa `cv2.remap` em $<0.8\text{ ms}$.
- `StereoDepthEngine(baseline_m=0.0804)`:
  - `triangulate_sparse_joints(rect_left, rect_right, joints_2d, search_radius_px=48, patch_half_size=6, vertical_tol_px=4) -> Dict[joint_id, (X, Y, Z, conf)]`:
    Executa busca em banda epipolar 2D no canal verde (`cv2.matchTemplate` com interpolação parabólica 2D) seguida de refinamento sub-pixel por Fluxo Óptico Piramidal Lucas-Kanade (`cv2.calcOpticalFlowPyrLK` em ROIs locais) em $<0.8\text{ ms}$, computando profundidade métrica $Z = \frac{f \cdot B}{d}$ e auto-calibrando dinamicamente o desalinhamento vertical entre as lentes (`vertical_offset_px`).
  - `compute_dense_depth_mask(rect_left, rect_right, target_w=320, target_h=240, min_z_m=0.8, max_z_m=2.8, align_to_right=True) -> np.ndarray`:
    Calcula mapa de disparidade a 320x200 via `cv2.StereoSGBM_3WAY` (~2.5ms), gerando máscara binária uint8 (255 = zona do jogador, 0 = fundo/fora).
  - `compute_confirmed_background_mask(rect_left, rect_right, target_w=320, target_h=240, min_z_m=0.8, max_z_m=2.8, align_to_right=True) -> np.ndarray`:
    Identifica regiões positivamente confirmadas fora do envelope de profundidade do dançarino ($Z > \text{max\_z\_m}$ ou $Z < \text{min\_z\_m}$), alinhadas à lente direita.

---

## 11. Emulador de Kinect e PlayStation Move em Memória (`sensor.kinect_emulator`)

O módulo `sensor.kinect_emulator` emula os sensores **Kinect v2 / Durango** (`tools/Legacy20.dll` x86 / `tools/Legacy20_x64.dll` x64) e **PlayStation Move ZCM2** (`tools/LegacyMove.dll` / `tools/LegacyMove_x64.dll`) diretamente na memória RAM do Just Dance Legacy 2018 (32-bit) e Legacy Lab / Legacy Lab Offline (64-bit), sem exigir a substituição ou alteração de qualquer arquivo no disco do jogo:

- `TARGET_PROCESS_NAMES` e `TARGET_PROCESS_ALIASES`: Monitora executáveis 32-bit (`legacy.exe`, `justdance.exe`, `justdance2017.exe`, `legacyoffline.exe`) e 64-bit (`legacy lab.exe`, `legacylab.exe`, `legacylab_offline.exe`, `legacy lab offline.exe`, `legacylaboffline.exe`), ignorando launchers (`legacylab-launcher.exe`).
- `KinectEmulatorDaemon(cfg=None)`:
  - `start() -> None` / `stop() -> None`: Inicia e encerra a thread daemon de monitoramento de processos (`KinectEmulatorDaemon`).
  - `get_status() -> Dict[str, Any]`: Retorna o estado atual (`enabled`, `running`, `connected`, `game_name`, `pid`, `mode` `"iat_hook_32"` / `"iat_hook_64"` / `"psmove_hook_32"` / `"psmove_hook_64"`, `kinect_hooked`, `psmove_hooked`).
  - `register_status_callback(cb: Callable[[bool, str, int], None]) -> None`: Registra callback acionado ao conectar ou desconectar do processo do jogo.
  - `_hook_psmove_only(pid, exe_name, is_64bit) -> bool`: Quando `camera_mode in ("ds4", "phone_ctrl")`, injeta exclusivamente `LegacyMove.dll` (32-bit) ou `LegacyMove_x64.dll` (64-bit) sem carregar `Legacy20*.dll` nem expor um Kinect fantasma ao jogo.
  - `_hook_running_game(pid, exe_name)` / `_hook_running_game_64(pid, exe_name)`: Nos modos de câmera, injeta exclusivamente `Legacy20.dll` (x86) ou `Legacy20_x64.dll` (x64) e aplica o patch na IAT padrão e Delay-Import IAT de `Kinect20.dll` (`GetDefaultKinectSensor`).
  - `_scan_for_game_process() -> Optional[Dict[str, Any]]`: Varre processos ativos em $<0.5\text{ ms}$ via snapshot de kernel `CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)`.
  - `_log_diag_once(pid, reason_key, message)`: Registra diagnósticos de injeção sem spam (incluindo detecção de `ERROR_ACCESS_DENIED (5)` quando o jogo roda como Administrador).

---

## 12. Subsistema de Logging & Telemetria de Dança (`sensor.session_logger`)

O módulo `sensor.session_logger` gerencia o ciclo de vida dos arquivos de diagnóstico e a gravação assíncrona da telemetria de dança:

### 12.1 Arquivos e Política de Retenção
- `logs/session.log`: Log textual formatado (`YYYY-MM-DD HH:MM:SS.mmm [LEVEL] [CATEGORY] message`) da sessão atual (único log solto na pasta).
- `logs/session_telemetry.csv`: Streaming tabular de alta frequência das variáveis de movimento da sessão atual.
- `logs/session_telemetry_phone.csv`: Telemetria IMU sincronizada do Phone Controller da sessão atual (quando ativo).
- `logs/previous_sessions.zip`: Arquivo compactado único (`ZIP_DEFLATED`, gravado atomicamente via `.tmp` → `os.replace`) contendo até as **5 sessões anteriores** em subpastas datadas (`YYYY-MM-DD_HH-MM-SS/session.log`, `session_telemetry.csv`, `session_telemetry_phone.csv`). Backups legados soltos (`*_previous.*`) são migrados automaticamente para o zip na inicialização.

### 12.2 Especificação do Esquema CSV (`session_telemetry.csv`)
O arquivo CSV de telemetria possui cabeçalho de 35 colunas (`TELEMETRY_CSV_HEADER`), compatível com o parser header-aware de `sensor/telemetry_benchmark.py`:

| Coluna | Tipo | Descrição |
|---|---|---|
| `timestamp_ms` | `uint64` | Timestamp Unix em milissegundos da amostra. |
| `rel_time_s` | `float32` | Tempo decorrido em segundos a partir do `START TRACKING`. |
| `source` | `string` | Origem do rastreamento (`"camera"` ou `"ds4"`). |
| `song_name` | `string` | Nome da música ativa detectada pelo jogo ou `"DanceSession"`. |
| `coach_id` | `int32` | Índice base zero do dançarino ativo selecionado (`0` a `3`). |
| `is_tracked` | `uint32` | `1` se o corpo ou controle estiver rastreado; `0` se perdido. |
| `ax, ay, az` | `float32` | Aceleração 3D calibrada em forças G. |
| `mag_g` | `float32` | Magnitude vetorial tridimensional: $\sqrt{a_x^2 + a_y^2 + a_z^2}$. |
| `speed_mps` | `float32` | Velocidade escalar da mão de pontuação em metros por segundo. |
| `hand_x, hand_y, hand_z` | `float32` | Coordenadas espaciais métricas da mão no espaço do sensor. |
| `shoulder_r_x/y/z` | `float32` | Coordenadas 3D do ombro direito. |
| `elbow_r_x/y/z` | `float32` | Coordenadas 3D do cotovelo direito. |
| `wrist_r_x/y/z` | `float32` | Coordenadas 3D do pulso direito. |
| `joints_tracked_count` | `int32` | Quantidade de articulações com confiança $> 0.3$ (de 0 a 20). |
| `cam_fps` | `float32` | Taxa real de quadros da câmera ou taxa de polling Hz do DualShock 4. |
| `infer_fps` | `float32` | Taxa de inferência do MediaPipe Pose Landmarker. |
| `game_feedback` | `string` | Classificação do movimento enviada pelo jogo (*PERFECT*, *SUPER*, *GOOD*, etc.). |
| `controller_btn` | `string` | Último evento de botão físico acionado (`"L1:press"`, `"R1:press"`, etc.). |
| `rumble_game` / `rumble_ctrl` | `int32` | Intensidade de vibração pedida pelo jogo e aplicada ao controle (`0` a `255`). |
| `gpu_backend` | `string` | Backend de aceleração auxiliar ativo (`cpu`, `opencl_aux`, ...). |
| `gpu_preproc_ms` / `infer_ms` | `float32` | Tempo do pré-processamento e tempo de CPU do loop de inferência, em ms. |
| `coasting` | `uint32` | `1` quando o esqueleto está sendo carregado por inércia durante uma falha de detecção; `0` caso contrário. |
| `missing_joints` | `string` | Nomes, separados por `\|`, das articulações com confiança publicada (já segurada por `confidence_hold_enabled`) $\le 0.3$ no quadro rastreado (ex.: `HandLeft\|FootRight`); vazio quando todas aparecem ou quando não há rastreamento. |

### 12.3 API Pública (`SessionLogger`)
- `initialize(wipe_old_logs=True, backup_previous=True) -> None`: Prepara diretórios, arquiva logs anteriores em `previous_sessions.zip` (mantendo as últimas 5 sessões) e inicia o consumidor assíncrono.
- `list_archived_sessions() -> List[str]`: Lista as subpastas datadas das sessões preservadas em `previous_sessions.zip`.
- `log_system_environment() -> None`: Registra versão do Windows, CPU, RAM (Win32 API) e runtime Python.
- `map_active_controller(controller_type: str, name: str, details: str = "") -> None`: Atualiza e registra o controle mapeado para a dança.
- `start_telemetry_tracking(source, song_name, coach_id, config_summary) -> None`: Abre e inicia o streaming do arquivo CSV no `START TRACKING`.
- `record_telemetry_sample(...) -> None`: Enfileira amostras de forma não-bloqueante na thread em segundo plano.
- `stop_telemetry_tracking(summary_metrics: Optional[Dict[str, Any]] = None) -> None`: Esvazia a fila pendente e grava resumo da sessão no `session.log`.
- `install_exception_hooks() -> None`: Registra hooks de crash em `sys.excepthook` e `threading.excepthook`.

---

## 13. Subsistema Modular Person Lock-In (`skalitz.vision.person_lock`)

O módulo `skalitz.vision.person_lock` fornece persistência cinemática e travamento de identidade do dançarino a 60 FPS, com chaves modulares individuais para ativação/desativação em tempo real:

### 13.1 Classes Principais
- `InertialCoastingFilter(cfg=None)`:
  - `is_enabled -> bool`: Verifica `person_lock_enabled` e `inertial_coasting_enabled`.
  - `set_enabled(enabled: bool) -> None`: Ativa ou desativa a predição inercial em tempo real.
  - `record_valid_frame(joints_3d, joints_2d, body_mask, norm_landmarks=None, dt=None) -> (joints_3d, joints_2d, body_mask)`: Atualiza velocidades 3D/2D amortecidas e aplica *re-entry LERP blend* por 3 frames após micro-quedas.
  - `coast(dt=None, frame_w=640, frame_h=480, max_ms_override=None, damping_override=None) -> (is_coasting, coasted_3d, coasted_2d, coasted_mask)`: Extrapola o esqueleto 3D/2D e translada a máscara `320x240` durante perdas de detecção de até `inertial_coasting_max_ms` (`250 ms`; `380 ms` com quadros de 35 ms ou mais). Sem `max_ms_override`, se a `Spine` da última detecção real estava a mais de 12% das laterais da imagem, o limite sobe para `inertial_coasting_inframe_max_ms` (`650 ms`). Os chamadores 2P/3P/4P passam o próprio limite e não são afetados.
- `DancerIdentityLock(cfg=None)`:
  - `is_enabled -> bool` / `is_roi_focus_enabled -> bool`: Verifica `person_lock_enabled`, `dancer_lock_enabled` e `dancer_lock_roi_focus`.
  - `validate_candidate(frame_bgr, norm_landmarks, dt=None) -> bool`: Extrai o histograma HSV 12x8 do tronco e valida a continuidade espacial/escala em $<0.05\text{ ms}$, rejeitando falsos positivos de fundo ou transeuntes.
  - `apply_roi_focus(infer_rgb) -> np.ndarray`: Atenua bordas periféricas distantes da envergadura ativa do dançarino no buffer privado de inferência.
- `PersonLockController(cfg=None)`:
  - Fachada unificada que coordena `InertialCoastingFilter` e `DancerIdentityLock` dentro do `PoseTracker`.
