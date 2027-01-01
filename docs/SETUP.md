# 🛠️ Guia de Instalação e Configuração — Legacy PSCam Sensor

Este documento apresenta o passo a passo completo para preparar o ambiente, instalar dependências, configurar o driver da **PlayStation 4 Camera**, vincular a DLL ao jogo **Just Dance PC** e executar a aplicação.

---

## 📋 Pré-Requisitos do Sistema

- **Sistema Operacional:** Windows 10 ou Windows 11 (64-bit). macOS 12+ em Apple Silicon roda o sensor em modo preparatório, sem integração com o jogo (seção 10).
- **Python:** Python 3.10 ou superior (recomendado Python 3.11 ou 3.12 de 64-bit).
- **Portas USB:**
  - Para Webcams comuns: Porta USB 2.0 ou superior.
  - Para câmeras virtuais (DroidCam, Iriun, OBS): abra o programa no PC e conecte o celular antes de iniciar o rastreamento. Se a câmera não abrir, instale a versão mais recente do programa e do driver e reinicie o Windows.
  - Em Configurações > Privacidade e segurança > Câmera, "Permitir que aplicativos da área de trabalho acessem a câmera" precisa estar ativado.
  - Para **PlayStation 4 Camera:** **Porta USB 3.0 (azul) obrigatória**, pois o sensor duplo da PS4 Camera requer a largura de banda total do USB 3.0 para alimentar o stream de 60 FPS.
- **Espaço em Disco:** Cerca de 1 GB com o Python e as dependências (MediaPipe, OpenCV e Qt).

---

## 1. Instalação das Dependências Python

Abra o prompt de comando (PowerShell ou CMD) na pasta do projeto e execute:

```powershell
python -m pip install -r requirements.txt
```
*(Ou manualmente: `python -m pip install opencv-python mediapipe numpy Pillow PySide6`)*

> Use o MediaPipe **1.4 ou mais novo** (`python -m pip install -U mediapipe`; testado na 1.5.0): é a partir dele que cada pose usa 2 threads de CPU e que a aceleração por GPU funciona no Windows. Versões 0.10.x–1.3 continuam funcionando, só que mais lentas.

> [!NOTE]
> O pacote `PySide6` provê a interface gráfica de alta performance baseada em Qt 6 com transições animadas inspiradas no console PlayStation 5.

---

## 2. Configuração da PlayStation 4 Camera (PS4 Camera — Backend Nativo WinUSB)

A PlayStation 4 Camera (modelos CUH-ZEY1 e **PlayStation 4 Camera Slim** CUH-ZEY2 com adaptador USB 3.0) é gerenciada diretamente pelo **Backend Nativo WinUSB** integrado ao `LegacyPSCam_Sensor`, sem necessidade do aplicativo externo `PSCam4Win`.

### Passo 2.1 — Conectar a Câmera
1. Conecte a PS4 Camera em uma porta **USB 3.0** nativa do computador.
2. Ao ser conectada fisicamente, a câmera inicia em seu modo de bootloader volátil (`USB\VID_05A9&PID_0580`).

### Passo 2.2 — Associação Automática ao WinUSB (`legacy_pscam_device.inf` Assinado Localmente & Fallback Zadig)
1. Ao abrir o **Legacy PSCam Sensor**, o módulo `PS4DriverInstaller` verifica automaticamente se o driver de sistema `WinUSB.sys` da Microsoft já está associado às interfaces da câmera (`VID_05A9&PID_0580` e `VID_05A9&PID_058A/058B&MI_00`).
2. Caso o driver WinUSB ainda não esteja instalado (ou esteja em erro), o balão de status da **PlayStation®Camera** exibe o botão dedicado **Install PlayStation Camera Driver** (ou **Repair**) com barra de progresso em tempo real.
3. Ao clicar, uma única confirmação UAC gera um certificado local de assinatura de código (o mesmo princípio PKI usado pelo `libwdi`/Zadig), cria e assina o catálogo de segurança `legacy_pscam_device.cat` (`New-FileCatalog` v2.0 + `Set-AuthenticodeSignature` SHA-256), remove imediatamente a chave privada temporária, registra o pacote via `pnputil.exe /add-driver /install` e dispara `pnputil /scan-devices`.
4. **Fallback Guiado com Zadig (libwdi v1.5.1):** Em ambientes restritos por política corporativa (GPO) que bloqueiem certificados locais, a interface oferece o download em 1 clique do utilitário open-source oficial **Zadig 2.9** em `%APPDATA%\LegacyPSCam_Sensor\tools\zadig-2.9.exe`.
5. Nas execuções seguintes, nenhuma elevação UAC é solicitada.

### Passo 2.3 — Gerenciamento Automático de Firmware OV580 (Online e Offline)
- O controlador OV580 armazena seu firmware em memória RAM volátil, exigindo o envio do `firmware.bin` (`68.032` bytes, SHA-1 `8b8a6621d358f6782c2e3b31aac2cdfb25102c00`) a cada reconexão física.
- **Modo Online (Automático):** Se o arquivo não estiver presente em `%ProgramData%\LegacySensor\Firmware\firmware.bin`, o `PS4FirmwareManager` baixa automaticamente a versão final verificada, valida seus hashes SHA-1 e SHA-256 em memória e a armazena em `%ProgramData%\LegacySensor\Firmware\`.
- **Modo Offline (Manual):** Para computadores sem acesso à internet, basta copiar o arquivo `firmware.bin` válido (68.032 bytes) para `%ProgramData%\LegacySensor\Firmware\firmware.bin` ou `<PastaDoApp>\Firmware\firmware.bin`.
- Assim que o firmware é enviado, a câmera reinicializa automaticamente (~1,5s) como `USB Camera-OV580` (`VID_05A9&PID_058B`) e inicia a captura em **1280x800 @ 60 FPS** utilizando o **Olho Direito** por padrão (com opção de alternar para o **Olho Esquerdo** na interface).

---

## 3. Integração Automática com Just Dance PC (Emulação em Memória & IPC Bridge)

O **Legacy PSCam Sensor** conecta-se ao Just Dance PC automaticamente através da Ponte de Memória Compartilhada do Windows sem substituir nenhum arquivo na pasta do jogo:

1. Abra o **Legacy PSCam Sensor** (a emulação em memória é inicializada automaticamente em segundo plano).
2. Inicie o Just Dance PC normalmente:
   - **Just Dance Legacy 2018 Offline (32-bit):** `Legacy.exe` ou `JustDance.exe`
   - **Just Dance Legacy Lab / Legacy Lab Offline (64-bit):** `Legacy Lab.exe` ou `LegacyLab_Offline.exe`
3. O daemon `KinectEmulatorDaemon` detecta a instância do jogo aberta e injeta na memória RAM:
   - **Sensor Corporal (Kinect v2 / Durango):** `tools/Legacy20.dll` (32-bit para `Legacy.exe`) ou `tools/Legacy20_x64.dll` (64-bit para `Legacy Lab.exe` / `LegacyLab_Offline.exe`), mantendo qualquer DLL original no disco 100% intacta.
   - **Controle de Movimento (PlayStation Move ZCM2):** `tools/LegacyMove.dll` (32-bit) ou `tools/LegacyMove_x64.dll` (64-bit), permanecendo 100% invisível ao jogo quando você joga pela câmera e ativando instantaneamente um PS Move nativo ao iniciar o modo **DualShock 4** ou **Phone Controller**.

---

## 4. Executando a Aplicação

Escolha o formato que preferir na página de Releases:
- **Executável Único (`LegacyPSCam.exe` — `--onefile`):** Arquivo único portátil que abre na hora uma janela branca com a logo cinza e `"Loading..."` enquanto se descompacta e o modelo de IA **Full AI** (`pose_landmarker_full.task`) embutido offline.
- **Pasta Portátil Rápida (`LegacyPSCam-Portable-Windows.zip` — `--onedir`):** Extraia uma única vez em qualquer pasta e abra `LegacyPSCam.exe` em menos de 1 segundo (sem re-extração em `%TEMP%`).

Você também pode executar diretamente via Python com `python main.py`:
```cmd
LegacyPSCam.exe
```

- Abre a interface gráfica moderna estilo PlayStation (Qt 6 — Crisp White & PlayStation Blue, com Dark Mode ao vivo em **Settings → Experimental**) sem janela de console/terminal.
- Permite alternar na barra lateral entre **PlayStation®Camera**, **Standard Webcam**, **DualShock 4**, **Phone Camera (Wi-Fi WebApp)** e **Phone Controller (iOS / Android Motion)**.
- Permite escolher resolução, taxa de quadros (ex.: `1280x800 @ 60 FPS`), preset de qualidade (**Performance**, **Balanced [RECOMMENDED]**, **High** ou **Custom**). O número de jogadores segue a câmera: até 2 na PlayStation 4 Camera, 1 na webcam e no Phone Camera.
- Clique em **`START TRACKING`** para iniciar a captura.

### Linha de Comando (CLI Avançada)
Você também pode iniciar via terminal passando parâmetros específicos:

```powershell
# Verificar versão instalada
python main.py --version

# Iniciar GUI forçando o modo PS4 Camera, uma webcam específica ou Phone Controller
python main.py --mode pscam
python main.py --mode webcam --camera 0
python main.py --mode phone_ctrl

# Iniciar diretamente em modo portátil (armazena config.json e logs/ na pasta do app)
python main.py --portable --start --mode pscam
```

---

## 5. Pareamento do Phone Controller (iOS / Android Motion → PS Move ZCM2)

Para transformar qualquer smartphone **iPhone (Safari)** ou **Android (Chrome)** em um controle de movimento 6-eixos sem instalar aplicativo:

1. Conecte o celular na **mesma rede Wi-Fi local** do PC (desative dados móveis e VPNs).
2. Na barra lateral do **Legacy PSCam Sensor**, selecione **Phone Controller**.
3. Caso necessário, selecione o adaptador Wi-Fi/Ethernet correto no seletor de IP e clique em **`Allow Firewall`** (cria a regra de entrada TCP sob `"Legacy PSCam Sensor (Phone Controller)"` na porta em que o servidor está escutando: `8444`, ou a porta reserva se a `8444` estiver ocupada, `8446` e depois uma porta livre escolhida pelo Windows; com o servidor ainda parado, a `phone_ctrl_port` configurada). A regra vale só para essa porta: se o servidor subir em outra, o botão volta a mostrar `Allow Firewall` e é preciso clicar de novo.
4. Escaneie o QR Code com o celular, aceite o certificado HTTPS local e toque em **`Enable Motion Sensors`** (necessário no iOS Safari para liberar acelerômetro e giroscópio).
5. Clique em **`START PHONE CONTROLLER`** no PC e selecione **Motion Controller / PlayStation Move** no Just Dance PC!
   - A página web exibe botões virtuais do PS Move, **Dance Lock** (bloqueio de toques acidentais durante a música), cor ao vivo da esfera do jogador e vibração háptica no Android.

---

## 6. Pareamento e Uso do DualShock 4 como PlayStation Move Nativo (Bluetooth / USB)

O modo **DualShock 4** emula um controle **PlayStation Move (ZCM2 — VID `0x054C` / PID `0x0C5E`)** diretamente na memória do Just Dance PC (`Legacy 2018 Offline`, `Legacy Lab` e `Legacy Lab Offline`), utilizando o acelerômetro e o giroscópio de 6 eixos reais do controle:

1. **Colocar o Controle em Modo de Pareamento (ou conectar via USB):**
   - **DualShock 4:** Com o controle desligado, mantenha pressionados os botões **Share** e **PS** simultaneamente por 3 a 5 segundos até que a barra de luz comece a piscar rapidamente em branco.
   - **Controles de Terceiros Licenciados (Hori, Nacon, Razer Raiju, Astro C40, Scuf, Qanba):** Siga as instruções do fabricante para pareamento Bluetooth no PC ou conecte o cabo USB / dongle sem fio correspondente.
   - **Réplicas / Clones Genéricos (ShanWan, DragonRise):** Podem ser pareados via Bluetooth ou plugados diretamente via cabo USB.
2. **Conectar no Windows:**
   - Acesse **Configurações do Windows > Bluetooth e Dispositivos > Adicionar Dispositivo > Bluetooth**.
   - Selecione o dispositivo (geralmente listado como **Wireless Controller**). O Windows concluirá o pareamento e registrará o dispositivo HID.
3. **No Legacy PSCam Sensor:**
   - Na barra lateral em `CAPTURE DEVICE`, clique em **DualShock 4**.
   - O sistema reconhece o modelo automaticamente (ex.: *"Sony DualShock 4"*, *"Razer Raiju (PS4)"*, *"ShanWan DS4 Clone"* ou *"Generic / Clone DS4"*).
   - O **Modo Permissivo** (`Permissive Discovery Mode`) vem ativado por padrão para aceitar controles de terceiros e clones.
   - **Aviso de IMU Travado (`[!] IMU SENSOR FROZEN 0G`):** Se o seu controle for uma réplica genérica que conecta no Windows via Bluetooth mas não transmite os dados de movimento pelo ar (gerando 0G contínuo em vez de ~1.0G de gravidade em repouso), a interface exibirá um alerta em vermelho. **Basta conectar o controle pelo cabo USB** para que o stream de aceleração física funcione normalmente.
   - Na aba **Controller Settings**, você verá o cartão **PLAYSTATION MOVE EMULATOR (NATIVE ZCM2)** com status do jogo, prévia ao vivo da cor RGB da esfera, opção **Sync DS4 Light Bar & Rumble with PS Move Sphere** e a leitura contínua do acelerômetro 3D.
   - Clique em **START CONTROLLER (DS4)** e selecione **PlayStation Move** no Just Dance PC!
4. **Pegada Recomendada e Mapeamento de Botões (1:1):**
   - **Pegada Vertical ("Joinha"):** Segure o DualShock 4 na vertical com a **barra de luz apontando para cima** (como a esfera do PS Move), dedos apoiados sobre o touchpad frontal e o polegar passando abaixo do analógico direito e dos botões frontais (`× △ ○ □`).
   - **Botões:** `R2` = Gatilho `T` (analógico + digital), `R1` = Botão `Move` (evitando duplo clique em menus com os botões faciais), `Cross (×)` / `Circle (○)` / `Square (□)` / `Triangle (△)` mapeados 1:1 aos botões faciais do Move, `Options` = `Start`, `Share` = `Select`, `PS` = `Menu`.
   - **Luz e Vibração Sincronizadas:** A cor da esfera do PS Move atribuída pelo Just Dance e os pulsos de vibração (como em *Gold Moves*) são espelhados em tempo real na Light Bar e nos motores hápticos do DualShock 4.

---

## 7. Pareamento do Phone Camera via Wi-Fi (QR Code & Firewall do Windows)

Para usar qualquer smartphone Android ou iOS como câmera de rastreamento sem instalar aplicativo:

1. Conecte o celular na **mesma rede Wi-Fi local** do PC (desative dados móveis 4G/5G, evite Wi-Fi Convidado/Guest e desative VPNs no PC ou celular).
2. Na barra lateral do **Legacy PSCam Sensor**, selecione **Phone Camera**.
3. Confira o adaptador/IP selecionado no menu suspenso acima da URL (escolha o IP do seu **Wi-Fi** ou **Ethernet**, evitando adaptadores VPN/Virtuais como Radmin, Tailscale, WSL ou VirtualBox).
4. **Se ocorrer `ERR_CONNECTION_TIMED_OUT` ao ler o QR Code:**
   - Clique no botão **`Allow Firewall`** ao lado do seletor de IP e confirme a elevação UAC do Windows. Isso cria automaticamente a regra de entrada TCP (todos os perfis de rede, **só para aparelhos da rede local** — `remoteip=localsubnet`) no Windows Defender Firewall, na porta em que o servidor está escutando: `8443`, ou `8445` com o WebApp Controller experimental ligado. Se essa porta estiver ocupada, o servidor sobe numa porta livre escolhida pelo Windows e a regra vai para ela; se a porta mudar em outra sessão, o botão volta a mostrar `Allow Firewall` e é preciso clicar de novo. Uma regra criada por versões anteriores, aberta a qualquer endereço, aparece de novo como `Allow Firewall`: clique para restringi-la à rede local.
   - Caso o erro persista, verifique no roteador se a opção **AP Isolation / Isolamento de Clientes** está desativada.
5. Escaneie o QR Code com a câmera do celular, aceite o aviso de certificado local HTTPS (*Avançado → Prosseguir*) e permita o acesso à câmera.
   - Em celulares **Android**, o **Cool Mode** (economia térmica) inicia ativado automaticamente com Auto-Dim e Standby Frio para evitar aquecimento prolongado.

---

## 8. Como Jogar no Just Dance PC

1. Com o rastreador ativo (janela com esqueleto e contadores de FPS visível), abra o **Just Dance PC**.
2. Na tela de seleção de controle do jogo, escolha a opção **Kinect Sensor**.
3. O jogo detectará imediatamente o sensor através da memória compartilhada `Local\LegacyWebcamKinectBody25` (`JDB2`, 25 articulações Kinect v2).
4. Posicione-se em frente à câmera a uma distância de aproximadamente **1,8 a 2,5 metros** para que todo o seu corpo (da cabeça aos tornozelos) fique visível.
5. Selecione sua música e dance! O esqueleto responderá a cada movimento e pontuará no jogo.

---

## 9. Armazenamento Centralizado no AppData e Modo Portátil

O **Legacy PSCam Sensor** armazena todas as configurações e arquivos de log no diretório de dados do usuário:

- **Pasta no AppData:** `%APPDATA%\LegacyPSCam_Sensor\` (`C:\Users\<Usuario>\AppData\Roaming\LegacyPSCam_Sensor\`).
  - `config.json`: preferências de câmera, resoluções, presets e modo de jogadores.
  - `logs\`: gravações de diagnóstico (`session.log`), telemetria de dança em tempo real e benchmarks.
- **Área de Trabalho Limpa:** Executar o `.exe` diretamente da Área de Trabalho ou pasta de Downloads nunca mais criará arquivos soltos no Desktop.
- **Botão "Open Logs Folder":** Em **Settings → General**, clique em *"Open Logs Folder"* para abrir instantaneamente o diretório de logs no Windows Explorer.
- **Modo Portátil (Opcional para Pendrives):** Para manter tudo junto ao executável sem tocar no AppData, crie um arquivo vazio chamado `portable.txt` ao lado do `.exe` ou execute com `--portable`.
- **Pasta de dados em outro lugar:** a variável `LEGACYPSCAM_DATA_DIR` substitui a pasta de dados (útil em testes e em máquinas emprestadas).

---

## 10. macOS (Apple Silicon) — Estado Atual

O código roda no macOS, mas o Just Dance ainda não recebe os dados lá: a injeção de DLL é do Windows, e a ponte para o Legacy Lab (que roda num Wine) está no kit `tools/macos_test_kit/`, ainda não testado num Mac.

- **O que funciona:** a interface, a webcam (AVFoundation), o Phone Camera, o Phone Controller, o MediaPipe no delegate GPU (Metal) e a gravação dos canais em arquivo. Num MacBook Air M1 o MediaPipe Full levou 7,9 ms por frame no Metal e 16,1 ms na CPU; o tracker completo em 1P, 17,8 ms na CPU.
- **O que fica desligado:** PlayStation 4 Camera, DualShock 4, FrameBus, gesto de braço levantado (ENTER) e a injeção no jogo. Sem janela de prévia durante o tracking: o botão do menu passa a **STOP TRACKING**.
- **Rodando pelo código:**
  ```bash
  python3.11 -m venv venv && . venv/bin/activate
  pip install -r requirements.txt
  python main.py
  ```
  Na primeira abertura da webcam o macOS pede permissão de câmera para o Terminal (ou para o app).
- **Pastas:** dados em `~/Library/Application Support/LegacyPSCam_Sensor/` (`config.json`, `logs/`), canais em `ipc/` dentro dela (ou em `LEGACYPSCAM_IPC_DIR`).
- **Build:** a release gera `LegacyPSCam-macOS-arm64.zip` (`LegacyPSCam.app` com assinatura ad-hoc, sem notarização). Ele só é anexado à release quando a variável de repositório `PUBLISH_MACOS` vale `true`; sem ela, o zip fica só como artefato do workflow. Por ser ad-hoc, o macOS pede para abrir com botão direito → **Abrir** na primeira vez. O atualizador interno não instala sozinho no macOS: ele abre a página da release.

