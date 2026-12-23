# Kit de Teste macOS — Legacy PSCam Sensor + Legacy Lab ("nativo" via Wine)

Este kit descobre se o Legacy PSCam Sensor pode funcionar no macOS **do mesmo jeito que funciona no Windows**:
injetando a DLL do sensor no Just Dance (Legacy Lab) em memória e alimentando o jogo com o esqueleto
rastreado pela câmera. Ele foi escrito para ser executado **por uma pessoa com um Mac, com a ajuda de um
agente de IA** (Claude Code, Antigravity, Cursor etc.). As instruções abaixo valem para os dois.

> [!IMPORTANT]
> **Para o agente de IA: INSISTA.** O objetivo é achar um caminho que funcione, não provar que é
> impossível. Se um passo falhar, **não pare no primeiro erro**: leia a mensagem, investigue a causa,
> tente as alternativas listadas em cada teste (e outras que você conheça), anote cada tentativa e siga
> em frente. Só declare um bloqueio depois de esgotar as alternativas, e mesmo assim explique o que
> exatamente bloqueia, se é limitação do macOS / Wine ou do nosso código, e o que mudaria para contornar.
>
> **Quando achar a solução, documente TUDO** em `results/MACOS_PORT_REPORT.md` (modelo em
> [`REPORT_TEMPLATE.md`](REPORT_TEMPLATE.md)): comandos exatos, caminhos, variáveis de ambiente, versões,
> números medidos e o que precisou ser mudado. Esse relatório é o que vamos usar para **portar o app e
> manter a compatibilidade** depois, então um detalhe a mais é melhor que um a menos.

## Prioridades

| Prioridade | O quê | Situação |
|---|---|---|
| **Obrigatório** | Webcam (a do Mac ou USB) rastreando o corpo e o jogo reagindo | É o que define se o porte vale |
| Bônus | PlayStation 4 Camera no Mac | Opcional, mas ótimo se der |
| Bônus | DualShock 4 / PS Move (`LegacyMove_x64.dll`) | Opcional, só registrar o que for descoberto |

## Como o app funciona no Windows (o que estamos reproduzindo)

1. O app procura o processo `Legacy Lab.exe` (64 bits).
2. Injeta `tools/Legacy20_x64.dll` no jogo **só em memória**, sem alterar arquivos do jogo:
   `OpenProcess` → `VirtualAllocEx` → `WriteProcessMemory` → `CreateRemoteThread(LoadLibraryW)`.
3. Troca na memória a entrada `GetDefaultKinectSensor` do `Kinect20.dll` na tabela de importação do jogo
   (IAT ou delay-import IAT) pela função da nossa DLL. O jogo passa a "ver" um Kinect v2.
4. A DLL lê o esqueleto e a imagem de canais de memória compartilhada do Windows (`Local\...`) que o app
   escreve a até 60 Hz, com seqlock (contador `seq` no byte 8: ímpar = escrevendo, par = pronto).

| Canal (`OpenFileMappingW`) | Magic | Bytes | Conteúdo |
|---|---|---:|---|
| `Local\LegacyWebcamKinectBody25` | `JDB2` | 4.976 | cabeçalho 32 B + 6 corpos × (25 juntas + 25 quatérnios + 24 B) |
| `Local\LegacyWebcamKinectPose` | `JDP1` | 344 | 20 juntas, 1 jogador |
| `Local\LegacyWebcamKinectPoseV2` | `JDP2` | 664 | 20 juntas, 2 jogadores |
| `Local\LegacyWebcamKinectImage` | `JMI1` | 1.305.632 | 640×480 BGRA + máscara 320×240 |
| `Local\LegacyWebcamKinectImageV2` | `JMI2` | 1.305.632 | idem, máscara indexada por jogador |
| `Local\LegacyWebcamKinectCoachX` | `JXC1` | 28 | posição do coach |
| `Local\LegacyPSMoveState` (`_1`, `_2`, `_3`) | `PSM1` | 128 cada | PS Move: bytes 0–63 sensor→jogo, 64–127 jogo→sensor |

O código de referência é o próprio repositório: `sensor/kinect_emulator.py` (injeção),
`sensor/kinect_shared_memory.py` e `sensor/psmove_shared_memory.py` (canais) e `tools/legacy20_src/`
(fonte das DLLs). **O contrato binário acima não pode mudar.**

## A ideia no macOS

O Legacy Lab "nativo" de Mac é um `.app` que **embrulha um Wine** com o `Legacy Lab.exe` de Windows dentro.
Então:

```
[ macOS nativo: câmera + MediaPipe + motor Skalitz ]   (Python do Mac, código do repositório)
        │  ponte: arquivo compartilhado (filemap) OU TCP 127.0.0.1 (relay)
        ▼
[ dentro do Wine do .app: lpsc_wine_bridge.py cria os canais Local\...  ]   (Python de Windows portátil)
[                          lpsc_wine_inject.py injeta a DLL (código original) ]
        ▼
[ Legacy Lab.exe + Legacy20_x64.dll ]
```

A injeção roda **o `kinect_emulator.py` original, sem reescrever nada**, com um Python de Windows dentro
do Wine do próprio jogo.

## Arquivos do kit

| Arquivo | Onde roda | Para quê |
|---|---|---|
| `mac/00_probe_env.sh` | macOS | Teste 1: descobre o wrapper, o Wine, o prefixo, a assinatura e as câmeras (só lê) |
| `wine/lpsc_wine_inject.py` | Wine (Python Windows) | Teste 5: a injeção original (`--list` só lista processos) |
| `wine/lpsc_wine_bridge.py` | Wine (Python Windows) | Testes 4–7: cria os canais (`filemap` / `relay`) e `probe` mostra o que o jogo veria |
| `mac/lpsc_mac_ipc.py` | macOS | Teste 4: self-test da ponte (só biblioteca padrão); `info` mostra o Python do Mac |
| `mac/fake_dancer.py` | macOS | Teste 6: boneco sintético dançando, enviado pelo código real do app |
| `mac/webcam_tracker.py` | macOS | Teste 7: **webcam real** + MediaPipe + Skalitz → jogo |
| `mac/ps4cam_probe.py` | macOS | Teste 8 (opcional): PS4 Camera via libusb (firmware, descritores, LED) |
| `common/lpsc_kit_common.py` | os dois | Tabela dos canais e carregador dos módulos do repositório |
| `REPORT_TEMPLATE.md` | — | Modelo do relatório final |

Tudo grava logs em `tools/macos_test_kit/results/`.

## Preparação

1. **Clonar o repositório** no Mac, de preferência na pasta do usuário (o caminho entra no Wine como `Z:\...`):
   ```bash
   cd ~ && git clone https://github.com/EddScissors42/LegacyPSCam_Sensor.git
   cd ~/LegacyPSCam_Sensor/tools/macos_test_kit
   ```
   O kit usa direto o código do repositório (`sensor/`, `skalitz/`, `pose_backends/`, `models/` e
   `tools/*.dll`), então ele precisa ficar dentro do clone. No Wine, essa pasta aparece como
   `Z:\Users\<voce>\LegacyPSCam_Sensor\tools\macos_test_kit\` (o `Z:` do Wine é a raiz `/` do Mac).
2. **Python do Mac** 3.11 ou 3.12 (o MediaPipe ainda não tem pacote para versões muito novas):
   ```bash
   python3 -m venv ~/lpsc-venv && source ~/lpsc-venv/bin/activate
   pip install numpy opencv-python mediapipe
   python3 mac/lpsc_mac_ipc.py info
   ```
3. **Python de Windows portátil** para rodar dentro do Wine: baixe o *Windows embeddable package (64-bit)*
   do Python 3.12 em python.org (ex.: `python-3.12.10-embed-amd64.zip`) e extraia para
   `<WINEPREFIX>/drive_c/lpsc_python/` (o prefixo é descoberto no Teste 1). Se essa versão não abrir no Wine
   do app, tente 3.11 ou 3.10 (veja o Teste 3).
4. **Não altere o `.app` original.** Se algum teste precisar mexer dentro dele, faça numa **cópia** do app
   e anote isso no relatório (alterar arquivos dentro de um app assinado pode impedir o macOS de abri-lo).

## Os testes, em ordem

Em cada teste: rode, confira o critério de sucesso e anote o resultado no relatório. Se falhar, **insista**
com as alternativas antes de seguir.

### Teste 1 — Mapear o ambiente (só leitura)
```bash
bash mac/00_probe_env.sh                     # ou: bash mac/00_probe_env.sh "/caminho/Legacy Lab.app"
```
- **Sucesso:** acha o `.app`, o binário `wine`/`wine64` dele e o prefixo (pasta com `drive_c`). No fim ele
  imprime os dois `export` para usar nos próximos testes:
  ```bash
  export WINE="/…/Legacy Lab.app/…/wine64"
  export WINEPREFIX="/…/Legacy Lab.app/…/prefix"
  ```
- Leia a seção *"How the bundle launches the game"*: o script de lançamento do app pode definir outras
  variáveis (`WINEDLLOVERRIDES`, `WINEDLLPATH`, `DYLD_*`, D3DMetal/DXVK, `WINEMSYNC`…). **Os nossos comandos
  precisam do mesmo ambiente**; se o `wine` não abrir nos próximos testes, replique essas variáveis.
- **Alternativas se não achar:** procurar manualmente dentro do `.app` (`find "/…/Legacy Lab.app" -name "wine*"`),
  ver se o app usa um Wine de fora (CrossOver, Homebrew, GPTK) e anotar qual.

### Teste 2 — O jogo roda bem sozinho (linha de base)
Abra o jogo pelo `.app`, normalmente, sem nada nosso. Anote: abre? vídeo dos coaches e áudio ok? FPS
aproximado? Se o jogo não roda bem nem sozinho, registre isso primeiro: nada do resto vai consertar.

### Teste 3 — O nosso Python roda dentro do Wine do jogo
Com o jogo **aberto** (para usar o mesmo `wineserver`):
```bash
"$WINE" 'C:\lpsc_python\python.exe' -c "import sys, ctypes, mmap; print('ok', sys.version)"
"$WINE" 'C:\lpsc_python\python.exe' 'Z:\Users\<voce>\LegacyPSCam_Sensor\tools\macos_test_kit\wine\lpsc_wine_inject.py' --list
```
- **Sucesso:** imprime `ok`, a primeira linha mostra `wine=<versão>`, e a lista de processos marca
  `Legacy Lab.exe <== GAME`.
- **Se o jogo não aparecer na lista:** estamos em outro `wineserver`. Confirme que `WINE`/`WINEPREFIX` são os do
  app, que o jogo está aberto e que as variáveis do script de lançamento foram replicadas.
- **Se o Python não abrir:** tente o embeddable 3.11 / 3.10; anote o erro exato. Último recurso: um helper
  em C compilado com `zig` (veja `tools/build_dlls.py`, que já compila PE x64 com `ziglang`).

### Teste 4 — A ponte macOS ↔ Wine (sem jogo e sem injeção)
Teste **os dois modos** e anote os números (atualizações/s, `torn`, `latency`).

**4a. filemap (zero cópia, o preferido):**
```bash
# janela 1 (Wine): cria os canais em arquivos de uma pasta do Mac
mkdir -p ~/lpsc_ipc
"$WINE" 'C:\lpsc_python\python.exe' 'Z:\Users\<voce>\LegacyPSCam_Sensor\tools\macos_test_kit\wine\lpsc_wine_bridge.py' filemap --dir 'Z:\Users\<voce>\lpsc_ipc'
# janela 2 (macOS): escreve 60 Hz de dados de teste nesses arquivos
python3 mac/lpsc_mac_ipc.py selftest --mode filemap --dir ~/lpsc_ipc --seconds 30
# janela 3 (Wine): lê exatamente como a DLL do jogo
"$WINE" 'C:\lpsc_python\python.exe' 'Z:\Users\<voce>\LegacyPSCam_Sensor\tools\macos_test_kit\wine\lpsc_wine_bridge.py' probe --seconds 10
```
- **Sucesso:** o `probe` mostra `JDB2 … ~60 upd/s` e `JMI1 … ~30 upd/s`, com `latency` baixa (< 20 ms).
- Se ficar em `0 upd/s`: o Wine não está vendo as escritas do Mac no arquivo (as páginas não são as mesmas).
  Tente outra pasta (dentro de `drive_c`, por exemplo), anote, e passe para o relay.

**4b. relay (TCP 127.0.0.1:47820):**
```bash
"$WINE" 'C:\lpsc_python\python.exe' 'Z:\Users\<voce>\LegacyPSCam_Sensor\tools\macos_test_kit\wine\lpsc_wine_bridge.py' relay
python3 mac/lpsc_mac_ipc.py selftest --mode relay --seconds 30
"$WINE" 'C:\lpsc_python\python.exe' 'Z:\Users\<voce>\LegacyPSCam_Sensor\tools\macos_test_kit\wine\lpsc_wine_bridge.py' probe --seconds 10
```
- **Sucesso:** mesmos números do 4a. Se a conexão falhar: firewall do macOS, porta ocupada (`--port`), ou o
  Wine sem rede; anote.

### Teste 5 — A injeção original no jogo
Com o jogo aberto **e a ponte do Teste 4 rodando** (o modo que funcionou):
```bash
"$WINE" 'C:\lpsc_python\python.exe' 'Z:\Users\<voce>\LegacyPSCam_Sensor\tools\macos_test_kit\wine\lpsc_wine_inject.py' --mode kinect
```
- **Sucesso:** aparece `STATUS CALLBACK: connected=True game='Legacy Lab.exe'` e o status mostra
  `kinect_hooked: True` e `mode: iat_hook_64`.
- **Se falhar**, o `last_error_code` / `last_error_message` dizem em que passo. Alternativas a esgotar, nesta ordem:
  1. rodar o injetor com o jogo já no menu principal **e** com o jogo acabando de abrir;
  2. conferir se o `Legacy Lab.exe` desta versão importa o `Kinect20.dll` (o erro
     "descriptor not found" diz que não: anote, é informação importante);
  3. `CreateRemoteThread` falhando no Wine: tentar com o Wine do app em modo WoW64/64 diferente, ou abrir o jogo
     pelo nosso Python já suspenso e injetar antes de ele rodar;
  4. **plano B sem injeção:** numa **cópia** do app, colocar `Legacy20_x64.dll` como `Kinect20.dll` ao lado do
     `Legacy Lab.exe` (ou usar `WINEDLLOVERRIDES="Kinect20=n"` com a DLL no caminho de busca). Funciona igual
     para o jogo, mas muda arquivos do app: registre como alternativa, não como solução final, se a injeção der.

### Teste 6 — Boneco sintético no jogo (ponta a ponta, sem câmera)
Ponte + injeção rodando, jogo aberto:
```bash
python3 mac/fake_dancer.py --mode relay --seconds 120      # ou --mode filemap --dir ~/lpsc_ipc
```
- **Sucesso:** o jogo reage a um corpo (silhueta/esqueleto no HUD, menus que esperam o jogador, tela do coach).
  Grave a tela ou tire prints para o relatório.

### Teste 7 — Webcam real no jogo (**o objetivo**)
```bash
python3 mac/webcam_tracker.py --mode relay --preview       # --camera 1 para outra câmera, --model lite se pesar
```
- O macOS vai pedir permissão de câmera para o Terminal na primeira vez.
- **Sucesso:** `tracked` alto com você na frente da câmera, o jogo mostra sua silhueta e pontua uma música.
- Anote: FPS, `pose … ms/frame`, % rastreado, uso de CPU (Monitor de Atividade) com o jogo aberto, modelo do Mac.
- O processamento aqui é síncrono e mais simples que o do app (que usa vários threads); FPS menor aqui não é o
  limite final, mas anote.

### Teste 8 — PlayStation 4 Camera (opcional)
```bash
brew install libusb && pip install pyusb
python3 mac/ps4cam_probe.py --download --led
```
- Mostra se a câmera aparece no USB, envia o firmware (se estiver no modo boot loader 05A9:0580), espera ela
  voltar como 05A9:058B, salva todos os descritores USB e acende o LED por 3 s.
- O vídeo em si ainda não está no kit: portar `sensor/ps4_backend/usb_device.py` + `frame_streamer.py`
  (UVC probe/commit + leitura isócrona + depacketizer) para `libusb` é o próximo passo, usando o dump dos
  descritores. Se o agente tiver tempo, **tente**: o modo é 1280×800 a 60 FPS em YUY2, lado a lado.

### Teste 9 — DualShock 4 / PS Move (opcional)
`lpsc_wine_inject.py --mode ds4` injeta o `LegacyMove_x64.dll`. Não há driver de DS4 para Mac no kit; só anote
se a injeção do PS Move funciona e se o canal `PSM1` aparece no `probe`.

## Entrega

1. Preencha `results/MACOS_PORT_REPORT.md` a partir do [`REPORT_TEMPLATE.md`](REPORT_TEMPLATE.md).
2. Compacte a pasta `results/` inteira (logs + relatório + prints) e mande de volta.
3. Se o agente mudou algum arquivo do kit para fazer funcionar, mande também o diff (`git diff`).

## Regras

- Não altere o `.app` original nem o prefixo dele sem anotar; prefira uma cópia.
- Feche apenas os processos que vocês abriram.
- Não inclua dados pessoais no relatório além do necessário (modelo do Mac e versões bastam).
