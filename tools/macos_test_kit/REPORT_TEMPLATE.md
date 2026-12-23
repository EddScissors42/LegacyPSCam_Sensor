# Relatório de Porte macOS — Legacy PSCam Sensor

> Copie este arquivo para `results/MACOS_PORT_REPORT.md` e preencha **tudo**. Onde algo falhou, descreva cada
> tentativa (comando, erro exato, o que foi mudado). Onde funcionou, descreva **exatamente** como, para que
> o app possa ser portado e continuar compatível com futuras versões do Legacy Lab para Mac.

## 1. Resumo (preencher por último)
- **O porte é viável do jeito que o app funciona hoje?** SIM / PARCIAL / NÃO
- **Webcam no jogo funcionou?** SIM / NÃO — FPS, % rastreado, pontuou numa música?
- **Transporte escolhido:** filemap / relay / outro — por quê
- **Injeção:** original (CreateRemoteThread + IAT) / plano B (DLL override) / nenhuma
- **PS4 Camera:** não testada / firmware ok / LED ok / vídeo ok
- **Maiores bloqueios restantes:**

## 2. Ambiente
- Mac (modelo, chip, RAM), versão do macOS, Rosetta 2:
- Legacy Lab para Mac: versão, `CFBundleIdentifier`, de onde veio:
- Tipo de wrapper (Wineskin / Kegworks / Sikarugir / CrossOver / outro) e como foi identificado:
- Wine: caminho do binário, `wine --version`, arquitetura (`file`), WoW64?:
- `WINEPREFIX` (caminho):
- Camada gráfica (D3DMetal / DXVK / wined3d):
- Variáveis de ambiente que o script de lançamento do app define (todas):
- Assinatura do app (`codesign -dv`): assinado? por quem? notarizado?
- Python do Mac (versão, arch) e versões de numpy / opencv / mediapipe:
- Python de Windows usado no Wine (versão do embeddable):

## 3. Resultados por teste
Para cada teste: resultado, números, comandos exatos que funcionaram, erros e tentativas.

### Teste 1 — Ambiente
### Teste 2 — Jogo sozinho (FPS, vídeo, áudio)
### Teste 3 — Python de Windows dentro do Wine do jogo (o jogo aparece em `--list`?)
### Teste 4 — Ponte
| Modo | JDB2 upd/s | JMI1 upd/s | torn | latência | Observações |
|---|---|---|---|---|---|
| filemap | | | | | |
| relay | | | | | |
### Teste 5 — Injeção
- `status` final completo (copiar a linha do log):
- `attached_mode`, `kinect_hooked`, `last_error_code`, `last_error_message`:
- O `Legacy Lab.exe` importa `Kinect20.dll` direto ou por delay-import?
- Se usou plano B: o que exatamente foi copiado/configurado e onde:
### Teste 6 — Boneco sintético (o jogo reagiu? prints)
### Teste 7 — Webcam
- FPS, `pose ms/frame`, % rastreado, CPU com o jogo aberto, modelo `full` ou `lite`:
- Pontuação/feedback do jogo numa música (nome da música, prints):
### Teste 8 — PS4 Camera (opcional)
- PID encontrado, firmware enviado?, voltou como 058B?, LED?, macOS lista como câmera?
- Dump dos descritores (anexar `ps4cam_probe_log.txt`):
- Se tentou o vídeo via libusb: até onde chegou:
### Teste 9 — DS4 / PS Move (opcional)

## 4. O que o app precisa para portar (lista de trabalho)
Liste as mudanças concretas, por arquivo/módulo do repositório, que vocês recomendam a partir do que foi visto
(ex.: "descobrir o wrapper em X", "transporte relay em `sensor/kinect_shared_memory.py`", "injetor rodando com
o Wine do app com as variáveis Y", "câmera via AVFoundation", ...).

## 5. Compatibilidade e manutenção
- Como o app deve **descobrir sozinho** o `.app`, o Wine e o prefixo (caminhos, padrões de nome):
- O que pode quebrar quando o Legacy Lab para Mac atualizar (versão do Wine, caminhos, assinatura):
- Permissões do macOS necessárias (câmera, rede local, USB, "controlar o computador"):
- Riscos (Gatekeeper, antivírus, sandbox):

## 6. Bloqueios não resolvidos (obrigatório se houver)
Para cada um:
1. **O que foi tentado** (todas as variações, com erros exatos)
2. **Causa raiz:** limitação do macOS / do Wine / do wrapper, **ou** do nosso código / biblioteca
3. **Dá para contornar?** SIM / PARCIAL / NÃO — com quais mudanças, esforço estimado e trade-offs

## 7. Arquivos anexos
Liste os arquivos em `results/` (logs, prints, vídeos, diffs).
