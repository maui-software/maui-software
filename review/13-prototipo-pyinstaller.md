# 13 — Protótipo: bundle PyInstaller com `dask.distributed` (R.1, EXE-07)

Resultado da tarefa `R.1` de [12-plano.md](12-plano.md). Responde ao risco `EXE-07` de [11-execucao-distribuida.md](11-execucao-distribuida.md): o executável desktop consegue rodar o executor planejado para a 0.3 (`LocalCluster` com workers em processos)?

**Status (2026-12-23):** ✅ **Linux validado.** Windows e macOS: ⏳ **pendentes**. O workflow para rodá-los está pronto no branch `spike/pyinstaller-distributed` do repositório da UI e só falta o push.

## Resposta curta

- **No Linux, sim:** os bundles `--onedir` e `--onefile` passam nos 7 pontos de verificação, com as mesmas garantias do script sem congelar.
  - O `distributed` cria os workers por `spawn` mesmo no Linux (`distributed.worker.multiprocessing-method`). Então o teste já exercita o mecanismo que o Windows e o macOS usam: o executável congelado reexecutado como worker.
  - Não foi preciso nenhum ajuste no PyInstaller. Os hooks do `pyinstaller-hooks-contrib` para `dask` e `distributed` já coletam os YAMLs de configuração.
- **`freeze_support()` é obrigatório (`PAR-06` confirmado, ✅ no Linux).** Sem ele, cada worker reexecuta o `main` do app, com argumentos do bootstrap do multiprocessing (`-B -S -I -c ...`), e o nanny não sobe (`RuntimeError: Nanny failed to start`). Na UI real, isso subiria outra instância do servidor e do navegador.
- **O plano B (`F2.5c`, loky só no bundle) continua em espera,** até os resultados do Windows e do macOS.

## Montagem

- **Código:** repositório `maui-software-ui`, branch `spike/pyinstaller-distributed`, pasta `spike/pyinstaller_distributed/`. São três arquivos:
  - `spike_app.py`: o app;
  - `run_checks.py`: roda o app (como script ou como bundle) e verifica os 7 pontos;
  - `README.md`.
- **Ambiente:** Python 3.12.3 numa venv descartável, distributed e dask 2026.11.0, scikit-maad 1.5.2, numpy 2.5.5, PyInstaller 6.22.3.
- **O app:**
  - cria `LocalCluster(n_workers=2, threads_per_worker=1, processes=True, dashboard_address=None)`;
  - submete tarefas que leem um WAV sintético de 5 s e calculam o ACI do maad.

## Verificações

| # | Verificação | Script | `--onedir` | `--onefile` | `--onedir` sem `freeze_support` |
|---|---|---|---|---|---|
| 1 | as 8 tarefas terminam nos workers | ✅ | ✅ | ✅ | ❌ nenhum worker sobe |
| 2 | worker morto uma vez com SIGKILL (como o OOM killer): a tarefa é reexecutada | ✅ | ✅ | ✅ | ❌ |
| 3a | tarefa que sempre mata o worker ("arquivo veneno"): termina em `KilledWorker`, sem travar | ✅ 2,1 s | ✅ 3,4 s | ✅ 3,4 s | ❌ |
| 3b | o cluster continua funcionando depois do veneno | ✅ | ✅ | ✅ | ❌ |
| 4 | depois de fechar o cluster, não sobra worker nem nanny | ✅ | ✅ | ✅ | ❌ |
| 5 | nenhum worker reexecuta o `main` do app (`PAR-06`) | ✅ | ✅ | ✅ | ❌ |
| 6 | o app morto com SIGKILL: os workers morrem junto | ✅ | ✅ | ✅ | ❌ o app nem chega a criar os workers |

Notas:
- **Na verificação 4,** o único processo que resta é o `resource_tracker` do multiprocessing. Ele não é um worker e encerra junto com o app.
- **Na verificação 6,** os workers já tinham morrido quando o processo principal terminou, ou seja, em menos de 1 s.
- **No Windows,** o "SIGKILL" do teste é um `TerminateProcess`.

## Números (Linux)

| Medida | `--onedir` | `--onefile` |
|---|---|---|
| Tamanho | 239 MB (pasta) | 100 MB (arquivo) |
| Tempo de build | 29 s | cerca de 30 s |
| Criação do `LocalCluster` com 2 workers | 0,33 s | 0,33 s |
| As 7 verificações, do início ao fim | 9,1 s | 9,7 s |

- O bundle inclui numpy, scipy, maad e o `distributed`, mas não Dash nem a UI.
- Os 100 MB do `--onefile` são o tamanho comprimido. Ele descompacta na partida, e os workers reaproveitam a pasta extraída pelo processo principal. Por isso o tempo de criação do cluster ficou igual ao do `--onedir`.

## O que falta (⏳)

1. **Windows e macOS:** rodar o workflow `.github/workflows/spike-pyinstaller.yml` do branch da UI (exige push), que repete a tabela acima nos 3 SOs e publica os relatórios JSON como artefatos.
2. **O diálogo de firewall** do Windows e do macOS, quando o `LocalCluster` abre portas em `127.0.0.1`. A CI não mostra isso, então alguém precisa abrir o `.exe` e o `.app` numa máquina real. Fica ⚠️ até lá.
3. **Um `.app` assinado no macOS** (Gatekeeper e notarização) fica fora deste protótipo. É assunto do empacotamento da UI (`U3.6`).

## Decisão (provisória)

- **`distributed` no bundle desktop:** mantido, condicionado aos resultados do Windows e do macOS.
- Se um dos dois falhar e não houver contorno simples, entra `F2.5c` (backend loky só para o bundle), como o usuário já aceitou.
- **Requisito para a UI em qualquer caso:** `multiprocessing.freeze_support()` como primeira linha do bloco `if __name__ == "__main__":` do `app.py` (`U0.1`).
