# 13 — Protótipo: bundle PyInstaller com `dask.distributed` (R.1, EXE-07)

Resultado da tarefa `R.1` de [12-plano.md](12-plano.md). Responde ao risco
`EXE-07` de [11-execucao-distribuida.md](11-execucao-distribuida.md): o
executável desktop consegue rodar o executor planejado para a 0.3
(`LocalCluster` com workers em processos)?

**Status (2026-12-23):** ✅ **validado em Linux, Windows e macOS.**

## Resposta curta

- **Sim.** Nos 3 sistemas, os bundles `--onedir` e `--onefile` passam nas 7
  verificações de robustez, com as mesmas garantias do script sem congelar.
  - Não foi preciso nenhum ajuste no PyInstaller. Os hooks do
    `pyinstaller-hooks-contrib` para `dask` e `distributed` já coletam os YAMLs
    de configuração.
  - O `distributed` cria os workers por `spawn` em todos os sistemas, inclusive
    no Linux (`distributed.worker.multiprocessing-method`). O teste exercita,
    portanto, o executável congelado sendo reexecutado como worker.
- **`freeze_support()` é obrigatório (`PAR-06` ✅ nos 3 sistemas).** Sem ele,
  cada worker reexecuta o `main` do app:
  - **Linux e macOS:** 5 instâncias do `main` (o app e 4 tentativas de worker),
    e o app falha em 1 a 2 s com `RuntimeError: Nanny failed to start`;
  - **Windows:** 3 instâncias, e **o app trava** (até o timeout, de 10 min na
    primeira execução e de 2 min na segunda).
  - Na UI real, cada instância a mais subiria outro servidor e abriria outro
    navegador.
- **Decisão: `distributed` também no bundle desktop.** O plano B (`F2.5c`, loky
  só no bundle) **não entra** no plano.
- **Um ponto de atenção no macOS:** congelado, o reinício de um worker morto é
  lento (ver os números).

## Montagem

- **Código:** repositório `maui-software-ui`, branch
  `spike/pyinstaller-distributed` (não é mergeado). Arquivos:
  - `spike/pyinstaller_distributed/spike_app.py`: o app;
  - `spike/pyinstaller_distributed/run_checks.py`: roda o app (como script ou
    como bundle), verifica os 7 pontos e conta quantos processos chegaram ao
    `main` do app;
  - `.github/workflows/spike-pyinstaller.yml`: o build e as verificações em
    `ubuntu-latest`, `windows-latest` e `macos-latest`.
- **Ambiente:** Python 3.12, distributed e dask 2026.11.0, scikit-maad 1.5.2,
  PyInstaller 6.22.
  - Na máquina local: Python 3.12.3, numpy 2.5.5.
  - Na CI: o Python 3.12 de cada runner.
- **O app:**
  - cria
    `LocalCluster(n_workers=2, threads_per_worker=1, processes=True, dashboard_address=None)`;
  - submete tarefas que leem um WAV sintético de 5 s e calculam o ACI do maad.
- **Execuções:** esta máquina (Linux) e o run
  [51345349484](https://github.com/maui-software/maui-software-ui/actions/runs/51345349484)
  da CI.
  - O primeiro run (51341842768) passou no Linux e no Windows.
  - Nesse run, o macOS ficou sem runner e foi cancelado.
  - Nele também o caso do Windows sem `freeze_support` travou o script de
    verificação, o que foi corrigido.

## Verificações

| #   | Verificação                                                                               | Linux | Windows | macOS |
| --- | ----------------------------------------------------------------------------------------- | ----- | ------- | ----- |
| 1   | as 8 tarefas terminam nos workers                                                         | ✅    | ✅      | ✅    |
| 2   | worker morto uma vez (SIGKILL; `TerminateProcess` no Windows): a tarefa é reexecutada     | ✅    | ✅      | ✅    |
| 3a  | tarefa que sempre mata o worker ("arquivo veneno"): termina em `KilledWorker`, sem travar | ✅    | ✅      | ✅    |
| 3b  | o cluster continua funcionando depois do veneno                                           | ✅    | ✅      | ✅    |
| 4   | depois de fechar o cluster, não sobra worker nem nanny                                    | ✅    | ✅      | ✅    |
| 5   | só 1 processo chega ao `main` do app                                                      | ✅    | ✅      | ✅    |
| 6   | app morto à força: os workers morrem junto                                                | ✅    | ✅      | ✅    |

- Cada ✅ vale para o script, para o `--onedir` e para o `--onefile`.
- Sem `freeze_support`, todas as verificações falham nos 3 sistemas, como
  descrito acima.
- Na verificação 4, no Linux e no macOS, o único processo que resta é o
  `resource_tracker` do multiprocessing. Ele não é um worker e encerra junto com
  o app.

## Números

| Medida                                                    | Linux                                         | Windows          | macOS                 |
| --------------------------------------------------------- | --------------------------------------------- | ---------------- | --------------------- |
| Tamanho `--onedir` / `--onefile`                          | 287 MB / 115 MB (CI); 239 MB / 100 MB (local) | 206 MB / 91 MB   | 155 MB / 65 MB        |
| Criação do `LocalCluster` com 2 workers (congelado)       | 0,5 s                                         | 0,9 s            | 0,6 a 0,8 s           |
| Verificação 3a (veneno, 3 tentativas): script / congelado | 3,3 s / 4 s                                   | 5,7 s / 7 s      | 4,1 s / **47 a 49 s** |
| As 7 verificações: script / congelado                     | 9 s / 10 a 12 s                               | 13 s / 15 a 20 s | 27 s / **75 a 78 s**  |

- O bundle inclui numpy, scipy, maad e o `distributed`, mas não Dash nem a UI.
- O tamanho do `--onefile` é o comprimido. Ele descompacta na partida, e os
  workers reaproveitam a pasta extraída pelo processo principal.

## Pontos de atenção

1. **Reinício lento de worker no macOS congelado** ⚠️:
   - a partida inicial é rápida (0,6 a 0,8 s), mas cada reinício depois de uma
     morte custa cerca de 15 s;
   - a causa não foi investigada. Hipóteses: a verificação de assinatura do
     Gatekeeper num binário não assinado, ou o tempo até o nanny detectar a
     morte;
   - o efeito é pequeno no uso normal, porque um worker só morre por OOM ou por
     um arquivo veneno. Mas um dataset com muitos arquivos que estouram a
     memória ficaria lento;
   - **ação:** medir de novo com o `.app` assinado em `U3.6`, e no motor
     (`F2.5b`), dimensionar os workers pela RAM para que mortes por OOM sejam
     raras.
2. **O diálogo de firewall** do Windows e do macOS, quando o `LocalCluster` abre
   portas em `127.0.0.1`, não aparece na CI. Alguém precisa abrir o `.exe` e o
   `.app` numa máquina real. Fica ⚠️ até lá, em `U3.6`.
3. **Assinatura e notarização do `.app` no macOS** ficam fora deste protótipo
   (`U3.6`).

## Consequências para o plano

- `F2.5b`: o executor `distributed` vale também para o desktop.
- `F2.5c` (plano B com loky) sai do plano.
- `U0.1`: `multiprocessing.freeze_support()` como primeira linha do bloco
  `if __name__ == "__main__":` do `app.py`. É obrigatório nos 3 sistemas, e no
  Windows a ausência dele trava o app.
- `U3.6`: o spec do PyInstaller parte deste protótipo. Fica com ele a
  verificação do firewall, da assinatura e do reinício no macOS.
