# 09 — Robustez da execução paralela

Legenda em [README.md](README.md). Complementa `UX-07`, `PERF-A02`, `PERF-A03` e
`LOG-A01`/`A05`/`A06`.

> **Atualização (decisão 3):** o executor proposto passou a ser o
> `dask.distributed` (API de futures), não o loky. Os experimentos comparando os
> dois e o desenho para local, servidor e cluster estão em
> [11-execucao-distribuida.md](11-execucao-distribuida.md). As correções abaixo
> continuam válidas; muda só quem as entrega.

## Resposta direta

**Não, o modo paralelo não é robusto.** Ele funciona no caminho feliz, no Linux,
com funções definidas em módulo e sem nenhuma falha. Fora disso, nos testes
desta sessão ele:

- **trava para sempre** quando um worker morre;
- **vaza 16 processos** quando um índice lança exceção;
- perde todo o trabalho feito;
- não funciona com funções de notebook em `spawn`;
- recebe aviso de deadlock dentro do servidor da UI.

## Como funciona hoje

Em
[acoustic_indices.py:315-330](../maui/acoustic_indices/acoustic_indices.py#L315):

```python
pool = mp.Pool(processes=mp.cpu_count())          # contexto padrão do SO; 16 processos aqui
temp_files = pool.map(worker, df_chunks)           # bloqueia até tudo terminar
pool.close(); pool.join()                          # não executado se map lançar
```

## Experimentos

Os scripts estão no scratchpad da sessão. Os cenários usaram 4 WAVs pequenos,
`chunk_size=1` e `parallel=True`.

| Cenário                                                                                                                         | O que aconteceu                                                                                                                                                                                                                                                                             |
| ------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Um worker morto por `SIGKILL` (simula o OOM killer, que é o desfecho provável com 16 workers × arquivos longos em 14 GB de RAM) | **`pool.map` nunca retorna.** O processo ficou travado até ser morto pelo `timeout` de 45 s. Sem timeout, a UI ou o notebook ficariam pendurados indefinidamente                                                                                                                            |
| Um método de índice lança exceção num arquivo                                                                                   | a exceção sobe em 0,2 s, mas **16 processos-filho continuam vivos** depois da chamada (o pool não é terminado). Sobram **3 arquivos temporários** dos chunks que deram certo. O trabalho concluído é descartado. Na saída do interpretador aparece `OSError: [Errno 9] Bad file descriptor` |
| `fork` com outras threads ativas (simulando o waitress da UI)                                                                   | `DeprecationWarning: This process is multi-threaded, use of fork() may lead to deadlocks in the child`                                                                                                                                                                                      |
| Serializar uma lambda (relevante para `spawn`/`forkserver`)                                                                     | `AttributeError: Can't pickle local object '<lambda>'`                                                                                                                                                                                                                                      |

## Achados

### PAR-01 · P0 · ✅ Worker morto trava a chamada para sempre

- O `multiprocessing.Pool` substitui o worker morto, mas a task que estava com
  ele nunca é concluída, e `map()` espera para sempre. Com `cpu_count()` workers
  e arquivos longos (`PERF-A02`), o OOM é **provável** nesta máquina.
- **Correção:**
  - um executor que detecta a morte de workers e reenvia a task. O
    `dask.distributed` faz isso de fábrica (✅ em `11`: 16/16 tasks concluídas
    depois de um SIGKILL). No loky, o executor inteiro quebra e todas as futures
    falham com `TerminatedWorkerError`;
  - um timeout por task;
  - depois de N tentativas (`KilledWorker`), marcação do arquivo como
    `error="worker died (OOM?)"`;
  - limite de workers pela memória (`PAR-04`).

### PAR-02 · P0 · ✅ Uma exceção descarta tudo e vaza processos

- `pool.map` é tudo ou nada.
- O pool não é gerenciado (nem `with`, nem `try/finally`), então os processos
  ficam vivos depois do erro. Num servidor, isso acumula processos a cada falha.
- **Correção:**
  - captura de erros **por arquivo** dentro do worker (`LOG-A01`);
  - o executor sempre num `with`;
  - `terminate()` em caso de erro ou cancelamento;
  - gravação incremental, para que o que foi concluído seja preservado
    (`ARQ-03`).

### PAR-03 · P1 · 🔎 Sem cancelamento nem tratamento de Ctrl-C

- No notebook, o Ctrl-C durante `pool.map` costuma deixar workers órfãos ou
  travar o kernel. A UI não tem como cancelar.
- **Correção:**
  - um `cancel_event` cooperativo, checado entre arquivos e entre janelas;
  - tratamento de `KeyboardInterrupt` que encerra o executor e fecha o lote
    corrente;
  - a retomada (`resume=True`) torna o cancelamento barato.

### PAR-04 · P1 · 🔎 Dimensionamento ingênuo

- `processes=cpu_count()` conta threads lógicas (16 aqui, com 8 núcleos físicos)
  e ignora a RAM.
- O `chunk_size` padrão (`min(len // n + 1, 20)`) mistura dois conceitos: a
  granularidade de trabalho e o tamanho do lote de gravação. O pool é criado
  mesmo para 1 chunk.
- **Correção:**
  - `n_workers="auto"` =
    `min(núcleos físicos, floor(0,7 × RAM disponível / pico medido por worker))`,
    calibrado numa janela de teste (`ARQ-03`);
  - a unidade de trabalho é o arquivo, separada do tamanho do lote de escrita;
  - `maxtasksperchild` (ou equivalente) para conter fragmentação e vazamentos de
    memória;
  - `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` e `MKL_NUM_THREADS=1` nos
    workers.

### PAR-05 · P1 · ✅ Dependência do método de start

- Com `fork` (o padrão do Linux até o Python 3.13), funções de notebook
  funcionam.
- Com `spawn` (Windows e macOS) e `forkserver` (⚠️ o padrão no Linux a partir do
  Python 3.14), as funções precisam ser importáveis. Funções de notebook e
  lambdas falham.
- Dentro de um processo com threads (a UI), `fork` pode causar deadlock (✅
  aviso reproduzido).
- **Correção:**
  - usar um executor que serializa as funções com cloudpickle e funciona em
    qualquer método de start. O `dask.distributed` faz isso (✅ lambda em
    `forkserver` no Python 3.14, em `11`);
  - nunca usar `fork` implicitamente quando houver threads;
  - testar `spawn` na CI do Linux (`TEST-08`) e rodar a CI em Windows e macOS
    (`CI-05`).

### PAR-06 · P1 · ✅ Executável PyInstaller sem `freeze_support`

- **Confirmado em 2026-12-23 nos 3 sistemas** no protótipo `R.1`
  ([13-prototipo-pyinstaller.md](13-prototipo-pyinstaller.md)): sem
  `freeze_support()`, cada worker do `distributed` (criado por `spawn` em todos
  os sistemas) reexecuta o `main` do app. No Linux e no macOS o app falha em 1 a
  2 s; **no Windows ele trava**, com 3 instâncias do `main`.
- O `app.py` da UI não chama `multiprocessing.freeze_support()`, e o build é
  `--onefile`.
- No Windows e no macOS (`spawn`), cada processo-filho reexecuta o próprio
  executável. Sem `freeze_support()` no início do `main`, cada filho tende a
  subir **outra instância do app** (servidor e navegador), um problema conhecido
  do PyInstaller.
- Com o código de hoje (`multiprocessing.Pool`), o app congelado funciona no
  Linux por acaso, porque o método padrão lá é `fork` (até o Python 3.13; no
  3.14 passa a ser `forkserver`). Com o `distributed`, que usa `spawn` em todos
  os sistemas, o Linux também falha (confirmado acima).
- **Correção:**
  - `freeze_support()` como primeira linha do `if __name__ == "__main__"`;
  - na UI, rodar os jobs pesados como subprocesso da CLI do maui (`ARQ-12`), o
    que evita multiprocessing dentro do processo web.

### PAR-07 · P1 · ✅ Arquivos temporários compartilhados entre execuções

- Os nomes são `temp_{pid}_{i}` (paralelo) e `temp_{i}` (sequencial), num
  `temp_dir` padrão compartilhado e relativo ao CWD.
- No WIP não commitado (branch `wip-dask`), o caminho `use_dask` lê **todos** os
  `.parquet` do diretório (`LOG-A05`). O código commitado usa CSV e não tem
  `use_dask`.
- Execuções concorrentes (duas abas da UI, dois notebooks) contaminam uma à
  outra (`LOG-A06`).
- **Correção:** um diretório por execução (`run_id`), nomes determinísticos por
  `file_id`, gravação atômica e o progresso registrado (`ARQ-03`).

### PAR-08 · P2 · 🔎 O processo principal é um gargalo e um ponto único de falha

- Todo o resultado volta ao processo principal, que monta tudo em memória:
  `read_csv` (`read_parquet` no WIP), `astype` e `concat`. Num servidor, isso
  ocupa a memória do processo web.
- **Correção:**
  - o processo principal só agrega lotes pequenos e grava no store;
  - para a UI, o job inteiro roda num **processo separado** do servidor web
    (subprocess), então uma falha catastrófica, mesmo um OOM do coordenador, não
    derruba a interface.

## Arquitetura de execução proposta (resumo para o plano)

```text
UI (Dash)  ──submit(config JSON)──►  maui job runner (subprocess: `maui run job.json`)
   ▲                                     │  coordenador: lê catálogo, calibra, distribui, grava store,
   │ polling progress.jsonl / status      │  escreve progress.jsonl, trata SIGTERM (cancelar)
   └─────────────────────────────────────┤
                                         ▼
                          executor dask.distributed (LocalCluster local, ou cluster remoto; ver 11)
                          N workers dimensionados por RAM, memory_limit no nanny
                          task: lote de arquivos → janelas → índices → grava a própria parte → devolve recibo
                          (opcional) estágio GPU: ver 10-gpu.md
Notebook: maui.indices.compute(...) usa o MESMO coordenador em processo (com tqdm), ou job.wait().
```

**Garantias que o plano deve exigir, cada uma com um teste dedicado:**

1. Uma falha por arquivo **não** aborta o lote e fica registrada.
2. A morte de um worker é detectada em segundos. A task é reenviada ou marcada
   como falha. Não há hang.
3. Depois de uma exceção, um cancelamento ou um Ctrl-C, **não sobram
   processos-filho**.
4. Interromper e retomar produz o mesmo resultado que uma execução direta
   (idempotência).
5. Funciona com `fork`, `spawn` e `forkserver`, com funções de notebook, em
   Linux, Windows e macOS.
6. O pico de memória fica abaixo do limite configurado.
7. Duas execuções concorrentes não interferem uma na outra.
