# 11 — Execução local, em servidor e em cluster: Dask ou não?

Legenda em [README.md](README.md). Responde à decisão 3 do README.

**Status:** decidido. O usuário delegou a escolha, com a condição de funcionar
local, em paralelo e distribuído. Tudo o que este arquivo propõe atende essa
condição: o cálculo com `dask.distributed` (§4), a consulta com DuckDB e Zarr, e
um motor distribuído substituível (§8).

**Requisito informado:** o cálculo deve rodar em três ambientes:

- local;
- num servidor de máquina única;
- num cluster, local ou remoto, de forma distribuída.

Este arquivo **substitui a escolha do executor** feita em `ARQ-03` e em
`09-paralelismo.md` (loky) e **fecha a decisão** de `ARQ-04`.

## Resposta direta

- **Sim ao Dask, mas só ao `dask.distributed` como agendador de tarefas.** O
  motor usa a API de futures (`submit`, `as_completed`, `cancel`). **Não** usa
  `dask.dataframe` como formato dos resultados.
- **O cálculo (áudio → features) é o único estágio que precisa de muitos
  processos ou máquinas.** É trivialmente paralelo por arquivo. O `distributed`
  é a única opção avaliada que:
  - roda com o mesmo código nos três ambientes;
  - nos experimentos abaixo, já entrega de fábrica as garantias de robustez de
    `09` (reexecução após a morte de um worker, isolamento do "arquivo veneno" e
    limpeza de processos).
- **Os resultados (features) cabem num disco e são consultados numa máquina
  só.** Para isso bastam Parquet e Zarr, lidos com pyarrow e agregados com
  DuckDB. O `dask.dataframe` é desnecessário aqui, e o caminho atual com ele tem
  bugs próprios (`LOG-A05`, `LOG-V22`, `PERF-V04`).
- **Para HPC há um complemento sem framework:** um modo "shard" na CLI, para job
  arrays de SLURM ou PBS (`EXE-04`).

## 1. Dois problemas que as flags `use_dask` atuais misturam

| Estágio                                         | Volume                                                                                                                        | Natureza                                                                                                                                           | Precisa de cluster?                                                                                                                                                                                                                                                                             |
| ----------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Cálculo** (áudio → índices)                   | TB de áudio, lidos uma vez                                                                                                    | Limitado por CPU: cerca de 0,39 s de CPU por minuto de áudio por núcleo hoje, ou cerca de 0,2 s com STFT única (`PERF-A05`). Paralelo por arquivo. | **Sim, para volumes grandes.** 1 TB (48 kHz, 16 bits, mono) são cerca de 173 mil minutos, ou seja cerca de 19 h de CPU. 10 TB levam cerca de **1 dia** nesta máquina com 8 workers, cerca de 3 h num servidor de 64 núcleos e menos de 1 h num cluster de 10 × 32 núcleos, se o I/O acompanhar. |
| **Consulta e visualização** (features → figura) | Escalares: cerca de 28 MB por TB a 1 min (cerca de 1,7 GB por TB a 1 s). Por bin: cerca de 0,36 GB por índice por TB a 1 min. | Leituras parciais e repetidas, em que a latência importa mais que a vazão.                                                                         | **Não.** Uma máquina com SSD resolve, e a pirâmide (`ARQ-05`) mantém as figuras pequenas.                                                                                                                                                                                                       |

## 2. Experimentos ✅

**Configuração:**

- Python 3.14 (o método de start padrão no Linux é `forkserver`),
  `dask`/`distributed` 2026.11.0 e `loky` 3.7.0, numa venv descartável do
  scratchpad;
- 4 workers e 16 tasks de 0,2 s;
- os cenários são os mesmos de `09-paralelismo.md`.

| Cenário                                                                      | `loky.get_reusable_executor`                                                                                                                                                                                                                                               | `distributed.LocalCluster` (processos)                                                                                                    |
| ---------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| Import                                                                       | 0,03 s                                                                                                                                                                                                                                                                     | 0,19 s                                                                                                                                    |
| Criação do pool                                                              | cerca de 0,01 s                                                                                                                                                                                                                                                            | 0,23 a 0,27 s                                                                                                                             |
| Tudo certo                                                                   | 16/16 em 0,88 s                                                                                                                                                                                                                                                            | 16/16 em 1,35 s                                                                                                                           |
| **Worker morto uma vez** (SIGKILL, como faz o OOM killer)                    | **0/16**. As 16 futures falham com `TerminatedWorkerError`, porque o executor inteiro quebra. Recriar e reenviar fica por nossa conta.                                                                                                                                     | **16/16**. A task é reexecutada em outro worker, de forma transparente.                                                                   |
| **Worker morto sempre na mesma task** ("arquivo veneno")                     | 0/16                                                                                                                                                                                                                                                                       | **15/16**. Só a task venenosa falha, com `KilledWorker`, depois de 3 tentativas (`distributed.scheduler.allowed-failures`).               |
| Exceção numa task                                                            | 15/16, mais o `ValueError`                                                                                                                                                                                                                                                 | 15/16, mais o `ValueError`                                                                                                                |
| Lambda ou função do `__main__` com `forkserver`                              | ok (cloudpickle)                                                                                                                                                                                                                                                           | ok (cloudpickle)                                                                                                                          |
| **Processo principal morto com SIGKILL** (por exemplo um OOM do coordenador) | **os 4 workers e 2 resource trackers ficam órfãos**, reparentados para o init. Continuavam vivos 83 s depois e só tinham sumido em cerca de 345 s, o que bate com o timeout de ociosidade do loky (300 s). Um worker no meio de uma task longa termina a task antes disso. | todos os workers terminam (o nanny detecta a morte do pai)                                                                                |
| Instalação adicional                                                         | cerca de 1 MB                                                                                                                                                                                                                                                              | cerca de 30 MB: dask, distributed, tornado, msgpack, pyyaml, jinja2, zict, etc. Tudo Python puro ou com wheels para todas as plataformas. |

**Para comparação, o `mp.Pool` atual (`09`):**

- um worker morto **trava a chamada para sempre** (`PAR-01`);
- uma exceção deixa 16 processos vivos (`PAR-02`).

**Leitura dos resultados:**

- **O loky é leve, mas a robustez fica por nossa conta.** Teríamos de escrever e
  testar reexecução, isolamento de arquivo veneno e um watchdog contra órfãos.
- **O `distributed` já entrega as garantias 2 e 3 de `09`.** Além disso traz:
  - limite de memória por worker: o nanny reinicia o worker que passa do limite,
    que é a proteção contra OOM de `PAR-04` (⚠️ testar com áudio real);
  - um dashboard opcional;
  - `resources` para controlar quantas tasks usam a GPU ao mesmo tempo
    (`GPU-02`);
  - o mesmo código para conectar num cluster remoto.
- O custo é cerca de 0,25 s de partida, 0,19 s de import (que pode ser tardio,
  dentro da função) e cerca de 30 MB.

## 3. Alternativas avaliadas

|                             | Local          | Servidor único                            | Cluster LAN ou SSH                                | HPC (SLURM, PBS)       | Kubernetes ou nuvem                   | Windows e macOS         | Peso                                         | Robustez de fábrica          |
| --------------------------- | -------------- | ----------------------------------------- | ------------------------------------------------- | ---------------------- | ------------------------------------- | ----------------------- | -------------------------------------------- | ---------------------------- |
| `mp.Pool` (atual)           | sim            | sim                                       | não                                               | não                    | não                                   | parcial (spawn)         | 0                                            | **não** (`PAR-01`, `PAR-02`) |
| loky / joblib               | sim            | sim                                       | não                                               | não                    | não                                   | sim                     | 1 MB                                         | parcial (ver §2)             |
| **dask.distributed**        | `LocalCluster` | `LocalCluster` ou scheduler compartilhado | `SSHCluster`, ou `dask scheduler` + `dask worker` | `dask-jobqueue`        | dask-kubernetes, dask-gateway, Coiled | sim                     | cerca de 30 MB                               | **sim**                      |
| Ray                         | sim            | sim                                       | sim                                               | possível, menos direto | KubeRay                               | Windows ⚠️ menos maduro | wheel de cerca de 80 MB, mais o object store | sim                          |
| Shards via CLI (job arrays) | —              | sim                                       | sim (manual)                                      | **sim, nativo**        | sim (Indexed Jobs)                    | sim                     | 0                                            | via retomada (`ARQ-03`)      |

**Por que não Ray:** faz o mesmo que o `distributed` para este caso, com 3× mais
peso, um runtime próprio e suporte a Windows menos maduro. O diferencial do Ray
(pipelines de ML, atores, object store) não é necessário aqui.

**Por que não o `dask.dataframe`:** ver as medições em §7. Em resumo:

- o resultado não é uma tabela homogênea: os índices por bin são arrays 2D
  (tempo × frequência), e em colunas `object` ficam caros e frágeis (`LOG-A02`,
  `LOG-A03`);
- a consulta cabe numa máquina (§1);
- nas consultas típicas das visualizações, o DuckDB e o Zarr foram de 3× a 30×
  mais rápidos e usaram de 3× a 10× menos memória.

## 4. Proposta (`EXE-*`)

### EXE-01 · Uma interface de executor no motor

```python
store = maui.indices.compute(cat, preset="false-color", window="60s", out=STORE,
                             executor="auto")   # "serial" | "local" | Client | "tcp://host:8786"
```

- **`"serial"`:** no próprio processo. Serve para testes, depuração com `pdb`,
  datasets minúsculos e ambientes onde não é possível criar processos.
- **`"local"`** (o `"auto"` cai aqui):
  - um `LocalCluster(processes=True, threads_per_worker=1)`, criado e fechado
    pelo próprio job (gerenciador de contexto);
  - `n_workers` e `memory_limit` calculados a partir da calibração (`ARQ-03`);
  - `dashboard_address=None` por padrão.
- **`Client` ou endereço:** um cluster criado pelo usuário (SSH, SLURM via
  dask-jobqueue, Kubernetes, Coiled). O maui não cria clusters remotos; a
  documentação traz receitas para cada caso.
- **O motor usa só `submit`, `as_completed` e `cancel`.** Nenhuma coleção dask.
- O `import distributed` é tardio, dentro da função, para que o `import maui`
  continue rápido (`PERF-I*`).
- **`distributed` vira dependência do core**, porque é o executor padrão. Hoje o
  `pyproject` já declara `dask` e `distributed`. O que muda é o uso.

### EXE-02 · Unidade de trabalho e gravação distribuída

- **Task = lote de arquivos**, com alvo de cerca de 1 a 5 min de CPU por task:
  - arquivos curtos são agrupados;
  - arquivos muito longos são divididos em faixas de offset.
- **Cada task grava a sua própria parte no store**, de forma atômica
  (`scalars/part-<task_id>.parquet` e a parte por bin equivalente), e devolve ao
  coordenador só um recibo pequeno: `task_id`, arquivos, número de janelas,
  erros e tempos.
  - O coordenador grava o manifest e o `progress.parquet`.
  - **A atomicidade vem do commit no manifest, não de `rename`.** Object storage
    (S3, GCS, MinIO) não tem `rename` atômico. Por isso:
    - cada tentativa grava a parte com um nome único
      (`part-<task_id>-<attempt>`);
    - a parte só passa a fazer parte do store quando o coordenador a registra no
      manifest, numa escrita condicional. O S3 tem escritas condicionais
      (`If-None-Match`/`If-Match`) desde 2024 ⚠️ conferir nos outros provedores;
    - partes órfãs de tentativas que falharam são apagadas por `store.vacuum()`.
    - Funciona igual em disco local e em object storage, e é o mesmo modelo do
      Iceberg e do Delta Lake (§8).
  - **Isso muda `ARQ-03`**, que dizia "só o processo principal grava". Num
    cluster, fazer os arrays por bin passarem pelo scheduler seria o gargalo de
    `PAR-08`.
- **O `task_id` é determinístico:** hash dos `file_id`, das faixas de offset
  (início e fim de cada trecho, para arquivos longos divididos em várias tasks)
  e da config. Reexecutar uma task (retry do `distributed` ou retomada)
  sobrescreve a mesma parte; faixas diferentes do mesmo arquivo têm ids
  diferentes e não se sobrescrevem. **A idempotência é obrigatória,** porque o
  `distributed` pode executar uma task duas vezes.
- **`store.compact()`** junta as partes pequenas no fim e gera os níveis da
  pirâmide (`ARQ-05`). Também pode rodar como tasks, uma por sítio e período.

### EXE-03 · Storage acessível a todos os workers

- **Local e servidor:** disco local.
- **Cluster:**
  - storage compartilhado (NFS, Lustre ou GPFS no HPC, SMB) ou object storage
    (S3, GCS, MinIO), acessado por URLs `fsspec`, tanto na entrada de áudio
    quanto na saída do store;
  - o `soundfile` lê objetos file-like (⚠️ medir o desempenho de leitura por
    range request no S3, e documentar que o ideal é rodar os workers perto dos
    dados).
- **Portabilidade de caminhos:**
  - o catálogo guarda uma **raiz nomeada** mais o caminho relativo (o `file_id`
    de `ARQ-01` já usa o caminho relativo);
  - `compute(..., roots={"campanha2025": "/mnt/nfs/campanha2025"})` mapeia cada
    raiz no ambiente de execução;
  - assim a UI, o servidor e os workers podem montar o mesmo dado em caminhos
    diferentes.

### EXE-04 · Modo shard para HPC, sem cluster Dask

```text
maui indices catalog.parquet --preset false-color --out STORE --shard 7/200
maui store finalize STORE        # aponta tasks faltantes e compacta
```

- Particiona as tasks de `EXE-02` de forma determinística. Cada job grava as
  suas partes, e as tasks com falha são refeitas pela retomada.
- Funciona com:
  - `sbatch --array=0-199` (SLURM) ou PBS;
  - Indexed Jobs do Kubernetes;
  - vários PCs de um laboratório que compartilham um disco.
- **Lock e commit:** os shards de uma execução compartilham o mesmo `run_id` e o
  lock do store é por `run_id`, então eles rodam ao mesmo tempo; uma execução
  com outro `run_id` é recusada. Cada task faz commit da própria entrada no
  manifest de forma atômica, sem reescrever o manifest inteiro (contrato em
  `12-plano.md`, `F5.5`).
- Reaproveita `EXE-02` inteiro: só muda quem distribui as tasks. É a opção mais
  robusta para HPC, porque o scheduler do cluster cuida de filas, limites e
  reexecução.

### EXE-05 · Consulta e visualização numa máquina só

- `store.scalars(columns, filters, start, end)` usa `pyarrow.dataset`.
- **`store.aggregate(by, indices, agg)` usa DuckDB (core)** (recomendação):
  - group-by fora da memória, multithread, com spill em disco;
  - lê Parquet local ou do S3;
  - roda embutido, sem servidor; o wheel tem 38 MB;
  - substitui o `dask.dataframe` no único caso em que ele ajudaria (agregar
    centenas de milhões de linhas a escalas finas).
  - O Polars é igualmente viável; o importante é escolher um só.
- Por bin: fatias do Zarr e a pirâmide (`ARQ-04`, `ARQ-05`).
- `store.to_dask()` e `store.to_xarray()` (o xarray como extra) são
  conveniências para usuários avançados.
- **Limite assumido:** se as features em si não couberem no disco de uma máquina
  (algo como petabytes de áudio), isso fica fora do escopo.

### EXE-06 · Perfis de deploy

| Ambiente                           | Executor                                                                                                        | Storage                                         | Quem cria o cluster  |
| ---------------------------------- | --------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- | -------------------- |
| Notebook ou script no laptop       | `"local"` (auto)                                                                                                | disco local                                     | o maui, por job      |
| UI desktop                         | `"local"`, dentro do subprocesso do job (`ARQ-12`)                                                              | workspace em `platformdirs.user_data_dir`       | o maui               |
| UI em servidor único, multiusuário | um scheduler Dask de longa duração, compartilhado, criado pela **aplicação**; cada job conecta como um `Client` | storage do servidor                             | a aplicação          |
| Cluster numa rede local            | `dask scheduler` mais `dask worker` em cada máquina, ou `SSHCluster`                                            | NFS ou SMB, com mapeamento de raízes (`EXE-03`) | o usuário ou o admin |
| HPC                                | `dask-jobqueue` (interativo) ou shards via job array (`EXE-04`)                                                 | Lustre ou GPFS                                  | o usuário            |
| Nuvem ou Kubernetes                | dask-kubernetes, dask-gateway ou Coiled                                                                         | S3 ou GCS                                       | o admin              |

**Nesta máquina** (8 núcleos físicos, 14 GiB, cerca de 7 GiB livres):
`LocalCluster` com 6 a 8 workers e `memory_limit` em torno de 1 GB cada. Com
leitura por janela (`ARQ-02`), o pico por worker deve ficar em poucas centenas
de MB (⚠️ medir na calibração).

### EXE-07 · Riscos e pontos a confirmar

- **PyInstaller e `distributed`** ⚠️, a prototipar cedo, porque é o maior risco
  do desktop:
  - **Resultado (2026-12-23, `R.1`):** ✅ em Linux, Windows e macOS, `--onedir`
    e `--onefile` passam nas 7 verificações, sem ajuste no PyInstaller (os hooks
    de `dask` e `distributed` já coletam os YAMLs). O plano B (loky) não é
    necessário. Ponto de atenção: no macOS congelado, reiniciar um worker morto
    custa cerca de 15 s ⚠️. Detalhes em
    [13-prototipo-pyinstaller.md](13-prototipo-pyinstaller.md).
  - os workers nascem por `spawn` a partir do executável congelado, o que exige
    `freeze_support`;
  - os arquivos YAML de configuração do dask precisam ser coletados no bundle.
  - **Plano B (aceito pelo usuário):** a interface de `EXE-01` permite
    acrescentar um backend loky, com retry e watchdog próprios, só para o
    bundle, se o `distributed` se mostrar inviável nele. O protótipo decide; o
    plano registra o resultado.
- **Rede:**
  - o `LocalCluster` abre portas TCP em 127.0.0.1, o que pode disparar o diálogo
    de firewall no Windows e no macOS (⚠️ confirmar);
  - num servidor, as portas devem ser aleatórias (o padrão do `LocalCluster`) e
    sem dashboard.
- **Segurança:** um scheduler exposto na rede executa qualquer pickle recebido.
  Em servidor e cluster, ele deve ficar restrito a localhost ou rede privada, ou
  usar TLS (`distributed.security`). Isso é responsabilidade de quem faz o
  deploy, e a documentação deve dizer isso explicitamente.
- **Ambientes:**
  - o cliente, o scheduler e os workers precisam das mesmas versões de Python e
    dos pacotes (uma imagem de container, um `conda-pack` ou um `uv` lock);
  - o `distributed` fixa a versão exata do `dask`, então os dois são atualizados
    juntos.
- **`dask-jobqueue`:** o último release é de 2024-08 (0.9.0) ⚠️, a conferir. O
  modo shard (`EXE-04`) cobre o HPC de qualquer forma.
- **Idempotência das tasks:** é pré-requisito (`EXE-02`). Um teste deve matar um
  worker no meio da gravação de uma parte e verificar que o store final fica
  íntegro.

## 5. De onde vem cada garantia de `09-paralelismo.md`

| Garantia                                                              | Fonte                                                                                                         |
| --------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| 1. Uma falha por arquivo não aborta o lote                            | o código do maui (try/except por arquivo dentro da task e registro no recibo)                                 |
| 2. A morte de um worker é detectada, sem hang                         | o `distributed` (retry, depois `KilledWorker`), ✅                                                            |
| 3. Não sobram processos-filho                                         | o `distributed` (nanny e `close()`), ✅. O job runner (`ARQ-12`) encerra o cluster ao receber SIGTERM.        |
| 4. Retomar dá o mesmo resultado                                       | o maui (`task_id` determinístico, commit no manifest e `progress`)                                            |
| 5. `fork`, `spawn`, `forkserver` e notebook em Linux, Windows e macOS | o `distributed` (cloudpickle, spawn por padrão), ✅ com lambda em `forkserver`; ⚠️ falta a matriz de SO na CI |
| 6. O pico de memória fica abaixo do limite                            | o maui (janelamento e calibração) mais o `memory_limit` do nanny                                              |
| 7. Execuções concorrentes não interferem                              | o maui (store e workdir por job, lock no diretório)                                                           |

## 6. O que fazer com o trabalho não commitado (`use_dask`)

- Manter `dask` e `distributed` no `pyproject.toml`.
- **Não publicar as flags `use_dask`** (`UX-15`). O caminho com `dask.dataframe`
  dá lugar a `EXE-01` e `EXE-05`.
- Até a nova arquitetura existir, o working tree atual serve de referência: um
  `git stash` ou um branch `wip-dask`.

## 7. Por que não ficar com o `dask.dataframe`? (medido ✅)

**A pergunta é justa.** O `dask.dataframe` já está no working tree, e também
roda em cluster. A diferença está no tipo de dado e na forma de acesso que as
visualizações precisam.

**Benchmark:**

- **Ambiente:** dask 2026.11.0, pandas 3.1.2, pyarrow 27, duckdb 2.0.1 e zarr
  3.4.2, em Python 3.14 nesta máquina. Os dados são sintéticos e ficam no
  scratchpad.
- **Dados escalares:** 20 milhões de linhas (3 sítios × 77 dias a janelas de 1
  s, o equivalente a cerca de 2 TB de áudio nessa escala), com 10 índices
  float32, em Parquet particionado por sítio (1 GB).
- **Dados por bin:** 1 sítio × 1 ano a 1 min, ou seja 525.600 janelas × 256 bins
  float32 (538 MB por índice). Gravados de duas formas: como coluna de lista no
  Parquet, que é o que as colunas de arrays viram hoje, e como array 2D no Zarr.
- **Medição:** cada caso roda num processo separado. O tempo inclui o import da
  biblioteca (0,33 s no `dask.dataframe`, 0,05 s no duckdb e 0,17 s no zarr),
  porque é o que o usuário e a UI pagam a cada chamada.

| Consulta (o que a visualização pede)                                           | pandas + pyarrow                   | `dask.dataframe`                                    | DuckDB / Zarr              |
| ------------------------------------------------------------------------------ | ---------------------------------- | --------------------------------------------------- | -------------------------- |
| **S1.** Diel: média e mediana de um índice por sítio × hora, sobre 20 M linhas | 2,93 s · 1,8 GB                    | 5,70 s · 2,5 GB                                     | **DuckDB 0,21 s · 0,5 GB** |
| **S2.** Uma semana de um sítio, 3 colunas (filtro na leitura)                  | **0,03 s · 0,2 GB**                | 1,02 s · 1,6 GB                                     | DuckDB 0,08 s · 0,2 GB     |
| **P1.** Um dia × todos os bins (o zoom do false-color)                         | 0,08 s · 0,4 GB (lista no Parquet) | 0,95 s · 2,2 GB                                     | **Zarr 0,10 s · 0,13 GB**  |
| **P2.** Uma faixa de frequência (40 bins) do ano inteiro                       | 1,77 s · 3,5 GB                    | 1,66 s · 2,2 GB                                     | **Zarr 0,23 s · 0,3 GB**   |
| **P3.** Média diária por bin do ano (um nível da pirâmide, 365 × 256)          | —                                  | 2,60 s · 3,3 GB, com `map_partitions` escrito à mão | **Zarr 0,73 s · 0,45 GB**  |

**O que os números mostram:**

1. **O formato pesa mais que o motor.** Com os índices por bin numa coluna de
   lista, qualquer recorte de frequência obriga a ler todas as linhas inteiras e
   a fazer `np.stack` de arrays Python. P2 custa 2 a 3,5 GB para devolver 84 MB.
   No Zarr, o mesmo recorte lê só os chunks necessários. O `dask.dataframe` não
   muda isso, porque ele paraleliza a leitura, mas lê o mesmo formato.
2. **O `dask.dataframe` não tem operações para arrays por linha.** A média por
   bin (P3) precisou de uma função `map_partitions` própria, com metadados
   declarados à mão. É o mesmo tipo de código que hoje tem bugs no caminho do
   false-color (`LOG-V22`). No Zarr, é um loop de 6 linhas.
3. **Para os escalares, o DuckDB é cerca de 27× mais rápido que o dask e usa 5×
   menos memória** (S1). A mediana exata por grupo, que é o padrão do diel, é
   cara no dask. Nos filtros simples (S2), o `dask.dataframe` só soma overhead:
   1,0 s contra 0,03 s no pandas puro.
4. **Memória numa máquina de 14 GB:** o dask ficou entre 1,6 e 3,3 GB em todas
   as consultas, porque carrega várias partições em paralelo, com 16 threads. Na
   UI, isso acontece a cada interação e em cada sessão.
5. **A vantagem real do `dask.dataframe` é distribuir o processamento quando os
   dados não cabem numa máquina.** Não é o caso das features: mesmo 10 TB de
   áudio a 1 s geram cerca de 17 GB de escalares (§8.2), que o DuckDB agrega
   fora da memória numa máquina só.
6. **A API também pesa:** as funções devolveriam objetos preguiçosos
   (`dd.DataFrame`), com `.compute()` espalhado pelo código, e os erros
   apareceriam longe da causa (`UX-15`).

**Conclusão (decidida em 2026-12-23):**

- o Dask fica no projeto **onde ele é forte**: agendar e reexecutar tarefas de
  cálculo, local ou em cluster (§2);
- os dados ficam **no formato que as consultas pedem**: tabelas em Parquet,
  consultadas pelo DuckDB, e arrays tempo × frequência no Zarr;
- quem quiser trabalhar com `dask.dataframe` tem `store.to_dask()`, que é uma
  linha: `dd.read_parquet(<partes commitadas no manifest>)`. Não se lê o
  diretório `scalars/` inteiro, porque até o `store.vacuum()` ele pode ter
  partes de tentativas que falharam; o mesmo vale para as consultas do DuckDB.

**Limite da medição:** os dados são sintéticos e uniformes, e o benchmark rodou
numa máquina só, em SSD. Os números absolutos variam com a compressão real dos
índices e com o disco. As proporções entre as opções devem se manter (⚠️ repetir
com um store real na implementação, no `TEST-09`).

## 8. E quando os dados precisarem ficar em várias máquinas? (escalar o produto)

**Resposta curta:** a proposta já comporta isso. Escalar os dados não depende de
trocar o formato nem a API, e sim de **onde os arquivos ficam** e de **qual
motor executa cada consulta**. As duas coisas são substituíveis se três regras
forem seguidas desde já (§8.4).

### 8.1 "Distribuir os dados" são três problemas diferentes

| Problema                                                                  | Exemplo no produto                                                                    | Solução                                                                                                                                                                                                                                                                               | Precisa de um motor de consulta distribuído?                                                              |
| ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| **A. Os dados não cabem no disco de uma máquina**                         | muitos projetos, PB de áudio                                                          | **object storage** (S3, GCS, MinIO ou Ceph no laboratório). Parquet e Zarr são formatos feitos para isso: qualquer número de máquinas lê o mesmo store pela rede (`EXE-03`).                                                                                                          | **não**. O armazenamento fica distribuído, e cada consulta continua lendo só as partições de que precisa. |
| **B. Muitos usuários consultando ao mesmo tempo**                         | a UI web com centenas de sessões                                                      | **escala horizontal**: N réplicas sem estado do serviço de consulta, cada uma com DuckDB e Zarr lendo o object storage, com cache local. Tiles da pirâmide via CDN.                                                                                                                   | **não**. São muitas consultas pequenas, não uma consulta gigante.                                         |
| **C. Uma única consulta precisa varrer mais do que uma máquina processa** | estatística global sobre todos os projetos a 1 s; reprocessar tudo com um índice novo | (1) **pré-agregações** calculadas no próprio cálculo distribuído (pirâmide, rollups por hora e dia), para que a consulta leia o resumo; (2) quando ainda assim não bastar, um **motor distribuído sobre os mesmos arquivos**: `dask.dataframe`/`xarray`+`dask.array`, Spark ou Trino. | **sim, só aqui**, e sem migrar dados                                                                      |

**A pergunta anterior volta aqui:** o `dask.dataframe` faz sentido **como motor
do caso C**, sobre o mesmo Parquet. Ele não serve como o tipo que a API devolve,
nem como o motor padrão das consultas interativas (§7).

### 8.2 Quando uma máquina deixa de bastar (estimativas)

Os volumes de features usam as razões de §1. A coluna "uma consulta típica"
assume partições por projeto, sítio e data.

| Áudio total | Escalares a 1 min | Escalares a 1 s     | Por bin, por índice, a 1 min               | Uma consulta típica (1 sítio, 1 mês) | Varredura global                              |
| ----------- | ----------------- | ------------------- | ------------------------------------------ | ------------------------------------ | --------------------------------------------- |
| 10 TB       | cerca de 0,3 GB   | cerca de 17 GB      | cerca de 3,6 GB                            | MB                                   | uma máquina (DuckDB)                          |
| 100 TB      | cerca de 3 GB     | cerca de 170 GB     | cerca de 36 GB                             | MB                                   | uma máquina grande, ou rollups                |
| 1 PB        | cerca de 28 GB    | **cerca de 1,7 TB** | cerca de 360 GB (**cerca de 22 TB a 1 s**) | MB                                   | **rollups, ou um motor distribuído (caso C)** |

- Com partição e pirâmide, **o custo de uma consulta interativa não cresce com o
  tamanho total**, só com a fatia pedida. É por isso que os casos A e B resolvem
  a maior parte do produto.
- O caso C aparece perto de 1 PB a escalas finas, em análises globais. Nesse
  ponto, a resposta é um motor distribuído sobre os mesmos arquivos.

### 8.3 Arquitetura do produto em escala (alvo, não para agora)

```text
                 áudio (object storage)
                        │
   ┌────────────────────▼────────────────────┐
   │ cálculo distribuído: cluster Dask / k8s │  EXE-01..04: tasks idempotentes,
   │ (índices + pirâmide + rollups)          │  commit no manifest
   └────────────────────┬────────────────────┘
                        ▼
         store de features (object storage)
         Parquet (escalares, rollups) · Zarr (por bin, pirâmide)
         manifest / catálogo de tabelas
          │                 │                      │
          ▼                 ▼                      ▼
   serviço de consulta   tiles PNG (CDN)    análise pesada (caso C)
   N réplicas sem estado                   dask.dataframe / xarray+dask /
   (DuckDB + Zarr + cache)                 Spark / Trino sobre os mesmos arquivos
          │
          ▼
       UI web (maui-software-ui, modo servidor)
```

- **A lib entrega:** o formato do store, o motor de cálculo, os motores de
  consulta e os rollups.
- **O produto entrega:** o serviço de consulta, a autenticação, os tenants e a
  infraestrutura (decisão 7).

### 8.4 O que precisa ser decidido já, para não fechar portas (barato agora, caro depois)

1. **Formatos abertos e documentados como contrato:** Parquet e Zarr com um
   schema versionado, e nada de pickle nem de colunas `object`. É o que permite
   trocar de motor sem migrar dados.
2. **O store aceita URLs `fsspec` desde a primeira versão** (`EXE-03`). Os
   testes rodam também contra um object storage local (MinIO ou `moto`) na CI.
3. **Commit pelo manifest, não por `rename`** (`EXE-02`, atualizado acima). Sem
   isso, o writer não funciona em S3.
4. **Layout de partições pensado para multi-tenant:**
   - partições hive `project=/site=/date=` (o `project` é novo em relação a
     `ARQ-04`);
   - arquivos entre cerca de 128 MB e 1 GB, mantidos por `store.compact()`;
   - IDs globais (`file_id` inclui o projeto e a raiz).
5. **Zarr preparado para object storage:** chunks alinhados ao acesso (tempo ×
   todos os bins, como em `ARQ-04`), mais o codec de _sharding_ do Zarr v3, para
   não gerar milhões de objetos pequenos.
6. **Rollups e pirâmide como saída do cálculo:** são calculados nas tasks
   distribuídas, e não sob demanda na consulta (`ARQ-05`).
7. **Motor de consulta atrás da API do store:**
   - `store.scalars()`, `store.aggregate()` e `store.spectral()` devolvem
     pandas, numpy ou Arrow, nunca um tipo do motor;
   - internamente, `engine="duckdb"` (padrão) ou `engine="dask"`, que usa
     `dask.dataframe` e `xarray`+`dask.array` sobre os mesmos arquivos, com um
     `Client`, para o caso C;
   - o segundo motor só é implementado quando o produto precisar. A interface
     existe desde já.
8. **Formato de tabela transacional (avaliar na fase do produto):**
   - o manifest próprio do store segue o modelo de snapshots com commit atômico,
     para que migrar para o **Delta Lake** (`deltalake`/delta-rs) ou para o
     **Apache Iceberg** (`pyiceberg`) seja mecânico;
   - esses formatos trazem escritores concorrentes, histórico de versões,
     evolução de schema e leitura nativa pelo DuckDB, Spark, Trino e dask;
   - para o Zarr, o equivalente transacional é o **Icechunk** ⚠️ (maturidade a
     avaliar).
   - **Não recomendo começar por eles:** acrescentam dependências e conceitos
     antes de existir a necessidade. Mas o desenho não deve impedir a troca.

### 8.5 Riscos

- **Latência do object storage:** dezenas de ms por requisição. O serviço de
  consulta precisa de cache local, ou o DuckDB com cache de objetos, e de chunks
  grandes. Ler áudio direto do S3 no cálculo exige leitura sequencial em blocos
  grandes (⚠️ medir, como em `EXE-03`).
- **Custo de egress na nuvem:** o cálculo e a consulta devem rodar na mesma
  região do bucket.
- **Escritores concorrentes no mesmo store:** dois jobs do mesmo projeto. Hoje a
  proposta é um lock por store (`08` §5). Em escala, o commit condicional no
  manifest resolve, ou o Delta/Iceberg.
