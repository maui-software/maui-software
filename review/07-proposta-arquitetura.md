# 07 — Proposta de arquitetura e novas funcionalidades

Este documento é uma **proposta**: o agente de planejamento deve tratá-lo como
ponto de partida. As decisões do usuário de 2026-12-23 já estão incorporadas
(ver a seção "Decisões" do [README.md](README.md)); o que ainda estiver marcado
**[decisão]** continua em aberto. Os números citados vêm de
`02-performance-escala.md`.

## 1. Princípios

1. **Nunca copiar o áudio.** Nada de WAVs segmentados em disco: as janelas são
   lidas por offset, direto do arquivo original.
2. **Quatro camadas separadas:**
   - **catálogo**: os arquivos e seus metadados;
   - **cálculo**: áudio → features;
   - **store**: features persistidas;
   - **visualização**: features → figura.
3. **Memória limitada por configuração, não pelo tamanho do dataset:**
   - os workers são dimensionados pela RAM;
   - as figuras são dimensionadas pela **tela**, não pelo número de linhas.
4. **Tudo incremental, idempotente e retomável:** IDs determinísticos, gravação
   atômica e retomada após uma queda.
5. **O pandas continua sendo a interface para tabelas pequenas:** catálogo,
   índices escalares e resultados agregados. 1 TB de áudio gera cerca de 30 MB
   de escalares a 1 min. Os arrays grandes (índices por bin) ficam fora da
   memória.
6. **Falha por arquivo nunca derruba o lote:** os erros são registrados,
   resumidos e reprocessáveis.
7. **Quebra limpa, ainda em 0.x (decidido):**
   - a API nova sai na **0.3.0**, sem fachadas legadas;
   - a tabela da §3 vira o guia de migração;
   - antes dela, uma **0.2.8** só com hotfixes (Fase 0 do README), para os
     usuários atuais e para a UI;
   - a 1.0 só vem quando a API estabilizar, depois de a UI ter sido migrada e de
     um ciclo de uso real.

## 2. Layout de módulos sugerido

```text
maui/
  schema.py         # nomes canônicos de colunas e dtypes (UX-04)
  errors.py         # MauiError e subclasses; MauiWarning (UX-05)
  formats/          # (era files_metadata) parser compilado, templates {tag}, YAMLs embutidos
  catalog/          # scan incremental, cobertura/gaps, amostragem
  audio/            # leitura (soundfile), janelamento, canal, reamostragem
  indices/          # registro, presets, configs, motor de execução, writer, retomada
  store/            # IndexStore: Parquet (escalares) + Zarr (por bin) + pirâmide
  viz/              # plots: _prepare (puro) + render; false-color; tema
  eda/              # resumos e relatório PDF (extra [report])
  samples/          # datasets via pooch; Xeno-canto v3 (extra [samples])
  testing.py        # gerador de dataset sintético (TEST-07)
  cli.py            # `maui ...` (ARQ-08)
# os módulos antigos (maui.io, maui.files_metadata, maui.acoustic_indices, maui.utils, maui.visualizations)
# saem na 0.3.0; o guia de migração (§3) mapeia cada função
```

---

## ARQ-01 · Catálogo de arquivos (substitui `io.get_audio_info`)

```python
cat = maui.catalog.scan(
    paths=["/mnt/hdd/campanha2025"],
    format_name="LEEC_FILE_FORMAT",       # ou "auto", ou um FileNameParser
    extensions=("wav", "flac", "mp3"),    # sem distinção de caixa
    recursive=True,
    read_header=True,                     # soundfile.info: sr, channels, frames, subtype
    n_threads=16,                         # I/O-bound → threads
    tz="America/Sao_Paulo",               # timestamps tz-aware (AudioMoth grava em UTC)
    existing="catalog.parquet",           # incremental: só reprocessa arquivos novos ou alterados (size, mtime)
    on_error="collect",
)
cat.df        # schema canônico, 1 linha/arquivo
cat.errors    # arquivos não parseados ou ilegíveis, com o motivo
cat.to_parquet("catalog.parquet")
cat.coverage(by=["landscape", "channel"], tolerance="1s")  # intervalos, gaps, overlaps
```

**Schema canônico do catálogo:**

- identificação: `file_id` (hash estável do projeto, da raiz e do caminho
  relativo a ela, para que dois `audio/001.wav` em raízes diferentes não
  colidam), `root` (nome da raiz) e `rel_path`. O caminho absoluto é resolvido
  por ambiente com `roots={...}`, de modo que a UI, o servidor e os workers do
  cluster podem montar o dado em lugares diferentes (`EXE-03`);
- tags do formato (`landscape`, `channel`, ...), com os tipos aplicados;
- tempo: `start` e `end` (tz-aware), `duration`;
- áudio: `sample_rate`, `channels`, `frames`, `subtype`;
- arquivo: `size`, `mtime`.

**Parser de nomes** (resolve `LOG-M01` a `M05` e `PERF-M01`):

- templates com placeholders `{tag}`, compilados uma vez em grupos nomeados, com
  `fullmatch` e cast pelo `type`;
- `timestamp` montado genericamente a partir de `date_format`/`time_format`, sem
  caso especial;
- formatos embutidos: LEEC, AudioMoth (`YYYYMMDD_HHMMSS`), Song Meter
  (`PREFIX_YYYYMMDD_HHMMSS`), mais `list_formats()` e `"auto"`;
- o template antigo continua aceito, com um warning.

**Nova visualização:** `viz.recording_coverage_plot(cat, by="landscape")`. É uma
linha do tempo por sítio mostrando os períodos com gravação, os gaps e os
overlaps. É o primeiro controle de qualidade que se faz em TB de dados, e hoje
não existe.

## ARQ-02 · Leitura e janelamento de áudio (substitui `maad.sound.load` e `utils.segment_audio_files`)

```python
for win in maui.audio.iter_windows(path, window="60s", hop=None, channel="mix"|0|1,
                                   dtype="float32", align="clock", last="drop"|"pad"|"keep",
                                   target_sr=None):
    win.start   # timestamp absoluto da janela
    win.samples # np.ndarray float32
    win.sr
```

- Usa `soundfile.SoundFile` com `seek` e `read(frames)`, então a memória fica em
  O(janela), não O(arquivo). Resolve `PERF-A01` e `PERF-U01`.
- `align="clock"` alinha as janelas às fronteiras do relógio (por exemplo cada
  minuto cheio). Isso é essencial para combinar arquivos que começam em `:00:03`
  e para que o false-color de sítios diferentes fique alinhado.
- O tratamento da última janela é explícito (`LOG-U06`).
- Mistura de taxas de amostragem: ou erro por grupo, ou `target_sr` com
  `scipy.signal.resample_poly` (`LOG-A09`).
- Canal configurável (`LOG-A08`). Lê WAV (PCM, float e extensible), FLAC, OGG e
  MP3 (`LOG-U05`, `UX-18`).
- Escalas finas (0,2 s): as janelas saem do mesmo bloco lido. Opcionalmente, um
  único STFT do bloco maior pode ser fatiado em sub-janelas, o que corta a maior
  parte do overhead de 6× medido.

## ARQ-03 · Motor de cálculo retomável (substitui o núcleo de `calculate_acoustic_indices`)

```python
store = maui.indices.compute(
    cat,                                   # Catalog ou DataFrame com file_path/start
    indices=maui.indices.presets.FALSE_COLOR,  # ou lista de funções registradas
    window="60s",
    out="/mnt/nvme1/stores/campanha2025",  # obrigatório para jobs grandes (PERF-G02)
    n_workers="auto",                      # min(núcleos físicos, RAM_livre*0.7 / pico_medido)
    resume=True,
    on_error="record",
    progress=True,
)
```

- **Unidade de trabalho = um lote de arquivos**, com alvo de 1 a 5 min de CPU
  por task (`EXE-02`). Todas as janelas de um arquivo ficam na mesma task, o que
  amortiza o `open` e o seek. Arquivos muito longos são divididos em faixas de
  offset.
- **Executor:** `dask.distributed`, só a API de futures (decidido; análise e
  experimentos em [11-execucao-distribuida.md](11-execucao-distribuida.md),
  `EXE-01`):
  - `executor="auto" | "serial" | "local" | Client | endereço`, com o mesmo
    código no laptop, no servidor e no cluster;
  - serializa com cloudpickle, então funções de notebook e lambdas funcionam
    (`UX-07`);
  - o número de tasks em voo é limitado (backpressure), o progresso vem de
    `as_completed` com `tqdm` e ETA, e os workers rodam com `OMP_NUM_THREADS=1`.
- **Calibração:** antes de começar, uma janela de teste mede o pico de memória e
  o tempo. O motor imprime uma estimativa de tempo total e de disco e checa o
  espaço livre.
- **Writer** (revisto em `EXE-02`):
  - **cada task grava a sua própria parte** com nome único, e ela só fica
    visível depois de um commit no manifest (não `rename`, que não é atômico em
    object storage), com nome derivado de um `task_id` determinístico (arquivos,
    faixas de offset e config), o que torna as tasks idempotentes. O coordenador
    só recebe recibos pequenos e grava o manifest e o progresso;
  - `store.compact()` junta as partes no fim;
  - os escalares vão para o Parquet e os índices por bin para o Zarr (`ARQ-04`);
  - um `progress.parquet` registra `file_id`, `status`, `n_windows`, `error` e
    `elapsed`.
  - `resume=True` pula os `file_id` concluídos. Interromper com Ctrl-C ou uma
    queda de energia perde no máximo o lote em andamento (`LOG-A01`, `LOG-A05`,
    `LOG-A06`, `PERF-A03`).
- **Resultado por linha:** a inferência de tipos é feita na montagem (`LOG-A02`,
  `LOG-A03`). Linhas com falha ficam com `error` preenchido e os índices em NaN.
- **Proveniência no manifest do store:** versões do maui e do maad, configs de
  STFT, janela, canal, hash do catálogo e data (`UX-17`).
- **Compatibilidade, só durante a transição:** enquanto as duas APIs convivem em
  `development` (até `F4.6` do plano), `calculate_acoustic_indices(df, ...)`
  pode virar um wrapper que roda `compute` num store temporário e devolve um
  `pd.DataFrame`. A 0.3.0 sai sem esse wrapper (sem fachadas legadas, item 7
  acima); quem usa a função migra para `indices.compute` (tabela da §3).

## ARQ-04 · Store de features

**Layout proposto:**

```text
store/
  manifest.json        # versão do schema, proveniência, definição dos índices, freq_hz por grupo, janela
  progress.parquet
  scalars/             # dataset Parquet, partições hive por project/site/date; 1 linha por janela (11 §8.4)
  spectral.zarr/       # por site: {indice}[n_windows, n_bins] float32, chunks (4096, n_bins); time[n_windows] int64 ns; freq_hz[n_bins]
  pyramid.zarr/        # níveis agregados para o false-color (ARQ-05)
```

**API:**

- `store.scalars(columns=None, filters=[("site","=","X")], start=None, end=None) -> pd.DataFrame`,
  usando `pyarrow.dataset` com filtros aplicados na leitura.
- `store.spectral(index, site, start, end) -> SpectralSlice(times, freqs_hz, values)`.
- `store.aggregate(by=["site", "date", "hour"], indices=[...], agg="median")`,
  executado pelo **DuckDB** (core; fora da memória, com spill em disco, lendo
  Parquet local ou do S3; `EXE-05`).

**Tamanhos (1 TB de áudio a 1 min, 512 bins):** escalares cerca de 28 MB;
índices por bin cerca de 0,36 GB por índice em float32, antes da compressão.

**Motor fora da memória (decidido: opção A, com o Dask só como executor).**
Alternativas avaliadas:

| Opção                                                 | Prós                                                                                                            | Contras                                                                                                                                                  |
| ----------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **A. Parquet + Zarr com API própria (escolhida)**     | dependências leves; acesso aleatório a fatias de tempo × frequência; agregações via DuckDB; previsível em 14 GB | mais código no maui (o writer e o leitor de fatias)                                                                                                      |
| B. xarray + Zarr                                      | dimensões rotuladas (`time`, `freq`) combinam com espectros; `resample` temporal pronto                         | dependência extra; curva de aprendizado para o usuário final                                                                                             |
| C. dask.dataframe em tudo (o caminho do working tree) | um paradigma só                                                                                                 | ruim para arrays por bin em colunas `object`; nesta implementação faz 3 passadas e acaba trazendo tudo à memória (`PERF-V04`); erros difíceis de depurar |

- O Dask continua no projeto, mas **como agendador do cálculo** (`ARQ-03`,
  `EXE-01`), não como formato dos dados.
- `store.to_dask()` e `store.to_xarray()` existem como saídas de conveniência; o
  xarray fica num extra.
- **Python 3.11:** o zarr mais recente (3.4) exige ≥3.12, e a última versão para
  3.11 é a 3.1.6. Usar `zarr>=3.1` e testar as duas pontas (`DEP-06`).
- Os caminhos do store aceitam URLs `fsspec` (S3, GCS, NFS), para uso em cluster
  (`EXE-03`).

## ARQ-05 · False-color em escala: pirâmide e renderização raster

1. **Pirâmide:**
   - `maui.viz.build_pyramid(store, levels=("1min", "10min", "1h", "1d"), agg="mean")`;
   - lê o Zarr em blocos (memória constante) e grava os níveis agregados por
     índice e por sítio;
   - os gaps viram NaN.
2. **Normalização:**
   - percentis globais por índice, estimados em streaming (histogramas
     acumulados por bloco) e guardados no manifest;
   - limites fixos configuráveis por índice (com uma tabela padrão no estilo de
     Towsey et al.) e flag de inversão;
   - substitui o min-max atual (`LOG-V24`).
3. **Imagem:**
   - `img = maui.viz.false_color(store, site="X", start=..., end=..., indices=("aci_per_bin", "ent_per_bin", "evn_per_bin"), width_px=2000)`;
   - escolhe o nível da pirâmide em que o número de colunas fica próximo de
     `width_px` e lê só a fatia necessária;
   - mapeia os valores para RGB uint8, com NaN em cinza (os gaps ficam
     visíveis);
   - devolve um `FalseColorImage(rgb, times, freqs_hz, meta)`.
4. **Saídas:**
   - `img.to_png(path)`: Pillow direto, sem kaleido. Serve para imagens
     estáticas grandes, como 1 dia por PNG a 1 px por minuto (1.440 px);
   - `img.plot()`: `go.Image(source=<PNG em data-URI>)`, com o eixo x em datas
     reais (`x0`, `dx`), o eixo y em kHz e sem `customdata` por pixel. O tamanho
     fica em poucos MB, qualquer que seja o tamanho do dataset (`PERF-V04`,
     `LOG-V25`, `LOG-V26`).
5. **Modos:**
   - linha contínua;
   - "calendário": uma linha por dia (24 h × bins), o formato clássico para
     meses de dados;
   - facetas por sítio;
   - suporte a duty cycle e múltiplos sítios (`LOG-U04`).
6. **Interatividade (opcional, depois):** zoom que reconsulta a pirâmide, via
   `FigureWidget` com um callback de `relayout` (ipywidgets), ou um pequeno app
   Dash. Os PNGs estáticos multiescala cobrem a maior parte do uso.

## ARQ-06 · Contrato das funções de visualização

Toda função de plot:

1. **Aceita** um `pd.DataFrame` ou um `IndexStore`, mais os nomes das colunas,
   com padrão no `maui.schema`.
2. Tem uma etapa **pura** `_prepare_*()` que agrega e devolve no máximo
   `max_points` elementos, e que é testável sem Plotly (`TEST-05`).
3. **Devolve** uma `go.Figure`, nunca altera a entrada, e aceita `width`,
   `height`, `title`, `show` e `template` (`UX-01` a `UX-03`).
4. Quando os dados excedem `max_points`, agrega ou amostra **com um aviso
   explícito** (`PERF-V02`).

**Ajustes por função:**

- `diel_plot`: uma matriz completa (dias × bins do dia) via pivot (`LOG-V13`),
  bins sobre o minuto do dia (`LOG-V11`), suporte a fuso, e opcionalmente linhas
  de nascer e pôr do sol (`astral`, extra).
- `indices_violin_plot`: KDE calculado no Python sobre uma amostra estratificada
  (até cerca de 100 mil linhas), com `points="outliers"`.
- `indices_histogram_plot` e o `eda`: barras pré-binadas.
- `parallel_coordinates_plot`: amostragem estratificada por cor.
- `polar_bar_plot`: o ângulo é a fração do ano (`LOG-V30`), sem categoria
  fantasma (`LOG-V31`), com a opção de separar os anos.
- `spectrogram_plot`: `offset`/`duration` e decimação para a largura da tela.

**Novas visualizações úteis:**

- a linha do tempo de cobertura (ARQ-01);
- a série temporal de um índice com reamostragem e envelope mínimo e máximo,
  para milhões de pontos;
- a matriz de correlação entre índices;
- a comparação entre sítios (o mesmo índice num diel por sítio).

## ARQ-07 · Presets e registro de índices

```python
from maui.indices import presets, register_index, SpectrogramConfig

presets.FALSE_COLOR      # ACI, entropia e eventos por bin (para R, G e B)
presets.SOUNDSCAPE       # escalares comuns: ACI, ADI, AEI, BI, NDSI, H, Ht, Hf...
presets.from_maad_all()  # ⚠️ avaliar maad.features.all_spectral_alpha_indices / all_temporal_alpha_indices

@register_index("my_index", per_bin=False, requires=("sxx_power", "fn"))
def my_index(ctx): ...
```

- Os pré-cálculos são compartilhados: a STFT é calculada **uma vez** por janela
  e o resultado é derivado em potência, amplitude, dB e equalização sob demanda
  (`PERF-A05`).
- `SpectrogramConfig(nperseg, noverlap, window, fmin, fmax)` fica registrado na
  proveniência.
- As funções são de nível de módulo e, portanto, serializáveis (`UX-07`).
- A API plugável atual (`pre_calculation_method` mais uma lista de métodos)
  continua suportada, encapsulada num adaptador.

## ARQ-08 · CLI para jobs longos

```text
maui scan     DATA_DIR --format LEEC_FILE_FORMAT --out catalog.parquet [--incremental]
maui indices  catalog.parquet --preset false-color --window 60s --out STORE --workers auto [--resume]
maui pyramid  STORE
maui fcs      STORE --site X --start 2025-01-01 --end 2025-02-01 --mode calendar --png out.png
maui report   catalog.parquet --out report.html         # ou --format pdf (extra [report])
maui info     STORE                                       # proveniência, progresso, erros
```

- Usa `argparse` da stdlib, um arquivo de configuração TOML para reproduzir
  execuções e `nohup`/`tmux` em vez de um kernel Jupyter (`UX-14`).

## ARQ-09 · Documentação executável

- `maui.testing.make_synthetic_dataset(...)` gera um dataset com gaps, vários
  sítios e arquivos corrompidos em segundos.
- `sphinx-gallery` roda todos os exemplos na CI sobre esse dataset, então
  exemplo quebrado vira CI vermelha (`DOC-02`).
- O guia "Grandes volumes" traz a tabela de capacidade de `02`, a escolha de
  discos e a retomada.

## ARQ-10 · Backend de GPU opcional, de qualquer fabricante

- **Detalhado em [10-gpu.md](10-gpu.md).** Resumo:
  - o caminho numérico é escrito uma vez, contra o padrão Array API, mais um
    shim pequeno por backend;
  - em tempo de execução, roda com numpy (CPU), CuPy (NVIDIA), PyTorch (NVIDIA,
    AMD, Apple e Intel) ou outro backend compatível, sem dependência obrigatória
    de nenhum deles;
  - 1º passo híbrido: STFT e equalização em lote no dispositivo, índices do maad
    na CPU, com ganho estimado de cerca de 4× por worker;
  - depois, os índices em Array API.
- Workers de GPU nascem por `spawn`, com 1 ou 2 processos por GPU, via
  `resources={"GPU": 1}` do Dask. Extras `[gpu-cuda12]` e `[gpu-cuda13]`; o
  PyTorch é instalado pelo usuário.

## ARQ-12 · Job runner: a mesma execução para notebook, CLI e UI

- **Detalhado em [08-lib-e-ui.md](08-lib-e-ui.md) §4 e
  [09-paralelismo.md](09-paralelismo.md).**
- `maui.jobs.submit(kind, config: dict, workdir) -> Job`, com `status()`,
  `progress()`, `cancel()`, `result()` e `wait()`.
- A config é **serializável e validada**: índices por nome ou preset, nunca
  objetos.
- A execução roda num subprocesso (`maui run job.json`), que cria ou conecta o
  executor Dask (`EXE-06`), com:
  - `progress.jsonl` para o polling;
  - SIGTERM para cancelar;
  - retomada via `ARQ-03`.
- A UI usa só essa API. O notebook pode usar `job.wait()` ou chamar
  `compute(...)` diretamente.
- Nenhuma função da lib exibe figuras por conta própria nem mantém estado
  global.

## ARQ-11 · Tempo e fuso

- Timestamps tz-aware em todo o pacote. Conversão explícita de UTC para o
  horário local no diel, ou opcionalmente para o horário solar.
- Registrar o fuso no catálogo e no manifest.

---

## 3. Mapeamento das funções atuais para as propostas (base do guia de migração da 0.3.0)

| Atual                                           | Proposta                                                                                   | Observação                                                                                                                                                                                                                                      |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `io.get_audio_info`                             | `catalog.scan(...).df`                                                                     | removida na 0.3.0                                                                                                                                                                                                                               |
| `io.store_df`                                   | `df.to_parquet` / `Catalog.to_parquet`                                                     | descontinuar                                                                                                                                                                                                                                    |
| `files_metadata.extract_metadata`               | `formats.FileNameParser(...).parse(name)`                                                  | removida na 0.3.0                                                                                                                                                                                                                               |
| `acoustic_indices.calculate_acoustic_indices`   | `indices.compute(...)` mais `store.scalars()`                                              | para datasets pequenos, `compute(..., out=None)` usa um store temporário e devolve o DataFrame                                                                                                                                                  |
| `utils.segment_audio_files`                     | `audio.iter_windows` (e `audio.export_segments`, opcional)                                 | a segmentação deixa de ser obrigatória                                                                                                                                                                                                          |
| `utils.false_color_spectrogram_prepare_dataset` | `indices.compute(window=...)` mais `catalog.coverage()`                                    | gaps e sítios suportados                                                                                                                                                                                                                        |
| `visualizations.false_color_spectrogram_plot`   | `viz.false_color(...).plot()` / `.to_png()`                                                | pirâmide                                                                                                                                                                                                                                        |
| `eda.export_file_names_summary_pdf_leec`        | `eda.summary_report(catalog, path, categories=[...], title=..., logo=None, format="html")` | generalizado para qualquer formato de nome (decidido). `format="html"` (padrão; autocontido, sem Chrome, com `include_plotlyjs="cdn"` opcional para reduzir os cerca de 4 MB embutidos) ou `"pdf"` (extra `[report]`: fpdf2 + kaleido + Chrome) |
| `samples.get_audio_sample`                      | `samples.load("leec")` via pooch                                                           | asset de **GitHub Release** (decidido), com hash e cache                                                                                                                                                                                        |
| `samples.get_xc_data`                           | `samples.xeno_canto(query, key=None)` (API v3)                                             | mantido (decidido); a chave é **de cada usuário**, via parâmetro ou `XENO_CANTO_API_KEY` (`DEP-02`)                                                                                                                                             |
| `utils.get_blu_grn_palette`                     | remover                                                                                    | sem uso                                                                                                                                                                                                                                         |

## 4. Ordem de implementação sugerida (dependências entre itens)

1. **Fundação** (sem quebrar nada; publicada como 0.2.8):
   - `schema`, `errors`, CI verde e atualizada, dependências migradas, lint como
     gate;
   - as correções P0 isoladas (`DEP-01`, `LOG-E01`, `LOG-V08`, `LOG-V12`,
     `LOG-V20`, `LOG-V30`/`V31`, `LOG-M01`);
   - o gerador de dados sintéticos para os testes.
2. **Catálogo e formatos** (ARQ-01): habilitam todo o resto e resolvem os
   `LOG-M*` e `LOG-I*`.
3. **Áudio e janelamento** (ARQ-02), seguidos do **motor e do store** (ARQ-03 e
   ARQ-04), com o executor robusto de `09-paralelismo.md`: o núcleo de escala.
4. **Presets** (ARQ-07): reduzem o código de exemplo e o custo de CPU, e dão à
   UI e ao notebook os mesmos índices.
5. **Job runner e CLI** (ARQ-12, ARQ-08): habilitam a refatoração da UI
   (`08-lib-e-ui.md`). A UI pode ser migrada a partir daqui.
6. **False-color com pirâmide** (ARQ-05) e o **contrato de visualização**
   aplicado a cada função (ARQ-06).
7. **GPU** (ARQ-10, passo GPU-B em Array API) e **documentação executável**
   (ARQ-09), mais o guia de migração. A release 0.3.0 pode sair antes da GPU,
   logo depois do passo 6.
8. Os opcionais: GPU-A (índices em GPU), validação em MPS e ROCm, zoom
   interativo e modo shard para HPC (`EXE-04`). O Xeno-canto v3 entra junto com
   os samples, no passo 1 ou 2, porque hoje a função está morta.
