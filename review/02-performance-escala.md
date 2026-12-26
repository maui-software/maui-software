# 02 — Performance, memória e escala (TB de áudio)

Legenda em [README.md](README.md).

## 1. Premissas e medições

### Máquina de referência (a sua)

| Recurso          | Valor                                                   | Observação                                                                |
| ---------------- | ------------------------------------------------------- | ------------------------------------------------------------------------- |
| CPU              | AMD Ryzen 7 7700, 8 núcleos / 16 threads                | `cpu_count()` = 16                                                        |
| RAM              | 14 GiB                                                  | cerca de 7 GiB livres no momento da medição, com swap já em uso (2,4 GiB) |
| Disco de sistema | NVMe 500 GB, **92% ocupado (36 GB livres)**             | é onde o `temp_dir` relativo cai, se o CWD estiver no `/home`             |
| Outros discos    | NVMe 1 TB (Kingston SNV3S), HDD 1 TB rotacional (`sda`) | local provável dos datasets                                               |
| GPU              | RTX 5060, 8 GB                                          | não é usada (o maad roda só em CPU)                                       |

### Medições feitas nesta sessão (Python 3.12, maad 1.5.0)

| Operação                                                                                              | Custo medido                                                                                              |
| ----------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `pre_calculation_method` do docstring: 2 espectrogramas, `median_equalizer` e dB, sobre 60 s a 48 kHz | **0,324 s** por minuto de áudio por núcleo                                                                |
| ACI, spectral_events e spectral_activity sobre esse resultado                                         | **0,064 s** por minuto de áudio                                                                           |
| Pico de RSS do pipeline para 1 min a 48 kHz                                                           | **cerca de 460 MB** (inclui cerca de 200 MB de base do interpretador e das libs)                          |
| O mesmo pipeline em janelas de 0,2 s (`scale_02`)                                                     | 7,7 ms por janela, ou seja **2,31 s por minuto de áudio (6× mais)**, sem contar a gravação dos WAVs       |
| `extract_metadata` por arquivo (relê e reparseia o YAML a cada chamada)                               | **0,91 ms**, ou **15 min por milhão de arquivos** só de parsing                                           |
| Duração via `audioread` (WAV local, NVMe)                                                             | 0,24 ms por arquivo; ler só o cabeçalho com `wave` leva 0,011 ms                                          |
| `diel_plot`: parse e truncamento de hora linha a linha                                                | 40 µs por linha (cerca de 40 s por milhão); a versão vetorizada leva 2 µs por linha (**20× mais rápida**) |
| `import maui.visualizations`                                                                          | 0,86 s (dask e maad são importados no topo)                                                               |

### Conversão de 1 TB de áudio

WAV mono PCM 16 bits a 48 kHz ocupa 96 kB/s. Então 1 TB ≈ 1,04·10⁷ s ≈ **2.900 h
≈ 173.600 minutos** de áudio. A 44,1 kHz são cerca de 189 mil minutos.

## 2. Estimativas de capacidade (1 TB, nesta máquina)

| Etapa                                                       | Implementação atual                                                                                                                                   | Com a arquitetura proposta (`07`)                                                                                                                      |
| ----------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Varredura e metadados de cerca de 174 mil arquivos de 1 min | YAML reparseado a cada arquivo (cerca de 2,6 min) mais a duração arquivo a arquivo. No HDD, o seek de cerca de 10 ms por arquivo soma cerca de 30 min | cabeçalhos lidos em paralelo por threads e regex compilado uma vez: segundos no NVMe, poucos minutos no HDD. Varredura incremental (só arquivos novos) |
| Leitura do áudio (limite de I/O)                            | HDD a cerca de 150 MB/s: **cerca de 1,9 h**; HDD USB a cerca de 100 MB/s: cerca de 2,8 h; NVMe a cerca de 2 GB/s: cerca de 8 min                      | igual. O I/O é o piso físico                                                                                                                           |
| Índices a 1 min (`scale_60`, ou arquivo inteiro)            | 173.600 × 0,39 s ≈ 18,8 h de núcleo. Mas com 16 workers e arquivos de 1 h, **estoura a RAM** (ver `PERF-A02`)                                         | 8 a 12 workers limitados por memória: **cerca de 2 a 3 h**. No HDD o I/O empata com a CPU                                                              |
| Índices a 0,2 s (`scale_02`)                                | grava cerca de **52 milhões de WAVs**, cerca de **1 TB extra** (o disco de sistema tem 36 GB livres). **Inviável**                                    | janelas em memória: cerca de 6× a CPU, **cerca de 12 a 15 h** com 8 a 12 workers. Viável, mas a saída por bin é enorme (abaixo)                        |
| Saída escalar a 1 min (cerca de 20 índices)                 | cerca de 28 MB: trivial                                                                                                                               | igual                                                                                                                                                  |
| Saída por bin a 1 min (512 bins, 6 índices)                 | colunas `object` com `ndarray` float64: mais de 4,3 GB, com cópias durante concat e `astype`                                                          | arrays 2D float32 em Zarr ou Parquet: **cerca de 2,1 GB** em disco, comprimido, lido por fatias                                                        |
| Saída por bin a 0,2 s                                       | não se aplica (nem chega lá)                                                                                                                          | cerca de **640 GB** em float32: só no NVMe de 1 TB e só sob demanda                                                                                    |
| False-color de 1 ano a 1 min (525.600 colunas)              | `customdata` de **cerca de 10 GB** de strings, imagem de cerca de 400 MB virando JSON de vários GB, e um `print` de 525 mil strings. **Inviável**     | pirâmide multi-resolução. A tela recebe cerca de 2.000 a 4.000 px de largura: imagem de poucos MB, zoom por níveis                                     |

### Limites de hardware que valem mesmo com a melhor implementação

1. **I/O do HDD:** cerca de 2 h por TB é o piso. Para mais de 10 TB, são cerca
   de 18 h só de leitura. Isso exige **retomada** (`ARQ-03`): o processamento
   vai atravessar dias e reinícios.
2. **RAM de 14 GiB:** índices por bin de mais de 10 TB a 1 min (mais de 21 GB)
   **não cabem** em memória. Todo o pipeline de visualização precisa trabalhar
   fora da memória (fatias de Zarr, agregação incremental). Escalares e
   metadados continuam cabendo em pandas até dezenas de milhões de linhas.
3. **Disco livre:** o disco de sistema não serve como scratch. O `temp_dir` e os
   stores precisam ser configuráveis e apontar para o NVMe de 1 TB. A
   arquitetura não deve exigir cópia do áudio em lugar nenhum.
4. **Navegador:** independentemente da máquina, o Chrome não renderiza um canvas
   de mais de cerca de 268 milhões de pixels, e o Plotly com SVG degrada acima
   de cerca de 10⁴ a 10⁵ pontos (cerca de 10⁶ com WebGL). Imagens e gráficos
   precisam ser **agregados ou rasterizados no Python** antes de ir para o
   browser.
5. **Escalas finas (0,2 a 6 s) sobre o dataset inteiro:** computáveis em cerca
   de 1 noite por TB, mas o volume de saída torna isso pouco útil. Recomendo
   calculá-las **sob demanda, para janelas de tempo escolhidas** (zoom), e
   calcular a 1 min o dataset inteiro.
6. **GPU:** a RTX 5060 está ociosa. A STFT e a equalização somam cerca de 84% do
   custo, e as duas rodam bem em GPU, em lote. Estimativa: cerca de 4× por
   worker no modo híbrido. O ganho é grande com dados em NVMe e em escalas
   finas, e pequeno com dados em HDD, onde o I/O manda. Detalhes em
   [10-gpu.md](10-gpu.md).

---

## 3. Achados

### `files_metadata` / `io`

#### PERF-M01 · P1 · ✅ YAML relido e regex recompilado a cada arquivo

- `get_audio_info` chama `extract_metadata`, que chama `get_format_config`, que
  faz `open` e `yaml.safe_load` **a cada arquivo**. Medido: 0,91 ms por arquivo.
- **Correção:** um objeto `FileNameParser` compilado uma vez
  (`functools.lru_cache` no config e no regex compilado), reutilizado no laço.

#### PERF-I01 · P2 · 🔎 Varredura serial e duração arquivo a arquivo

- `glob` mais `audioread.audio_open` em série. Em HDD e storage de rede, a
  latência por arquivo domina. Também não há cache entre execuções: repetir a
  varredura de 1 milhão de arquivos custa o mesmo toda vez.
- **Correção:** ler só o cabeçalho (`soundfile.info`), num `ThreadPoolExecutor`,
  e salvar um manifesto incremental em Parquet chaveado por
  `(path, size, mtime)`. Ver `ARQ-01`.

### `acoustic_indices`

#### PERF-A01 · P0 (para a escala) · 🔎 O arquivo inteiro é carregado em float64

- `maad.sound.load` lê o WAV inteiro (scipy) e converte para float64. Os
  espectrogramas do arquivo inteiro também ficam em memória.
- Estimativa a partir da medição de 1 min: **arquivos de 1 h passam de 8 GB por
  worker**.
- **Correção:** ler por blocos (`soundfile.SoundFile.read(frames)`, `blocks()`)
  em janelas iguais à escala-alvo e processar janela por janela. Isso também
  elimina a segmentação em disco (`PERF-U01`).

#### PERF-A02 · P1 · 🔎 Número de workers = `cpu_count()`, sem olhar a RAM

- Nesta máquina, 16 workers × cerca de 460 MB (arquivos de 1 min) dão cerca de
  7,4 GB, ou seja **toda a RAM livre**. Com arquivos de 1 h é OOM ou swap
  garantido.
- **Correção:**
  - um parâmetro `n_workers`;
  - um padrão de
    `min(cpu_física, RAM_disponível / memória_estimada_por_worker)`, estimando
    por uma janela de teste;
  - `maxtasksperchild` para conter vazamentos.

#### PERF-A03 · P1 · 🔎 `pool.map`: tudo ou nada, sem progresso

- Bloqueia até o fim, descarta tudo se um chunk falha e não mostra progresso. O
  `tqdm` está nas dependências, mas não é usado aqui.
- **Correção:** `ProcessPoolExecutor` com `as_completed` ou `imap_unordered`,
  barra de progresso com ETA, e gravação incremental de cada resultado com
  retomada (`ARQ-03`).

#### PERF-A04 · P2 · 🔎 `gc.collect()` a cada arquivo

- Uma coleta completa por arquivo, e o custo cresce com o heap. Em Python
  moderno é desnecessário: os arrays grandes são liberados por refcount ao sair
  do escopo.
- **Correção:** remover. Se houver vazamento real, `maxtasksperchild`.

#### PERF-A05 · P2 · ✅ O pipeline do exemplo calcula a STFT duas vezes

- O `pre_calculation_method` documentado chama `sound.spectrogram` em modo `psd`
  **e** em modo `amplitude`. A STFT é 83% do custo medido.
- **Correção:** presets prontos e otimizados (`ARQ-07`) que calculam a STFT uma
  vez e derivam amplitude e potência dela.

#### PERF-A06 · P1 · 🔎 Resultado montado em memória, com cópias

- Os índices por bin viram colunas `object` com um `ndarray` por célula (cerca
  de 100 B de overhead por objeto e sem vetorização).
- No fim há `read_parquet` mais `astype(dtypes)` (outra cópia) e `concat` (mais
  uma), com pico de cerca de 2 a 3× o tamanho do resultado.
- **Correção:** índices por bin como matriz 2D (N × B) float32 num store
  chunked. Escalares em Parquet. Devolver um objeto leve (o caminho do store
  mais o DataFrame de escalares). Ver `ARQ-04`.

#### PERF-A07 · P3 · ⚠️ Superassinatura de threads

- 16 processos podem abrir threads de BLAS ou OpenMP cada um. O risco é baixo
  com maad e scipy.fft, mas o padrão recomendado é fixar `OMP_NUM_THREADS=1` (e
  equivalentes) nos workers.

### `utils` (pipeline do false-color)

#### PERF-U01 · P0 (para a escala) · 🔎 A segmentação grava cada janela como um WAV novo em disco

- `segment_audio_files` duplica o dataset em disco e cria `duração/unit`
  arquivos: 300 por minuto em `scale_02`. Para 1 TB, são cerca de 52 milhões de
  arquivos, inodes esgotados e cerca de 1 TB extra.
- Depois, `calculate_acoustic_indices` reabre cada arquivo pequeno, o que agrava
  o overhead.
- **Correção:** eliminar a segmentação física. O cálculo de índices passa a
  receber `window` (s) e `hop` e itera janelas em memória sobre o arquivo
  original (`ARQ-02`). A `segment_audio_files` pública pode continuar como
  utilitário opcional de exportação.

#### PERF-U02 · P2 · 🔎 Reabre o arquivo de origem a cada segmento

- O arquivo de origem é reaberto a cada segmento, e `row.copy()` cria uma
  `Series` por segmento. Com milhões de segmentos, montar o DataFrame vira um
  gargalo.
- **Correção:** abrir o arquivo uma vez, gerar as colunas como arrays numpy e
  montar o DataFrame de uma vez.

#### PERF-U03 · P2 · 🔎 Checagem de overlap e gap em laço Python com `.loc`

- **Correção:** vetorizar (`end[:-1] > start[1:]`, `np.diff`), o que leva
  milissegundos para milhões de linhas.

### `visualizations` e `eda`

#### PERF-V01 · P1 · 🔎 `copy.deepcopy(df)` no radar

- Copia o DataFrame inteiro, incluindo as colunas de arrays por bin, quando só
  são necessárias as colunas `indices + group_by`.

#### PERF-V02 · P1 · 🔎 Pontos crus enviados ao navegador

Para cada função afetada, o problema e a alternativa:

| Função                                                        | Problema                                                                                        | Alternativa                                                           |
| ------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| `indices_violin_plot`                                         | `points="all"` desenha um ponto por linha e o KDE é calculado em JS                             | `points=False` ou `"outliers"`, KDE no Python ou amostragem           |
| `indices_histogram_plot`                                      | o binning é feito no browser com todos os valores                                               | `np.histogram` no Python e `go.Bar`                                   |
| `eda.stacked_bar_analysis`, `eda.daily_distribution_analysis` | `px.histogram` sobre o DataFrame cru                                                            | `groupby().size()` e `px.bar`                                         |
| `eda.duration_distribution`                                   | rug plot e KDE com todos os pontos                                                              | histograma pré-binado e KDE sobre uma amostra                         |
| `eda.duration_analysis`                                       | `px.box` com todos os pontos                                                                    | estatísticas de box pré-calculadas (`go.Box` com `q1`, `median`, ...) |
| `parallel_coordinates_plot`                                   | uma linha por arquivo (`Parcoords` é WebGL, mas acima de cerca de 10⁵ linhas fica inutilizável) | amostragem estratificada com aviso, ou agregação por grupo e hora     |

- **Correção transversal:** um parâmetro `max_points` (padrão cerca de 50 mil)
  com amostragem ou agregação automática e um warning explícito.

#### PERF-V03 · P1 · 🔎 `spectrogram_plot` em resolução total

- Um arquivo de 1 h com `nperseg=1024` gera 512 × cerca de 337 mil células, ou
  cerca de 172 milhões, num `go.Heatmap`. O navegador trava.
- **Correção:** `offset`/`duration`, decimação para a largura da tela (máximo ou
  média por pixel) e renderização como imagem (`px.imshow(binary_string=True)`).

#### PERF-V04 · P0 (para a escala) · ✅ `false_color_spectrogram_plot`

- **No caminho pandas:**
  - `np.asarray(df[index].tolist())` monta a matriz inteira em memória, uma vez
    por índice;
  - `customdata = np.array([hover_text] * B)` cria **B × N strings**
    ([visualizations.py:1083](../maui/visualizations/visualizations.py#L1083)):
    10,2 GB para um ano a 1 min e 512 bins;
  - `go.Image(z=...)` serializa a imagem como lista aninhada em JSON;
  - `print(x_axis_values)` imprime N strings.
- **No caminho dask:**
  - `sort_values` dispara um shuffle de todo o dataset;
  - `_sanitize` faz `apply` elemento a elemento;
  - `head(1000, npartitions=10)`;
  - **três** chamadas a `compute_chunk_sizes()`, ou seja três passadas completas
    pelos dados;
  - e no fim `fc.compute()` traz o array inteiro para a memória, de qualquer
    jeito.
  - **Na prática, o dask só adiciona overhead.**
- **Correção:** ver `ARQ-05`:
  - uma pirâmide pré-calculada (média ou percentil por bloco de tempo);
  - a imagem enviada como PNG (`go.Image(source=...)`);
  - hover só no eixo x (tempo), sem `customdata` por pixel;
  - eixo x temporal real e eixo y em Hz.

#### PERF-V05 · P2 · ✅ `diel_plot` com parsing linha a linha

- 40 µs por linha contra 2 µs vetorizado. Usar `pd.to_datetime(format=...)` e
  `dt.floor`.

#### PERF-V06 · P3 · 🔎 `polar_bar_plot` valida categorias linha a linha

- Usa `apply(isinstance)` por linha. Basta checar o dtype.

#### PERF-E01 · P2 · 🔎 `card_summary` calcula `nunique` de todas as colunas

- Deveria calcular só das colunas usadas.

### Geral

#### PERF-G01 · P2 · ✅ Imports pesados no topo

- `import maui.visualizations` leva 0,86 s, porque `dask.dataframe` e
  `dask.array` são importados mesmo sem uso.
- **Correção:** imports tardios, dentro da função, para dependências opcionais
  (dask, fpdf, kaleido, gdown).

#### PERF-G02 · P2 · 🔎 `temp_dir` padrão relativo ao CWD

- O padrão `./tmp_maui_ac_files/` cai, em geral, no disco de sistema (36 GB
  livres). Há risco de encher o disco no meio de um processamento longo.
- **Correção:** exigir um diretório de saída explícito para jobs grandes, ou
  usar `platformdirs.user_cache_dir`, e checar o espaço livre antes de começar.
