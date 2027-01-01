# 01 — Problemas de lógica e corretude

Legenda em [README.md](README.md). Linhas referem-se ao working tree de
2026-12-23.

---

## `maui.files_metadata` — [files_metadata.py](../maui/files_metadata/files_metadata.py)

### LOG-M01 · P0 · ✅ Valores atribuídos à tag errada quando a ordem do YAML difere da do template

- **Onde:** `extract_metadata`,
  [files_metadata.py:191](../maui/files_metadata/files_metadata.py#L191) —
  `dict(zip(metadata_dict.keys(), result.groups()))`.
- **Problema:** os grupos do regex saem na ordem em que aparecem no **template**
  (`file_name_format`). As chaves são pareadas na ordem do **dicionário YAML**.
  Se as ordens diferirem, cada valor vai para a tag errada, sem erro nenhum.
  `yaml.safe_dump` ordena as chaves alfabeticamente por padrão, então qualquer
  YAML gerado por ferramenta tende a disparar o bug.
- **Evidência:** template `site_d_rec` com tags na ordem `d, rec, site` aplicado
  a `abc_20200101_xyz` devolveu
  `{'d': 'abc', 'rec': '20200101', 'site': 'xyz'}`.
- **Correção sugerida:** grupos nomeados (`(?P<site>...)`) e
  `match.groupdict()`.

### LOG-M02 · P1 · 🔎 Substituição de tags por `str.replace` ingênuo

- **Onde:**
  [files_metadata.py:182](../maui/files_metadata/files_metadata.py#L182).
- **Problema:**
  - Cada nome de tag é substituído em todo lugar onde aparece como substring.
    Uma tag que é substring de outra (`time` dentro de `datetime`, `date` dentro
    de `date_end`) corrompe o padrão.
  - Uma tag curta como `d` substitui o `d` de um `\d` já inserido por uma
    substituição anterior. O resultado depende da ordem.
  - Os caracteres literais do template não são escapados: um `.` no nome casa
    com qualquer caractere.
- **Correção sugerida:** template com placeholders explícitos
  (`{landscape}__{channel}__{date}_{time}_{environment}`), tokenização e
  `re.escape` nos literais. Manter compatibilidade com o formato antigo por um
  ciclo, com `DeprecationWarning`.

### LOG-M03 · P2 · ✅ `regex.match` aceita lixo após o padrão

- **Onde:**
  [files_metadata.py:186](../maui/files_metadata/files_metadata.py#L186).
- **Evidência:** `LEEC01__0__20200101_000000_br_EXTRA_JUNK` é aceito como
  válido.
- **Correção:** `fullmatch`.

### LOG-M04 · P1 · ✅ Nome fora do formato devolve `None`, e o chamador quebra

- **Onde:**
  [files_metadata.py:203](../maui/files_metadata/files_metadata.py#L203) devolve
  `None`; [io.py:129](../maui/io/io.py#L129) faz
  `file_dict_temp["duration"] = ...`.
- **Evidência:** um diretório com um único arquivo `random_name.wav` faz
  `get_audio_info` lançar
  `TypeError: 'NoneType' object does not support item assignment`, e o DataFrame
  inteiro se perde.
- **Correção:** ver `LOG-I01`. O ideal é `extract_metadata` lançar um erro
  tipado (`FileNameFormatError`) e `get_audio_info` coletar as falhas.

### LOG-M05 · P2 · 🔎 Metadados do YAML declarados e ignorados

- `type: Integer/Date/Time` não é aplicado: `channel` continua `str` (✅ dtype
  `object` observado).
- `date_format` e `time_format` não são usados. A montagem do timestamp está
  **hardcoded para o nome `LEEC_FILE_FORMAT`**
  ([files_metadata.py:194](../maui/files_metadata/files_metadata.py#L194)).
  Qualquer outro formato precisa de um `date_time_func` escrito à mão.
- `file_extension` é ignorado: `io` faz glob fixo em `*.wav`.
- Com `LEEC_FILE_FORMAT`, um `date_time_func` passado pelo usuário é ignorado em
  silêncio.
- **Correção:** cast por `type`. Gerar `timestamp_init` genericamente a partir
  de `date_format`/`time_format` (convertidos para `strptime`). Remover o caso
  especial do LEEC. Respeitar `file_extension`, aceitando uma lista.

### LOG-M06 · P2 · ✅ `verify_yaml_format` quebra em vez de validar

- YAML vazio gera `TypeError: argument of type 'NoneType' is not iterable`.
  `metadata_tag_info` que não seja um dict gera `AttributeError`.
- O retorno `bool` não diz _o que_ está errado.
- **Correção:** validação que lança `ValueError` com mensagem precisa, ou um
  schema declarativo.

### LOG-M07 · P3 · 🔎 Classes de caracteres do formato LEEC

- `[A-Za-zÀ-ü]` inclui `×` (U+00D7) e `÷` (U+00F7), e exclui `-`, que é comum em
  nomes de sítio.

---

## `maui.io` — [io.py](../maui/io/io.py)

### LOG-I01 · P1 · ✅ Um arquivo fora do padrão derruba a varredura do diretório inteiro

- Ver a evidência em `LOG-M04`. Em datasets de campo há sempre arquivos
  estranhos (`.wav` de teste, nomes renomeados à mão).
- **Correção:** coletar os erros numa lista ou coluna (`parse_error`), emitir um
  warning com a contagem e expor `on_error={"raise","skip","warn"}`.

### LOG-I02 · P1 · ✅ Só encontra `*.wav` minúsculo, sem recursão

- **Onde:** [io.py:116](../maui/io/io.py#L116).
- **Problema:**
  - `.WAV`, a extensão padrão dos AudioMoth, é ignorado em silêncio (✅
    observado: o arquivo `.WAV` não entrou no DataFrame).
  - Não há recursão, e datasets de campo normalmente são organizados em
    `site/data/*.wav`.
  - FLAC e MP3 não são aceitos (o Xeno-canto entrega MP3, e os notebooks locais
    tiveram que converter para WAV).
- **Correção:** varredura recursiva com `os.scandir`, extensões configuráveis e
  sem distinção de caixa.

### LOG-I03 · P2 · 🔎 `perc_sample` não reprodutível

- **Onde:** [io.py:117](../maui/io/io.py#L117).
- **Problema:** usa `random.uniform` sem semente. A amostragem de Bernoulli
  também dá um número variável de arquivos a cada chamada.
- **Correção:** parâmetro `seed` e amostragem por `n`/`frac` em vez de
  Bernoulli.

### LOG-I04 · P2 · 🔎 Diretório vazio devolve DataFrame sem colunas

- As funções seguintes falham com um `KeyError` opaco.
- **Correção:** devolver as colunas do schema esperado, ou lançar um erro claro.

### LOG-I05 · P2 · ✅ Schema de saída pobre

- Tudo sai como `object`, exceto `timestamp_init`.
- Não há `timestamp_end`, `sample_rate`, `channels` nem `file_size`.
- A coluna `dt`, que `eda.card_summary` e o PDF exigem, não é gerada. Ver
  `UX-04`.

### LOG-I06 · P2 · 🔎 `store_df`

- CSV grava o índice (`df.to_csv(full_path)`,
  [io.py:187](../maui/io/io.py#L187)).
- CSV não preserva arrays dos índices por bin: eles viram strings, e por isso
  existe o `_convert_string_to_list` (em uso no HEAD; só o WIP deixou de
  chamá-lo, ver `LOG-A11`).
- `base_dir` não é criado.
- Pickle não é seguro para compartilhar.
- **Correção:** Parquet como padrão. Aceitar um `path` completo e inferir o
  formato pela extensão.

---

## `maui.acoustic_indices` — [acoustic_indices.py](../maui/acoustic_indices/acoustic_indices.py)

### LOG-A01 · P0 · ✅ Um arquivo corrompido aborta o cálculo inteiro e perde todo o trabalho

- **Onde:**
  [acoustic_indices.py:150](../maui/acoustic_indices/acoustic_indices.py#L150)
  chama `sound.load` sem `try`. No modo paralelo, `pool.map`
  ([acoustic_indices.py:325](../maui/acoustic_indices/acoustic_indices.py#L325))
  propaga a primeira exceção e descarta os resultados de todos os chunks.
- **Evidência:** `maad.sound.load` **lança**
  `ValueError: Unexpected end of file.` para um WAV truncado e
  `FileNotFoundError` para um arquivo inexistente. Não devolve um array vazio. O
  cálculo inteiro abortou. O teste `len(s) == 0`
  ([acoustic_indices.py:152](../maui/acoustic_indices/acoustic_indices.py#L152))
  é praticamente código morto.
- **Impacto:** em TB de gravações de campo há sempre arquivos truncados (bateria
  acabou, cartão cheio). Horas de processamento se perdem.
- **Correção:** isolar a falha por arquivo (try/except), registrar `error` e
  `error_msg` por linha e gravar os resultados de forma incremental (ver
  `ARQ-03`).
- **Correção da evidência (2026-12-23, F0.3):** medido com scikit-maad e scipy
  1.15.2 sobre WAVs sintéticos, o comportamento depende de onde o arquivo foi
  cortado, e a mensagem `Unexpected end of file` não apareceu:
  - arquivo inexistente: `FileNotFoundError`;
  - arquivo vazio ou que não é WAV:
    `ValueError: File format ... not understood`;
  - cortado dentro do cabeçalho: `struct.error: unpack requires a buffer ...`;
  - cortado logo depois do cabeçalho: **carrega 0 amostras sem exceção** (só um
    `RuntimeWarning` do detrend). O teste `len(s) == 0` **não é código morto**:
    é o que pega esse caso;
  - cortado no meio dos dados: **carrega o áudio parcial em silêncio**. Ver
    `LOG-A12`.

  A conclusão do achado continua válida: os três primeiros casos abortavam o
  cálculo inteiro. A F0.3 trata todos eles (NaN na linha e um aviso no fim).

### LOG-A02 · P0 · ✅ Índice com valor inteiro quebra o worker

- **Onde:**
  [acoustic_indices.py:163-164](../maui/acoustic_indices/acoustic_indices.py#L163)
  — `np.empty(len(df), dtype=type(value))` seguido de `[:] = np.nan`.
- **Evidência:** `int` e `np.int64` geram
  `ValueError: cannot convert float NaN to integer`. Contagens (número de
  eventos, picos) são índices comuns.

### LOG-A03 · P0 · ✅ Índices `bool` e `str` corrompidos em silêncio

- Mesmo código. Com `dtype=bool`, o NaN vira `True`. Com `dtype=str`, o array
  vira `<U1` e **trunca as strings para 1 caractere** (`"hello"` vira `"h"`).
- O dtype é inferido do _primeiro_ valor e aplicado a todas as linhas.
- **Correção (A02/A03):** acumular uma lista de dicts por linha e montar o
  DataFrame no fim do chunk, deixando o pandas inferir. Ou usar `dtype=object` e
  converter no fim. Os índices por bin devem ir para uma estrutura 2D (ver
  `ARQ-04`).

### LOG-A04 · P1 · 🔎 Mensagem de erro usa `row['file_path']` fixo

- **Onde:**
  [acoustic_indices.py:154](../maui/acoustic_indices/acoustic_indices.py#L154).
- **Problema:** se a coluna tem outro nome, gera um `KeyError` dentro do
  tratamento de erro. No pipeline do false-color a coluna é `segment_file_path`,
  e a mensagem mostra o arquivo **pai**, o que confunde.

### LOG-A05 · P0 · ✅ `use_dask=True` lê arquivos de outras execuções e nunca limpa

- **Correção (2026-12-23):** Só existe no WIP não commitado; no HEAD `8760541`
  não se aplica, e preservar o WIP num branch (`12-plano.md`, `P.1`) resolve.
- **Onde:**
  [acoustic_indices.py:351](../maui/acoustic_indices/acoustic_indices.py#L351) —
  `dd.read_parquet(temp_dir)`.
- **Problema:**
  - Lê **todos** os `*.parquet` do diretório. O padrão `./tmp_maui_ac_files/` é
    compartilhado entre execuções, então resultados de datasets anteriores
    entram no resultado.
  - Os arquivos temporários nunca são removidos nesse caminho.
  - A restauração de dtypes não é aplicada.
  - O tipo de retorno muda entre `pd.DataFrame` e `dd.DataFrame` conforme a
    flag, e o docstring diz só `pd.DataFrame`.
- **Evidência:** depois de uma execução em `temp_N`, outra gravando
  `temp_{pid}_{i}` devolveu as linhas das duas
  (`[0, 1, 2, 10, 11, 101, 102, 100]`). Os temporários ficaram no disco depois
  do `use_dask=True`.

### LOG-A06 · P1 · 🔎 Nomes de arquivos temporários colidem entre execuções concorrentes

- **Problema:** o modo sequencial usa `temp_{i}` e o paralelo `temp_{pid}_{i}`,
  no mesmo `temp_dir`, que é relativo ao CWD. Dois notebooks rodando ao mesmo
  tempo sobrescrevem os arquivos um do outro.
- **Correção:** um diretório por execução (`tempfile.mkdtemp`, ou um `run_id`) e
  nomes determinísticos por chunk, o que também permite retomada.

### LOG-A07 · P2 · ✅ Ordem das linhas embaralhada no caminho dask

- A leitura segue a ordem dos nomes. Com `temp_{pid}_{i}` a ordem é por PID
  (observado `[101, 102, 100]`).
- O `ignore_index=True` no caminho pandas também descarta o índice original, o
  que impede o join com o DataFrame de entrada.

### LOG-A08 · P1 · 🔎 Áudio estéreo ou multicanal: só o canal esquerdo, sem aviso

- `maad.sound.load(filename, channel='left', detrend=True)` é chamado com os
  valores padrão. Gravadores estéreo (SM4, Zoom) perdem um canal em silêncio e
  não há como escolher.
- Só lê WAV (usa `scipy.io.wavfile`).
- **Correção:** a leitura de áudio passa a ser responsabilidade do maui (ver
  `ARQ-02`), com `channel`/`mixdown` configuráveis e suporte a FLAC e MP3 via
  `soundfile`.

### LOG-A09 · P1 · 🔎 Índices por bin de arquivos com taxas de amostragem diferentes são misturados

- Com `nperseg` fixo, o número de bins é igual (`nperseg/2+1`), mas **cada bin
  corresponde a outra frequência em Hz**. Um dataset com 44,1 kHz e 48 kHz gera
  um false-color sem sentido físico, sem aviso.
- **Correção:** registrar `sample_rate` e as frequências dos bins no resultado.
  Recusar ou reamostrar quando houver mistura.

### LOG-A10 · P2 · 🔎 Chunking ignora o paralelismo efetivo

- O `Pool` sempre cria `cpu_count()` processos, mesmo com 1 chunk.
- `chunk_size` grande demais gera menos chunks do que processos.
- Ver `PERF-A02` para o problema de memória.

### LOG-A11 · P3 · 🔎 Código morto

- `_convert_if_list_string` e `_convert_string_to_list`
  ([acoustic_indices.py:40-78](../maui/acoustic_indices/acoustic_indices.py#L40))
  não são mais chamadas, e a linha que as chamava está comentada.
- Restos de debug: `print("usando dask")` e `#client = Client()`.
- **Correção (2026-12-23):** isso vale só para o WIP. No HEAD, o cálculo lê os
  CSVs temporários e chama `_convert_string_to_list`, que devolve os índices por
  bin como listas; tirar essas funções sem trocar o CSV por Parquet deixaria os
  arrays como strings. Os restos de debug também são só do WIP.

### LOG-A12 · P1 · ✅ WAV cortado no meio dos dados gera índices sobre áudio parcial, em silêncio

- **Achado em 2026-12-23**, ao implementar a F0.3 (não estava no relatório
  original).
- **Onde:** `maad.sound.load`, chamado no worker de
  [acoustic_indices.py](../maui/acoustic_indices/acoustic_indices.py).
- **Evidência:** um WAV de 8000 amostras truncado em 1001 bytes carrega 478
  amostras, sem exceção e sem aviso. O cabeçalho ainda declara 8000.
- **Impacto:** a gravação interrompida (bateria, cartão cheio) entra na análise
  com índices calculados sobre um trecho menor que o declarado, e nada distingue
  essa linha das outras. Índices que dependem da duração (contagens, ACI
  acumulado) ficam enviesados.
- **Correção:** na leitura (`F2.2`), comparar o número de quadros do cabeçalho
  com o número lido. Por padrão, avisar e marcar a linha (`error`/`error_msg`,
  como em `LOG-A01`), com uma opção para descartar ou aceitar o trecho.

---

## `maui.utils` — [utils.py](../maui/utils/utils.py)

### LOG-U01 · P1 · ✅ `duration_col` com outro nome gera `KeyError`

- **Onde:** [utils.py:382](../maui/utils/utils.py#L382) usa `df["duration"]`
  fixo, mesmo quando `duration_col="len_s"`.

### LOG-U02 · P1 · 🔎 Altera o DataFrame do usuário

- **Onde:** [utils.py:379](../maui/utils/utils.py#L379) cria `df["duration"]`
  _antes_ do `df.copy()` da linha 391.

### LOG-U03 · P1 · ✅ Checagem de gap e overlap por igualdade exata

- **Onde:** `_check_overlaps` e `_check_time_gaps`
  ([utils.py:63-106](../maui/utils/utils.py#L63)).
- **Problema:**
  - Durações vêm em float. Uma diferença de 0,4 ms já é tratada como "overlap"
    (✅) e uma diferença minúscula como "gap".
  - Arquivos de 59,9996 s são **recusados** em `scale_60` ("all the files must
    have duration greater or equal to 60.0") (✅). Gravadores reais geram
    exatamente esse tipo de duração.
- **Correção:** uma tolerância configurável (por exemplo `tolerance="1s"`) e
  arredondamento das durações para o período de amostragem.

### LOG-U04 · P1 · ✅ Exige gravação contínua e de um único sítio

- Gravação com duty cycle (por exemplo 1 min a cada 10 min), que é o padrão em
  monitoramento passivo, gera "Time gaps found" (✅).
- Dois sítios gravando ao mesmo tempo no mesmo DataFrame geram "should not
  overlap" (✅).
- **Correção:** agrupar por sítio e canal (`group_by`) e representar os gaps
  como colunas vazias (NaN, renderizadas em cinza) em vez de abortar. Ver
  `ARQ-05`.

### LOG-U05 · P1 · ✅ Formatos WAV não-PCM são descartados em silêncio

- **Onde:** `segment_audio_files` usa o módulo `wave`
  ([utils.py:186](../maui/utils/utils.py#L186)).
- **Problema:** o módulo `wave` não suporta WAV float32 (`unknown format: 3`). O
  arquivo é pulado com um `print` e a função devolve um DataFrame vazio ou
  parcial (✅ 0 segmentos). Depois o pipeline segue com buracos que ninguém vê.

### LOG-U06 · P2 · 🔎 Segmentos herdam a `duration` do arquivo pai

- **Onde:** `new_row = row.copy()`
  ([utils.py:221](../maui/utils/utils.py#L221)).
- **Problema:**
  - Um segmento de 0,2 s fica com `duration=60`.
  - O último segmento, mais curto que `unit`, é mantido. Isso enviesa os
    índices: o espectrograma tem menos quadros.

### LOG-U07 · P2 · 🔎 Colisões e defaults inválidos na segmentação

- Arquivos com o mesmo basename em pastas diferentes sobrescrevem os segmentos
  um do outro.
- `output_dir=None`, que é o padrão, gera um `TypeError` em
  `os.path.exists(None)` ([utils.py:178](../maui/utils/utils.py#L178)).

### LOG-U08 · P2 · 🔎 kwargs "opcionais" que na verdade são obrigatórios

- `kwargs["temp_dir"]`, `kwargs["parallel"]`,
  `kwargs["acoustic_indices_methods"]` e `kwargs["pre_calculation_method"]`
  geram `KeyError` se ausentes
  ([utils.py:424-428](../maui/utils/utils.py#L424)), mas o docstring diz
  _optional_.
- O `chunk_size` padrão aqui é 5, contra 20 em `calculate_acoustic_indices`.
- O exemplo do docstring passa `indices=` e `store_audio_segments=True`, que não
  existem e são engolidos pelo `**kwargs`.

### LOG-U09 · P2 · 🔎 `_get_audio_duration` devolve `None` em caso de erro

- O usuário recebe "all the files must have duration >= ..." quando o problema
  real é um arquivo ilegível.

### LOG-U10 · P3 · 🔎 Validação de unidades e utilitário sem uso

- `_unit_conversion` cai em 60 s para qualquer unidade desconhecida. A lista de
  unidades está duplicada em 3 lugares.
- `get_blu_grn_palette` é exportado em `__all__`, não está documentado e não é
  usado em lugar nenhum. É o único motivo da dependência de `matplotlib`.

---

## `maui.visualizations` — [visualizations.py](../maui/visualizations/visualizations.py)

### LOG-V01 · P1 · ✅ `indices_radar_plot`: typo `df.column`

- **Onde:**
  [visualizations.py:120](../maui/visualizations/visualizations.py#L120).
- **Problema:** quando a coluna de agrupamento não existe, o usuário recebe
  `AttributeError: 'DataFrame' object has no attribute 'column'` em vez da
  mensagem pretendida.

### LOG-V02 · P1 · ✅ `indices_radar_plot`: categoria NaN gera `IndexError`

- **Onde:** `r.append(r[0])` com lista vazia
  ([visualizations.py:230](../maui/visualizations/visualizations.py#L230)). O
  ramo com 1 coluna de agrupamento não checa `len(r) > 0`.

### LOG-V03 · P2 · 🔎 Radar: normalização min-max sem proteção

- Um índice constante gera 0/0, ou seja NaN, e o traço some.
- `stddev` e `var` calculados sobre dados já normalizados têm interpretação
  estranha.
- `copy.deepcopy(df)` copia o DataFrame inteiro, incluindo as colunas de arrays
  (ver `PERF-V01`).

### LOG-V04 · P2 · ✅ `indices_histogram_plot` com `group_by`: legenda errada

- **Onde:**
  [visualizations.py:435](../maui/visualizations/visualizations.py#L435) —
  `name=index` usa a variável que vazou do laço de validação.
- **Evidência:** todos os traços se chamam `'a'` (o nome do índice), e não `'x'`
  e `'y'` (as categorias).

### LOG-V05 · P3 · 🔎 Resíduos nas specs de layout

- `update_layout(polar=...)` no histograma.
- `specs={"type": "histogram"}` no violino.

### LOG-V08 · P0 · ✅ `spectrogram_plot` quebrado nos valores padrão

- **Onde:**
  [visualizations.py:702-733](../maui/visualizations/visualizations.py#L702).
- **Problema:**
  1. `mode=None` (o padrão) gera `AssertionError: 'None' is not in [...]`. A
     função não roda sem argumentos.
  2. `mode="amplitude"` está documentado e tem ramo no código, mas é recusado
     pela lista `["psd", "mean", "complex"]`.
  3. `mode="mean"` passa na validação e depois falha com uma `UnboundLocalError`
     em `sxx_disp` (pylint E0606).
  4. `fig_size = {"height": 500, "width": 1200}` sobrescreve o valor do usuário
     ([visualizations.py:733](../maui/visualizations/visualizations.py#L733)).
  5. `complex` aplica `amplitude2dB` sobre um número complexo, o que exige um
     `abs()` antes.
  6. `hoverinfo=None` não desativa nada.
- **Correção da premissa (F0.8b):** o `maad.sound.spectrogram` só tem os modos
  `psd`, `amplitude` e `complex`. O modo `mean` nunca funcionou e não há o que
  "tratar": a F0.8b tira `mean` da lista e passa a recusá-lo na checagem. No
  item 5, o efeito visível era pequeno: a parte real de `20·log10(z)` é
  `20·log10|z|`, e foi ela que chegou ao gráfico; o `abs()` tira o número
  complexo do caminho e o corte de `db_range`, que comparava complexos.

### LOG-V09 · P2 · 🔎 `spectrogram_plot` sem recorte temporal

- Carrega o arquivo inteiro. Não há `offset`/`duration` nem `fmin`/`fmax`. O
  eixo y é em Hz, mas não há opção de escala logarítmica. Ver `PERF-V03`.

### LOG-V10 · P1 · ✅ `diel_plot` altera o DataFrame do usuário

- **Evidência:** `time` passa de `['9am', '13:17']` para `['09:00', '13:15']`, e
  `date` vira `datetime64`, no objeto do chamador.

### LOG-V11 · P2 · 🔎 Bins de tempo irregulares

- **Onde:** `_truncate_time_to_bin`
  ([visualizations.py:785](../maui/visualizations/visualizations.py#L785))
  trunca o minuto dentro da hora.
- **Problema:** `time_bin_size` que não divide 60 (7, 25, 45) gera bins de
  tamanhos diferentes. Com 45, por exemplo, surgem os bins `:00` (45 min) e
  `:45` (15 min).
- **Correção:** aceitar só divisores de 60, ou calcular os bins sobre o minuto
  do dia (`dt.floor(f"{n}min")`).

### LOG-V12 · P0 · ✅ `_aggregate_dataframe`: `stddev`/`var` quebram e as outras agregações calculam tudo

- **Onde:**
  [visualizations.py:846-857](../maui/visualizations/visualizations.py#L846) —
  `df.groupby(gb).std(grouped_col)`.
- **Problema:** o nome da coluna é passado **posicionalmente**.
  - Em `std` e `var`, o primeiro parâmetro é `ddof`, e dá
    `TypeError: an integer is required` (✅).
  - Em `mean`, `median`, `max` e `min` ele vira `numeric_only="col"` (um valor
    truthy), e **todas** as colunas numéricas são agregadas (✅ a coluna `w`
    apareceu no resultado). Isso é desperdício, e quebra com colunas de arrays.
- **Correção:** `df.groupby(gb)[col].agg(func)`. Mapear `"stddev"` para `"std"`.

### LOG-V13 · P1 · 🔎 Heatmap do `diel_plot` com eixos categóricos fora de ordem

- **Problema:** `go.Heatmap(z=..., x=strings, y=...)` em formato longo. O Plotly
  ordena as categorias **por ordem de aparição**. Se o primeiro dia não tem
  todos os bins, o eixo do tempo sai embaralhado.
- **Correção:** pivotar para a grade completa (todos os bins do dia × todos os
  dias) com NaN e passar a matriz `z`.

### LOG-V14 · P2 · 🔎 Semântica incompleta do `diel_plot`

- Com `color_map_col` categórico, os valores da categoria são ignorados e só as
  linhas são contadas.
- `duration_col` é obrigatório, mas só alimenta um warning.
- `date_col` precisa estar como string `%Y-%m-%d`. Strings com hora viram NaT e
  são descartadas.
- `_parse_time_format` usa o `dateutil` permissivo: aceita strings ambíguas e
  aborta na primeira inválida, em vez de marcá-la.

### LOG-V20 · P0 · ✅ `false_color_spectrogram_plot(display=True)` quebra sem dask

- **Correção (2026-12-23):** Só existe no WIP não commitado; no HEAD `8760541`
  não se aplica, e preservar o WIP num branch (`12-plano.md`, `P.1`) resolve.
- **Onde:**
  [visualizations.py:1434](../maui/visualizations/visualizations.py#L1434) —
  `use_dask = True` fixo.
- **Evidência:** `AttributeError: 'Series' object has no attribute 'compute'`. O
  teste `test_display_false_color_spectrogram_plot` falha.

### LOG-V21 · P1 · ✅ `_sanitize` usa `ast` sem importar

- **Correção (2026-12-23):** Só existe no WIP não commitado; no HEAD `8760541`
  não se aplica, e preservar o WIP num branch (`12-plano.md`, `P.1`) resolve.
- **Onde:**
  [visualizations.py:1143](../maui/visualizations/visualizations.py#L1143)
  (pylint E0602).
- **Problema:** gera `NameError` justamente no caso que a função deveria tratar:
  arrays vindos de CSV como string.

### LOG-V22 · P1 · 🔎 Caminho dask descarta linhas e desalinha os canais

- **Correção (2026-12-23):** Só existe no WIP não commitado; no HEAD `8760541`
  não se aplica, e preservar o WIP num branch (`12-plano.md`, `P.1`) resolve.
- **Onde:** `s2da._stack_part`
  ([visualizations.py:1155-1171](../maui/visualizations/visualizations.py#L1155))
  só empilha os arrays não vazios.
- **Problema:**
  - Uma linha com NaN em um índice e não nos outros deixa os canais R, G e B com
    comprimentos ou posições diferentes. A imagem fica deslocada, e também fica
    desalinhada dos timestamps do eixo x e do hover.
  - Arrays de comprimentos diferentes são cortados ou preenchidos com zero, em
    silêncio.
- **Correção:** manter uma linha por timestamp, sempre, com NaN onde faltar
  dado.

### LOG-V23 · P1 · ✅ Caminho pandas: NaN e índice constante

- Uma linha que falhou (NaN) gera `ValueError: inhomogeneous shape`, e nenhum
  gráfico sai.
- Um índice constante divide por zero e vira um canal todo 0, com
  `RuntimeWarning` (✅).

### LOG-V24 · P2 · 🔎 Normalização científica fraca

- O min-max global deixa os outliers dominarem e a imagem fica escura. A
  literatura de LDFC (Towsey et al.) usa limites fixos por índice ou clipping
  por percentis, e inverte alguns índices (por exemplo `1-H`).
- **Correção:** `normalization={"method": "percentile", "q": (2, 98)}`, com
  limites configuráveis por índice.

### LOG-V25 · P2 · 🔎 Eixos sem significado físico

- O parâmetro `unit` só muda o `floor` do texto do hover. Em `scale_02` os
  timestamps do hover se repetem (5 por segundo).
- O eixo x é uma lista de strings, não um eixo temporal.
- O eixo y mostra o índice do bin, não Hz.
- Os gaps não são representados.

### LOG-V26 · P2 · 🔎 A função não devolve a figura

- `_display_false_color_spectrogram` sempre chama `fig.show()` e não devolve
  nada. A função pública devolve só o array.
- O usuário não consegue salvar nem customizar a figura. Ver `UX-02`.

### LOG-V27 · P2 · ✅ Número de índices não validado

- O docstring pede 3 índices (R, G, B), mas só valida "não vazio". Com 2
  índices, devolve um array de 2 canais sem avisar (✅) e o `go.Image` falha ao
  exibir. Com mais de 3, o mesmo.
- O título só remove `_per_bin` dos dois primeiros.

### LOG-V28 · P3 · 🔎 Resíduos de debug

- `print(x_axis_values)`
  ([visualizations.py:1105](../maui/visualizations/visualizations.py#L1105)).
- Mensagem de erro e comentários em português no caminho dask ("Não foi possível
  inferir B.").
- `from dask import delayed` no meio do módulo.
- `s2da` e `_pad_factory` têm nomes que parecem públicos, e `_pad_factory` não é
  usado.

### LOG-V30 · P0 · ✅ `polar_bar_plot`: dia do ano interpretado como graus

- **Onde:** `theta="day_of_year"`
  ([visualizations.py:1573](../maui/visualizations/visualizations.py#L1573) no
  WIP; linha 1469 no HEAD).
- **Problema:** o eixo angular tem período de 360°. Os dias 361 a 366 caem sobre
  os dias 1 a 6 (✅ `theta_max=366`). Os `tickvals` dos meses também estão em
  graus.
- **Correção:** `theta = (doy - 1) / 366 * 360`, ou `thetaunit`/categorias
  explícitas. Os `tickvals` dos meses passam pela mesma conversão; senão o dia
  335 vai para cerca de 329° e o tique de dezembro fica em 335°. O teste confere
  que cada tique cai sobre a barra do dia 1 do mês.

### LOG-V31 · P1 · ✅ `polar_bar_plot`: categoria fantasma "0"

- **Onde:** `pd.merge(all_days, ...).fillna(0)`
  ([visualizations.py:1552](../maui/visualizations/visualizations.py#L1552) no
  WIP; linha 1448 no HEAD) preenche também a coluna de categoria.
- **Evidência:** os traços saem `['A', 'B', '0']`.

### LOG-V32 · P2 · 🔎 `day_of_month` errado em anos bissextos

- `pd.to_datetime(doy, format="%j")` assume o ano 1900, que não é bissexto. Em
  2024, o dia 60 é 29/fev, mas aparece como 1/mar, e o erro se estende até o fim
  do ano.

### LOG-V33 · P2 · ✅ `polar_bar_plot` descarta datetimes vindos como string com hora

- `format="%Y-%m-%d"` transforma `"2024-01-01 10:00:00"` em NaT, e todas as
  linhas são descartadas com um warning.

### LOG-V34 · P2 · 🔎 Validação e casos de borda do `polar_bar_plot`

- A validação de "categoria discreta" é feita por `apply(isinstance)` linha a
  linha.
- Uma categoria NaN gera a mensagem "should be discrete", que confunde.
- Em `percent=True`, dias sem dados viram 0/0, ou seja NaN.

### LOG-V40 · P1 · ✅ `parallel_coordinates_plot` altera o DataFrame do usuário

- **Evidência:** após a chamada, o DataFrame do usuário tem a coluna extra
  `_color_code`.

### LOG-V41 · P1 · ⚠️ `parallel_coordinates_plot` quebra no pandas 3

- **Onde:**
  [visualizations.py:1690](../maui/visualizations/visualizations.py#L1690) —
  `df[color_col].dtype == object`.
- **Problema:** no pandas 3, strings têm dtype `str` por padrão, não `object`. O
  ramo categórico não é usado e strings são passadas como cor numérica. Ver
  `DEP-10`.
- **Correção:** `pd.api.types.is_numeric_dtype` para decidir.
- **Feito na F0.10:** o lock atualizado instala o pandas 3.1.2 no Python 3.11 e
  no 3.12, e a falha apareceu na CI (`cmax` recebia uma string). Confirmado; a
  correção acima entrou na 0.2.8. A `LOG-V42` continua na `F1.7`.

### LOG-V42 · P2 · 🔎 Cores com NaN e booleanos

- NaN em `color_col` vira o código `-1`, e o mapeamento de cores fica deslocado.
- `bool` é tratado como numérico.

---

## `maui.eda` — [eda.py](../maui/eda/eda.py)

### LOG-E01 · P0 · ✅ O relatório PDF quebra com `NameError`

- **Onde:** [eda.py:709](../maui/eda/eda.py#L709) e
  [eda.py:716](../maui/eda/eda.py#L716) chamam `histogram_analysis`, renomeada
  para `stacked_bar_analysis` no commit `b85a3fb`.
- **Evidência:** `NameError: name 'histogram_analysis' is not defined`. Nenhum
  teste cobre a função, e o pylint aponta E0602.

### LOG-E02 · P0 · ✅ `import pkg_resources`

- O import fica no topo do módulo ([eda.py:36](../maui/eda/eda.py#L36)). Ver
  `DEP-01`: o **módulo inteiro** deixa de importar.

### LOG-E03 · P1 · ✅ `card_summary` quebra com colunas de arrays

- `df.nunique(axis=0)` é calculado sobre **todas** as colunas. Com índices por
  bin, isso gera `TypeError: unhashable type: 'numpy.ndarray'`. Também é
  desperdício.
- As colunas `file_path`, `dt` e `duration` estão fixas no código.
- Há `delta={"reference": 320}`, que sobrou e não tem efeito no modo `number`.

### LOG-E04 · P1 · ✅ `daily_distribution_analysis` altera o DataFrame do usuário

- **Onde:** `df[date_column] = pd.to_datetime(...)`
  ([eda.py:479](../maui/eda/eda.py#L479)).

### LOG-E05 · P1 · 🔎 `nbins=num_days` não garante 1 bin por dia

- O Plotly trata `nbins` como um máximo e escolhe tamanhos "redondos". Com dias
  faltando no meio do período, cada bin cobre mais de um dia.
- **Correção:** `xbins=dict(size=86_400_000)`, ou pré-agregar por dia e usar
  `px.bar`.

### LOG-E06 · P2 · 🔎 `duration_distribution`

- A coluna `duration` está fixa.
- O rótulo do eixo y, "Density (number of files)", está errado: é densidade de
  probabilidade.
- O rug plot desenha todos os pontos (ver `PERF-E01`).
- `ff.create_distplot` é legado (⚠️ verificar o status no plotly 7).

### LOG-E07 · P2 · 🔎 `heatmap_analysis`

- Conta pela coluna `file_path`, que está fixa.
- `sorted(df[x].unique())` falha com tipos misturados ou NaN.
- O título está em português ("Número de arquivos de áudio por"), e o resto do
  pacote está em inglês.

### LOG-E08 · P2 · 🔎 PDF específico do LEEC

- As colunas `landscape`, `environment` e `dt` estão fixas.
- Usa a API do fpdf 1.x e kaleido 0.2.1 (ver `DEP-04`, `DEP-05`).
- Há um erro de digitação no texto ("Maui Sotware").
- **Decidido:** generalizar, com HTML como saída padrão e PDF como opção.
  Proposta em `07` §3:
  `eda.summary_report(catalog, path, categories=[...], title=..., logo=None, format="html")`,
  sem colunas nem papel timbrado fixos.

### LOG-E09 · P1 · ✅ Linhas sem categoria somem dos gráficos

- Achado na `F1.10`. `stacked_bar_analysis`, `daily_distribution_analysis`,
  `duration_analysis` e `heatmap_analysis` descartam, sem aviso, as linhas sem
  valor na coluna da categoria, e as contagens ficam menores que o catálogo.
- **Correção:** uma categoria "(missing)", como nos gráficos de `visualizations`
  (`F1.9`).

### LOG-E10 · P1 · ✅ `heatmap_analysis` troca os eixos

- Achado na `F1.10`. O `px.imshow` põe o índice da tabela no eixo y, e o índice
  era `x_axis`. A docstring diz o contrário.

### LOG-E11 · P1 · `stacked_bar_analysis` junta categorias numéricas

- Achado na `F1.11`. Com categorias numéricas, como o número do local, o
  `px.histogram` agrupa valores próximos na mesma barra (60 locais viram 7
  barras). O `eda.summary_report` já passa as categorias como texto. Falta a
  função pública, na `F4.3`.
- **Correção:** um eixo de categorias, com uma barra por valor.

---

## `maui.samples` — [audio_samples.py](../maui/samples/audio_samples.py)

### LOG-S01 · P0 · ✅ API v2 do Xeno-canto desligada

- Ver `DEP-02`. `_get_xc_dataset` recebe 404, imprime `Error: 404` e devolve um
  DataFrame vazio. Em seguida, `_download_xc_files` roda sobre esse DataFrame
  vazio. O usuário não vê nenhuma exceção.

### LOG-S02 · P1 · 🔎 Paginação ignorada

- Só a primeira página de resultados é baixada.

### LOG-S03 · P1 · 🔎 Requisições frágeis

- A query não é codificada para URL. Valores com espaço precisam de aspas no XC.
- `requests.get` não tem timeout, e não há retry.
- `urlretrieve` roda sequencialmente e sem timeout.

### LOG-S04 · P1 · ✅ `get_audio_sample` baixa sempre, e para dentro do pacote instalado

- **Problema:**
  - O arquivo vai para `maui/samples/data/leec.zip`, dentro do diretório do
    pacote ([audio_samples.py:117](../maui/samples/audio_samples.py#L117)). Em
    instalações de sistema ou conda esse diretório pode ser somente leitura, e o
    pacote fica poluído.
  - Não há cache nem checksum.
  - Em caso de zip inválido, devolve `None` em vez de lançar erro.
  - Faz `print` dos caminhos.
- **Evidência:** a execução dos testes criou um arquivo de 375 MB em
  `maui/samples/data/` (que removi depois).
- **Correção:** `pooch`, com cache no diretório de usuário, hash e um asset de
  GitHub Release (decidido; ver `DEP-08`).

### LOG-S05 · P2 · 🔎 O DataFrame do XC não segue o schema do maui

- Tem colunas de listas e dicts e não traz `file_path`, `timestamp_init` nem
  `duration`.
- Nos notebooks locais o usuário precisou remover as colunas não-hasheáveis,
  renomear colunas, calcular a duração e converter MP3 para WAV à mão.
