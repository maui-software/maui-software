# 03 — Experiência do usuário e consistência da API

Legenda em [README.md](README.md). Os itens aqui são sobre como o pacote se
comporta para quem o usa. Os bugs pontuais estão em `01`.

## UX-01 · P1 · ✅ Funções alteram o DataFrame recebido

- **Casos confirmados:**
  - `diel_plot` (`LOG-V10`);
  - `daily_distribution_analysis` (`LOG-E04`);
  - `parallel_coordinates_plot` (`LOG-V40`);
  - `false_color_spectrogram_prepare_dataset` (`LOG-U02`).
- **Impacto:** em notebook, rodar uma célula duas vezes dá resultados
  diferentes. Um usuário que chama `diel_plot` perde a coluna de hora original.
- **Regra proposta:** nenhuma função pública altera a entrada. Copiar apenas as
  colunas necessárias (`df[cols].copy()`), o que também resolve `PERF-V01`.
  Adicionar um teste genérico que compare a entrada antes e depois, para todas
  as funções públicas.

## UX-02 · P1 · 🔎 Exibição e retorno inconsistentes

| Função                          | Parâmetro de exibição | Retorno                                                                  |
| ------------------------------- | --------------------- | ------------------------------------------------------------------------ |
| `card_summary`                  | `show_plot`           | `(dict, fig)`                                                            |
| `heatmap_analysis`              | `show_plot`           | `(df, fig)`                                                              |
| demais `eda` e `visualizations` | `show_plot`           | `fig`                                                                    |
| `false_color_spectrogram_plot`  | `display`             | `np.ndarray` (a figura nunca é devolvida; `fig.show()` é sempre chamado) |

- **Proposta:**
  - toda função de plot devolve a `go.Figure`; as que também calculam dados
    expõem esses dados por uma função separada (`compute_*` / `plot_*`) ou por
    um objeto de resultado;
  - um parâmetro único `show` (ou nenhum, já que em notebook a figura retornada
    é exibida sozinha);
  - para o false-color, separar
    `false_color_spectrogram(...) -> FalseColorImage` (dados) de
    `plot_false_color_spectrogram(img) -> Figure`.

## UX-03 · P1 · 🔎 Tamanho da figura: três convenções

- Dict `fig_size={"height", "width"}`: radar, histograma, violino, espectrograma
  e o false-color (este via kwargs).
- `**kwargs` com `height`/`width`: `diel_plot`, `polar_bar_plot`,
  `heatmap_analysis`. Só têm efeito se os dois forem passados.
- Sem nenhum controle: `parallel_coordinates_plot` e várias funções do `eda`.
- **Proposta:** parâmetros explícitos `width=None, height=None, title=None`,
  mais `**layout` repassado ao `fig.update_layout`.

## UX-04 · P1 · ✅ Contratos de colunas ocultos

- `eda.card_summary` e o PDF exigem as colunas `file_path`, `dt` e `duration`.
  `get_audio_info` **não gera** `dt`, e o próprio docstring manda o usuário
  criar com `pd.to_datetime(df["timestamp_init"]).dt.date`.
- O display do false-color usa uma coluna `timestamp` criada internamente, que
  sobrescreve uma coluna do usuário com o mesmo nome.
- `heatmap_analysis` conta pela coluna `file_path`.
- **Proposta:** um schema canônico documentado (`maui.schema`) com constantes:
  - `FILE_PATH`, `START`, `END`, `DURATION`, `DATE`, `SAMPLE_RATE`, `CHANNELS`,
    `SITE`;
  - `get_audio_info` sempre produz essas colunas;
  - as funções recebem os nomes das colunas como parâmetros, com esses valores
    como padrão.

## UX-05 · P1 · 🔎 Validação e erros

- `assert` é usado para validar entrada, e é removido com `python -O`.
- Os tipos de exceção são inadequados:
  - `Exception` genérica (11 ocorrências, pylint W0719);
  - `AttributeError` e `IndexError` para valores inválidos;
  - o certo seria `ValueError`, `KeyError` ou `TypeError`.
- Há erros "engolidos" com `print` e `continue` (segmentação, duração,
  downloads), e falhas silenciosas (`return None`, DataFrame vazio).
- **Proposta:**
  - uma hierarquia `maui.errors`: `MauiError`, com `FileNameFormatError`,
    `AudioReadError`, `SchemaError` e `ContiguityError`, cada uma herdando
    também da exceção padrão adequada;
  - validação centralizada (`_require_columns(df, cols)`);
  - `warnings.warn` com uma categoria própria (`MauiWarning`) para os casos
    recuperáveis.

## UX-06 · P1 · 🔎 `print` em vez de logging e progresso

- Exemplos: "Calculating acoustic indices...", "usando dask", os caminhos
  impressos em `get_audio_sample` e prints dentro dos workers.
- Para jobs de horas não há barra de progresso, ETA nem resumo de falhas.
- **Proposta:** `logging.getLogger("maui")`, `tqdm` opcional (`progress=True`) e
  um resumo final com o número de arquivos processados, falhos e pulados, e onde
  está o log de erros.

## UX-07 · P1 · ✅ Paralelismo frágil em notebooks e em outros sistemas

- As funções do usuário (`pre_calculation_method` e os métodos de índice)
  precisam ser serializáveis com pickle por referência. Lambdas falham sempre
  (✅ `Can't pickle local object '<lambda>'`).
- Com `spawn`, que é o padrão no Windows e no macOS, funções definidas numa
  célula de notebook falham com
  `Can't get attribute ... on <module '__main__'>`. O README diz que o pacote
  foi testado no Windows.
- ⚠️ No Python 3.14 o método padrão no Linux deixou de ser `fork` (passou a
  `forkserver`). Os notebooks Linux também passam a falhar ao migrar para 3.14.
  **A confirmar** com um teste em 3.14 na CI.
- **Proposta:** um executor `dask.distributed` (decisão 3; ver
  [11-execucao-distribuida.md](11-execucao-distribuida.md)), que serializa com
  cloudpickle e funciona com funções de notebook e lambdas (✅ lambda em
  `forkserver` no Python 3.14). Além disso, presets importáveis (`ARQ-07`), para
  que a maioria dos usuários não precise passar funções próprias.
- A análise completa de robustez (hang com worker morto, vazamento de processos,
  PyInstaller) está em [09-paralelismo.md](09-paralelismo.md).

## UX-08 · P2 · 🔎 A API de índices plugáveis exige muito código repetido

- Todo exemplo do docstring repete cerca de 40 linhas de
  `pre_calculation_method` mais 3 funções (`get_aci`, `get_spectral_events`,
  ...).
- O usuário precisa saber quais índices são por bin (necessários para o
  false-color) e quais são escalares.
- Não há um catálogo de índices prontos.
- **Proposta:** presets mais um registro de índices (`ARQ-07`). A API plugável
  continua disponível para usuários avançados.

## UX-09 · P2 · 🔎 Nomes de parâmetros inconsistentes

- Coluna de tempo: `datetime_col`, `date_time_col`, `date_col` e `date_column`.
- Coluna de categoria: `category_column`, `categories_col`, `color_col`,
  `group_by` e `color_map_col`.
- DataFrame de entrada: `df` e `df_init`.
- Escala: `unit="scale_02"` é opaco. Aceitar `window=0.2` (segundos) ou strings
  `"200ms"`/`"1min"`, e manter `scale_*` como aliases deprecados.
- `store_duration=1` (int onde se espera bool). `perc_sample` seria melhor como
  `sample_frac` com `seed`.

## UX-10 · P2 · 🔎 Nomes de funções e módulos

- `export_file_names_summary_pdf_leec`: nome específico de um dataset na API
  pública. Proposta:
  `eda.summary_report(df, path, categories=[...], title=...)`.
- `indices_histogram_plot` em `visualizations` convive com
  `stacked_bar_analysis`, `duration_analysis` e similares em `eda`: os sufixos
  `_plot` e `_analysis` não seguem um critério.
- `from maui import io` sombreia o `io` da stdlib no namespace do usuário (P3).
  Vale considerar um alias `maui.audio_io` ou `maui.catalog`.
- `get_blu_grn_palette` é público, não está documentado e não é usado
  (`LOG-U10`).

## UX-11 · P2 · 🔎 Tipagem incompleta

- Muitas assinaturas não têm type hints. Os retornos (`-> np.array`) estão
  errados ou ausentes. Não há `py.typed`.
- **Proposta:** hints completos, `py.typed` e mypy ou pyright na CI (modo
  básico).

## UX-12 · P2 · ✅ Mistura de idiomas na saída

- Há textos em português visíveis ao usuário: o título do `heatmap_analysis`, o
  erro e o `print` do caminho dask, e os comentários. O resto está em inglês.
- **Proposta:** saída e mensagens em inglês, de forma consistente.

## UX-13 · P2 · 🔎 Qualidade visual e acessibilidade dos gráficos

- Os títulos são fixos, sem parâmetro `title`, e têm erros de digitação
  ("Comparisson").
- Os eixos não mostram unidades. No false-color, o eixo y mostra bins em vez de
  Hz (`LOG-V25`).
- A paleta qualitativa de 10 cores se repete a partir de 10 categorias, só com
  um warning. Não há opção de paleta amigável para daltônicos.
- **Proposta:** um tema maui (`plotly.io.templates`) com paleta acessível, e
  `title`/`labels` configuráveis.

## UX-14 · P2 · 🔎 Não há interface de linha de comando para jobs longos

- Processar TB dentro de um kernel Jupyter é frágil: se o kernel morre, tudo se
  perde.
- **Proposta:** uma CLI (`ARQ-08`): `maui scan`, `maui indices`, `maui pyramid`
  e `maui report`, retomáveis, com configuração em YAML ou TOML.

## UX-15 · P2 · 🔎 O dask está espalhado por flags `use_dask`

- Cada função ganhou uma flag `use_dask`, com o tipo de retorno mudando de
  `pd.DataFrame` para `dd.DataFrame`, e caminhos de código duplicados e
  divergentes (o do false-color tem bugs próprios: `LOG-V20` a `LOG-V22`).
- **Proposta:** uma abstração de fonte de dados (`ARQ-04`). As funções de
  visualização recebem um DataFrame pandas **ou** um store de features, e a
  agregação fora da memória fica num só lugar (DuckDB, `EXE-05`). O Dask fica só
  como executor do cálculo, e as flags `use_dask` não são publicadas (`11` §6).

## UX-16 · P3 · 🔎 Formatos de nome de arquivo

- `format_name` é obrigatório, mas não há como listar os formatos disponíveis. O
  único formato embutido é o do LEEC.
- **Proposta:**
  - uma função `files_metadata.list_formats()`;
  - formatos comuns embutidos: AudioMoth (`YYYYMMDD_HHMMSS.WAV`), Song Meter
    (`PREFIX_YYYYMMDD_HHMMSS.wav`) e o LEEC;
  - `format_name="auto"`, que tenta cada um.

## UX-17 · P2 · 🔎 Sem proveniência dos resultados

- Os resultados não registram a versão do maui e do maad, os parâmetros da STFT,
  a janela, o canal nem a data. Isso é essencial para reprodutibilidade
  científica.
- **Proposta:** guardar essas informações nos metadados do store (no
  `schema.metadata` do Parquet ou nos atributos do Zarr), mais um
  `maui.provenance(store)`.

## UX-18 · P2 · ✅ Só WAV é suportado

- MP3 e FLAC não são aceitos. Os notebooks locais mostram um usuário convertendo
  MP3 do Xeno-canto para WAV, o que gerou 3 GB de arquivos.
- **Proposta:** leitura via `soundfile` (libsndfile lê WAV, FLAC, OGG e, desde a
  1.1, MP3). O FLAC também reduz o armazenamento de datasets de campo em 40% a
  60%.

## UX-19 · P2 · 🔎 Amostras e Xeno-canto pouco práticos

- Ver `LOG-S04` e `LOG-S05`. A proposta é que `get_xc_data` devolva o schema do
  maui, já com `file_path`, `timestamp_init` e `duration`, e sem as colunas de
  listas e dicts.
- **Decidido:** manter o Xeno-canto (API v3) com a chave **de cada usuário**.
  Ver `DEP-02` para o que a lib precisa deixar claro.
- **Decidido:** a amostra LEEC passa a ser um asset de GitHub Release, baixado
  via pooch (`DEP-08`).
