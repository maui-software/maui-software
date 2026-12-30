# 06 — Testes

Legenda em [README.md](README.md).

## Estado atual (medido em 2026-12-23)

- **81 testes: 78 passam e 3 falham.** Sem o teste que baixa da rede: 77 passam
  e 3 falham, em cerca de 6 s.
- **Cobertura de 65%** (`--cov=maui`):

| Módulo                     | Cobertura | Lacunas relevantes                                                                                                       |
| -------------------------- | --------- | ------------------------------------------------------------------------------------------------------------------------ |
| `files_metadata.py`        | 100%      | as linhas executam, mas os casos de erro de lógica (`LOG-M01` a `M03`) não são testados                                  |
| `io.py`                    | 92%       | o ramo Parquet do `store_df`                                                                                             |
| `utils.py`                 | 88%       | as conversões de unidade e o caminho com índices                                                                         |
| `samples/audio_samples.py` | 63%       | `get_audio_sample` só é testado com download real                                                                        |
| `visualizations.py`        | 61%       | os ramos `group_by` de radar, histograma e violino; o display e o caminho dask do false-color; os modos do espectrograma |
| `acoustic_indices.py`      | 54%       | o caminho dask, a montagem do resultado e os casos de erro                                                               |
| `eda.py`                   | 49%       | **todo o PDF** (linhas 659 a 797)                                                                                        |

## Achados

### TEST-01 · P0 · ✅ Três testes falhando

- **Correção (2026-12-23):** Só existe no WIP não commitado; no HEAD `8760541`
  não se aplica, e preservar o WIP num branch (`12-plano.md`, `P.1`) resolve. No
  HEAD a suíte passa inteira: 80/80 sem o teste de rede.
- `test_calculate_acoustic_indices` e `test_calculate_acoustic_indices_parallel`
  fazem mock de `to_csv`, `read_csv` e `os.makedirs`. Com a troca para Parquet
  no working tree, o código chama `to_parquet`, e o diretório "criado" pelo mock
  não existe:
  `OSError: Cannot save file into a non-existent directory: 'temp_dir'`.
- `test_display_false_color_spectrogram_plot` falha por causa do `LOG-V20`.

### TEST-02 · P1 · ✅ Teste com download real de 375 MB para dentro do pacote

- `test_get_audio_sample_valid_dataset_leec` chama o Google Drive de verdade. O
  zip vai para `maui/samples/data/leec.zip`, no código-fonte; o `extract_path`
  vai para o `tmp_path`.
- Isso deixa a CI lenta e instável, sujeita à cota do Drive, e suja o
  repositório. Ver `CI-06`.

### TEST-03 · P1 · ✅ Testes escrevem no diretório do repositório

- Os testes de `utils` usam `output_dir="output"`, relativo ao CWD: a execução
  criou `./output/*.wav`.
- Os testes de `acoustic_indices` usam `temp_dir="./temp_dir"`.
- Esses arquivos ficam no repositório e podem acabar commitados. A execução
  desta revisão criou `output/` e `maui/samples/data/`, que eu removi depois.
- **Correção:** sempre usar `tmp_path`.

### TEST-04 · P1 · ✅ Excesso de mocks: os testes testam os mocks

- Os testes de `calculate_acoustic_indices` simulam o I/O inteiro. Por isso:
  - quebraram por uma mudança de implementação que não muda o comportamento (CSV
    para Parquet);
  - **não detectaram** os bugs reais: índice inteiro (`LOG-A02`), arquivo
    corrompido (`LOG-A01`) e mistura de arquivos temporários (`LOG-A05`).
- **Correção:** fixtures com WAVs sintéticos pequenos (de 1 a 2 s, gerados com
  numpy em milissegundos) e execução real. Mock só para a rede.

### TEST-05 · P1 · ✅ Asserções fracas

- 15 asserções da suíte só verificam `isinstance(fig, go.Figure)` ou
  `is not None`, e em vários testes é a única asserção.
- `test_polar_bar_plot_valid_input` passa com 366 dias, mesmo com a categoria
  fantasma "0" (`LOG-V31`) e a sobreposição angular (`LOG-V30`).
- **Correção:** verificar o _conteúdo_ da figura: nomes e quantidade de traços,
  a ordem dos eixos, os valores de `z` e `r`, os ranges. Funções puras de
  preparação de dados (`_prepare_*`) testáveis sem Plotly ajudam muito.

### TEST-06 · P2 · ✅ Efeitos colaterais globais

- `sys.modules["tqdm"] = MagicMock()` no import de `test_audio_samples.py`
  substitui o `tqdm` para **toda** a sessão de testes. O resultado passa a
  depender da ordem dos testes.
- Vários `@patch("os.path.exists")` são globais.
- **Correção:** usar `monkeypatch` ou `patch` com o escopo do teste, apontando o
  alvo exato (`maui.samples.audio_samples.tqdm`).

### TEST-07 · P2 · 🔎 Fixture pesada e repetida

- Vários testes de `io` e `utils` extraem o zip de 20 MB, cada um no seu
  `tmpdir`.
- **Correção:**
  - um `conftest.py` com fixtures de escopo `session`;
  - um gerador de dataset sintético
    `maui.testing.make_synthetic_dataset(n_files, duration, sr, format_name, gaps=..., corrupt=...)`,
    que serve aos testes e à documentação;
  - manter só alguns arquivos reais pequenos para os testes de integração.

### TEST-08 · P2 · 🔎 Categorias de teste ausentes

- **Imutabilidade da entrada** em todas as funções públicas (`UX-01`).
- **Bordas:** DataFrame vazio, NaN nas colunas de índice e de categoria, índice
  constante, uma única categoria, categorias numéricas.
- **Dados reais de campo:** `.WAV` maiúsculo, subpastas, WAV float32 ou 24 bits,
  estéreo, taxas de amostragem misturadas, duty cycle, vários sítios, arquivo
  truncado.
- **Paralelismo com `spawn`**, simulando Windows e macOS no Linux via
  `mp.get_context("spawn")`.
- **Um teste de regressão por item `LOG-*` corrigido**, nomeado com o ID para
  rastreabilidade.
- **Smoke test de importação** de todos os subpacotes numa venv limpa (teria
  pego o `DEP-01`).

### TEST-09 · P2 · 🔎 Sem benchmarks de escala

- Não há como saber se uma mudança degrada a performance.
- **Correção:** um benchmark com `pytest-benchmark` ou `asv` sobre um dataset
  sintético (por exemplo 1.000 arquivos de 60 s), medindo a varredura, os
  índices e a pirâmide do false-color. Não precisa rodar em todo PR, só sob
  demanda ou semanalmente.

### TEST-10 · P3 · 🔎 Organização

- O nome `test_files__metadata.py` tem um underscore duplo.
- Os testes não estão organizados por camadas (unidade e integração).
- Não há `[tool.pytest.ini_options]` com `testpaths`, `markers` (`network`,
  `slow`) e `filterwarnings = error::DeprecationWarning:maui`. Esse último faria
  os próprios avisos de depreciação do maui aparecerem como falha.
- **Correção (2026-12-30):** esse filtro compara o módulo de quem chama. Ele
  pega o maui usando algo depreciado, não os avisos que o maui emite para o
  usuário.
