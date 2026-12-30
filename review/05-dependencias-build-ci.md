# 05 — Dependências, versão de Python, empacotamento, CI e higiene do repositório

Legenda em [README.md](README.md). As versões "latest" foram consultadas no PyPI
em 2026-12-23.

## 1. Tabela de dependências de runtime

As versões instaladas são as da venv do poetry (que segue o `poetry.lock`).

| Pacote                       | Declarado                | Instalado | Latest                                        | Uso real no código                                                                                    | Ação proposta                                                                                                                                       |
| ---------------------------- | ------------------------ | --------- | --------------------------------------------- | ----------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| python                       | `>=3.10,<3.13`           | 3.12.3    | 3.14                                          | —                                                                                                     | **`>=3.11` (decidido**, ver `DEP-06`), testar 3.11 a 3.14, sem teto rígido                                                                          |
| scikit-maad                  | `^1.3.0`                 | 1.5.0     | 1.5.2                                         | sim (core)                                                                                            | `>=1.5`                                                                                                                                             |
| numpy                        | `>=1.21`                 | 2.2.4     | 2.5.5 (py≥3.12; a última para 3.11 é a 2.4.6) | sim                                                                                                   | `>=2.0`                                                                                                                                             |
| pandas                       | `>=1.5`                  | 2.2.3     | 3.1.2 (py≥3.11)                               | sim                                                                                                   | `>=2.2`, testar 2.2 e 3.x (`DEP-10`)                                                                                                                |
| plotly                       | `^5.16.1` (**<6**)       | 5.24.1    | 7.2.0                                         | sim                                                                                                   | `>=6.1`, migrar e testar na 7 (`DEP-11`)                                                                                                            |
| pyarrow                      | `^17.0.0` (**<18**)      | 17.0.0    | 27.0.0 (py≥3.11)                              | sim (parquet)                                                                                         | `>=15`, sem teto                                                                                                                                    |
| pyyaml                       | `^6.0.1`                 | 6.0.2     | 6.0.5                                         | sim                                                                                                   | `>=6.0`                                                                                                                                             |
| tqdm                         | `^4.66.1`                | 4.67.1    | 4.70.2                                        | sim (samples)                                                                                         | `>=4.66`; passar a usar também no cálculo de índices                                                                                                |
| audioread                    | `^3.0.0`                 | 3.0.1     | 3.1.0                                         | sim (duração)                                                                                         | **substituir por `soundfile`**. A 3.0.x não importa em Python ≥3.13, porque `aifc` e `sunau` saíram da stdlib; a 3.1 corrige isso (`standard-aifc`) |
| fpdf                         | `^1.7.2`                 | 1.7.2     | **abandonado (2015)**                         | sim (PDF)                                                                                             | trocar por **`fpdf2`** num extra `[report]` (`DEP-05`)                                                                                              |
| kaleido                      | `==0.2.1`                | 0.2.1     | 1.5.2                                         | sim (PDF, `write_image`)                                                                              | extra `[report]`, `>=1.0`, que exige Chrome ou Chromium (`DEP-04`)                                                                                  |
| gdown                        | `^5.2.0`                 | 5.2.0     | 7.0.1                                         | sim (amostra LEEC)                                                                                    | **remover**; usar `pooch` com um asset de GitHub Release (decidido, `DEP-08`)                                                                       |
| dask                         | `^2025.7.0` (**<2026**)  | 2025.7.0  | 2026.11.0                                     | sim (flags `use_dask`)                                                                                | **core**, `>=2026.1`, mas só como dependência do `distributed`. As flags `use_dask` e o `dask.dataframe` saem (decisão 3, `11`)                     |
| distributed                  | `^2025.7.0`              | 2025.7.0  | 2026.11.0                                     | **não** hoje (só um `Client` comentado)                                                               | **core**, como executor do cálculo (`EXE-01`). Ele fixa a versão exata do `dask`, então os dois sobem juntos                                        |
| fastparquet                  | `^2024.5.0`              | 2024.11.0 | 2026.11.0                                     | **não** (o pandas usa pyarrow)                                                                        | **remover**                                                                                                                                         |
| matplotlib                   | `^3.8.3`                 | 3.10.1    | 3.11.2                                        | só em `get_blu_grn_palette`, que não é usado, e num `import matplotlib as plt` que também não é usado | **remover** a dependência direta (continua como dependência transitiva do maad)                                                                     |
| pydub                        | `^0.25.1`                | —         | —                                             | **não**                                                                                               | **remover**                                                                                                                                         |
| objgraph                     | `^3.6.1`                 | 3.6.2     | 3.7.0                                         | **não** (é ferramenta de debug)                                                                       | **remover**                                                                                                                                         |
| requests                     | — (**não declarado**)    | via gdown | —                                             | sim (Xeno-canto)                                                                                      | declarar, ou trocar por `urllib`                                                                                                                    |
| setuptools / `pkg_resources` | — (**não declarado**)    | 78.1.0    | 84.2.1 (**sem `pkg_resources`**)              | sim (eda)                                                                                             | **trocar por `importlib.resources`** (`DEP-01`)                                                                                                     |
| python-dateutil              | — (transitivo do pandas) | —         | —                                             | sim (diel)                                                                                            | trocar por parsing do pandas                                                                                                                        |

**Novas dependências propostas.** Todas são leves, com wheels para Linux, macOS
e Windows.

- `soundfile`: lê cabeçalho e blocos de WAV, FLAC, OGG e MP3 (`ARQ-02`).
- `pooch` (com `platformdirs`): cache e download de amostras.
- `zarr>=3.1`: índices por bin (`ARQ-04`). A 3.4 exige Python ≥3.12; no 3.11 o
  resolver fica na 3.1.6.
- `duckdb`: agregação fora da memória (`EXE-05`). Wheel de 38 MB, sem
  dependências.
- `array-api-compat`: o caminho numérico independente de backend (`10-gpu.md`).
  0,1 MB, Python puro.
- `pillow`: PNG do false-color. Já vem como dependência transitiva.
- O executor de processos é o `distributed`, que já está declarado (ver a linha
  dele na tabela). O `joblib`/`loky` proposto antes foi descartado depois dos
  experimentos de `11`.

## 2. Tabela de dependências de desenvolvimento

| Pacote                   | Declarado           | Latest        | Ação                                                                                                |
| ------------------------ | ------------------- | ------------- | --------------------------------------------------------------------------------------------------- |
| black                    | `^24.3.0`           | 26.12.0       | trocar `black` e `pylint` por **`ruff`** (lint e format), mantendo o `pylint` só se o Codacy exigir |
| pylint                   | `^3.1.0`            | 4.2.1         | `>=4`, ou ver a linha acima                                                                         |
| pytest / pytest-cov      | `^8.2.1` / `^5.0.0` | 9.2.0 / 7.1.0 | atualizar                                                                                           |
| sphinx                   | `^7.2.6`            | 9.2.0         | atualizar, junto com o tema e as extensões                                                          |
| sphinx-rtd-theme         | `^2.0.0`            | 3.1.1         | atualizar (ou trocar por `pydata-sphinx-theme`)                                                     |
| sphinx-autodoc-typehints | `^2.0.0`            | 3.17.13       | atualizar (⚠️ verificar a compatibilidade com o numpydoc)                                           |
| numpydoc                 | `^1.7.0`            | 1.11.0        | atualizar e usar o `numpydoc lint`                                                                  |
| ghp-import               | `^2.1.0`            | —             | remover; usar `actions/deploy-pages`                                                                |
| jupyterlab               | `^4.1.5`            | 4.7.0         | tirar do grupo `dev` e criar um grupo `notebooks` opcional                                          |

---

## 3. Achados

### DEP-01 · P0 · ✅ `pkg_resources` foi removido do setuptools

- **Onde:** `import pkg_resources` em [eda.py:36](../maui/eda/eda.py#L36), usado
  no PDF (linhas 738 e 741).
- **Evidência:**
  - o wheel do setuptools 84.2.1 não contém `pkg_resources/`;
  - o setuptools não é dependência declarada, e venvs novas no Python 3.12 nem o
    instalam;
  - mesmo na venv atual (78.1.0) já aparece `DeprecationWarning`.
- **Impacto:** `from maui import eda` gera `ModuleNotFoundError` em instalações
  novas.
- **Correção:** `importlib.resources.files("maui") / "data" / "letterhead.png"`,
  que já é usado em `files_metadata`. O resultado não é um caminho de texto, e o
  fpdf 1.7.2 só aceita texto (✅ com um `Path`, `image()` lança
  `AttributeError: 'PosixPath' object has no attribute 'rfind'`). Então: abrir
  com `importlib.resources.as_file(...)`, manter o contexto aberto enquanto o
  PDF é gerado e passar `str(path)` ao `fpdf.image`, para as duas imagens do
  timbre.

### DEP-02 · P0 · ✅ API v2 do Xeno-canto desligada; a v3 exige chave

- **Evidência:**
  - `GET https://xeno-canto.org/api/2/recordings?query=cnt:brazil` devolve HTTP
    404: _"Xeno-canto API v2 is no longer available"_;
  - a v3 sem chave devolve _"Missing or invalid 'key' parameter"_.
- **Correção:**
  - migrar para a v3, implementando paginação, codificação da query, timeout e
    retry;
  - ⚠️ a documentação da v3 não pôde ser lida (o site bloqueia acesso
    automatizado). Conferir manualmente a sintaxe da query (a v3 parece exigir
    tags, como `cnt:`) e os campos de paginação.
  - **Verificado em 2026-12-25 (F0.6, #98)** pelo mantenedor, com a própria
    chave e `tests/data/record_xc_v3.py`: endpoint
    `https://xeno-canto.org/api/3/recordings` com `query`, `page` e `key`; a
    resposta traz `numRecordings`, `numSpecies`, `page`, `numPages` e
    `recordings`, com 100 gravações por página; valores com espaço vão entre
    aspas (`cnt:"united kingdom"`); a v3 só aceita tags, e uma tag desconhecida
    devolve HTTP 400 com `{"error": "client_error", "message": ...}`; chave
    inválida devolve HTTP 401 no mesmo formato, apontando para
    `https://xeno-canto.org/account`.
- **Decidido: manter, com a chave de cada usuário.** A lib deve deixar isso
  claro e não criar armadilhas:
  - `samples.xeno_canto(query, key=None)`: sem `key`, a função lê
    `XENO_CANTO_API_KEY`;
  - sem nenhuma das duas, um erro específico (`XenoCantoKeyError`) explica que a
    chave é pessoal, onde obtê-la (a página da conta no xeno-canto.org) e as
    duas formas de passá-la;
  - a chave **nunca** é logada, gravada em arquivos de saída ou de configuração
    de job, nem registrada na proveniência. Por isso a config de job (`ARQ-12`)
    referencia a variável de ambiente, não o valor;
  - na UI, a chave é uma preferência do usuário guardada pela aplicação, e no
    servidor, por usuário. Isso é assunto da aplicação (decisão 7);
  - a docstring, o guia de samples e o README dizem isso explicitamente;
  - os testes usam respostas gravadas (mock), sem chave real na CI.

### DEP-03 · P1 · 🔎 Tetos de versão (caret `^`) numa biblioteca

- O `^` do Poetry vira um teto: `plotly<6`, `pyarrow<18`, `dask<2026`,
  `fastparquet<2025`, `gdown<6`, além de `kaleido==0.2.1` e `python<3.13`.
- Numa biblioteca, isso torna o maui **não instalável** junto com qualquer
  ambiente moderno (por exemplo, um ambiente com pyarrow 18 ou mais) e o deixa
  defasado em poucos meses. Foi o que aconteceu.
- **Correção:** só limites inferiores (`>=`). A compatibilidade com versões
  novas é garantida pela CI, com o Dependabot e uma matriz de versões (ver
  `CI-10`).

### DEP-04 · P1 · 🔎 Kaleido 0.2.1

- A partir do plotly 6.1, o kaleido 0.x foi descontinuado em favor do kaleido
  1.x (⚠️ conferir a versão exata em que o suporte foi removido). O kaleido 1.x
  não traz o Chrome junto: precisa de um Chrome ou Chromium instalado
  (`kaleido.get_chrome_sync()` ou `plotly_get_chrome`).
- **Impacto:** o PDF e qualquer `write_image` precisam de passos extras de
  instalação, inclusive na CI.
- **Achado na F1.2 (2026-12-30):** no Windows, o kaleido 0.2.1 trava no
  `write_image` (3 dos 4 Pythons na primeira rodada da CI, os 4 na segunda).
  Quem gera o PDF do LEEC no Windows fica com o processo parado, sem erro. A
  `F1.8` troca pelo kaleido 1 e volta a rodar o teste do PDF no Windows.
- **Correção:**
  - extra `[report]`;
  - uma mensagem de erro clara quando o Chrome não estiver disponível;
  - para o false-color, gerar o PNG com Pillow diretamente a partir do array,
    sem kaleido (`ARQ-05`).

### DEP-05 · P1 · 🔎 fpdf 1.7.2 está abandonado

- **Correção:** `fpdf2` mantém o mesmo `import fpdf`. Pontos de atenção na
  migração:
  - `output(name, "F")` (o parâmetro `dest` foi descontinuado);
  - `cell(..., ln)` virou `new_x`/`new_y`;
  - as fontes core em latin-1, porque textos em português precisam de uma fonte
    TTF Unicode.
- O fpdf2 2.9 exige Python ≥3.11.

### DEP-06 · P1 · ✅ Política de versão do Python

- Python 3.10 chegou ao fim de vida em out/2026, e a CI ainda usa 3.9.
- O teto `<3.13` exclui as versões 3.13 e 3.14, que são as atuais.
- numpy 2.5 e scipy 1.18 exigem ≥3.12. pandas 3, pyarrow 27, fpdf2 2.9 e
  platformdirs 4.16 exigem ≥3.11.
- **Decidido: `requires-python = ">=3.11"`.** Subir só se for necessário. Nada
  na proposta exige 3.12 hoje, conferido no PyPI em 2026-12-23:

  | Pacote                                                      | Mais recente | Exige          | Última para 3.11  |
  | ----------------------------------------------------------- | ------------ | -------------- | ----------------- |
  | numpy                                                       | 2.5.5        | ≥3.12          | 2.4.6 (mai/2026)  |
  | scipy                                                       | 1.18.1       | ≥3.12          | 1.17.1 (fev/2026) |
  | zarr                                                        | 3.4.2        | ≥3.12          | 3.1.6 (mar/2026)  |
  | xarray (extra)                                              | 2026.12.0    | ≥3.12          | 2026.9.0          |
  | pandas, pyarrow, duckdb, fpdf2, cupy, torch                 | —            | ≥3.11          | atual             |
  | dask, distributed, scikit-maad, soundfile, array-api-compat | —            | ≥3.10 ou menos | atual             |

- **Consequências:**
  - quem usa 3.11 fica com numpy, scipy e zarr de meados de 2026. É suficiente
    para tudo o que foi proposto;
  - ⚠️ **o `poetry.lock` resolve uma versão só para toda a faixa `>=3.11`**, o
    que provavelmente fixa numpy 2.4 e scipy 1.17 até no ambiente de
    desenvolvimento em 3.12+. Para não deixar as versões novas sem teste, a CI
    ganha um job "latest" que instala sem o lock (`pip install .[test]` no
    3.14), além do job com o lock e do job com as mínimas (`CI-05`). **Corrigido
    na F1.1:** a premissa estava errada. O Poetry 2 trava uma versão por faixa
    de Python quando precisa: o lock tem numpy 2.4.6 e scipy 1.17.1 para o 3.11,
    e numpy 2.6.0 e scipy 1.18.1 para o 3.12 ou mais novo. Então os jobs com o
    lock já testam as versões novas; o job "latest" continua útil para o que
    sair depois do lock.
- **Quando subir para 3.12:** no fim de vida do 3.11 (out/2027), ou antes, se
  uma dependência necessária passar a exigir 3.12 (por exemplo, um release do
  maad ou do zarr com uma correção de que o maui precise).

### DEP-07 · P2 · ✅ Dependências mortas e não declaradas

- **Mortas:** `objgraph`, `pydub`, `fastparquet` e `matplotlib` (direta). O
  `distributed` também não é usado hoje, mas passa a ser o executor (decisão 3).
- **Usadas sem declaração:** `requests`, `setuptools` e `python-dateutil`.
- `docs/requirements.txt` lista `pypalettes`, que não é usado, e omite `dask` e
  `pyarrow`, que são usados.
- **Correção:** um único lugar de verdade (o `pyproject.toml`). A CI de docs
  instala `.[docs]`.

### DEP-08 · P2 · 🔎 Distribuição de amostras via Google Drive (`gdown`) e no wheel

- **Problemas:**
  - o Google Drive tem limite de cota e muda o HTML com frequência, o que quebra
    o `gdown`;
  - não há checksum;
  - o download vai para dentro do pacote (`LOG-S04`).
- **O wheel tem 20,5 MB, dos quais 20 MB são o zip de teste**
  (`maui/data/audio_samples/leec_data_test_sample.zip`). Ele só serve para os
  testes, mas todo usuário o baixa.
- **Correção:**
  - **decidido:** publicar a amostra como asset de um GitHub Release dedicado
    (por exemplo a tag `samples-v1`, separada das releases do pacote). O limite
    por asset é de 2 GB, e o zip LEEC tem 375 MB;
  - a redistribuição foi autorizada (confirmado pelo usuário). Registrar a
    licença e a citação junto do asset;
  - `pooch.retrieve(url, known_hash=...)` com cache em
    `platformdirs.user_cache_dir("maui")`;
  - tirar o zip de teste do pacote e movê-lo para `tests/data/`, ou baixá-lo via
    pooch nos testes, com cache na CI.

### DEP-09 · P2 · ✅ A venv local diverge do lock

- O `pip check` acusa:
  `numba 0.61.0 has requirement numpy<2.2, but you have numpy 2.2.4`. O numba
  não está no lock: foi instalado à mão, provavelmente por um notebook.
- **Correção:** `poetry sync` (no Poetry 2). Documentar no CONTRIBUTING.

### DEP-10 · P1 · ⚠️ Riscos da migração para o pandas 3

- **Strings com dtype `str` por padrão**, não mais `object`. Afeta:
  - `parallel_coordinates_plot` (`LOG-V41`);
  - o `_convert_string_to_list` morto;
  - qualquer checagem de `dtype == object`.
- **Copy-on-Write como padrão:** atribuições encadeadas param de ter efeito.
  Revisar o código de usuário mostrado nos exemplos.
- **Assinaturas de `GroupBy.mean/std/...`:** argumentos posicionais podem ter
  passado a ser só por palavra-chave (⚠️ confirmar). O `_aggregate_dataframe` já
  está errado de qualquer jeito (`LOG-V12`).
- **`fillna` e downcasting:** mudaram de comportamento, com efeito em
  `polar_bar_plot`.
- **`DataFrame.applymap`:** foi removido (usado nos notebooks locais).
- **Achado na F0.10:** a inferência de string transforma o `None` de uma lista
  em `NaN`. O `local_file_path` do `get_xc_data` deixava de ser `None` para um
  download que falhou; a F0.10 cria a coluna com dtype `object`.
- **Avisos do pandas 4 corrigidos na F0.10:** `Series.dt.dayofyear` (use
  `day_of_year`) e `to_datetime` com inteiros e `format` (converter para texto
  antes), ambos no `polar_bar_plot`.
- **Correção:** CI com matriz pandas 2.2 e pandas 3.x. Rodar os testes com
  `pd.options.future.infer_string = True` já no pandas 2.2.

### DEP-11 · P2 · ⚠️ Migração do plotly 5 para 7

- **Pontos a verificar:**
  - `fig.append_trace`, usado em `card_summary` e descontinuado há muito tempo;
  - `ff.create_distplot`, que é legado;
  - a dependência de `narwhals` (compatível com pandas 3);
  - a mudança do kaleido (`DEP-04`).
- **Verificado na F1.1 (plotly 7.3.0 e kaleido 1.5.2, Python 3.14):** o plotly 7
  removeu o `ff.create_distplot` (`AttributeError` em `duration_distribution` e
  no PDF do LEEC); o resto da suíte passa. Por isso `plotly` (`<6`) e `kaleido`
  (`==0.2.1`) mantêm um teto temporário até a `F1.8`.
- **Resolvido na F1.8:** `add_trace(row=, col=)`, histograma e KDE próprios no
  lugar do `create_distplot`, `plotly>=6.1.1` e `kaleido>=1.0` sem teto. O
  plotly 7 já traz uma mensagem clara quando falta o Chrome.
- **Correção:** rodar a suíte com plotly 7 e trocar as APIs legadas
  (`add_trace(row=, col=)`, e histograma com `marginal` ou um KDE próprio).

### DEP-12 · P2 · ✅ `pyproject.toml` no formato antigo do Poetry

- O `poetry check` avisa que
  `[tool.poetry.name/version/description/readme/authors]` estão descontinuados.
- **Correção:**
  - migrar para o PEP 621 (`[project]`), com `license`, `classifiers`,
    `keywords` e `urls` (homepage, docs, issues);
  - extras em `[project.optional-dependencies]`: `report` (fpdf2 e kaleido, **só
    para o PDF**: o relatório HTML, que é o padrão, não precisa de extra),
    `gpu-cuda12`, `gpu-cuda13` (cupy), `xarray`, `docs`. Dask, Zarr e DuckDB
    passam para o core (decisão 3);
  - grupos de dev no formato do Poetry ou no PEP 735 (`[dependency-groups]`);
  - versão única, lida pelo Sphinx via `importlib.metadata` (`DOC-05`);
  - adicionar `[tool.pytest.ini_options]` (`testpaths`, `markers`),
    `[tool.coverage]` e `[tool.ruff]`.

### DEP-13 · P1 · ✅ Alertas de segurança do Dependabot (181 em 2026-12-23)

- **Fonte:** os alertas abertos do repositório (o lock do `main`), conferidos
  contra o lock do `development` em 2026-12-23: os 181 valem para os dois. Dos
  181, 8 são críticos, 76 altos, 66 médios e 31 baixos.
- **Numa biblioteca, o `poetry.lock` não chega ao usuário.** Quem roda
  `pip install maui-software` recebe as faixas do `pyproject.toml`. Por isso os
  alertas se dividem em três grupos:

| Grupo                                                                | Pacotes                                                                                                                            | Efeito                                                                                                                                          |
| -------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| **Só no ambiente de desenvolvimento e na CI**                        | jupyterlab, jupyter-server, nbconvert, mistune, tornado, anyio, h11, bleach, docutils, pygments, setuptools, black, pylint, pytest | não chegam ao usuário. Resolvidos ao atualizar o lock e o grupo dev (`F1.1`, `F1.3`); o `jupyterlab` sai do grupo dev                           |
| **No runtime, mas o usuário consegue corrigir atualizando o pacote** | pillow e fonttools (via matplotlib); requests, urllib3, certifi, idna, soupsieve e filelock (via gdown); gdown                     | as nossas faixas não impedem a versão corrigida. A cadeia do `gdown` sai junto com ele (`F0.5`); o `requests` continua, declarado (`F0.6`)      |
| **No runtime e travado por uma faixa nossa**                         | **pyarrow** (`^17.0.0`, ou seja `<18`)                                                                                             | **todo usuário da 0.2.x fica com um pyarrow vulnerável** (GHSA-rgxp-2hwp-jwgg, alto: use-after-free ao ler arquivos IPC; a correção é a 23.0.1) |

- **O Python do usuário também trava correções,** e isso não depende do maui:

| Python | pillow (56 alertas, 4 críticos)                          | filelock (31) | urllib3 (8) | pyarrow (1)                  |
| ------ | -------------------------------------------------------- | ------------- | ----------- | ---------------------------- |
| 3.9    | 0 corrigíveis (a última pillow para 3.9 é a 11.3)        | 0             | 5           | 0 (a última para 3.9 é a 21) |
| 3.10   | 17 (a última pillow é a 12.3; os 4 críticos exigem a 13) | 2             | 8           | 1                            |
| 3.11   | 55 (só 1 sem correção publicada)                         | 31            | 8           | 1                            |

- **Consequências:**
  - **na 0.2.8:** tirar o teto do `pyarrow` (`>=17`, sem `^`). O código
    commitado não usa o pyarrow (o Parquet era do WIP), mas ele não pode sair,
    porque a UI lê e grava Parquet contando que ele venha com o maui. Atualizar
    o lock dentro das faixas, para a CI rodar com versões corrigidas onde o
    Python permitir. Avisar no README e no CHANGELOG que, no Python 3.9 e no
    3.10, as correções do Pillow (inclusive as 4 críticas) não estão
    disponíveis, e recomendar o 3.11 ou mais novo;
  - **manter `>=3.9` na 0.2.8 continua certo** (`12-plano.md`, §5, pergunta 3).
    Subir o mínimo não protegeria quem está no 3.9 ou no 3.10: essas pessoas
    ficariam na 0.2.7, com o mesmo Pillow vulnerável e ainda com o `eda`
    quebrado;
  - **o `>=3.11` da Fase 1 (decisão 1) também é o que libera todas as correções
    publicadas.** É um motivo a mais para a decisão, não uma mudança nela;
  - **CI-09 (Dependabot):** com só limites inferiores (`DEP-03`), os alertas
    passam a ser resolvidos por atualização do lock, sem mudar o que o usuário
    instala.
- **Fora do Dependabot:** o `kaleido==0.2.1` traz um Chromium de 2021 embutido,
  sem alerta publicado. O risco é baixo, porque ele só renderiza figuras geradas
  pelo próprio maui, mas é mais um motivo para `DEP-04`.

---

## 4. CI e release (`.github/workflows/`)

### CI-01 · P0 · ✅ A CI usa Python 3.9 e o `pyproject` exige ≥3.10

- **Correção (2026-12-23):** Só existe no WIP não commitado; no HEAD `8760541`
  não se aplica, e preservar o WIP num branch (`12-plano.md`, `P.1`) resolve. O
  HEAD declara `>=3.9,<3.13`.
- `tests.yml` e `documentation.yml` configuram `python-version: "3.9"`. Com a
  mudança não commitada do `pyproject.toml`, o `poetry install` falha na CI.
- O `publish_pypi.yml` também usa 3.9.

### CI-02 · P1 · 🔎 Actions defasadas e Poetry não fixado

- Usa `actions/checkout@v2`/`@v3` e `actions/setup-python@v2`, que dependem de
  runtimes Node antigos (⚠️ conferir as majors atuais).
- Instala a versão mais recente do Poetry via `curl | python3`, o que torna o
  build não reprodutível.
- **Correção:**
  - fixar as majors atuais das actions;
  - instalar o Poetry com versão fixa (por exemplo `pipx install poetry==2.x`),
    ou migrar o fluxo para `uv`;
  - usar cache de dependências.

### CI-03 · P1 · 🔎 A CI de docs publica a partir de pull requests

- `documentation.yml` roda em `pull_request` e executa `ghp-import -n -p -f`. Um
  PR para `main` publica no GitHub Pages documentação de código ainda não
  mergeado. Em PRs vindos de fork, o passo falha por falta de permissão.
- **Correção:** no PR, só o build com `-W`. O deploy (`upload-pages-artifact` e
  `deploy-pages`) roda só em push para `main` ou em release.

### CI-04 · P1 · ✅ Sem gate de lint e tipos

- O pylint já aponta os erros reais: **E0602** em `histogram_analysis`
  (`LOG-E01`) e em `ast` (`LOG-V21`), e **E0606** em `sxx_disp` (`LOG-V08`).
  Nada disso bloqueia o merge. A nota geral é 8,63/10, com cerca de 110
  mensagens (C0301, W0719, R0914, ...).
- **Correção:** um job de lint que falha em erros (`ruff check`, mais um
  subconjunto equivalente ao `pylint -E`), mais `numpydoc lint` e `mypy` em modo
  básico.

### CI-05 · P2 · 🔎 Sem matriz de sistema operacional e de versões

- O README diz que o pacote foi testado no Windows, mas a CI só roda em
  `ubuntu-latest`. O multiprocessing com `spawn` no Windows e no macOS tem um
  comportamento diferente (`UX-07`).
- **Correção:**
  - matriz `{ubuntu, windows, macos} × {3.11, 3.12, 3.13, 3.14}` para os testes
    unitários;
  - um job com dependências mínimas no 3.11 (`--resolution lowest-direct`);
  - um job "latest" sem lock no 3.14 (`DEP-06`).

### CI-06 · P2 · ✅ Os testes acessam a rede

- `test_get_audio_sample_valid_dataset_leec` baixa **375 MB** do Google Drive a
  cada execução (`TEST-02`).
- **Correção:** um marcador `network`, desligado por padrão, e um job semanal
  separado.

### CI-07 · P2 · 🔎 Publicação

- Usa um token da PyPI. A forma recomendada hoje é o **Trusted Publishing**
  (OIDC).
- Falta checar se a tag corresponde à versão, rodar `twine check` e fazer um
  smoke test
  (`pip install dist/*.whl && python -c "import maui.eda, maui.visualizations"`).
  Esse smoke test teria pego o `DEP-01`.

### CI-08 · P3 · 🔎 Coberturas e upload

- `--cov=.` também mede os próprios testes. O correto é `--cov=maui`.
- O upload para o Codacy é feito com `curl | bash`.
- A regra "PR para `main` só a partir de `development`" impede hotfixes. É
  aceitável, mas vale documentar.

### CI-09 · P2 · 🔎 Sem Dependabot ou Renovate

- Sem atualização automática, as dependências envelhecem em silêncio. Foi assim
  que o projeto chegou ao estado atual.
- **Correção:** `.github/dependabot.yml` para `pip` e `github-actions`, com
  frequência mensal.

---

## 5. Higiene do repositório

### REPO-01 · P2 · ✅ Artefatos versionados no git

- `dist/` tem 30 versões de wheels e sdists (73 MB). O `.git` tem 119 MB.
- Há 20 arquivos `__pycache__/*.pyc` versionados, de Python 3.8 e 3.9.
- `maui/acoustic_indices/.ipynb_checkpoints/Untitled-checkpoint.ipynb` está
  versionado **e vai para o wheel** (✅ conferido na listagem do wheel).
- **Acrescentado em 2026-12-23:** `docs/build/` também está versionado (160
  arquivos), embora o `AGENTS.md` o trate como saída local. Qualquer `make html`
  suja a árvore de trabalho (✅ visto ao validar a `F0.2`).
- **Correção:** `git rm --cached` nesses arquivos e atualização do `.gitignore`.
  Reescrever o histórico para reduzir o `.git` é opcional e precisa de
  coordenação.

### REPO-02 · P2 · ✅ O wheel leva arquivos que o usuário não precisa

- Leva o zip de teste (20 MB), 5 variantes do logo em SVG ou PNG e o favicon.
- **Correção:** usar `exclude` e `include` explícitos no `pyproject`. Ficam só o
  YAML de formatos e os letterheads, se o relatório PDF for mantido.

### REPO-03 · P2 · 🔎 `.gitignore` incompleto

- Faltam:
  - `tmp_maui_ac_files/`, `temp_dir/`, `output/` (criados pelos testes ou pelo
    uso);
  - `maui/samples/data/`;
  - `.coverage` e `coverage.xml`;
  - `*.egg-info`, `__pycache__/` e `dist/`;
  - `docs/source/generated/` e `docs/build/`.

### REPO-04 · P3 · ✅ Ferramentas de agente

- O hook `.claude/hooks/python-lint.sh` roda `black` e `pylint` em **qualquer**
  `.py` editado, inclusive fora do repositório. Nesta sessão ele reformatou
  arquivos do scratchpad.
  - **Correção:** filtrar por `$CLAUDE_PROJECT_DIR`.
- O `AGENTS.md` afirma que o zip usa Git LFS, o que é falso (`DOC-08`).
- Não há uma configuração de `pre-commit` que rode as mesmas checagens
  localmente.

### REPO-05 · P3 · ✅ Quebras de linha CRLF, sem `.gitattributes`

- **Acrescentado em 2026-12-23**, ao implementar a `F0.2`.
- 36 arquivos estão gravados no git com CRLF, entre eles 22 dos 23 `.py`, os
  testes, o README, o CONTRIBUTING e dois workflows. Não há `.gitattributes`.
- Qualquer ferramenta que reescreva um desses arquivos em LF (um script, um
  editor, um agente) transforma uma mudança de poucas linhas num diff do arquivo
  inteiro: na `F0.2`, uma edição de 60 linhas virou um diff de 1.645 antes de as
  quebras serem restauradas.
- **Correção:** `.gitattributes` com `* text=auto eol=lf` e uma normalização
  única (`git add --renormalize .`), feita no mesmo commit da formatação com
  `ruff format` (`F1.3`). Até lá, as edições preservam o CRLF dos arquivos que
  já o usam.
