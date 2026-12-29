# 08 — Uso como biblioteca e pela interface (maui-software-ui)

Legenda em [README.md](README.md). Repositório da UI analisado:
`/home/caio/Documents/maui-software-ui` (git,
`origin maui-software/maui-software-ui`, último commit em 2025-08-19, com
alterações não commitadas em `pages/spectrograms.py` e `pages/welcome.py`). As
pastas em `/home/caio/Documents/maui-ui/` são cópias antigas, sem git, com
experimentos de empacotamento (AppImage, specs do PyInstaller), e não foram
consideradas fonte.

## 1. Como a UI funciona hoje (fatos)

- **Stack:** Dash 3 com `dash-mantine-components` e 7 páginas (`use_pages`).
- **Execução:**
  - em desenvolvimento, `app.run(debug=True)`;
  - empacotada, `waitress.serve(app.server, host="127.0.0.1", threads=4)` mais a
    abertura do navegador;
  - **correção (U0.1):** o `waitress` não estava declarado no `pyproject.toml`
    da UI nem instalado no ambiente Poetry. Sem ele, o `main()` caía no
    `app.run_server`, que o Dash 3 removeu, e o executável quebrava ao abrir. A
    U0.1 (maui-software-ui#2) declara o `waitress` e troca o fallback por
    `app.run`;
  - o build usa PyInstaller `--onefile` (`build.py`).
- **Na prática é um app desktop:** o "servidor" roda na máquina do usuário e só
  escuta em `127.0.0.1`. Não há hoje um modo multiusuário remoto. **Decidido:**
  o alvo é **desktop e servidor remoto**. Autenticação e autorização são
  problema da aplicação, não da lib (ver §5).
- **Estado:**
  - `dcc.Store(storage_type="session")` guarda **só um JSON com o caminho** de
    um arquivo em disco (`{"data_path": ...}`), e não o DataFrame. Isso está
    correto;
  - cada callback **recarrega o arquivo inteiro** do disco.
- **Chamadas ao maui** (todas síncronas, dentro do callback e numa thread do
  waitress):
  - `io.get_audio_info`;
  - `utils.segment_audio_files`;
  - `acoustic_indices.calculate_acoustic_indices(parallel=...)`;
  - `visualizations.*` e `eda.*` com `show_plot=False`;
  - `false_color_spectrogram_plot(display=False)`, seguida de uma **cópia** da
    função privada `_display_false_color_spectrogram` dentro da UI.
- **Índices:** a classe `AcousticIndices` (em
  `acoustic_indices/acoustic_indices_calculation.py`) reimplementa um catálogo
  de índices e um pré-cálculo próprio (PCEN, `remove_background`, ...). Ela é
  instanciada **globalmente no módulo** (`AIdx = AcousticIndices()`) em duas
  páginas.

## 2. Resposta direta: a lib está otimizada para os dois usos?

**Não.** A lib foi escrita para notebook, com um usuário, execução síncrona,
saída no stdout e figuras exibidas na hora. A UI contorna as lacunas
reimplementando partes da lib (catálogo de índices, unidades, display do
false-color, serialização) e herda todos os problemas de escala e de
paralelismo.

| Requisito                           | Notebook / script    | UI (servidor local ou remoto)                   | Estado na lib                                                                        |
| ----------------------------------- | -------------------- | ----------------------------------------------- | ------------------------------------------------------------------------------------ |
| Não exibir nada por conta própria   | conveniente exibir   | **obrigatório** não exibir                      | `show_plot=True` é o padrão; `display=True` chama `fig.show()` sem devolver a figura |
| Progresso                           | barra no terminal    | **callback** de progresso estruturado           | só `print`                                                                           |
| Cancelamento                        | Ctrl-C               | **obrigatório** (botão "cancelar", aba fechada) | inexistente; Ctrl-C vaza workers (`PAR-03`)                                          |
| Execução de jobs longos             | bloquear é aceitável | **fora** do processo web, com polling           | síncrono dentro do callback                                                          |
| Persistência de resultados          | DataFrame em memória | **formato estável** em disco, por caminho ou ID | não definido; cada página da UI lê de um jeito (CSV, Parquet, "complex parquet")     |
| Leitura parcial (colunas, períodos) | desejável            | **obrigatória** (cada clique relê o dataset)    | inexistente                                                                          |
| Configuração serializável (JSON)    | indiferente          | **obrigatória** (vem de formulários)            | os índices são passados como funções e métodos ligados                               |
| Estado global                       | indiferente          | **proibido** (sessões e abas concorrentes)      | a UI usa um objeto global mutável (`AIdx.set_indices`)                               |
| Tamanho das figuras                 | browser local        | igual, mais o tráfego HTTP                      | sem limite (`PERF-V02`, `PERF-V04`)                                                  |
| Logs                                | stdout               | `logging` configurável                          | `print`                                                                              |

---

## 3. Achados

### UI-01 · P0 · ✅ A próxima release da lib quebra a UI na inicialização

- **Onde:** `pages/eda.py:34` acessa `eda.histogram_analysis` **no import do
  módulo** (num dict de configuração). A função foi renomeada para
  `stacked_bar_analysis` no commit `b85a3fb`, que está no `development` e ainda
  não foi publicado: a UI usa o maui 0.2.7 do PyPI.
- **Impacto:** ao publicar a próxima versão do maui, `import pages.eda` lança
  `AttributeError` e o Dash não sobe.
- **Correção:**
  - na 0.2.8, manter `histogram_analysis` como alias com `DeprecationWarning`.
    Na 0.3.0 ele sai junto com a quebra planejada (decisão 2), e a UI fixa
    `^0.2` até migrar;
  - entre os repositórios, testes de contrato: a CI da UI roda contra o
    `development` da lib, e a lib tem um smoke test que importa as páginas da
    UI.

### UI-02 · P1 · 🔎 Contrato de dados indefinido: CSV, Parquet e "complex parquet" misturados

- **O que acontece:**
  - `load_data` salva com `io_utils.save_df_complex_parquet`, que serializa os
    arrays como **strings JSON** dentro do Parquet;
  - `acoustic_indices` salva o resultado com `df_indices.to_csv(...)` num
    arquivo chamado **`acoustic_indices_dataset.parquet`**;
  - `summary_visualizations` lê com `pd.read_csv`, `eda` com `pd.read_parquet` e
    `spectrograms` com `load_df_complex_parquet`;
  - o diff não commitado alterna justamente entre esses leitores.
- **Consequências:**
  - os índices por bin passam por CSV e viram strings;
  - os timestamps perdem o dtype, e a página do false-color tenta **adivinhar a
    unidade** pela magnitude (`if max_val > 1e12: 'us'`);
  - a combinação "segmentar, depois calcular índices, depois FCS" depende da
    ordem em que os arquivos foram gerados.
- **Causa raiz na lib:** não há formato persistido para o catálogo nem para as
  features (`LOG-I06`, `ARQ-04`).
- **Correção:** a lib passa a ser dona da persistência:
  - `Catalog.to_parquet` / `read_catalog`;
  - um `IndexStore` com versão de schema (`ARQ-04`);
  - a UI só guarda caminhos e IDs e lê via API da lib, com projeção de colunas e
    filtros.

### UI-03 · P1 · 🔎 Jobs longos rodam dentro do callback HTTP

- `calculate_acoustic_indices`, `segment_audio_files` e `get_audio_info` rodam
  **sincronamente** numa das 4 threads do waitress.
- **Consequências:**
  - não há progresso nem cancelamento;
  - recarregar a página ou clicar duas vezes **inicia um segundo job
    concorrente**, e os dois gravam no mesmo `temp_dir` (`LOG-A06`). O padrão é
    `./temp_dir_ac`, relativo ao CWD do executável;
  - 4 cliques em botões pesados ocupam todas as threads e a UI inteira congela;
  - num deploy atrás de um proxy (servidor remoto), requisições longas morrem
    por timeout.
- **Correção (proposta, ver `ARQ-12`):**
  - a lib expõe um **job runner** que roda em processo separado, configurado por
    um dict serializável, com progresso em arquivo e cancelamento por sinal ou
    flag;
  - a UI dispara jobs e acompanha por polling (`dcc.Interval`) ou por background
    callbacks do Dash (`DiskcacheManager` no desktop, Celery ou RQ num servidor
    remoto).

### UI-04 · P1 · ✅ Paralelismo da lib dentro de um servidor com threads

- O `mp.Pool` é criado com `fork` a partir de um processo com várias threads (o
  waitress). O Python 3.12 avisa: _"This process is multi-threaded, use of
  fork() may lead to deadlocks in the child"_ (✅ reproduzido, simulando as
  threads do waitress).
- Ver `09-paralelismo.md` (`PAR-01` a `PAR-08`), inclusive o empacotamento com
  PyInstaller (`PAR-06`).

### UI-05 · P1 · 🔎 Estado global mutável compartilhado entre sessões

- `AIdx = AcousticIndices()` no nível do módulo, com `AIdx.set_indices(indices)`
  chamado a cada requisição (`pages/acoustic_indices.py:17` e `:258`; também em
  `pages/spectrograms.py:27`). Duas abas ou dois usuários calculando índices
  diferentes ao mesmo tempo trocam a configuração um do outro.
- **Correção:** a configuração de índices vira um **valor imutável e
  serializável** (`IndexSpec`, ou uma lista de nomes do registro, `ARQ-07`)
  passado ao job. Nada de objetos globais.

### UI-06 · P1 · 🔎 A UI reimplementa partes da lib, e os resultados divergem

- **Duplicações:**
  - `AVAILABLE_UNITS` e `unit_conversion` (é a 4ª cópia);
  - `_generate_fcs_fig`, uma cópia de `_display_false_color_spectrogram`, com os
    mesmos problemas de `customdata` por pixel (`PERF-V04`);
  - o catálogo de índices.
- **Pré-processamento diferente:** o `pre_calculation_method` da UI usa PCEN,
  `remove_background` e `median_equalizer` para o ACI, enquanto os exemplos da
  lib usam `median_equalizer` sobre a PSD. **O mesmo dataset processado no
  notebook e na UI dá índices diferentes**, sem que isso fique registrado em
  lugar nenhum.
- **Correção:**
  - presets versionados na lib (`ARQ-07`), com a proveniência gravada no store
    (`UX-17`);
  - a UI lista os presets e índices disponíveis via API
    (`maui.indices.list_indices()`, `list_presets()`), e as unidades via
    `maui.schema`.

### UI-07 · P1 · 🔎 Serialização cara dentro dos workers

- Os métodos de índice da UI convertem cada array por bin para uma **lista
  Python** (`to_serializable`) antes de devolver ao maui. Isso multiplica a
  memória por 4 a 8 (24 B por float Python mais 8 B de ponteiro, contra 4 a 8 B)
  e deixa tudo mais lento. Depois, o `save_df_complex_parquet` ainda transforma
  em string JSON.
- **Correção:** arrays numpy float32 do começo ao fim, no store (`ARQ-04`).

### UI-08 · P2 · 🔎 Cada interação relê o dataset inteiro

- Todo callback chama `load_df_complex_parquet(path)`, ou seja, lê todas as
  colunas e faz `json.loads` de cada célula complexa. Com 1 milhão de linhas e
  índices por bin, cada clique (até para popular um dropdown de colunas) custa
  minutos.
- **Correção:**
  - leitura só do schema para listar colunas (`pq.read_schema`);
  - projeção de colunas e filtros;
  - cache por processo (LRU por `(path, mtime)`);
  - para o false-color, a pirâmide (`ARQ-05`).

### UI-09 · P2 · 🔎 Caminhos do servidor digitados à mão

- O usuário digita caminhos absolutos para o dataset, o YAML, o `temp_dir` e o
  diretório de saída. Funciona no desktop. Num servidor remoto, isso expõe o
  sistema de arquivos do servidor e não funciona para quem acessa de outra
  máquina.
- O `temp_dir` padrão é relativo ao CWD. Num executável PyInstaller `--onefile`,
  o CWD é imprevisível, e num `.app` do macOS pode ser somente leitura.
- **Correção:**
  - desktop: um seletor de diretório e um workspace padrão em
    `platformdirs.user_data_dir("maui")`;
  - servidor remoto (decidido): workspaces por usuário, autenticação, upload ou
    montagem de storage, e um catálogo indexado pelo servidor. **Tudo isso fica
    na aplicação.** A lib só garante o que a §5 lista.

### UI-10 · P2 · 🔎 Figuras grandes trafegando pelo Dash

- O Dash serializa a `go.Figure` em JSON e manda ao browser a cada callback, com
  o mesmo limite de `PERF-V02` e `PERF-V04`, agravado pelo HTTP.
- **Correção:**
  - as funções de plot da lib respeitam um `max_points` (`ARQ-06`);
  - o false-color sai como PNG da pirâmide, por `go.Image(source=...)` ou por
    uma rota Flask `/tiles/<store>/<level>/<x>.png`;
  - o zoom é tratado via `relayoutData`, recalculando o nível da pirâmide.

### UI-11 · P2 · 🔎 Erros e logs

- A UI captura `Exception` e mostra `str(e)`. Como a lib lança `Exception`
  genérica, `AssertionError` ou `KeyError`, a mensagem chega crua ao usuário
  ("'duration'").
- Os `print` da lib e da UI ("-------------> calculado", `print(df)`) poluem o
  console do executável.
- **Correção:** a hierarquia `maui.errors` com mensagens para o usuário final
  (`UX-05`), e `logging` configurado pela UI.

### UI-12 · P3 · 🔎 Higiene do repositório da UI

- `utils/__init__.py.backup` está versionado.
- Há saídas de execução na raiz do diretório de trabalho, fora do git:
  `outputs/`, `output_demo/`, `output_demonstration/`, `temp_dir_ac/` (com
  muitos arquivos) e `datasets/`. Isso é efeito do `temp_dir` e do diretório de
  saída relativos ao CWD.
- `python = ">=3.9,<3.13"`, desalinhado com a lib.
- Não há testes nem CI.
- Os textos misturam português e inglês.
- O README tem os downloads de executáveis marcados como WIP.

---

## 4. O que a lib precisa oferecer para servir bem os dois usos

Isso entra no plano como requisitos da lib, complementando `07`:

1. **Funções puras por padrão:** nunca exibir, nunca alterar a entrada e sempre
   devolver um objeto (figura ou dados). `show=False` como padrão, ou nenhum
   parâmetro de exibição.
2. **Operações longas como "jobs":**
   - `maui.jobs.submit(kind, config: dict, workdir) -> Job`;
   - `Job.status()`, `Job.progress()`, `Job.cancel()`, `Job.result()`;
   - a config é validada e serializável, a execução isolada em processo próprio
     (subprocess da CLI, `ARQ-08`), e o progresso vai num arquivo JSON-lines.
   - O notebook usa a mesma API, de forma síncrona (`job.wait()`), ou chama
     `compute(...)` diretamente.
3. **Ganchos opcionais nas funções longas:**
   `progress: Callable[[ProgressEvent], None] | None` e
   `cancel: threading.Event | None`, para quem preferir chamar em processo.
4. **Persistência e leitura parcial:** catálogo e `IndexStore` com schema
   versionado, projeção, filtros e pirâmide (`ARQ-01`, `ARQ-04`, `ARQ-05`).
5. **Descoberta para formulários:** `list_formats()`, `list_indices()`,
   `list_presets()`, `schema.UNITS` e `describe_function(...)`, que devolve os
   parâmetros e tipos para montar os formulários.
6. **Configuração por nomes, não por funções:**
   `indices=["aci_per_bin", "evn_per_bin"]` ou `preset="false-color"`. Funções
   customizadas continuam possíveis no modo biblioteca.
7. **Estabilidade de API:** ainda 0.x (decidido). Pela convenção usada pelo
   Poetry, uma mudança incompatível sobe o minor (0.3 → 0.4) e uma correção sobe
   o patch, então a UI declara `maui-software = "^0.3"` (que significa
   `>=0.3,<0.4`) e não quebra sozinha. Mais um CHANGELOG com a seção "Breaking"
   e testes de contrato com a UI.
8. **Dependências leves no core:**
   - o executável da UI não deve arrastar kaleido, Chrome nem bibliotecas de GPU
     (extras);
   - o `distributed` entra no core como executor (cerca de 30 MB, Python puro;
     `11`), e ⚠️ precisa de um protótipo de bundle PyInstaller cedo (`EXE-07`).

## 5. Desktop e servidor remoto: o que é da lib e o que é da aplicação (decisão 7)

A lib **não** faz autenticação, autorização, gestão de usuários nem quotas. Para
que a aplicação consiga fazer isso por cima dela com segurança, a lib precisa
garantir o seguinte:

| Garantia da lib                                                                                                                                                                                                                                     | Por que importa no servidor                                                                                                             | Estado hoje                                                                                                                                        |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Nenhum estado global.** Tudo é passado por parâmetro ou fica no `workdir`/store do job.                                                                                                                                                           | Várias sessões e vários processos do servidor web (gunicorn com N workers) usam a lib ao mesmo tempo.                                   | a UI tem um global (`UI-05`); a lib usa CWD e diretórios padrão                                                                                    |
| **Nada é gravado fora dos caminhos recebidos.** Sem padrão relativo ao CWD e sem gravar dentro do pacote. O cache fica em `platformdirs.user_cache_dir`, configurável por `MAUI_CACHE_DIR`.                                                         | No servidor, o site-packages é compartilhado ou somente leitura, e o CWD é o do processo web.                                           | ✅ `samples` grava em `maui/samples/data` ([audio_samples.py:117](../maui/samples/audio_samples.py#L117)); `temp_dir` é relativo ao CWD (`PAR-07`) |
| **Jobs isolados por `workdir`, com lock.** Dois jobs no mesmo diretório são recusados.                                                                                                                                                              | Duas abas, dois usuários, dois cliques.                                                                                                 | inexistente (`LOG-A06`)                                                                                                                            |
| **A config de job é dados, não código.** Índices, presets e formatos são referenciados por nome (registro). Importar funções por caminho pontilhado (`"pacote.modulo:func"`) só funciona com `allow_custom_code=True`, que a aplicação liga ou não. | Uma config que chega de um formulário web não pode virar execução remota de código.                                                     | os índices são objetos Python; não existe config                                                                                                   |
| **Os YAMLs de formato são lidos com `yaml.safe_load`.**                                                                                                                                                                                             | YAML de usuário no servidor.                                                                                                            | ✅ já é assim ([files_metadata.py:119](../maui/files_metadata/files_metadata.py#L119))                                                             |
| **Segredos fora das configs e dos logs.** Ex.: a chave do Xeno-canto (`DEP-02`).                                                                                                                                                                    | As configs e os logs de job ficam no disco do servidor.                                                                                 | a chave nem existe                                                                                                                                 |
| **Limites de recurso por job.** `n_workers`, `memory_limit`, `device` e `executor` (um scheduler Dask compartilhado criado pela aplicação; `EXE-06`).                                                                                               | A aplicação decide quanto cada usuário pode usar. A lib só respeita.                                                                    | `cpu_count()` fixo (`PAR-04`)                                                                                                                      |
| **Entradas por caminho ou URL `fsspec`.**                                                                                                                                                                                                           | Upload para um storage, um bucket S3 ou uma montagem NFS. A aplicação valida o que cada usuário pode acessar **antes** de chamar a lib. | só caminhos locais                                                                                                                                 |
| **Erros tipados e mensagens para o usuário final**, mais `logging` com o id do job. Nunca `print`.                                                                                                                                                  | A aplicação mostra a mensagem certa e audita por usuário.                                                                               | `print` e exceções genéricas (`UI-11`)                                                                                                             |
| **Saída em formatos servíveis:** PNG e tiles da pirâmide, figuras com `max_points`, leitura parcial do store.                                                                                                                                       | Tráfego HTTP e memória do processo web.                                                                                                 | `UI-10`                                                                                                                                            |

**Fica com a aplicação (`maui-software-ui`), e não com a lib:**

- login, papéis, workspaces por usuário e quotas;
- upload e acesso a storage;
- a política de quais caminhos cada usuário pode ver;
- a fila de jobs: o scheduler Dask compartilhado, ou um Celery ou RQ que chama
  `maui.jobs`;
- TLS e a exposição do scheduler Dask (`EXE-07`).

**Mesma UI nos dois modos:**

- **desktop:** a aplicação cria o executor `"local"` em cada job;
- **servidor:** a aplicação mantém um scheduler e passa o endereço dele no
  `executor=`.

O código das páginas é o mesmo; muda só a configuração de deploy.
