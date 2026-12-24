# Revisão completa do maui-software — dez/2026

Revisão técnica do pacote `maui-software` 0.2.7 (branch `development`,
**incluindo as mudanças não commitadas** do working tree em 2026-12-23:
parquet/dask em `acoustic_indices`, `io`, `utils`, `visualizations`). Todos os
números de linha se referem a esse estado. Esse WIP hoje está no branch
`wip-dask`; nos quatro arquivos que ele muda, os links não batem com o HEAD
(`8760541`) e com `development`. Onde isso muda a conclusão, o achado traz uma
nota de correção.

O objetivo é servir de insumo para um plano de desenvolvimento. Cada achado tem
um ID estável, severidade, localização, evidência e uma correção sugerida. As
sugestões são propostas. As exceções são as **decisões do usuário de
2026-12-23**, que estão no fim deste arquivo e já foram incorporadas aos demais.

## Arquivos

| Arquivo                                                    | Conteúdo                                                                                                                               |
| ---------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| [01-logica.md](01-logica.md)                               | Bugs de lógica e resultados incorretos, por módulo (`LOG-*`)                                                                           |
| [02-performance-escala.md](02-performance-escala.md)       | Performance, memória e escala para TB de áudio, com medições e limites de hardware desta máquina (`PERF-*`)                            |
| [03-ux-api.md](03-ux-api.md)                               | Experiência do usuário e consistência da API pública (`UX-*`)                                                                          |
| [04-documentacao.md](04-documentacao.md)                   | Docstrings, README, Sphinx, exemplos (`DOC-*`)                                                                                         |
| [05-dependencias-build-ci.md](05-dependencias-build-ci.md) | Dependências quebradas/desatualizadas, versão de Python, empacotamento, CI, higiene do repositório (`DEP-*`, `CI-*`, `REPO-*`)         |
| [06-testes.md](06-testes.md)                               | Estado da suíte de testes e lacunas (`TEST-*`)                                                                                         |
| [07-proposta-arquitetura.md](07-proposta-arquitetura.md)   | Proposta de arquitetura para grandes volumes e novas funções (`ARQ-*`)                                                                 |
| [08-lib-e-ui.md](08-lib-e-ui.md)                           | Uso como biblioteca **e** pela interface `maui-software-ui` (Dash): contrato entre os dois, jobs, estado e persistência (`UI-*`)       |
| [09-paralelismo.md](09-paralelismo.md)                     | Robustez da execução paralela, com experimentos de falha (`PAR-*`)                                                                     |
| [10-gpu.md](10-gpu.md)                                     | Uso de GPU de qualquer fabricante: onde está o custo, Array API, backends, restrições e empacotamento (`GPU-*`)                        |
| [11-execucao-distribuida.md](11-execucao-distribuida.md)   | Local, servidor e cluster: por que `dask.distributed` como executor (e não `dask.dataframe`), com experimentos contra o loky (`EXE-*`) |
| [12-plano.md](12-plano.md)                                 | Plano de desenvolvimento: fases, PRs, testes, dependências e rastreabilidade dos achados                                               |
| [13-prototipo-pyinstaller.md](13-prototipo-pyinstaller.md) | Resultado do protótipo do bundle PyInstaller com `dask.distributed` (`R.1`, `EXE-07`)                                                  |

## Legenda

### Severidade

- **P0 (crítico):** a função está quebrada para todos os usuários, ou produz
  resultado errado **silenciosamente**, ou perde trabalho.
- **P1 (alto):** quebra em casos comuns de uso real, ou impede o uso em grandes
  volumes.
- **P2 (médio):** comportamento incorreto em casos de borda, inconsistência
  relevante ou ineficiência significativa.
- **P3 (baixo):** cosmético, estilo ou melhoria menor.

### Evidência

- ✅ **reproduzido**: executei o código e observei o problema. Os scripts de
  sonda ficaram no scratchpad da sessão e não fazem parte do repo.
- 🔎 **leitura**: confirmado pela leitura do código, sem ter sido executado.
- ⚠️ **a confirmar**: hipótese plausível que precisa de verificação durante a
  implementação.

## Resumo executivo

O pacote tem uma boa ideia central: um DataFrame por arquivo de áudio, índices
plugáveis via `scikit-maad` e visualizações prontas. Mas hoje ele está
**parcialmente quebrado** e **não escala** para o cenário-alvo de terabytes de
áudio.

### O que está quebrado agora (P0)

> **Correção (2026-12-23, ao montar o plano):** os itens 4 (`LOG-V20`), 6
> (`LOG-A05`) e 11 (`TEST-01` e `CI-01`) só existem no WIP não commitado. No
> HEAD `8760541`, sem o WIP, a suíte passa inteira (80/80, sem o teste de rede)
> e o `pyproject.toml` declara `>=3.9,<3.13`, compatível com a CI. O mesmo vale
> para `LOG-V21` e `LOG-V22`. Preservar o WIP num branch (`12-plano.md`, `P.1`)
> resolve esses itens. Os demais P0 existem no HEAD.

1. **`import maui.eda` falha em qualquer instalação nova.** O módulo usa
   `pkg_resources`, que foi removido do setuptools (o 84.2.1 atual não o
   contém), e o setuptools nem é dependência declarada (✅ `DEP-01`).
2. **`samples.get_xc_data` está morto.** A API v2 do Xeno-canto responde 404
   ("API v2 is no longer available"), e a v3 exige chave de API (✅ `DEP-02`).
3. **`eda.export_file_names_summary_pdf_leec` lança `NameError`.** Ela chama
   `histogram_analysis`, que foi renomeada para `stacked_bar_analysis` (✅
   `LOG-E01`).
4. **`false_color_spectrogram_plot(display=True)` sem dask quebra.** O
   `use_dask = True` está fixo no código (✅ `LOG-V20`, teste falhando).
5. **`calculate_acoustic_indices` tem três falhas graves:**
   - um único arquivo corrompido derruba o lote inteiro e todo o trabalho é
     perdido (✅ `LOG-A01`);
   - qualquer índice com valor inteiro quebra o cálculo (✅ `LOG-A02`);
   - índices booleanos e strings são corrompidos em silêncio (✅ `LOG-A03`).
6. **O caminho `use_dask=True` mistura dados de execuções anteriores.** Ele lê
   _todos_ os parquet do `temp_dir`, inclusive os de outras execuções, e nunca
   limpa nada (✅ `LOG-A05`).
7. **O parsing de metadados pode atribuir valores à coluna errada em silêncio.**
   Basta que a ordem das tags no YAML difira da ordem no template do nome de
   arquivo (✅ `LOG-M01`).
8. **`polar_bar_plot` desenha um gráfico errado.** Os dias 361 a 366 se
   sobrepõem aos dias 1 a 6, porque o dia do ano é tratado como graus, e aparece
   uma categoria fantasma "0" na legenda (✅ `LOG-V30`, `LOG-V31`).
9. **Agregações `stddev` e `var` do `diel_plot` lançam `TypeError`** (✅
   `LOG-V12`).
10. **`spectrogram_plot()` com os valores padrão lança `AssertionError`.** O
    modo `amplitude`, que está documentado, é recusado, e o `fig_size` do
    usuário é ignorado (✅ `LOG-V08`).
11. **3 testes falham hoje e a CI do jeito que está não instala o pacote.** A CI
    usa Python 3.9, mas o `pyproject.toml` agora exige ≥3.10 (✅ `TEST-01`,
    `CI-01`).

### Por que não escala (resumo de `02` e `07`)

- **Segmentar para o false-color grava cada segmento como um `.wav` novo em
  disco.**
  - Para 1 TB de áudio em `scale_02`, isso dá cerca de 52 milhões de arquivos e
    cerca de 1 TB a mais de disco. O disco de sistema desta máquina tem 36 GB
    livres.
  - O custo de CPU por minuto de áudio sobe 6× em relação a processar o arquivo
    inteiro (medido: 2,3 s contra 0,39 s por núcleo).
- **O cálculo de índices não tem limites, recuperação nem visibilidade.**
  - Ele carrega o arquivo inteiro em float64 e usa `cpu_count()` workers sem
    considerar a RAM. Com arquivos de 1 h, cada worker passa de 5 GB, e com os
    16 workers padrão esta máquina entra em swap.
  - Não tem checkpoint nem retomada, e não mostra progresso.
- **A visualização do false-color monta toda a matriz na memória e no
  navegador.**
  - Um ano a 1 minuto (cerca de 525 mil colunas × 512 bins) gera um `customdata`
    de cerca de 10 GB de strings, uma imagem de cerca de 400 MB no JSON do
    Plotly e um `print` de 525 mil strings.
- **Os outros gráficos mandam todos os pontos crus ao navegador.** É o caso de
  `violin(points="all")`, `px.histogram` e `parcoords`.
- **Ponto positivo:** 1 TB de áudio vira só cerca de 30 MB de índices escalares
  a 1 min e cerca de 2 GB de índices por bin em float32. **O problema de escala
  é de arquitetura, não de volume das features.** Para metadados e índices
  escalares, pandas continua adequado. O que precisa mudar:
  1. o processamento de áudio: streaming por janela, pool limitado por memória e
     saída incremental retomável;
  2. o formato dos índices por bin: arrays 2D em Zarr ou Parquet em vez de
     colunas `object`;
  3. a renderização: agregar ou rasterizar antes de enviar ao Plotly, e usar uma
     pirâmide multi-resolução para o false-color.

### Biblioteca e UI (resumo de `08`)

A lib foi pensada para notebook: exibe figuras por conta própria, faz `print`,
executa de forma síncrona e não tem progresso, cancelamento nem formato de
persistência. A UI (Dash, rodando local via waitress e empacotada com
PyInstaller) contorna isso reimplementando partes da lib, e herda os problemas.

- **A próxima release da lib quebra a UI na inicialização.** A UI referencia
  `eda.histogram_analysis` no import (`UI-01`).
- **Não há contrato de dados.** Os mesmos artefatos são lidos como CSV, Parquet
  ou "complex parquet" conforme a página, e os índices são salvos com `to_csv`
  num arquivo `.parquet` (`UI-02`).
- **Jobs longos rodam dentro do callback HTTP, sem progresso nem cancelamento.**
  Um clique duplo dispara jobs concorrentes no mesmo `temp_dir` (`UI-03`).
- **Há um objeto global mutável compartilhado entre as sessões** (`UI-05`).
- **Os índices calculados na UI e no notebook dão valores diferentes,** porque
  cada um usa um pré-processamento próprio (`UI-06`).
- **Proposta:** um job runner na lib, com config serializável, processo
  separado, progresso e cancelamento (`ARQ-12`), mais um store com leitura
  parcial e APIs de descoberta para montar formulários.

### Paralelismo (resumo de `09`)

**O modo paralelo não é robusto.** Nos experimentos:

- um worker morto, que é o que o OOM killer faz, **trava a chamada para
  sempre**;
- uma exceção num índice **deixa 16 processos vivos** e descarta o trabalho
  concluído;
- `fork` dentro do servidor da UI dispara o aviso de deadlock;
- lambdas e funções de notebook falham em `spawn`/`forkserver`;
- o executável PyInstaller não chama `freeze_support`.

**Proposta (decisão 3, `11`):**

- o executor passa a ser o `dask.distributed`. Nos experimentos, ele reexecutou
  a task de um worker morto (16/16), isolou o "arquivo veneno" com
  `KilledWorker` e não deixou órfãos;
- o loky perdeu todas as tasks com um único worker morto e deixou workers órfãos
  por cerca de 5 min;
- o mesmo código roda local, num servidor e num cluster (SSH, SLURM e
  Kubernetes), mais um modo shard para job arrays de HPC.

### GPU (resumo de `10`)

**Hoje não há uso de GPU.** O maad é só numpy/scipy, e a RTX 5060 (8 GB,
Blackwell) fica ociosa. A STFT e o `median_equalizer` são cerca de 84% do custo
e rodam bem em GPU em lote.

**Proposta (decisão 8):**

- o caminho numérico é escrito uma vez contra o **padrão Array API**;
- ele roda com o backend que estiver instalado: CuPy (NVIDIA) ou PyTorch
  (NVIDIA, AMD, Apple e Intel), sem depender de nenhum deles;
- 1º passo, um modo híbrido (cerca de 4× por worker, estimado), com
  `device="auto"` e fallback para CPU;
- depois, os índices em Array API.

AMD, Apple e Intel precisam de validação em hardware de terceiros.

O ganho é grande com dados em NVMe e escalas finas, e pequeno com dados em HDD.

### Dependências (resumo de `05`)

- **Removidas ou abandonadas:** `pkg_resources`, `fpdf` 1.7.2 (abandonado desde
  2015; substituto `fpdf2`) e a API v2 do Xeno-canto.
- **Tetos que travam o ecossistema:** `kaleido==0.2.1`, `plotly<6`, `pyarrow<18`
  e `dask<2026` (as versões atuais são plotly 7.2, pyarrow 27 e dask 2026.11).
- **Declaradas mas não usadas:** `objgraph`, `pydub`, `fastparquet`,
  `distributed`. `matplotlib` só é usado para um colormap.
- **Usada mas não declarada:** `requests`.
- **Segurança (`DEP-13`):** 181 alertas do Dependabot. Quase todos são do
  ambiente de desenvolvimento ou o usuário corrige atualizando o pacote. O único
  que a nossa faixa obriga o usuário a ter é o do `pyarrow` (`^17`); a 0.2.8
  tira esse teto (`F0.10`). No Python 3.9 e no 3.10, as correções do Pillow não
  existem, o que reforça o `>=3.11` da Fase 1.
- **Versão de Python:**
  - Python 3.10 chegou ao fim de vida em out/2026.
  - numpy 2.5, scipy 1.18 e zarr 3.4 exigem ≥3.12, mas todos têm versões de 2026
    que funcionam no 3.11. pandas 3 e pyarrow 27 exigem ≥3.11.
  - **Decidido: `requires-python >=3.11`**, testando de 3.11 a 3.14, com um job
    "latest" sem lock. Sobe para 3.12 no fim de vida do 3.11 (out/2027) ou se
    uma dependência necessária exigir (`DEP-06`).
- **pandas 3 muda o dtype padrão de strings.** Isso quebra a detecção de
  categorias em `parallel_coordinates_plot` (`dtype == object`). Ver `DEP-10`.

### Prioridade sugerida para o plano

1. **Fase 0, estancar, publicada como 0.2.8:**
   - `DEP-01`, `LOG-E01`, `LOG-V20`, `TEST-01`, `CI-01`, `LOG-A01`, `LOG-A02` e
     `PAR-01`/`PAR-02`, mais o lint de erros (`E`) como gate na CI;
   - na UI: `UI-01` (o alias `histogram_analysis` volta na 0.2.8) e
     `freeze_support` (`PAR-06`);
   - o Xeno-canto v3 com chave do usuário (`DEP-02`) e as amostras via GitHub
     Release (`DEP-08`), porque as duas funções estão mortas ou frágeis hoje.
   - É barato, destrava o resto e atende os usuários atuais antes da quebra.
2. **Fase 1, corretude:** todos os `LOG-*` P0 e P1 e a migração de dependências
   (`DEP-*`).
3. **Fase 2, escala:** catálogo com raízes nomeadas, janelamento, motor
   retomável com executor `dask.distributed` e partes idempotentes, e store
   Parquet + Zarr + DuckDB (`ARQ-01` a `ARQ-04`, `EXE-01` a `EXE-03`, `EXE-05`).
   - Inclui um **protótipo inicial do bundle PyInstaller com `distributed`**
     (`EXE-07`), porque esse é o maior risco do desktop.
4. **Fase 3, integração:**
   - presets (`ARQ-07`), job runner e CLI (`ARQ-12`, `ARQ-08`);
   - **refatoração da UI** sobre essas APIs (`08`).
5. **Fase 4, visualização em escala:** a pirâmide do false-color, a agregação
   antes de plotar e a padronização da API (`ARQ-05`, `ARQ-06`, `UX-*`). No fim
   desta fase sai a **0.3.0**, com o guia de migração.
6. **Fase 5:**
   - GPU híbrida em Array API (`10`);
   - documentação executável (`DOC-*`, `ARQ-09`);
   - modo shard para HPC (`EXE-04`);
   - os opcionais.
7. **1.0:** quando a API estabilizar, depois de a UI ter sido migrada e de um
   ciclo de uso real.

## Processo obrigatório: declaração de uso de IA

O projeto é usado em pesquisa acadêmica, e artigos e relatórios precisam
declarar o uso de IA (JOSS, Elsevier, Springer Nature, CNPq Portaria nº
2.664/2026). Por isso:

- **toda PR do plano atualiza o `AI_USAGE.md`** (na raiz do repositório),
  seguindo `.claude/skills/maui-ai-disclosure/SKILL.md`;
- a regra está em destaque no `AGENTS.md`;
- o `maui-release` confere o registro antes de cada release;
- **a CI bloqueia** PRs para `development` e `main` sem uma entrada nova com o
  `#número` da PR (`.github/workflows/ai_usage.yml`). Para valer de fato,
  precisa ser marcada como check obrigatório nas regras de proteção dos dois
  branches, no GitHub;
- o agente de planejamento deve incluir esse passo na definição de "pronto" de
  cada tarefa;
- achado relacionado: o artigo do JOSS não tem a seção "AI usage disclosure"
  (`DOC-11`). **Não se aplica (2026-12-23):** o mantenedor disse que o artigo
  não é mais relevante.

## Decisões do usuário (2026-12-23)

Já incorporadas aos arquivos indicados. O agente de planejamento deve tratá-las
como requisitos.

| #   | Tema            | Decisão                                                                                            | Consequência principal                                                                                                                                                                                                                                                                                        | Onde                            |
| --- | --------------- | -------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------- |
| 1   | Python mínimo   | Subir só se for necessário; senão, 3.11                                                            | `requires-python >=3.11`. Nada exige 3.12 hoje. A CI vai de 3.11 a 3.14, com um job sem lock para testar numpy, scipy e zarr novos. Rever em out/2027.                                                                                                                                                        | `DEP-06`, `CI-05`               |
| 2   | Compatibilidade | Quebra permitida; continuar em 0.x                                                                 | 0.2.8 só com hotfixes (com o alias `histogram_analysis`), depois **0.3.0** com a API nova, **sem fachadas legadas**, e um guia de migração. Mudança incompatível sobe o minor, e a UI fixa `^0.3`. A 1.0 vem depois.                                                                                          | `07` §1 e §3, `DOC-07`, `08` §4 |
| 3   | Dask            | Requisito: local, servidor de máquina única e cluster (local ou remoto). Pediu ajuda para decidir. | **Recomendação, com experimentos:** `dask.distributed` no core, como executor (só futures), e **sem `dask.dataframe`**. Store em Parquet + Zarr, agregação com DuckDB, partes idempotentes gravadas pelas próprias tasks, e um modo shard para HPC. Os experimentos favoreceram o `distributed` sobre o loky. | `11`, `ARQ-03`, `ARQ-04`, `09`  |
| 4   | Relatório PDF   | Generalizar; o usuário escolhe o formato, com HTML como padrão                                     | `eda.summary_report(catalog, path, categories=..., title=..., logo=None, format="html" \| "pdf")` para qualquer formato de nome. O HTML não exige extra; o PDF usa o extra `[report]`.                                                                                                                        | `LOG-E08`, `07` §3              |
| 5   | Amostras        | GitHub Release                                                                                     | Asset num release dedicado (`samples-v1`), via pooch, com hash e cache no diretório do usuário. Nada mais é gravado dentro do pacote.                                                                                                                                                                         | `DEP-08`, `LOG-S04`             |
| 6   | Xeno-canto      | Manter, com a chave de cada usuário, e deixar isso claro                                           | API v3 com `key=` ou `XENO_CANTO_API_KEY`, e um erro explicativo quando faltar. A chave nunca vai para logs, configs nem proveniência.                                                                                                                                                                        | `DEP-02`, `UX-19`               |
| 7   | Deploy da UI    | Desktop **e** servidor remoto; autenticação é problema da aplicação                                | A lib garante: nenhum estado global, nada gravado fora dos caminhos recebidos, jobs isolados com lock, config como dados (não código), segredos fora das configs, limites de recurso e um executor injetável. Login, workspaces, quotas e a fila ficam na aplicação.                                          | `08` §5, `EXE-06`               |
| 8   | GPU             | Funcionar com todos os fabricantes, não só NVIDIA. "Por que o PyTorch?"                            | O código fica em **Array API**, mais um shim por backend, e a lib não depende de nenhuma biblioteca de GPU. O PyTorch só apareceu porque é o único backend que hoje alcança NVIDIA, AMD, Apple e Intel; ele é opcional e detectado em tempo de execução. Para NVIDIA, basta o CuPy.                           | `10` §3 e §5, `ARQ-10`          |

### Pontos menores (2ª rodada, 2026-12-23)

| #   | Tema                                         | Situação                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| --- | -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1   | Motor de consulta do store                   | O usuário perguntou por que não ficar com o `dask.dataframe`. **Medido** em `11` §7: nas consultas das visualizações, o DuckDB e o Zarr foram de 3× a 30× mais rápidos e usaram de 3× a 10× menos memória, e a média por bin no dask exigiu código próprio. **Decidido (o usuário delegou a escolha, com a condição de funcionar local, em paralelo e distribuído):** DuckDB para os escalares e Zarr para os índices por bin, como motor padrão. `engine="dask"` (`dask.dataframe` e `xarray`+`dask.array` sobre os mesmos arquivos) fica previsto na interface, para varreduras distribuídas (`11` §8.4), e `store.to_dask()` existe como saída de conveniência. |
| 2   | Formato do relatório                         | **Decidido:** o usuário escolhe, com **HTML como padrão** (`format="html" \| "pdf"`). O HTML é autocontido e não precisa de Chrome. O PDF fica no extra `[report]`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| 3   | Licença do LEEC                              | **Confirmado:** o usuário tem autorização para redistribuir via GitHub Release.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| 4   | Plano B do PyInstaller                       | **Aceito:** se o protótipo com `distributed` falhar, entra um backend loky (com retry e watchdog próprios) só para o executável desktop (`EXE-07`). **Resultado (2026-12-23):** o protótipo passou em Linux, Windows e macOS, então o plano B não é necessário ([13-prototipo-pyinstaller.md](13-prototipo-pyinstaller.md)).                                                                                                                                                                                                                                                                                                                                       |
| 5   | GPU fora da NVIDIA                           | **Decidido:** AMD, Apple e Intel ficam marcados como **"não validado"** na documentação, em `maui.gpu_info()` e num aviso no primeiro uso, até alguém validar em hardware real (`GPU-05`, `GPU-07`).                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| 6   | Dados em várias máquinas (escala do produto) | **Analisado** em `11` §8. O formato não precisa mudar: object storage resolve o volume, réplicas sem estado resolvem a concorrência, e um motor distribuído (`dask.dataframe`, Spark ou Trino) sobre os mesmos arquivos resolve as varreduras globais. Exige 8 escolhas já agora (`11` §8.4), entre elas commit pelo manifest em vez de `rename`, partições `project/site/date` e um motor de consulta substituível atrás da API do store. Iceberg ou Delta ficam para avaliar na fase do produto.                                                                                                                                                                 |
