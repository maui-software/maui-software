# 12 — Plano de desenvolvimento

Plano de execução da refatoração do `maui-software` e da `maui-software-ui`,
montado a partir da auditoria (`README.md` e `01` a `11`) em 2026-12-23.
**Status: aprovado pelo mantenedor em 2026-12-23**, com as respostas da §5.

- As decisões do usuário (tabela "Decisões do usuário" do README) são
  requisitos. A §2 mostra onde cada uma entra.
- Cada tarefa vira **uma PR pequena** para `development` (na UI, para `main`),
  num branch de feature. Nada vai direto para `main`.
- IDs de tarefa: `P.n` (preparação), `R.n` (trilha de risco), `F<fase>.n` (lib),
  `U<fase>.n` (UI). Tamanho estimado entre parênteses: **(P)** até ~1 dia,
  **(M)** 2 a 4 dias, **(G)** mais que isso, e nesse caso a tarefa já vem
  dividida.
- O apêndice A liga cada ID de achado a uma tarefa.

---

## 1. Estado de partida (verificado em 2026-12-23)

**A auditoria descreveu o working tree com o WIP não commitado.** Sem o WIP, o
HEAD `8760541` de `development` está melhor do que o README sugere:

| Verificação                                                                                                                                                                                           | Resultado                                                          |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| `pytest` no HEAD commitado, sem o teste de rede (worktree limpa)                                                                                                                                      | **80 passam, 0 falham**                                            |
| `use_dask = True` fixo (`LOG-V20`), `ast` sem import (`LOG-V21`), caminho dask do false-color (`LOG-V22`), `dd.read_parquet` do `temp_dir` (`LOG-A05`)                                                | **só existem no WIP**                                              |
| Os 3 testes que falhavam (`TEST-01`)                                                                                                                                                                  | falham por causa do WIP (Parquet temporário e `LOG-V20`)           |
| `requires-python >=3.10` (`CI-01`)                                                                                                                                                                    | é do WIP. O HEAD declara `>=3.9,<3.13`, compatível com a CI em 3.9 |
| `pkg_resources` (`DEP-01`), `histogram_analysis` no PDF (`LOG-E01`), `mp.Pool.map` (`PAR-01`/`PAR-02`), `sound.load` sem `try` (`LOG-A01`), `dtype=type(value)` (`LOG-A02`/`A03`), `gdown` (`DEP-08`) | **existem no HEAD**                                                |

**Consequência para o plano:** preservar o WIP num branch (`P.1`) já resolve
`LOG-V20`, `LOG-V21`, `LOG-V22`, `LOG-A05` e `TEST-01`, e a 0.2.8 parte de uma
base verde. Os arquivos `README.md`, `01`, `05` e `06` receberam uma nota com
essa correção.

---

## 2. Como o plano atende as decisões do usuário

| #   | Decisão                                                                                                      | Onde entra                                                                                                                                      |
| --- | ------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | `requires-python >=3.11`, CI de 3.11 a 3.14 e job sem lock                                                   | `F1.1`, `F1.2`. A 0.2.8 mantém a faixa atual (§5, pergunta 3)                                                                                   |
| 2   | 0.2.8 só com hotfixes (com o alias), depois 0.3.0 sem fachadas, com guia de migração                         | Fase 0 (`F0.2` traz o alias); a remoção da API antiga fica toda em `F4.6`; o guia, em `F4.7`. A UI fixa `<0.3` em `U0.1` e `^0.3` em `U4.2`     |
| 3   | `dask.distributed` só como executor (futures); sem `dask.dataframe`; Parquet + Zarr + DuckDB; shard para HPC | `P.1` (WIP fora), `F2.4` (store), `F2.5` (executor), `F5.5` (shard). Plano B loky: descartado, porque o `R.1` validou o `distributed` no bundle |
| 4   | `eda.summary_report`, HTML padrão e PDF no extra `[report]`                                                  | `F1.11`                                                                                                                                         |
| 5   | Amostras num GitHub Release, via pooch                                                                       | `F0.5`                                                                                                                                          |
| 6   | Xeno-canto v3 com a chave de cada usuário                                                                    | `F0.6` (na API 0.2) e `F4.6` (nome novo)                                                                                                        |
| 7   | Desktop e servidor; a lib dá as garantias da §5 de `08`                                                      | `F3.2` (job runner), `U3.x`                                                                                                                     |
| 8   | GPU em Array API, sem depender de fabricante; fora da NVIDIA, "não validado"                                 | Fase 5 (`F5.1` a `F5.3`)                                                                                                                        |

**Uma escolha de ordem que vale registrar.** O README põe "todos os `LOG-*` P0 e
P1" na Fase 1. Como a 0.3.0 remove `maui.io`, `files_metadata`,
`acoustic_indices` e `utils` sem fachadas, corrigir esses módulos e depois
apagá-los seria trabalho dobrado. Então:

- os P0 desses módulos que afetam usuários de hoje já saem na **0.2.8**
  (`LOG-A01`/`A02`/`A03`, e `LOG-M01` se a pergunta 2 da §5 for aprovada);
- os demais `LOG-M*`, `LOG-I*`, `LOG-A*` e `LOG-U*` são resolvidos **pelo módulo
  substituto** (`F1.6`, `F2.1`, `F2.2`, `F2.5`), com um teste de regressão por
  ID no módulo novo;
- os módulos que continuam (`visualizations`, `eda`) são corrigidos na Fase 1,
  como o README pede.

---

## 3. Definição de "pronto" (vale para toda PR)

1. **Testes:** `poetry run pytest` passa a partir da raiz, sem o marcador
   `network`. Cada achado corrigido ganha um teste com o ID no nome
   (`test_LOG_A01_corrupt_file_does_not_abort`). Os testes não gravam fora de
   `tmp_path`.
2. **Lint sem erros no código tocado:** até `F1.3`, `black` e `pylint -E` (o
   hook do Claude Code roda os dois); depois, `ruff check`,
   `ruff format --check` e `numpydoc lint`.
3. **Funções públicas** com numpydoc completo (`Parameters`, `Returns`,
   `Raises`, `Examples`), exportadas no `__init__` e no `autosummary`, seguindo
   a skill `maui-public-api`. O build da documentação não ganha avisos novos
   (depois de `F1.12`, roda com `-W`).
4. **`AI_USAGE.md`** com a entrada da PR e o `#número` na primeira linha,
   seguindo a skill `maui-ai-disclosure`;
   `bash .github/scripts/check_ai_usage.sh development <n>` passa localmente.
   Commits feitos com IA mantêm o trailer `Co-Authored-By`.
5. **`CHANGELOG.md`** atualizado (a partir de `F0.9`), com a seção "Breaking"
   quando couber.
6. **Premissas:** se um item ⚠️ se mostrar errado, o arquivo de `review/` é
   corrigido na mesma PR e a descrição da PR avisa.
7. **Fluxo:** eu implemento num branch local e rodo tudo; peço confirmação antes
   de cada push e de abrir a PR (como rascunho, para obter o número); o
   mantenedor revisa e faz o merge.

---

## 4. Trilhas que começam já

### 4.1 Preparação (antes da Fase 0)

#### P.1 · Preservar o WIP num branch `wip-dask` (P) — sem PR

- **O que:** criar `wip-dask` a partir de `development`, commitar nele as
  mudanças à mão do mantenedor (`maui/acoustic_indices`, `maui/io`,
  `maui/utils`, `maui/visualizations`, `pyproject.toml`, `poetry.lock`) e voltar
  para `development` limpo. Push do branch só com confirmação (recomendo, como
  backup).
- **Resolve:** `UX-15` (as flags `use_dask` não são publicadas, `11` §6); torna
  obsoletos `LOG-V20`, `LOG-V21`, `LOG-V22`, `LOG-A05` e `TEST-01`.
- **Teste:** `pytest` verde em `development` limpo (80/80 sem rede, já medido).
- **Depende de:** confirmação do mantenedor.

#### P.2 · PR "Processo de declaração de IA, configuração de agentes e auditoria" (P)

- **Status (2026-12-23): ✅ mergeada** como #90, depois da revisão do CodeRabbit
  (18 comentários tratados). O bug do check que ela trouxe (números de linha
  comparados como texto) foi corrigido na #91.

- **Arquivos:** `review/` (com este plano), `AGENTS.md`, `CLAUDE.md`,
  `AI_USAGE.md`, `.claude/`, `.github/workflows/ai_usage.yml`,
  `.github/scripts/check_ai_usage.sh`.
- **Ajustes incluídos, por serem arquivos novos desta mesma PR:**
  - `REPO-04`: o hook `python-lint.sh` passa a ignorar arquivos fora de
    `$CLAUDE_PROJECT_DIR`;
  - `DOC-08` (parte do `AGENTS.md`): tirar a afirmação falsa sobre Git LFS.
- **`AI_USAGE.md`:** as duas entradas de 2026-12-23 recebem o `#número` desta
  PR.
- **Testes:** `check_ai_usage.sh development <n>`; a suíte continua verde
  (nenhum código de `maui/` muda).
- **Depende de:** `P.1` (para a PR não levar o WIP junto).

#### P.3 · Configuração do GitHub (ação do mantenedor, ou minha com confirmação)

- **Status (2026-12-23): ✅ feita**, com a confirmação do mantenedor: o check
  `ai-usage` é obrigatório em `development` e `main`. As regras já existentes
  (uma aprovação, commits assinados, conversas resolvidas) continuam; como o
  repositório tem um mantenedor só e os commits não são assinados, os merges são
  feitos como administrador.

- Marcar o check "AI usage declaration" como obrigatório nas regras de proteção
  de `development` e `main`.
- **Depende de:** `P.2` mergeada (o workflow precisa existir no branch base).

#### ~~P.4 · Seção "AI usage disclosure" do artigo JOSS (`DOC-11`) — branch `paper`~~ (cancelada em 2026-12-23)

- **Cancelada:** o mantenedor disse que o artigo não é mais relevante. O uso do
  ChatGPT (GPT-4.1, ajuda com a gramática, em 2025) ficou registrado no
  `AI_USAGE.md`; um artigo futuro que reaproveite o texto precisa declará-lo.
- Rascunho com a skill `maui-ai-disclosure` (tarefa B) a partir do
  `AI_USAGE.md`. **Bloqueado** até o mantenedor dizer para que usou o ChatGPT e
  em que período (item 1 de "Open items"). Não bloqueia nenhuma outra tarefa.

### 4.2 Trilha de risco: protótipo do bundle PyInstaller com `dask.distributed`

#### R.1 · Spike `EXE-07` (M) — começa logo depois de `P.2`, em paralelo com a Fase 0

- **Status (2026-12-23): ✅ concluído.** Linux, Windows e macOS passam nos 7
  pontos, em `--onedir` e `--onefile`; `PAR-06` confirmado nos 3 (no Windows,
  sem `freeze_support` o app trava). **`distributed` no bundle; `F2.5c` sai do
  plano.** Resultado em
  [13-prototipo-pyinstaller.md](13-prototipo-pyinstaller.md).
- **Por que agora:** é o maior risco do desktop, e o resultado decide entre o
  `distributed` no bundle ou o plano B (loky só no bundle, aceito pelo usuário).
  A Fase 2 (`F2.5b`) depende dessa resposta.
- **Onde:** repositório da UI, branch `spike/pyinstaller-distributed` (não é
  mergeado). O relatório vai para a lib como
  `review/13-prototipo-pyinstaller.md`, numa PR só de documentação.
- **O protótipo:** um `spike_app.py` mínimo que:
  1. chama `multiprocessing.freeze_support()` como primeira linha;
  2. cria
     `LocalCluster(processes=True, n_workers=2, threads_per_worker=1, dashboard_address=None)`;
  3. submete tasks que leem um WAV sintético e calculam um índice do maad;
  4. mata um worker com SIGKILL e verifica a reexecução;
  5. fecha o cluster e verifica que não sobra processo;
  6. num segundo modo, mata o processo principal e verifica se os workers morrem
     (nanny).
- **Build:** `--onedir` e `--onefile`, com os YAMLs de configuração do `dask` e
  do `distributed` coletados (`collect_data_files`). Linux nesta máquina;
  Windows e macOS num workflow `workflow_dispatch` no repositório da UI, com
  runners `windows-latest` e `macos-latest` (o push pede confirmação).
- **Medir:** tamanho do bundle, tempo de partida do app e dos workers, os 6
  pontos acima por SO, e o diálogo de firewall (no Windows e no macOS só dá para
  observar manualmente; fica ⚠️ se ninguém testar numa máquina real).
- **Também verifica `PAR-06`:** um build no Windows **sem** `freeze_support`
  confirma ou não que cada filho sobe outra instância do app.
- **Critério:** os 6 pontos passam nos 3 SOs → `distributed` no bundle. Se não →
  `F2.5c` entra no plano.
- **Resolve:** `EXE-07` (a decisão), `PAR-06` (a confirmação).
- **Depende de:** nada da lib (usa o maad direto).

### 4.3 Linha do tempo da UI (o que depende da lib)

| Quando                       | Tarefa da UI                                                                                                   | Depende da lib                         |
| ---------------------------- | -------------------------------------------------------------------------------------------------------------- | -------------------------------------- |
| Logo depois da 0.2.8 no PyPI | `U0.1`: `stacked_bar_analysis`, `freeze_support`, fixar `>=0.2.8,<0.3`, teste de import das páginas, CI mínima | `F0.9`                                 |
| Fase 2                       | `R.1` define o empacotamento                                                                                   | —                                      |
| Fase 3                       | `U3.1` a `U3.7`: migração para catálogo, store, presets e job runner                                           | `F2.1`, `F2.4`, `F3.1`, `F3.2`, `F3.3` |
| Fase 4                       | `U4.1` (false-color com a pirâmide) e `U4.2` (release da UI com `^0.3`)                                        | `F4.2`, `F4.8`                         |
| Depois da 0.3.0              | `U5.1`: modo servidor (login, workspaces, fila), com plano próprio                                             | `F3.2`, `EXE-06`                       |

---

## 5. Perguntas ao mantenedor e respostas

**Respostas de 2026-12-23:** o mantenedor aprovou todas as recomendações abaixo
(1 a 5). Feito: `wip-dask` e `wip-ui` criados e enviados ao GitHub. A pergunta 6
continua aberta e bloqueia só o release `samples-v1` (`F0.5`). Na 7, o modelo
foi informado (ChatGPT, GPT-4.1); o propósito e o período continuam em aberto e
bloqueiam só `P.4`.

**Respostas de 2026-12-23 (segunda rodada):** na 6, não há texto formal de
licença nem de citação. A autorização para redistribuir já está confirmada
(decisão 3 do README), então o release leva o crédito que o README e a
documentação já usam, e o mantenedor confirma o texto quando o release for
criado (ver `F0.5`). Na 7, o ChatGPT ajudou com a gramática, em 2025, e o artigo
não é mais relevante: `P.4` foi cancelada e `DOC-11` não se aplica. Sobre o NVMe
secundário: ele não é necessário. Os áudios reais de teste são lidos de
`/media/caio/KROSS1/Gympie NP/1192_GympieNP` (só leitura; o disco está cheio), e
o que precisa ser gravado vai para uma pasta temporária no disco de sistema, com
limite de tamanho e apagada no fim.

1. **`P.1`:** posso criar o branch `wip-dask` com o WIP e fazer push dele como
   backup? _Recomendo sim._
2. **Escopo da 0.2.8:** incluir `F0.8` (`LOG-M01`, `LOG-V08`, `LOG-V12`,
   `LOG-V30`/`V31`)? O README não os põe na Fase 0, mas o `07` §4 põe. São P0
   que dão **resultado errado em silêncio** ou quebram com os valores padrão, e
   cada um tem 5 a 20 linhas. _Recomendo incluir_, porque a 0.3.0 vai levar
   meses.
3. **Python da 0.2.8:** manter `>=3.9,<3.13` (o do HEAD, sem mexer no lock) e
   testar de 3.9 a 3.12. Subir para `>=3.11` só em `F1.1`. _Recomendo assim:_ um
   hotfix não deve tirar usuários de 3.9 e 3.10 da correção do `pkg_resources`.
4. **Falha por arquivo na 0.2.8 (`F0.3`):** a linha que falhou fica com NaN e
   sai um `UserWarning` com a contagem e os primeiros caminhos, **sem coluna
   nova** (a coluna `error` chega com o motor novo). _Recomendo assim_, para não
   mudar o schema da saída num patch.
5. **Repositório da UI:** há mudanças não commitadas em `pages/spectrograms.py`,
   `pages/welcome.py` e `.gitignore`. São suas? Preservo num branch `wip-ui`
   como no `P.1`? E a UI também adota um `AI_USAGE.md` com o mesmo check de CI?
   _Recomendo sim nos dois._
6. **Amostra LEEC (`F0.5`):** qual texto de licença e de citação vai junto do
   asset no release `samples-v1`? **Resposta:** não há texto formal; usar o
   crédito do README (ver `F0.5`).
7. **`DOC-11`:** para que o ChatGPT foi usado no artigo, em quais seções e
   quando. Não bloqueia nada além de `P.4`. **Resposta:** gramática, em 2025; o
   artigo não é mais relevante, e `P.4` foi cancelada.

---

## 6. Fase 0 — release 0.2.8 (hotfixes na API atual)

Base: `development` depois de `P.1`. Nenhuma mudança incompatível. A ordem
sugerida é `F0.2` → `F0.1` → (`F0.3` → `F0.4`) ‖ (`F0.5` → `F0.6`) ‖ `F0.7` ‖
`F0.8` → `F0.10` → `F0.9`.

### F0.1 · CI verde e atualizada, com gate de erros (P)

- **Resolve:** `CI-01` (reformulado: a CI testa a faixa declarada, 3.9 a 3.12,
  em vez de só 3.9), `CI-02` (actions nas majors atuais, Poetry com versão fixa,
  cache), `CI-03` (docs: só build no PR; deploy só em push para `main` ou
  release), `CI-04` parcial (job de lint que falha em erros: `pylint -E maui`),
  `CI-06` e `TEST-02` (marcador `network`, fora por padrão), `CI-08` parcial
  (`--cov=maui`), `TEST-03` (testes de `utils` e `acoustic_indices` em
  `tmp_path`), `TEST-06` (fim do `sys.modules["tqdm"] = MagicMock()` global),
  `TEST-10` parcial (`[tool.pytest.ini_options]` com `testpaths` e `markers`),
  `REPO-03` (`.gitignore`), `DOC-09` (o nome "Unity Tests" do workflow).
- **Arquivos:** `.github/workflows/tests.yml`, `documentation.yml`,
  `pyproject.toml` (só configuração do pytest), `tests/test_audio_samples.py`,
  `tests/test_utils.py`, `tests/test_acoustic_indices.py`, `.gitignore`.
- **Testes:** a matriz 3.9 a 3.12 verde; rodar a suíte não cria nada no
  repositório (`git status` limpo depois); `pytest -m network` continua
  disponível.
- **Depende de:** `F0.2` (senão o gate `pylint -E` já nasce vermelho com o
  `E0602` do `eda`).
- **Correção (2026-12-23):** a `F0.2` não bastava. O `pylint -E` acusou mais
  dois erros: um falso positivo em `utils.py` (`wave.open(..., "wb")` inferido
  como leitura) e o `LOG-V08` em `spectrogram_plot`. Os dois ficaram com
  `disable` local e comentário; a `F0.8b` corrige o `LOG-V08` e tira o seu.

### F0.2 · `maui.eda` importável e relatório PDF funcionando (P)

- **Resolve:** `DEP-01`/`LOG-E02` (`importlib.resources` no lugar de
  `pkg_resources`, com `as_file` e `str(path)` para o fpdf, que não aceita
  `Path`), `LOG-E01` (`stacked_bar_analysis` no PDF), `UI-01` (alias
  `histogram_analysis` com `DeprecationWarning`, exportado e documentado como
  descontinuado), `DOC-09` parcial ("Sotware").
- **Arquivos:** `maui/eda/eda.py`, `maui/eda/__init__.py`, `tests/test_eda.py`.
- **Testes:** `import maui.eda` com `pkg_resources` bloqueado (`monkeypatch` de
  `sys.modules`); o PDF é gerado a partir de um DataFrame sintético num
  `tmp_path` (hoje nenhum teste cobre a função); o alias emite o aviso e devolve
  a mesma figura que `stacked_bar_analysis`.
- **Depende de:** `P.1`.

### F0.3 · Falha por arquivo isolada e dtypes corretos no cálculo de índices (P)

- **Resolve:** `LOG-A01` (try/except por arquivo, linha com NaN, aviso com a
  contagem), `LOG-A02` e `LOG-A03` (acumular dicts por linha e deixar o pandas
  inferir os tipos), `LOG-A04` (mensagem usa `file_path_col`), `TEST-04` parcial
  (execução real sobre WAVs sintéticos, sem mock de I/O).
- **Arquivos:** `maui/acoustic_indices/acoustic_indices.py`,
  `tests/test_acoustic_indices.py`, `tests/conftest.py` (fixture que gera WAVs
  de 1 a 2 s, um deles truncado).
- **Testes:** `test_LOG_A01_*` (arquivo cortado no cabeçalho, arquivo só com
  cabeçalho e arquivo inexistente, nos modos serial e paralelo),
  `test_LOG_A02_integer_index`, `test_LOG_A03_bool_and_str_index` (strings não
  truncadas, bool sem `True` falso).
- **Depende de:** `P.1`.

### F0.4 · Execução paralela sem hang e sem processos órfãos (M)

- **Resolve:** `PAR-01` (um worker morto não trava mais: `ProcessPoolExecutor`
  detecta o `BrokenProcessPool`, o pool é recriado uma vez para os chunks
  pendentes, e o chunk que mata o worker duas vezes vira NaN com aviso;
  **implementado (2026-12-24):** depois da segunda quebra, cada arquivo restante
  roda sozinho, e só o arquivo que mata o processo fica com NaN, em vez do chunk
  inteiro), `PAR-02` (em exceção e em `KeyboardInterrupt`: primeiro guardar a
  lista `list(executor._processes.values())`, porque o `shutdown` zera
  `_processes`; depois `shutdown(wait=False, cancel_futures=True)`; por fim
  `terminate()` e `join(timeout)` em cada processo guardado. O `cancel_futures`
  só cancela o que ainda não começou, e o `with` espera as tasks em execução,
  então sozinhos eles travam com uma task pendurada. `_processes` é privado, mas
  estável do 3.9 ao 3.13; no 3.14 usar `terminate_workers()` quando existir. ✅
  medido no 3.12: volta em menos de 0,1 s com duas tasks de 30 s rodando e sem
  processos filhos; o teste roda em toda a matriz da `F0.1`, do 3.9 ao 3.12),
  `PAR-07` e `LOG-A06` parciais (um subdiretório por execução com
  `tempfile.mkdtemp(dir=temp_dir)`, apagado no fim), `LOG-A10`
  (`n_workers = min(cpu_count, n_chunks)`).
- **Arquivos:** `maui/acoustic_indices/acoustic_indices.py`,
  `tests/test_acoustic_indices.py`.
- **Testes:** `test_PAR01_killed_worker_does_not_hang` (um índice que se mata
  com SIGKILL num arquivo; a chamada volta em menos de 60 s e os outros arquivos
  têm valores; só POSIX), `test_PAR02_no_leftover_children` (com uma task de 60
  s em execução, a chamada volta em menos de 5 s e
  `multiprocessing.active_children()` fica vazio depois de uma exceção e de um
  `KeyboardInterrupt` simulado), `test_LOG_A06_concurrent_runs_isolated` (duas
  execuções no mesmo `temp_dir`).
- **Depende de:** `F0.3`.

### F0.5 · Amostra LEEC via GitHub Release e pooch (M)

- **Pré-requisito externo (com confirmação):** baixar o zip do Drive para uma
  pasta temporária (375 MB, no disco de sistema), calcular o SHA-256 e criar o
  release `samples-v1` com o zip, sem marcá-lo como _Latest_
  (`gh release create --latest=false`).
- **Correção (2026-12-24):** o `publish_pypi.yml` disparava em qualquer release
  publicado, então criar o `samples-v1` rodaria a publicação no PyPI. Antes do
  release, o job passa a rodar só para tags `v*` (PR #96), e a tag `samples-v1`
  aponta para um commit que já tem essa condição.
- **Texto do release (pergunta 6; não há licença formal):** "Recordings provided
  by the Spatial Ecology and Conservation Laboratory (LEEC) at São Paulo State
  University (UNESP), redistributed with their permission for use with
  maui-software. No other license is granted; contact LEEC for other uses. To
  cite, cite maui-software and acknowledge LEEC." O mantenedor confirma esse
  texto antes de o release ser criado.
- **Resolve:** `DEP-08` (asset no release, `pooch.retrieve` com `known_hash`,
  cache em `platformdirs.user_cache_dir("maui")` ou `MAUI_CACHE_DIR`), `LOG-S04`
  (nada gravado dentro do pacote; zip inválido lança erro em vez de devolver
  `None`; `print` vira `logging`), `TEST-02` (o teste de rede usa o cache do
  pooch).
- **Arquivos:** `maui/samples/audio_samples.py`, `maui/samples/__init__.py`,
  `pyproject.toml`/`poetry.lock` (entram `pooch` e `platformdirs`; sai `gdown`;
  **o `requests` também entra aqui (2026-12-24)**, porque só estava instalado
  via `gdown` e o Xeno-canto o usa direto), `docs/requirements.txt`,
  `tests/test_audio_samples.py`.
- **Testes:** `pooch.retrieve` mockado (caminho do cache, hash passado,
  `MAUI_CACHE_DIR` respeitado); zip inválido lança erro; nenhum arquivo aparece
  em `maui/samples/data`. O teste real fica sob `-m network`.
- **Depende de:** `P.1` e o release `samples-v1`.

### F0.6 · Xeno-canto API v3 com a chave do usuário (M)

- **Resolve:** `DEP-02`/`LOG-S01` (v3, `key=None` ou `XENO_CANTO_API_KEY`; sem
  chave, `XenoCantoKeyError(ValueError)` explicando que a chave é pessoal e onde
  obtê-la), `LOG-S02` (paginação), `LOG-S03` (query codificada, timeout e
  retry), `UX-19` parcial, `DEP-07` parcial (`requests` declarado).
- **API:** o parâmetro `key` é acrescentado a `get_xc_data`, sem quebrar a
  assinatura atual. A chave nunca vai para logs, avisos, mensagens de erro nem
  arquivos.
- **Arquivos:** `maui/samples/audio_samples.py`, `maui/samples/__init__.py`,
  `pyproject.toml`, `docs/requirements.txt`, `tests/test_audio_samples.py`,
  `tests/data/xc_v3_*.json` (respostas gravadas, sem a chave), `README.md`
  (seção sobre a chave).
- **Testes:** respostas mockadas com 2 páginas; erro sem chave; a chave não
  aparece no `caplog` nem no texto das exceções; o 404 da v2 não é mais chamado.
- **Verificação manual ⚠️:** a documentação da v3 não pôde ser lida pela
  auditoria. O mantenedor roda uma consulta real com a própria chave para
  confirmar a sintaxe e os campos de paginação, e as respostas gravadas saem
  dessa execução (sem a chave).
- **Feito (2026-12-25, #98):** a consulta real confirmou a sintaxe e a paginação
  (ver `DEP-02`). A lista local de tags, que era da v2 (`group`, `lng`), saiu: o
  Xeno-canto valida as tags e devolve HTTP 400 para as desconhecidas, com uma
  mensagem que o `XenoCantoError` repassa.
- **Depende de:** `F0.5` (mesmo arquivo; em sequência para evitar conflito).

### F0.7 · Empacotamento enxuto e smoke test de publicação (P)

- **Resolve:** `REPO-02` (o zip de teste e os logos saem do wheel; o wheel cai
  de 20,5 MB para menos de 1 MB), `REPO-01` (`git rm --cached` de `dist/`, dos
  `.pyc`, do `.ipynb_checkpoints` e de `docs/build/`; o histórico não é
  reescrito), `CI-07` parcial (no `publish_pypi.yml`: Python atual,
  `twine check`, tag igual à versão, e instalação do wheel numa venv limpa sem
  setuptools com `import` de todos os subpacotes).
- **Arquivos:** `pyproject.toml` (`include`/`exclude`),
  `.github/workflows/publish_pypi.yml`, `.gitignore`, remoção do índice do git
  dos artefatos.
- **Testes:** um job de CI que roda o mesmo smoke test em todo PR (pegaria o
  `DEP-01`); conferir a listagem do wheel.
- **Feito (2026-12-25, #99):** o wheel caiu de 20,3 MB para 0,05 MB. O smoke
  test (`.github/scripts/smoke_test_wheel.sh`), rodado na 0.2.7 publicada, falha
  com `No module named 'pkg_resources'`, como esperado. Fica para depois: o
  Trusted Publishing (precisa de configuração na PyPI) e o
  `docs/source/generated/` (`F1.12`).
- **Depende de:** `F0.1`.

### F0.8 · (se aprovado, pergunta 2) P0 silenciosos baratos na API atual (P + P)

- **F0.8a — `files_metadata`:** `LOG-M01` (grupos nomeados e `groupdict()`);
  `fullmatch` (`LOG-M03`) fica para `F1.6`, porque pode recusar nomes que hoje
  passam. Teste: `test_LOG_M01_tag_order`. **Feito (2026-12-25):** para usar
  grupos nomeados, o regex passou a ser montado numa passada só, com as tags
  mais longas primeiro, o que já resolve duas partes do `LOG-M02` (tag dentro do
  nome de outra, como `date` em `date_end`, e tag curta dentro de um regex
  inserido, como `d` em `\d`). Ficam para a `F1.6` o `re.escape` dos literais do
  template e a sintaxe com placeholders.
- **F0.8b — `visualizations`:** `LOG-V08` (valores padrão do `spectrogram_plot`,
  modo `amplitude`, `fig_size` do usuário, e o modo `mean`, que hoje passa na
  checagem mas não define `sxx_disp`; com os três modos tratados, tirar o
  `pylint: disable=possibly-used-before-assignment` posto na `F0.1`, e um teste
  por modo; na implementação, o scikit-maad não tem modo `mean`, então ele saiu
  da lista e é recusado, e os modos são `psd`, `amplitude` e `complex`),
  `LOG-V12` (`groupby()[col].agg`, `stddev` → `std`), `LOG-V30` (ângulo = fração
  do ano), `LOG-V31` (sem categoria "0"). Testes que verificam o conteúdo da
  figura (nomes dos traços, `theta` máximo menor que 360, cada tique de mês
  sobre a barra do dia 1 do mês, `z` agregado), não só o tipo.
- **Depende de:** `F0.1`.

### F0.10 · Dependências da 0.2.8 sem versão vulnerável travada (P)

- **Resolve:** `DEP-13` (para a 0.2.8) e `DEP-03` parcial: `pyarrow = ">=17"`
  sem teto; lock atualizado dentro das faixas (`poetry update`), para a CI rodar
  com as versões corrigidas onde o Python permitir; nota no README e no
  CHANGELOG de que, no Python 3.9 e no 3.10, as correções do Pillow não estão
  disponíveis, recomendando o 3.11 ou mais novo.
- **Arquivos:** `pyproject.toml`, `poetry.lock`, `README.md`, `CHANGELOG.md` (ou
  a nota vai em `F0.9`).
- **Testes:** a matriz de `F0.1` verde com o lock novo; no 3.12, `pip install`
  do wheel numa venv limpa resolve um `pyarrow` 23.0.1 ou mais novo (o smoke
  test de `F0.7`).
- **Depende de:** `F0.5` (que remove o `gdown` e a cadeia dele do lock) e
  `F0.7`.
- **Nota da implementação:** a premissa de que a CI continuaria no pandas 2 até
  a `F1.7` não vale. O `poetry update` resolve o pandas 3.1.2 no Python 3.11 e
  no 3.12 (o 2.3.3 no 3.9 e no 3.10), e a faixa `pandas>=1.5` já leva o pandas 3
  a quem instala a 0.2.7 nesses Pythons. A F0.10 inclui então a `LOG-V41`
  (`is_numeric_dtype`), o `None` do `get_xc_data` e os dois avisos do pandas 4
  no `polar_bar_plot` (`DEP-10`). O smoke test confere que o pip resolve um
  `pyarrow` 23.0.1 ou mais novo. No lock, o 3.10 fica com o pyarrow 21 e o
  Pillow 11.3, porque o Poetry agrupa o 3.9 e o 3.10; isso só afeta a CI.

### F0.9 · Release 0.2.8 (P)

- **Inclui:** `CHANGELOG.md` com a 0.2.8 (`DOC-07` parcial), correção do quick
  start do README e do `index.rst` (`DOC-01` parcial: `format_name`), versão em
  `pyproject.toml` e `docs/source/conf.py`, linha de release no `AI_USAGE.md`.
- **Fluxo:** skill `maui-release`. PR `development` → `main`, tag `v0.2.8` e
  release, cada passo com confirmação.
- **Depende de:** `F0.1` a `F0.8` e `F0.10`.

### U0.1 · UI compatível com a 0.2.8 (P) — repositório da UI

- **Resolve:** `UI-01` (página `eda` usa `stacked_bar_analysis`), `PAR-06`
  (`freeze_support()` como primeira linha do bloco `__main__`), `UI-12` parcial
  (`maui-software = ">=0.2.8,<0.3"`, remoção do `utils/__init__.py.backup`,
  `.gitignore` com as pastas de saída).
- **Testes:** `tests/test_import_pages.py` importa todas as páginas; CI mínima
  (pytest no Ubuntu).
- **Depende de:** `F0.9` publicada; resposta da pergunta 5.
- **Nota da implementação (maui-software-ui#2):** também troca os modos do
  espectrograma (`mean` sai, `amplitude` entra), declara o `waitress` (ver a
  correção em `08` §1), adota o `AI_USAGE.md` com o check de CI (pergunta 5) e
  testa no Python 3.9 e no 3.12. O histórico da UI antes de 2026-12-23 ficou
  como "to be confirmed" no registro dela.

**Hotfix depois da 0.2.8:** a partir daqui `development` acumula mudanças
incompatíveis. Se for preciso uma 0.2.9, ela sai de um branch `release/0.2.x`
criado da tag `v0.2.8`, o que exige liberar esse branch no
`main_pr_from_dev.yml` (`CI-08`). Fica registrado; só se faz se houver
necessidade.

---

## 7. Fase 1 — corretude, dependências e fundação (rumo à 0.3.0)

### F1.1 · `pyproject` no PEP 621, Python ≥3.11 e dependências (M)

- **Resolve:** `DEP-06` (`requires-python = ">=3.11"`), `DEP-03` (só limites
  inferiores), `DEP-07` (saem `objgraph`, `pydub`, `fastparquet` e `matplotlib`
  direto; `dask` e `distributed` `>=2026.1` no core), `DEP-12` (`[project]`,
  `classifiers`, `urls`, extras `report` e `docs`, grupos de dev),
  `LOG-U10`/`UX-10` parcial (remove `get_blu_grn_palette`, que não é usada e era
  o único motivo do `matplotlib`).
- **Arquivos:** `pyproject.toml`, `poetry.lock`, `docs/requirements.txt`
  (substituído pelo extra `docs`), `maui/utils/utils.py`,
  `maui/utils/__init__.py`, `tests/test_utils.py`.
- **Testes:** suíte verde em 3.11 e 3.14; `poetry check --lock`;
  `pip install .[docs]` numa venv limpa.
- **Ajustes na execução:** `plotly` e `kaleido` mantêm o teto até a `F1.8` (o
  plotly 7 removeu o `create_distplot`), e o extra `report` só repete `fpdf` e
  `kaleido`, que saem do core na `F1.8` e na `F1.11`. O `docs/requirements.txt`
  passa a apontar para `.[docs]`; ele é apagado na `F1.2`, quando a CI de docs
  instalar o extra direto. A matriz da CI vai de 3.11 a 3.14 já aqui, só no
  Ubuntu, porque o lock novo não instala no 3.9 nem no 3.10.
- **Depende de:** `F0.9`.

### F1.2 · CI completa (M)

- **Resolve:** `CI-05` (matriz `{ubuntu, windows, macos} × {3.11 … 3.14}`, job
  com dependências mínimas no 3.11, job "latest" sem lock no 3.14), `CI-09`
  (Dependabot mensal para `pip` e `github-actions`), `CI-07` (Trusted
  Publishing: exige configurar a PyPI, ação do mantenedor), `CI-08` (upload do
  Codacy sem `curl | bash`), `DOC-05` (a CI de docs instala `.[docs]`), `PAR-05`
  parcial (Windows e macOS rodam `spawn` de verdade).
- **Arquivos:** `.github/workflows/*.yml`, `.github/dependabot.yml`.
- **Ajustes na execução:** o macOS roda só no 3.11 e no 3.14, porque faltam
  runners no GitHub e os jobs eram cancelados na fila. O GitHub só lê o
  `dependabot.yml` do branch padrão (`main`), então o Dependabot começa a
  funcionar no merge da próxima release. **`CI-07` (Trusted Publishing)
  adiada:** cadastrar o publisher exige entrar na conta da PyPI, e o acesso está
  em recuperação (2026-12-30). A publicação continua com o segredo
  `PYPI_API_TOKEN`, que não deve ser apagado até lá. Quando o acesso voltar:
  cadastrar o publisher (repositório `maui-software/maui-software`, workflow
  `publish_pypi.yml`, ambiente `pypi`), separar o job de upload com
  `id-token: write` e só então apagar o segredo. O `docs/requirements.txt` foi
  apagado.
- **Depende de:** `F1.1`.

### F1.3 · `ruff`, `pre-commit` e gates de qualidade (P)

- **Resolve:** `CI-04` (`ruff check` e `ruff format --check` como gate,
  `numpydoc lint`, `mypy` em modo básico só nos módulos novos), `REPO-04`
  (`.pre-commit-config.yaml` com as mesmas checagens), `REPO-05`
  (`.gitattributes` com `* text=auto eol=lf` e `git add --renormalize .` no
  mesmo commit do `ruff format`, para que a troca de CRLF por LF não gere um
  segundo diff do repositório inteiro). Atualiza o hook do Claude Code e o
  `AGENTS.md` para `ruff`.
- **Arquivos:** `pyproject.toml` (`[tool.ruff]`, `[tool.mypy]`),
  `.pre-commit-config.yaml`, `.claude/hooks/python-lint.sh`, `AGENTS.md`,
  `.github/workflows/tests.yml`.
- **Ajustes na execução:** o `mypy` e o `numpydoc lint` cobrem todo módulo que
  não esteja na lista de módulos antigos do `pyproject.toml`, então os módulos
  novos entram sozinhos; a `F1.12` e as migrações esvaziam a lista. O `black`
  sai, mas o `pylint -E` continua no gate, porque o `ruff` não tem o `E0606`
  (`LOG-V08`) nem o `no-member`. As ferramentas do `pre-commit` rodam pelo
  Poetry, com a versão do `poetry.lock`, e a CI roda o mesmo arquivo.
- **Depende de:** `F1.1`.

### F1.4 · Infraestrutura de testes e dados sintéticos (M)

- **Resolve:** `TEST-07`
  (`maui.testing.make_synthetic_dataset(n_files, duration, sr, format_name, gaps=..., corrupt=..., sites=..., subtype=...)`,
  pública, e fixtures de sessão no `conftest.py`), `TEST-08` parcial
  (`tests/test_contract.py`: teste genérico de imutabilidade da entrada,
  parametrizado sobre as funções públicas, com `xfail` nas que ainda alteram a
  entrada; cada correção tira o `xfail`), `TEST-10` (renomeia
  `test_files__metadata.py`; `filterwarnings = error::DeprecationWarning:maui`),
  `ARQ-09` parcial (o gerador serve também à documentação).
- **Arquivos:** `maui/testing.py`, `maui/__init__.py`, `tests/conftest.py`,
  `tests/test_contract.py`, `tests/test_testing.py`.
- **Ajustes na execução:** `n_files`, `gaps` e `corrupt` valem por sítio; os
  dois últimos são posições de arquivos. O gerador ganhou `interval` (duty
  cycle: poucos segundos de áudio cobrem vários dias) e `seed`. Só há o formato
  do LEEC até a `F1.6`. O filtro `error::DeprecationWarning:maui` olha o módulo
  de quem chama: pega o maui usando algo depreciado, mas não os avisos do
  próprio maui, que apontam para o código do usuário (`stacklevel=2`);
  `FutureWarning` entrou também. Cinco funções ainda alteram a entrada: duas de
  `eda` (`F1.10`), `diel_plot` (`F1.9c`), `parallel_coordinates_plot` (`F1.9e`)
  e `false_color_spectrogram_prepare_dataset` (`LOG-U02`, sai na `F4.6`). As
  colunas de arrays ficam fora do teste de `card_summary` até a `F1.10`
  (`LOG-E03`).
- **Depende de:** `F1.1`.

### F1.5 · `maui.schema` e `maui.errors` (P)

- **Resolve:** `UX-04` (constantes `FILE_PATH`, `START`, `END`, `DURATION`,
  `DATE`, `SAMPLE_RATE`, `CHANNELS`, `SITE` e `UNITS`), `UX-05` (`MauiError` e
  subclasses que herdam da exceção padrão adequada, `MauiWarning`,
  `_require_columns`), `UI-11` parcial. `XenoCantoKeyError` passa para
  `maui.errors`.
- **Arquivos:** `maui/schema.py`, `maui/errors.py`, `maui/__init__.py`,
  `maui/samples/audio_samples.py`, testes e docs.
- **Ajustes na execução:** os valores seguem o schema do catálogo (`07`,
  `ARQ-01`): `START` é `"start"` e `END` é `"end"`, colunas que passam a existir
  na `F2.1`; até lá o `get_audio_info` devolve `timestamp_init`. `SITE` é
  `"site"` e `DATE` é `"date"`; a `F1.6` decide como o `landscape` do LEEC vira
  `site`. `SchemaError` herda de `ValueError`, não de `KeyError`, que mostra a
  mensagem entre aspas. `CategoryLimitError` também foi para `maui.errors`.
  `samples` continua reexportando os dois erros do Xeno-canto. `UNITS` substitui
  as três cópias da lista na biblioteca (`LOG-U10`). `_require_columns` ainda
  não é usado: as funções passam a chamá-lo na `F1.9` e na `F1.10`.
- **Depende de:** `F1.1`.

### F1.6 · `maui.formats`: parser de nomes compilado (M)

- **Resolve:** `LOG-M01` a `LOG-M07`, `PERF-M01` (parser compilado uma vez),
  `UX-16` (`list_formats()`, formatos AudioMoth e Song Meter embutidos,
  `format_name="auto"`), `DOC-06` parcial (guia "como escrever um formato
  próprio").
- **Desenho:** templates com `{tag}` viram grupos nomeados, com `re.escape` nos
  literais, `fullmatch` e cast pelo `type`; o timestamp é montado a partir de
  `date_format`/`time_format`, sem caso especial do LEEC; a sintaxe antiga de
  template **no YAML** continua aceita com um aviso (é compatibilidade de dados,
  não de API). `maui.io` passa a usar o parser novo; `maui.files_metadata` é
  removido em `F4.6`.
- **Arquivos:** `maui/formats/__init__.py`, `maui/formats/parser.py`,
  `maui/formats/*.yaml`, `maui/io/io.py`, `tests/test_formats.py`,
  `docs/source/`.
- **Ajustes na execução:** os três formatos ficam num só `formats.yaml`. O
  `landscape` do LEEC continua como coluna, e `alias: site` cria também a coluna
  `site`; qualquer formato pode usar `alias`. Sem hora no nome não há `start`,
  para não inventar um horário. O `io` ainda chama `start` de `timestamp_init` e
  só procura `*.wav` minúsculo, sem recursão (`LOG-I02`, `F2.1`); um nome fora
  do formato agora dá um erro com o nome do arquivo, e pular ou coletar esses
  arquivos fica para a `F2.1` (`LOG-I01`). O texto literal do template antigo
  também é escapado. O `make_synthetic_dataset` aceita os três formatos.
- **Testes:** um por `LOG-M*` (ordem das tags, tag que é substring de outra, `.`
  literal, lixo depois do padrão, cast de tipos, YAML vazio com `ValueError`
  explicativo, `-` em nome de sítio); `"auto"` reconhece cada formato embutido;
  benchmark simples de 1 milhão de nomes.
- **Depende de:** `F1.4`, `F1.5`.

### F1.7 · pandas 3 (P)

- **Resolve:** `DEP-10`, `LOG-V41` (`is_numeric_dtype`, feito na `F0.10`),
  `LOG-V42`.
- **Ajustes na execução:** nada mais no maui dependia do dtype `object` nem de
  atribuição encadeada. A imutabilidade do `parallel_coordinates_plot` (`UX-01`)
  saiu junto; a `F1.9e` fica só com a `LOG-V40`. O job das versões mínimas roda
  a suíte duas vezes, a segunda com `future.infer_string`.
- **Testes:** a matriz roda pandas 2.2 e 3.x; no 2.2, com
  `future.infer_string = True`.
- **Depende de:** `F1.2`.

### F1.8 · plotly 7 e kaleido 1 (P)

- **Resolve:** o travamento do PDF no Windows (`DEP-04`; tira o `skipif` de
  `tests/test_eda.py`), `DEP-03` (tira o teto temporário de `plotly` e
  `kaleido`, e a exceção em `tests/test_packaging.py`), `DEP-11` (`append_trace`
  → `add_trace(row=, col=)`, `create_distplot` substituído), `DEP-04` parcial
  (`kaleido` só no extra `report`, com erro claro sem Chrome), `LOG-E06`
  parcial.
- **Depende de:** `F1.1`.

### F1.9 · Correções em `visualizations` (5 PRs pequenas)

Cada correção extrai uma função pura `_prepare_<plot>()` testável sem Plotly. É
a etapa que o contrato da Fase 4 (`ARQ-06`) precisa de qualquer forma, então
nada se perde.

- **F1.9a — radar, histograma e violino (P):** `LOG-V01` a `LOG-V05`,
  `PERF-V01`, `UX-01`.
- **F1.9b — `spectrogram_plot` (P):** `LOG-V08` (o que sobrar de `F0.8b`:
  `complex` com `abs()`, `hoverinfo`). Na implementação, a `F0.8b` já tinha
  resolvido os dois; sobraram os erros de `noverlap` e de gravação curta
  (`ZeroDivisionError` e `IndexError`), e as unidades nos eixos (`UX-13`
  parcial).
- **F1.9c — `diel_plot` (M):** `LOG-V10`, `LOG-V11` (`dt.floor`), `LOG-V12` (se
  não entrou na 0.2.8), `LOG-V13` (matriz completa via pivot), `LOG-V14`,
  `PERF-V05`, `UX-01`. Na implementação, os bins contam a partir da meia-noite
  (o `dt.floor` conta desde 1970, e o primeiro bin mudaria de um dia para o
  outro quando o tamanho não divide 24 h), e a grade tem todos os bins, mas só
  os dias vizinhos de cada lacuna: um gravador que perdeu o relógio (1970) daria
  milhares de linhas vazias.
- **F1.9d — `polar_bar_plot` (P):** `LOG-V30`/`V31` (se não entraram na 0.2.8),
  `LOG-V32` a `LOG-V34`, `PERF-V06`. Achado na implementação e corrigido junto:
  o eixo radial ia só até a maior categoria do dia, mas as barras são empilhadas
  e saíam cortadas.
- **F1.9e — `parallel_coordinates_plot` (P):** `LOG-V40` (depois de `F1.7`).
  Resolvida na `F1.7` (#115), sem PR própria.
- **Arquivos:** `maui/visualizations/visualizations.py`,
  `tests/test_visualizations.py`.
- **Testes:** `TEST-05`: asserções sobre o conteúdo (traços, ordem dos eixos,
  valores de `z` e `r`); imutabilidade em `test_contract.py`; `UX-12` (texto só
  em inglês) e `UX-13` parcial (títulos sem erro de digitação).
- **Depende de:** `F1.4`; `F1.9e` depende de `F1.7`.

### F1.10 · Correções em `eda` (P)

- **Resolve:** `LOG-E03` (`nunique` só das colunas usadas), `LOG-E04`/`UX-01`,
  `LOG-E05` (um bin por dia), `LOG-E06` (rótulo, coluna parametrizada),
  `LOG-E07` (contagem e título em inglês), `PERF-E01`, `UX-12`. Achados na
  implementação e corrigidos junto: `LOG-E09` (linhas sem categoria sumiam) e
  `LOG-E10` (eixos do heatmap trocados). Os auxiliares de categorias e datas da
  `F1.9` passaram para `maui/_columns.py`, usado pelos dois módulos.
- **Depende de:** `F1.4`, `F1.5`.

### F1.11 · `eda.summary_report` genérico, HTML ou PDF (M)

- **Resolve:** `LOG-E08` e a decisão 4
  (`summary_report(df, path, categories=[...], title=..., logo=None, format="html" | "pdf")`,
  para qualquer formato de nome), `DEP-05` (`fpdf2` com fonte TTF Unicode),
  `DEP-04` (extra `report`). `export_file_names_summary_pdf_leec` e o alias
  `histogram_analysis` passam a emitir `DeprecationWarning` apontando para a
  função nova; os dois saem em `F4.6`, com o resto da API 0.2 (as duas APIs
  convivem em `development` até lá).
- **Testes:** o HTML é autocontido (sem recursos externos, salvo com
  `include_plotlyjs="cdn"`), funciona com um catálogo AudioMoth sintético e com
  acentos; o PDF fica sob o marcador `report` e é pulado sem Chrome.
- **Na implementação:** a coluna de data é um argumento (`date_column`, padrão
  `date`, que todo formato de `maui.formats` produz). A fonte do PDF é a
  Helvetica ou, se o texto tiver letras fora do Latin-1, a DejaVu que vem com o
  matplotlib, já instalado pelo scikit-maad: entra no extra `report`, sem
  aumentar o wheel. Na CI, os testes do PDF não são pulados. O relatório tem a
  identidade do maui (logo e as cores do papel timbrado do relatório do LEEC, a
  pedido do mantenedor), com a estrutura daquele relatório. As regras ficam em
  `DESIGN.md`, e os valores, em `maui/data/design/`. O HTML guarda um valor por
  arquivo nas caixas e nas barras (cerca de 70 MB por milhão de gravações com
  duas categorias); a pré-agregação é da `F4.3` (`PERF-V02`).
- **Depende de:** `F1.5`, `F1.8`, `F1.10`.

### F1.12 · Documentação e higiene (M)

- **Resolve:** `DOC-04` (numpydoc formatado, com `numpydoc lint` no gate),
  `DOC-05` (`docs/source/generated/` fora do git, `cleanup_rst.py` removido,
  `conf.py` sem `print`, versão via `importlib.metadata`,
  `files_metadata`/`formats` no toctree), `DOC-08` (`CONTRIBUTING.md`: sem LFS,
  `poetry sync`, como rodar testes, lint e docs), `DEP-09`, `DOC-09`, `DOC-10`
  (`CITATION.cff`; a integração com o Zenodo é configuração do mantenedor no
  GitHub).
- **Na implementação:** os docs compilam sem avisos, e a CI passa a usar `-W`.
  As docstrings recuadas em 8 ou 12 espaços (`DOC-04`) já renderizavam bem; só o
  `eda`, que continua na 0.3.0, foi reformatado e saiu das exceções do
  `numpydoc lint`. Os outros módulos antigos saem da lista quando são
  substituídos.
- **Depende de:** `F1.2`, `F1.3`.

---

## 8. Fase 2 — escala (catálogo, áudio, store e motor)

Até `F4.6`, a API antiga e a nova convivem em `development` (não há release no
meio). A remoção da antiga acontece de uma vez, no fim da Fase 4.

### F2.1 · `maui.catalog.scan` (M)

- **Resolve:** `ARQ-01`, `ARQ-11` (timestamps com fuso), `LOG-I01` a `LOG-I05`,
  `LOG-U03` (tolerância em `coverage()`), `LOG-U09` (arquivo ilegível vai para
  `cat.errors`), `PERF-I01` (cabeçalho via `soundfile.info` em threads;
  varredura incremental por `(path, size, mtime)`), `UX-04` (schema canônico),
  `UX-09` parcial (`sample_frac` com `seed`), `UX-18` (WAV, FLAC, OGG, MP3),
  `EXE-03` (raízes nomeadas e `file_id` estável, que inclui o projeto e a raiz,
  `11` §8.4 item 4), `PERF-U03` (gaps e overlaps vetorizados).
- **API:** `Catalog` com `.df`, `.errors`, `.to_parquet()`, `read_catalog()` e
  `.coverage(by=..., tolerance=...)`. Entra `soundfile`; sai `audioread`.
- **Arquivos:** `maui/catalog/`, `pyproject.toml`, `tests/test_catalog.py`.
- **Testes:** dataset sintético com `.WAV` maiúsculo, subpastas, FLAC, nomes
  fora do formato (`on_error`), arquivo truncado, duty cycle e dois sítios;
  varredura incremental relê só o arquivo alterado; raízes mapeadas para outro
  caminho dão os mesmos `file_id`.
- **Ajustes na execução:** `tz` é o fuso do relógio do gravador, não o de
  exibição (o exemplo de `ARQ-01` misturava os dois); um horário que o horário
  de verão pulou ou repetiu vai para `errors`. Um formato pode ter o fuso no
  nome, com `%z` no `time_format`. A varredura incremental relê sempre os nomes
  e só reaproveita os cabeçalhos, então mudar o formato ou o fuso tem efeito. Os
  erros e a versão do schema ficam nos metadados do Parquet. `project` e as
  outras colunas do catálogo passam a ser nomes reservados, que uma tag não pode
  usar. `coverage()` exige `by`. Medido: 100 mil arquivos em 6 s (2 s na
  incremental, SSD), e os 847 do Gympie NP em 24 s (HDD). O `soundfile.info` de
  um FLAC ou MP3 cortado repete a duração original: a `F2.2` trata disso
  (`LOG-A12`).
- **Depende de:** `F1.5`, `F1.6`.

### F2.2 · `maui.audio`: leitura e janelamento (M)

- **Resolve:** `ARQ-02`, `PERF-A01` (memória O(janela)), `PERF-U01` (sem
  segmentos em disco), `LOG-A08` (canal configurável), `LOG-A09` (taxas
  misturadas: erro ou `target_sr`), `LOG-A12` (WAV cortado no meio dos dados:
  comparar os quadros do cabeçalho com os lidos), `LOG-U05` (WAV float e 24
  bits), `LOG-U06` (política da última janela), `LOG-U07`
  (`audio.export_segments` opcional, sem colisão de nomes).
- **Arquivos:** `maui/audio/`, `tests/test_audio.py`.
- **Testes:** PCM 16 e 24 bits, float32, estéreo, FLAC e MP3; `align="clock"`;
  `last="drop" | "pad" | "keep"`; pico de memória (`tracemalloc`) constante para
  um arquivo sintético de 10 min.
- **Caso real (verificação manual, fora da CI):** o conjunto Gympie NP (abaixo,
  em `F2.6`) tem arquivos de até 6,8 h e 2,1 GB. Hoje o `maad.sound.load`
  converteria um deles para cerca de 8,6 GB em float64, acima da RAM livre. Com
  a leitura em janelas, o pico de memória deve ficar no tamanho da janela ⚠️.
- **Na execução (2027-01-02):**
  - confirmado: 5,2 h do maior arquivo (6,8 h, 2,1 GB, 22,05 kHz, estéreo) em
    janelas de 60 s levam 40 s no disco USB, com pico de 198 MB no processo;
  - o parâmetro `last` virou `partial`, porque com `align="clock"` a primeira
    janela também pode ser incompleta. Uma janela com falta ou sobra de até 1 %
    conta como completa (arquivos de 59,9996 s, `LOG-U03`);
  - `LOG-A12`: num WAV cortado a `libsndfile` informa o tamanho real, não o do
    cabeçalho. O declarado só aparece no log dela (`extra_info`), e é dele que
    vem o aviso. FLAC e MP3 só mostram o corte na leitura, e OGG não mostra;
  - num MP3 ou OGG, o som sai errado no começo de uma leitura, até em sequência:
    o `soundfile` faz um `seek` depois de cada uma. O módulo lê 16384 quadros
    antes da janela, na mesma chamada, e os descarta;
  - `LOG-A09`: aqui entra `target_sr`. Recusar taxas misturadas depende de ver
    todos os arquivos, então fica no cálculo (`F2.5`);
  - a marca do arquivo cortado na linha do resultado fica na `F2.5`.
- **Depende de:** `F1.4`, `F1.5`. Em paralelo com `F2.1`.

### F2.3 · Registro mínimo de índices e adaptador da API plugável (P)

- **O que:** `register_index(name, per_bin=..., requires=...)`, `IndexSpec`
  serializável e o adaptador que embrulha `pre_calculation_method` + lista de
  métodos (para quem já tem código). Os presets completos e validados entram em
  `F3.1`, como o README pede.
- **Resolve:** base de `ARQ-07`, `UX-07` parcial (funções de módulo). Com os
  nomes dos índices conhecidos antes do cálculo, uma execução em que todos os
  arquivos falham pode limpar as colunas de índice que já existiam na entrada
  (hoje elas voltam inalteradas; ver a revisão do CodeRabbit em #94).
- **Depende de:** `F1.5`.

### F2.4 · Store de features: Parquet + Zarr + manifest (G, em duas PRs)

- **F2.4a — store local (M):** layout de `ARQ-04` com partições
  `project=/site=/date=`; partes gravadas com nome único e **commit pelo
  manifest**, não por `rename` (`EXE-02`, `11` §8.4 item 3);
  `store.scalars(columns, filters, start, end)` via `pyarrow.dataset`;
  `store.spectral(index, site, start, end) -> SpectralSlice`;
  `store.aggregate(by, indices, agg)` via DuckDB (`EXE-05`); interface
  `engine="duckdb"` com espaço para `"dask"` (`11` §8.4 item 7); proveniência no
  manifest (`UX-17`); `sample_rate` e `freq_hz` por grupo (`LOG-A09`); schema
  versionado; lock por store (`08` §5).
- **F2.4b — object storage e manutenção (M):** URLs `fsspec` (`EXE-03`, `11`
  §8.4 item 2), testes contra `moto` (S3 local), codec de sharding do Zarr v3
  (`11` §8.4 item 5), `store.compact()` e `store.vacuum()`, `store.to_dask()` e
  `store.to_xarray()` (extra `xarray`).
- **Resolve também:** `PERF-A06`, `LOG-I06` (o formato persistido substitui o
  `store_df`), `UI-02` e `UI-08` do lado da lib (projeção, filtros, leitura só
  do schema).
- **Arquivos:** `maui/store/`, `pyproject.toml` (`zarr>=3.1`, `duckdb`),
  `tests/test_store*.py`.
- **Testes:** escrita concorrente de partes com o mesmo `task_id` (a última
  tentativa registrada vence; a parte órfã é removida pelo `vacuum`); consultas
  do DuckDB e `to_dask()` leem só as partes commitadas no manifest, nunca uma
  parte órfã; leitura com filtros e projeção; `aggregate` igual ao pandas num
  caso pequeno; zarr 3.1 (Python 3.11) e 3.4 (Python 3.12+); o mesmo conjunto de
  testes em disco local e em `moto`.
- **Depende de:** `F1.1`. Independente de `F2.1` e `F2.2` (os testes usam arrays
  sintéticos).

### F2.5 · Motor `maui.indices.compute` (G, em duas PRs, mais uma condicional)

- **F2.5a — coordenador, executor serial e retomada (M):** unidade de trabalho =
  lote de arquivos com alvo de 1 a 5 min de CPU, faixas de offset para arquivos
  longos (`EXE-02`); `task_id` determinístico (arquivos, faixas de offset e
  config); cada task grava a própria parte e devolve um recibo;
  `progress.parquet`; `resume=True`; `on_error="record"` com a coluna `error`;
  `out` obrigatório para jobs grandes e checagem de espaço livre (`PERF-G02`);
  `logging` e `tqdm` (`UX-06`); ganchos `progress` e `cancel` (`08` §4 item 3).
  Resolve `LOG-A01` a `LOG-A04`, `LOG-A06`, `LOG-A07`, `LOG-A11`, `PERF-A03`,
  `PERF-A04`, `PAR-07`, `PAR-08`, `UX-15`.
- **F2.5b — executor `dask.distributed` (M):**
  `executor="auto" | "serial" | "local" | Client | endereço`, só
  `submit`/`as_completed`/`cancel` (`EXE-01`);
  `LocalCluster(processes=True, threads_per_worker=1)` criado e fechado pelo
  job; calibração numa janela de teste para `n_workers="auto"` e `memory_limit`
  (`PERF-A02`, `PAR-04`); `OMP_NUM_THREADS=1` nos workers (`PERF-A07`); import
  tardio do `distributed`. Resolve `PAR-01` a `PAR-05`, `UX-07`, `LOG-A10`,
  `UI-04` do lado da lib.
- ~~**F2.5c — backend loky para o bundle desktop.**~~ Fora do plano: o `R.1`
  validou o `distributed` no bundle nos 3 sistemas.
- **Testes (as 7 garantias de `09`, cada uma com um teste dedicado):**
  1. arquivo corrompido não aborta o lote e fica em `error`;
  2. SIGKILL num worker: a task é reexecutada; o "arquivo veneno" termina como
     `KilledWorker` registrado, sem hang;
  3. nenhum processo sobra depois de exceção, cancelamento ou
     `KeyboardInterrupt`;
  4. interromper e retomar dá o mesmo store que uma execução direta (incluindo
     matar um worker no meio da gravação de uma parte, `EXE-07`);
  5. lambda e função de `__main__` com `spawn` e `forkserver`; a matriz de SO de
     `F1.2` cobre Windows e macOS;
  6. o pico de memória fica abaixo do `memory_limit` configurado;
  7. duas execuções concorrentes em stores diferentes não interferem, e no mesmo
     store a segunda é recusada pelo lock. O lock é da execução (`run_id`), não
     do processo: os shards de uma mesma execução (`F5.5`) compartilham o
     `run_id` e são aceitos, e cada um faz commit só das próprias tasks no
     manifest;
  8. um arquivo longo dividido em duas faixas de offset gera dois `task_id` e as
     duas partes ficam commitadas.
- **Arquivos:** `maui/indices/`, `tests/test_indices_*.py`.
- **Depende de:** `F2.1`, `F2.2`, `F2.3`, `F2.4a`; `F2.5b` também de `R.1`
  (concluído: `distributed` no bundle).

### F2.6 · Benchmark de escala (P)

- **Resolve:** `TEST-09` (`pytest-benchmark` sob demanda sobre 1.000 arquivos
  sintéticos de 60 s: varredura, índices e consultas); repete o `11` §7 com um
  store real ⚠️.
- **Onde:**
  - os 1.000 arquivos sintéticos (cerca de 2,6 GB) vão para uma pasta temporária
    no disco de sistema; o benchmark checa o espaço livre antes e apaga tudo no
    fim;
  - dados reais, só leitura: `/media/caio/KROSS1/Gympie NP/1192_GympieNP`. São
    847 WAVs, 905 GB, de jun/2015 a jun/2016, 22,05 kHz, 16 bits. São 792
    estéreo e 54 mono, com mediana de 3,4 h e no máximo 6,8 h, e um ilegível
    (`20150715T000003+1000_Gympie-NP_277036.wav`). O disco (HDD) está cheio,
    então nada é gravado nele, e a leitura fica limitada pelo I/O. Os nomes
    (`20150622T000000+1000_Gympie-NP_331565.wav`) também servem para testar um
    formato com fuso horário em `maui.formats`;
  - os stores e o `temp_dir` do benchmark ficam na pasta temporária, com limite
    de tamanho.
- **Depende de:** `F2.5b`.

---

## 9. Fase 3 — integração (presets, job runner, CLI e migração da UI)

### F3.1 · Presets validados e descoberta de índices (M)

- **Resolve:** `ARQ-07` (`presets.FALSE_COLOR`, `presets.SOUNDSCAPE`,
  `SpectrogramConfig`), `PERF-A05` (STFT única por janela), `UX-08`, `UI-06` e
  `UI-07` do lado da lib (`list_indices()`, `list_presets()`; arrays float32 até
  o store).
- **Testes:** cada índice dos presets bate com o maad sobre o mesmo sinal, com
  `rtol` documentado; o preset `FALSE_COLOR` gera os 3 índices por bin.
- **Depende de:** `F2.3`, `F2.5a`.

### F3.2 · Job runner `maui.jobs` (M)

- **Resolve:** `ARQ-12` e as garantias da §5 de `08`: sem estado global; nada
  gravado fora dos caminhos recebidos; `workdir` com lock; config como dados
  (índices e presets por nome; funções por caminho só com
  `allow_custom_code=True`); segredos por variável de ambiente, nunca no
  `job.json` nem no log; limites (`n_workers`, `memory_limit`, `executor`);
  entradas por caminho ou URL `fsspec`; `logging` com o id do job. Também
  `PAR-03` (SIGTERM cancela e encerra o cluster), `PAR-08`, `EXE-06` (executor
  injetável: a aplicação passa o endereço de um scheduler compartilhado), `08`
  §4 item 5 (`describe_function` para montar formulários).
- **API:** `jobs.submit(kind, config, workdir) -> Job` com `status()`,
  `progress()`, `cancel()`, `result()` e `wait()`; o processo filho roda
  `python -m maui.jobs run job.json` e escreve `progress.jsonl`. Esse entrypoint
  mínimo (`maui/jobs/__main__.py`) entra nesta PR, para o teste de ciclo
  completo não depender da CLI; o `maui run` da `F3.3` é só um atalho para ele.
- **Testes:** ciclo completo submit → progress → result; cancelar não deixa
  processos; config com caminho de função é recusada sem `allow_custom_code`; um
  `grep` no `workdir` não encontra a chave do Xeno-canto; dois jobs no mesmo
  `workdir` → o segundo é recusado.
- **Depende de:** `F3.1`, `F2.5b`.

### F3.3 · CLI `maui` (M)

- **Resolve:** `ARQ-08`, `UX-14`: `maui scan`, `maui indices`, `maui report`,
  `maui info`, `maui run` (atalho para o entrypoint de `F3.2`; os subcomandos
  `pyramid` e `fcs` entram em `F4.2`). `argparse` e config TOML.
- **Testes:** `subprocess` sobre o dataset sintético; `--resume` depois de um
  `kill`.
- **Depende de:** `F3.2`, `F2.1`, `F1.11`.

### F3.4 · Teste de contrato lib ↔ UI (P)

- **Resolve:** `UI-01` (segunda metade): um job da CI da lib instala o branch de
  migração da UI e roda os testes dela contra o `development` da lib.
- **Depende de:** `U3.1`.

### UI — migração para a API nova (repositório `maui-software-ui`, branch `migrate-0.3`, PRs para `main`)

- **U3.1 — base (P):** Python `>=3.11`, `maui-software` apontando para o
  `development` da lib (git) até a 0.3.0; CI com testes; workspace padrão em
  `platformdirs.user_data_dir("maui")` e seletor de diretório (`UI-09`,
  desktop); `UI-12` (textos num idioma só). Depende de `U0.1`.
- **U3.2 — carregar dados (M):** `catalog.scan` + `Catalog.to_parquet`; a página
  guarda só caminhos e IDs (`UI-02`); listas de colunas lidas do schema
  (`UI-08`). Depende de `F2.1`.
- **U3.3 — índices acústicos (M):** `jobs.submit` com presets por nome,
  progresso por `dcc.Interval`, botão de cancelar, botão desabilitado com job em
  andamento; fim do `AIdx` global e da classe `AcousticIndices` (`UI-03`,
  `UI-04`, `UI-05`, `UI-06`, `UI-07`). Depende de `F3.2`.
- **U3.4 — EDA e visualizações (M):** leitura pelo store com projeção e filtros
  (`UI-08`), cache LRU por `(path, mtime)`, erros tipados com mensagens para o
  usuário e `logging` no lugar de `print` (`UI-11`). Depende de `F2.4a`, `F1.5`.
- **U3.5 — espectrogramas (P):** usa as funções da lib; sai a cópia de
  `_display_false_color_spectrogram` e de `unit_conversion` (`UI-06`). A versão
  com a pirâmide é `U4.1`.
- **U3.6 — empacotamento (M):** spec do PyInstaller vindo de `R.1` (com
  `distributed` ou com o plano B), builds por SO na CI como artefatos,
  `freeze_support`.
- **U3.7 — perfil de servidor (P):** configuração para um scheduler Dask
  compartilhado passado como `executor=`, sem dashboard, só em localhost ou rede
  privada; documentação de segurança do scheduler (`EXE-06`, `EXE-07`).

---

## 10. Fase 4 — visualização em escala e release 0.3.0

### F4.1 · Pirâmide multi-resolução (M)

- **Resolve:** `ARQ-05` itens 1 e 2 (`build_pyramid` lendo o Zarr em blocos;
  níveis `1min`, `10min`, `1h`, `1d`; gaps como NaN), `LOG-V24` (percentis em
  streaming e limites fixos por índice, com inversão), `11` §8.4 item 6 (os
  níveis são gerados no `compact()`).
- **Testes:** memória constante para um ano sintético a 1 min; média de um nível
  igual à média direta; percentis em streaming dentro da tolerância.
- **Depende de:** `F2.4b`.

### F4.2 · `FalseColorImage` e saídas raster (M)

- **Resolve:** `ARQ-05` itens 3 a 5
  (`viz.false_color(store, site, start, end, indices, width_px)`, `to_png()` com
  Pillow, `plot()` com `go.Image(source=PNG)`, eixo x em datas, eixo y em kHz,
  modos contínuo, calendário e facetas por sítio), `PERF-V04`, `LOG-V23` a
  `LOG-V28`, `LOG-U04` (duty cycle e vários sítios), `LOG-V20` a `LOG-V22` em
  definitivo (o caminho antigo some), `UI-10` do lado da lib (PNG e tiles), CLI
  `maui pyramid` e `maui fcs`.
- **Testes:** a figura de um ano a 1 min tem menos de 5 MB serializada; NaN vira
  cinza; os 3 canais ficam alinhados com o tempo mesmo com linhas faltando.
- **Depende de:** `F4.1`, `F2.1`, `F3.3`.

### F4.3 · Contrato das funções de visualização (4 PRs)

- **F4.3a — infraestrutura + radar, histograma e violino (M):** parâmetros
  comuns `width`, `height`, `title`, `show=False`, `template`, `**layout`;
  aceitar `pd.DataFrame` ou `IndexStore`; `max_points` com amostragem ou
  agregação e aviso explícito; tema maui com paleta acessível. Resolve `ARQ-06`,
  `UX-02`, `UX-03`, `UX-13`, `PERF-V02` (parte).
- **F4.3b — diel, polar e coordenadas paralelas (M):** `UX-09` (nomes de
  parâmetros), `PERF-V02` (parte).
- **F4.3c — `spectrogram_plot` (P):** `offset`/`duration`, `fmin`/`fmax`,
  decimação para a largura da tela, `px.imshow(binary_string=True)`. Resolve
  `PERF-V03`, `LOG-V09`.
- **F4.3d — funções do `eda` (M):** barras pré-binadas, box com estatísticas
  pré-calculadas. Resolve `LOG-E11`, `PERF-V02` (eda), `UX-02` (`card_summary` e
  `heatmap_analysis` devolvem só a figura; os dados por uma função `compute_*`).
- **Depende de:** `F1.9`, `F1.10`, `F2.4a`.

### F4.4 · Visualizações novas (M)

- `viz.recording_coverage_plot` (`ARQ-01`) e série temporal com envelope mínimo
  e máximo (`ARQ-06`). A matriz de correlação e a comparação entre sítios ficam
  opcionais (podem ir para a Fase 5).
- **Depende de:** `F4.3a`, `F2.1`.

### F4.5 · Tipagem (P)

- **Resolve:** `UX-11` (`py.typed`, hints completos na API pública, `mypy`
  básico em todo o pacote).
- **Depende de:** `F4.3`.

### F4.6 · Remoção da API 0.2 e layout final (M)

- Remove `maui.io`, `maui.files_metadata`, `maui.acoustic_indices`, `maui.utils`
  e `maui.visualizations` (que vira `maui.viz`). Renomeia as amostras para
  `samples.load("leec")` e `samples.xeno_canto(query, key=None)`, que passa a
  devolver o schema do maui (`LOG-S05`, `UX-19`). Imports pesados ficam tardios
  (`PERF-G01`: medir `import maui` antes e depois). Também `UX-10` (o `maui.io`
  que sombreava o `io` da stdlib deixa de existir). Remove também
  `eda.export_file_names_summary_pdf_leec` e o alias `histogram_analysis`,
  descontinuados em `F1.11`.
- **Resolve em definitivo:** `LOG-U01`, `LOG-U02`, `LOG-U08` (o código sai),
  `UX-15`.
- **Testes:** smoke test de import de todos os subpacotes na venv limpa; tempo
  de `import maui` medido.
- **Depende de:** todas as tarefas anteriores da lib.

### F4.7 · Guia de migração, CHANGELOG e documentação da 0.3.0 (M)

- **Resolve:** `DOC-07` (guia com a tabela antiga → nova de `07` §3 e exemplos
  lado a lado), `DOC-01` (README com o fluxo completo), `DOC-02` (exemplos dos
  docstrings da API nova rodando como doctest na CI; o `sphinx-gallery` fica
  para `F5.4`), `DOC-03`, `DOC-06` parcial (modelo de dados, grandes volumes com
  a tabela de capacidade de `02`, receitas de executor).
- **Depende de:** `F4.6`.

### F4.8 · Release 0.3.0 (P)

- Skill `maui-release`, com os mesmos pontos de confirmação da 0.2.8. Antes: o
  branch de migração da UI (`U3.x`) passa no teste de contrato (`F3.4`).
- **Depende de:** `F4.7`, `F3.4` verde.

### UI — fim da Fase 4

- **U4.1 — false-color com a pirâmide (M):** PNG da pirâmide por
  `go.Image(source=...)` ou por uma rota Flask de tiles, zoom por `relayoutData`
  (`UI-10`). Depende de `F4.2`.
- **U4.2 — release da UI (P):** `maui-software = "^0.3"`, executáveis por SO.
  Depende de `F4.8`.

---

## 11. Fase 5 — GPU, documentação executável, HPC e opcionais

- **F5.1 · Shim de backend e `gpu_info()` (M):** `maui/_backend.py` (`GPU-01`),
  resolução de `device`/`backend="auto"` com calibração e queda para a CPU com
  aviso, status `validated`/`not_validated` por par backend/dispositivo, aviso
  no primeiro uso de um par não validado (`GPU-05`), CI com `numpy`,
  `array-api-strict` e torch de CPU, marcador `gpu` rodado nesta máquina
  (`GPU-07`). Depende de `F3.1`.
- **F5.2 · GPU-B híbrido (M):** STFT e equalização em lote no dispositivo,
  índices do maad na CPU; `gpu_batch="auto"` (`GPU-02`); workers de GPU com
  `resources={"GPU": 1}` (`GPU-03`); extras `[gpu-cuda12]` e `[gpu-cuda13]`
  (`GPU-06`); benchmark CPU × GPU (`GPU-04`, `TEST-09`); tabela de validação
  publicada. Depende de `F5.1`, `F2.6`.
- **F5.3 · GPU-A, índice por índice (opcional, M cada):** só se o profiling
  mostrar os índices do maad como gargalo; cada índice com teste de equivalência
  contra o maad. `GPU-C` (torchaudio, nnAudio) fica descartado, como a auditoria
  recomenda.
- **F5.4 · Documentação executável (M):** `sphinx-gallery` rodando sobre
  `make_synthetic_dataset` na CI (`ARQ-09`, `DOC-02`); guias de `DOC-06` (teoria
  do LDFC, GPU, receitas de cluster com a nota de segurança do scheduler);
  atualizar ou aposentar o repositório `maui-software-examples`.
- **F5.5 · Modo shard para HPC (M):** `maui indices ... --shard 7/200` e
  `maui store finalize` (`EXE-04`). Contrato com o lock de `F2.5`: os 200 shards
  recebem o mesmo `run_id` (criado por `maui indices --plan`, ou passado pelo
  job array), dividem as tasks de forma determinística e fazem commit de cada
  task no manifest de forma atômica e independente (uma entrada por task, sem
  reescrever o manifest inteiro); uma execução com outro `run_id` continua
  recusada, e o `finalize` só roda quando todas as tasks do plano têm commit.
  Teste: dois shards concorrentes no mesmo store, tasks distintas, as duas
  commitadas. Depende de `F3.3`.
- **F5.6 · `engine="dask"` nas consultas (opcional):** só quando o produto
  precisar de varreduras distribuídas (`11` §8.4 item 7, caso C de §8.1).
- **F5.7 · Zoom interativo do false-color (opcional):** `ARQ-05` item 6.
- **U5.1 · UI em modo servidor:** login, workspaces por usuário, quotas, fila de
  jobs e acesso a storage. É assunto da aplicação (decisão 7) e merece um plano
  próprio, feito depois da 0.3.0.

---

## 12. 1.0

Critérios para abrir a 1.0:

1. a API da 0.3.x (ou 0.4.x) passou por um ciclo de uso real, sem mudança
   incompatível pendente;
2. a UI foi migrada e lançada sobre ela (`U4.2`);
3. nenhum achado P0 ou P1 em aberto;
4. documentação completa e executável (`F5.4`), com a tabela de validação de
   GPU;
5. `CITATION.cff` e DOI do Zenodo por release;
6. a política de compatibilidade pós-1.0 escrita (SemVer: quebra só no major,
   com um ciclo de depreciação).

O artigo do JOSS, se for submetido nessa época, leva a seção "AI usage
disclosure" gerada a partir do `AI_USAGE.md` da tag citada. A versão mínima do
Python é revista em out/2027 (`DEP-06`).

---

## 13. Dependências e caminho crítico

```mermaid
graph LR
  P1[P.1 wip-dask] --> P2[P.2 PR processo IA]
  P2 --> P3[P.3 check obrigatório]
  P2 --> R1[R.1 spike PyInstaller]
  P1 --> F02[F0.2 eda] --> F01[F0.1 CI]
  P1 --> F03[F0.3 falha por arquivo] --> F04[F0.4 pool]
  P1 --> F05[F0.5 amostras] --> F06[F0.6 Xeno-canto]
  F01 --> F07[F0.7 empacotamento]
  F01 --> F08[F0.8 P0 silenciosos]
  F05 & F07 --> F010[F0.10 deps sem vulnerabilidade travada]
  F04 & F06 & F07 & F08 & F010 --> F09[F0.9 release 0.2.8] --> U01[U0.1 UI]
  F09 --> F11[F1.1 pyproject] --> F14[F1.4 testes] & F15[F1.5 schema/errors]
  F14 & F15 --> F16[F1.6 formats] --> F21[F2.1 catalog]
  F14 & F15 --> F22[F2.2 audio]
  F11 --> F24[F2.4 store]
  F21 & F22 & F24 --> F25a[F2.5a motor]
  F25a --> F25b[F2.5b distributed]
  R1 --> F25b
  F25b --> F31[F3.1 presets] --> F32[F3.2 jobs] --> F33[F3.3 CLI]
  F32 --> U3[U3.x migração da UI]
  F24 --> F41[F4.1 pirâmide] --> F42[F4.2 false-color]
  F33 --> F42
  F42 --> F46[F4.6 remoção da API 0.2] --> F47[F4.7 guia] --> F48[F4.8 release 0.3.0] --> U42[U4.2 release da UI]
```

**Caminho crítico até a 0.3.0:** `P.1` → `F0.*` → `F0.9` → `F1.1` →
`F1.4`/`F1.5` → `F1.6` → `F2.1` → `F2.5a` → `F2.5b` → `F3.1` → `F3.2` → `F3.3` →
`F4.2` → `F4.6` → `F4.7` → `F4.8`. `R.1` precisa terminar antes de `F2.5b`. As
correções de visualização (`F1.7` a `F1.10`), o store (`F2.4`) e a pirâmide
(`F4.1`) correm em paralelo ao caminho crítico.

---

## Apêndice A — rastreabilidade (achado → tarefa)

| Achados                                       | Tarefa                                                              |
| --------------------------------------------- | ------------------------------------------------------------------- |
| LOG-M01                                       | F0.8a (0.2.8), F1.6                                                 |
| LOG-M02 a M07, PERF-M01, UX-16                | F1.6                                                                |
| LOG-I01 a I05, PERF-I01, ARQ-01, ARQ-11       | F2.1                                                                |
| LOG-I06                                       | F2.1, F2.4, F4.6                                                    |
| LOG-A01, A02, A03, A04                        | F0.3 (0.2.8), F2.5a                                                 |
| LOG-A05                                       | obsoleto com P.1 (só no WIP); o desenho de F2.4/F2.5 impede a volta |
| LOG-A06, PAR-07                               | F0.4 (parcial), F2.5a                                               |
| LOG-A07                                       | F2.5a (a parte dask é obsoleta com P.1)                             |
| LOG-A08, A09                                  | F2.2 (A09 também em F2.4)                                           |
| LOG-A10                                       | F0.4, F2.5b                                                         |
| LOG-A11                                       | F2.5a, F4.6                                                         |
| LOG-A12                                       | F2.2                                                                |
| LOG-U01, U02, U08                             | F4.6 (o código sai; substitutos em F2.1, F2.2, F2.5)                |
| LOG-U03, U09, PERF-U03                        | F2.1                                                                |
| LOG-U04                                       | F2.1, F4.2                                                          |
| LOG-U05, U06, U07, PERF-A01, PERF-U01, ARQ-02 | F2.2                                                                |
| LOG-U10                                       | F1.1                                                                |
| LOG-V01 a V05, PERF-V01                       | F1.9a                                                               |
| LOG-V08                                       | F0.8b, F1.9b                                                        |
| LOG-V09, PERF-V03                             | F4.3c                                                               |
| LOG-V10, V11, V13, V14, PERF-V05              | F1.9c                                                               |
| LOG-V12                                       | F0.8b, F1.9c                                                        |
| LOG-V20, V21, V22                             | obsoletos com P.1 (só no WIP); F4.2 reescreve o false-color         |
| LOG-V23 a V28, PERF-V04                       | F4.2 (V24 em F4.1)                                                  |
| LOG-V30, V31                                  | F0.8b, F1.9d                                                        |
| LOG-V32 a V34, PERF-V06                       | F1.9d                                                               |
| LOG-V40                                       | F1.9e                                                               |
| LOG-V41, V42, DEP-10                          | F1.7                                                                |
| LOG-E01, E02, DEP-01                          | F0.2                                                                |
| LOG-E03 a E07, E09, E10, PERF-E01             | F1.10 (E06 também em F1.8)                                          |
| LOG-E08, DEP-05                               | F1.11                                                               |
| LOG-S01 a S03, DEP-02                         | F0.6                                                                |
| LOG-S04, DEP-08                               | F0.5 (o zip de teste sai do wheel em F0.7)                          |
| LOG-S05                                       | F4.6                                                                |
| PERF-A02, A07, PAR-01 a PAR-05, UX-07, EXE-01 | F0.4 (PAR-01/02, parcial), F2.5b                                    |
| PERF-A03, A04, PERF-G02, PAR-08, UX-06        | F2.5a (PAR-08 também em F3.2)                                       |
| PERF-A05, ARQ-07, UX-08                       | F3.1 (base em F2.3)                                                 |
| PERF-A06, UX-17, ARQ-04, EXE-05               | F2.4                                                                |
| PERF-V02                                      | F4.3                                                                |
| PERF-G01                                      | F4.6                                                                |
| UX-01                                         | F1.4 (teste), F1.9, F1.10                                           |
| UX-02, UX-03, UX-13, ARQ-06                   | F4.3 (UX-13 parcial em F1.9)                                        |
| UX-04, UX-05                                  | F1.5 (UX-04 também em F2.1)                                         |
| UX-09                                         | F2.1, F4.3b                                                         |
| UX-10                                         | F1.1, F1.11, F4.6                                                   |
| UX-11                                         | F4.5                                                                |
| UX-12                                         | F1.9, F1.10                                                         |
| UX-14, ARQ-08                                 | F3.3 (pyramid e fcs em F4.2)                                        |
| UX-15                                         | P.1, F2.5a                                                          |
| UX-18                                         | F2.1, F2.2                                                          |
| UX-19                                         | F0.6, F4.6                                                          |
| DOC-01                                        | F0.9, F4.7                                                          |
| DOC-02                                        | F4.7, F5.4                                                          |
| DOC-03                                        | DoD de cada PR, F4.7                                                |
| DOC-04, DOC-05, DOC-09, DOC-10                | F1.12 (DOC-05 também em F1.2; DOC-09 parcial em F0.1/F0.2)          |
| DOC-06                                        | F1.6, F4.7, F5.4                                                    |
| DOC-07                                        | F0.9, F4.7                                                          |
| DOC-08                                        | P.2 (AGENTS.md), F1.12 (CONTRIBUTING)                               |
| DOC-11                                        | não se aplica (artigo abandonado; `P.4` cancelada)                  |
| DEP-03, DEP-06, DEP-07, DEP-12                | F1.1 (DEP-07 parcial em F0.6; DEP-03 parcial em F0.10 e F1.8)       |
| DEP-13                                        | F0.10 (0.2.8), F1.1, F1.3                                           |
| DEP-04                                        | F1.8, F1.11, F4.2                                                   |
| DEP-09                                        | F1.12                                                               |
| DEP-11                                        | F1.8                                                                |
| CI-01, CI-02, CI-03, CI-06                    | F0.1 (CI-02 também em F1.2)                                         |
| CI-04                                         | F0.1 (erros), F1.3                                                  |
| CI-05, CI-09                                  | F1.2                                                                |
| CI-07                                         | F0.7, F1.2                                                          |
| CI-08                                         | F0.1, F1.2                                                          |
| REPO-01, REPO-02                              | F0.7                                                                |
| REPO-03                                       | F0.1                                                                |
| REPO-05                                       | F1.3                                                                |
| REPO-04                                       | P.2, F1.3                                                           |
| TEST-01                                       | obsoleto com P.1 (HEAD verde, 80/80)                                |
| TEST-02                                       | F0.1, F0.5                                                          |
| TEST-03, TEST-06                              | F0.1                                                                |
| TEST-04                                       | F0.3, F2.5                                                          |
| TEST-05                                       | F0.8b, F1.9                                                         |
| TEST-07                                       | F1.4                                                                |
| TEST-08                                       | F1.4 e cada PR                                                      |
| TEST-09                                       | F2.6, F5.2                                                          |
| TEST-10                                       | F0.1, F1.4                                                          |
| ARQ-03                                        | F2.5                                                                |
| ARQ-05                                        | F4.1, F4.2, F5.7                                                    |
| ARQ-09                                        | F1.4, F5.4                                                          |
| ARQ-10, GPU-01 a GPU-07, GPU-A, GPU-B         | F5.1 a F5.3                                                         |
| GPU-C                                         | descartado (recomendação de `10`)                                   |
| ARQ-12                                        | F3.2                                                                |
| UI-01                                         | F0.2, U0.1, F3.4                                                    |
| UI-02                                         | F2.1, F2.4, U3.2                                                    |
| UI-03, UI-04, UI-05, UI-06, UI-07             | F3.1, F3.2, U3.3 (UI-06 também em U3.5)                             |
| UI-08                                         | F2.4, U3.2, U3.4                                                    |
| UI-09                                         | U3.1 (desktop), U5.1 (servidor)                                     |
| UI-10                                         | F4.2, U4.1                                                          |
| UI-11                                         | F1.5, U3.4                                                          |
| UI-12                                         | U0.1, U3.1                                                          |
| PAR-06                                        | R.1, U0.1, U3.6                                                     |
| EXE-02                                        | F2.4a, F2.5a                                                        |
| EXE-03                                        | F2.1, F2.4b                                                         |
| EXE-04                                        | F5.5                                                                |
| EXE-06                                        | F3.2, U3.7                                                          |
| EXE-07                                        | R.1 (concluído), U3.6 (firewall, assinatura e reinício no macOS)    |
| `11` §8.4 itens 1 a 7                         | F2.4 (1, 2, 3, 5, 7), F2.1 (4), F4.1 (6), F5.6 (motor dask)         |
