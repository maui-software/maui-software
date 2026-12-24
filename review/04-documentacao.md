# 04 — Documentação

Legenda em [README.md](README.md). O build do Sphinx foi testado numa cópia de
`docs/source`. Ele **conclui** no ambiente do poetry, com os avisos listados
abaixo. Os avisos de logo e favicon vieram só de o build ter rodado numa cópia e
foram ignorados.

## DOC-01 · P1 · ✅ README: o quick start não funciona e as informações estão desatualizadas

- `io.get_audio_info(audio_dir, store_duration=1, perc_sample=0.01)` omite
  `format_name`, que é obrigatório, e gera `TypeError`. É o primeiro código que
  um usuário novo executa. O mesmo erro está no `docs/source/index.rst`.
- A lista de dependências está desatualizada: inclui `pypalettes`, que não é
  usado, e Python `>=3.9`. Ela também está duplicada no `index.rst`.
  - **Proposta:** remover a lista do README e do `index.rst`, porque o
    `pyproject.toml` já é a fonte.
- O badge diz "Active", mas aponta para a imagem `wip.svg`.
- Não há um exemplo do fluxo completo: varredura, índices, visualização.

## DOC-02 · P1 · ✅ Exemplos dos docstrings usam APIs que não existem

| Onde                                                                                      | Problema                                                                                                                                                                                  |
| ----------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `indices_radar_plot`, `indices_histogram_plot`, `indices_violin_plot`, `spectrogram_plot` | `samples.get_leec_audio_sample()` não existe (o correto é `get_audio_sample(dataset="leec")`), e `calculate_acoustic_indices(df, indices_list, parallel=False)` usa uma assinatura antiga |
| `calculate_acoustic_indices`                                                              | usa `indices_methods` e `pre_calc`, que não estão definidos, e `maad` sem import. A seção se chama `Example`, que o numpydoc não reconhece (aviso no build)                               |
| `false_color_spectrogram_prepare_dataset` e `false_color_spectrogram_plot`                | passam `indices=` e `store_audio_segments=True`, que não existem                                                                                                                          |
| `get_audio_info`                                                                          | o primeiro exemplo não passa `format_name`                                                                                                                                                |
| `diel_plot`                                                                               | usa `df['time'].str.contains(r'?')`, que é um regex inválido (`re.error: nothing to repeat`), e lê um `xc_data.csv` que não é fornecido                                                   |
| `get_xc_data`                                                                             | a seção `Example` não é reconhecida, e a API v2 morreu (`DEP-02`)                                                                                                                         |
| `export_file_names_summary_pdf_leec`                                                      | o exemplo usa um `df` sem as colunas exigidas                                                                                                                                             |

- **Proposta:** transformar os exemplos em doctests executáveis, ou em scripts
  do `sphinx-gallery` que rodam na CI sobre a amostra pequena (`ARQ-09`).
  Exemplo que não roda não deve ser publicado.

## DOC-03 · P1 · 🔎 Parâmetros não documentados ou errados

- `get_audio_info`:
  - `format_name`, `date_time_func` e `format_file_path` não estão documentados;
  - `store_duration` aparece como `int`, com "default is 0";
  - falta o `:` em `perc_sample float`.
- `calculate_acoustic_indices`:
  - fala em "temporary CSV files", mas agora é Parquet;
  - o retorno diz só `pd.DataFrame`, e com `use_dask` é um `dd.DataFrame`;
  - as notas mencionam `_convert_string_to_list`, que não roda mais.
- `spectrogram_plot`: os modos documentados não batem com os aceitos
  (`LOG-V08`).
- `false_color_spectrogram_plot`: a lista de unidades omite `scale_60`, e o
  parâmetro `unit` é descrito como "truncate the timestamps", o que é só um
  efeito no hover.
- `extract_metadata`: o docstring diz que o padrão é `'files_formats.yaml'`, mas
  o padrão é `None`, ou seja o YAML embutido.
- `false_color_spectrogram_prepare_dataset`: os kwargs são descritos como
  opcionais, mas são obrigatórios (`LOG-U08`). `acoustic_indices_methods`
  aparece como "list of str", mas é uma lista de funções.
- `card_summary`: diz que a figura é "only returned if show_plot is True", mas
  ela é sempre devolvida.
- Docstrings de módulo desatualizados:
  - `io` fala em "CSV or Pickle";
  - `eda` lista uma "CategoryLimitError" e só uma função;
  - `acoustic_indices` lista `tempfile` como dependência.

## DOC-04 · P2 · ✅ Formatação numpydoc

- `io.py` indenta `Parameters` e `Returns` com 8 espaços, e `eda.py` com 12, o
  que renderiza mal.
- O build mostra:
  - "Inline strong start-string without end-string" (vem do `**kwargs`);
  - "Bullet list ends without a blank line" (em `parallel_coordinates_plot` e em
    outros);
  - "potentially wrong underline length".
- **Proposta:** `numpydoc lint` ou `numpydoc validate` na CI (o hook
  `numpydoc-validation`).

## DOC-05 · P1 · ✅ Estrutura do Sphinx

- **Os `.rst` gerados estão versionados e defasados:**
  - `docs/source/generated/maui.eda.histogram_analysis.rst` ainda existe
    ("failed to import function 'histogram_analysis'");
  - `stacked_bar_analysis` só aparece quando o autosummary regenera o diretório.
  - **Proposta:** ignorar `docs/source/generated/` no git e deixar o autosummary
    sempre gerar.
  - O `cleanup_rst.py` da CI compara nomes de `.rst` (`maui.eda.card_summary`)
    com nomes de módulo (`eda.eda`). Eles nunca coincidem, então o script apaga
    tudo sempre. Com o diretório fora do git, o script fica desnecessário.
- **`files_metadata.rst` não está em nenhum toctree.** O módulo fica fora da
  navegação, embora seja central para quem tem um formato próprio. O mesmo vale
  para `modules.rst` e `maui.rst`, que sobraram.
- **Configuração em `conf.py`:**
  - faz `print(sys.path)`;
  - `html_static_path = ['_static']` aponta para um diretório que não existe;
  - `autodoc_mock_imports = ['matplotlib']` é inútil, porque o matplotlib está
    instalado;
  - o copyright diz 2024;
  - a versão está duplicada em `conf.py` e no `pyproject.toml`. **Proposta:**
    `importlib.metadata.version("maui-software")`.
- ⚠️ **A CI de docs instala `docs/requirements.txt`**, onde faltam `dask` e
  `pyarrow`, e o `maui.visualizations` importa dask no topo.
  - **A confirmar:** o build da CI deve gerar páginas de API vazias para
    `visualizations` e `acoustic_indices`, porque o import falha e o autosummary
    só emite um aviso.
  - **Proposta:** a CI de docs instala o próprio pacote (`pip install .[docs]`),
    com um grupo de docs no `pyproject`, e trata avisos como erro
    (`-W --keep-going`).

## DOC-06 · P2 · 🔎 Falta documentação conceitual

Não há guias explicando:

- o modelo de dados (uma linha por arquivo ou por janela, e as colunas
  canônicas);
- **como escrever um formato de nome de arquivo próprio** (YAML, tags e
  `date_time_func`), que é a primeira barreira de todo usuário com dados
  próprios;
- o pipeline de índices: o que é `pre_calculation_method`, quais índices são por
  bin e quais são escalares, e o significado de cada escala;
- o false-color: a teoria (LDFC), a escolha dos índices para R, G e B, a
  normalização e a interpretação;
- **como processar grandes volumes**: requisitos de hardware, estimativas de
  tempo e disco, retomada, onde colocar o store;
- uma referência de erros e avisos.

Além disso, a "Example gallery" é só um link para outro repositório
(`maui-software-examples`), que provavelmente está tão defasado quanto os
docstrings (⚠️ não verificado).

## DOC-07 · P2 · 🔎 Sem CHANGELOG nem política de depreciação

- Há 30 versões (0.1.0 a 0.2.7) sem notas de release.
- Renomeações que quebram código (`histogram_analysis` para
  `stacked_bar_analysis`) não foram comunicadas.
- **Proposta:** um `CHANGELOG.md` no formato Keep a Changelog, com uma seção
  "Breaking" em cada release.
- **Decidido:** a 0.3.0 é uma quebra limpa, sem período de deprecação. Em troca,
  ela traz um **guia de migração** com a tabela antiga → nova (`07` §3) e
  exemplos lado a lado. Enquanto o pacote estiver em 0.x, mudanças incompatíveis
  sobem o minor.

## DOC-08 · P2 · ✅ CONTRIBUTING e AGENTS.md com informações falsas

- **Git LFS:** o `CONTRIBUTING.md` e o `AGENTS.md` dizem que o zip de amostra
  usa Git LFS. Mas o `.gitattributes` está vazio (1 byte) e o `git lfs` nem está
  instalado. O zip de 20 MB está no git normal.
- `poetry install --all-extras`: não existem extras.
- `poetry add --group test`: não existe um grupo `test`.
- Faltam instruções de como rodar os testes, o lint e o build da documentação
  localmente.
- **Proposta:** atualizar as duas fontes juntas (o `AGENTS.md` é lido pelos
  agentes, e uma informação falsa ali gera trabalho errado).

## DOC-09 · P3 · 🔎 Erros de digitação visíveis ao usuário

- "sudios" (`visualizations/__init__.py`), "Comparisson", "Usefull", "more
  then", "descrite", "Joinning threads", "preferencially", "cand installed",
  "maui-softwre", "Sotware", "lettterhead" e "Unity Tests" (nome do workflow;
  deveria ser "Unit").

## DOC-10 · P2 · 🔎 Sem informação de citação

- É software acadêmico com financiamento da FAPESP, mas não há `CITATION.cff`
  nem DOI.
- **Proposta:** um `CITATION.cff` e a integração Zenodo-GitHub, que gera um DOI
  por release. O dataset de amostra fica num GitHub Release (decidido,
  `DEP-08`); o DOI do Zenodo é para citar o software.

## DOC-11 · P1 · ✅ O artigo do JOSS não tem a seção obrigatória "AI usage disclosure"

- **Não se aplica (2026-12-23):** o mantenedor disse que o artigo não é mais
  relevante. O uso do ChatGPT (GPT-4.1, ajuda com a gramática, em 2025) fica
  registrado no `AI_USAGE.md`.
- **Correção (2026-12-23):** o último commit do artigo é de 2025-09-09 ("Refine
  language and improve clarity in paper.md"), não de 2025-09-02.
- **Onde:** `paper/paper.md`, no branch `origin/paper` (último commit em
  2025-09-09). As seções são Summary, Statement of need, Modules architecture
  and useflow, Related Work, Acknowledgements e References.
- **Problema:** o JOSS hoje exige uma seção "AI usage disclosure" mesmo quando
  não houve uso de IA. Uma seção ausente, vaga ou evasiva é inaceitável para os
  revisores
  ([JOSS policies](https://joss.readthedocs.io/en/latest/policies.html)). A
  lista atual de seções obrigatórias também inclui State of the field, Software
  design e Research impact statement (⚠️ conferir o formato vigente na
  submissão).
- **Uso de IA já registrado no repositório:**
  - docstrings e testes gerados pelo CodeRabbit (commit `6ccdf2c`, 2025-07-16);
  - a auditoria de 2026-12-23.
  - Ver `AI_USAGE.md`.
- **Correção:** gerar a seção com a skill `maui-ai-disclosure` (tarefa B,
  template 1), a partir do `AI_USAGE.md`, depois de o mantenedor fechar os itens
  em aberto dele.
