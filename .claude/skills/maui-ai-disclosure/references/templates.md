# AI statement templates

Fill every `[...]` from `AI_USAGE.md` and from the author's answers. Remove the
sentences that do not apply. Adapt the section title and the placement to the
venue (`venues.md`).

## 1. JOSS: "AI usage disclosure" section (EN)

```markdown
# AI usage disclosure

Generative AI tools were used in the development of maui-software [VERSION].
[TOOL 1] ([MODEL/VERSION], [DEVELOPER]) was used for [code generation /
refactoring / test scaffolding / docstrings / code review / drafting the audit
of the code base] in [MODULES OR AREAS], between [MONTH YEAR] and [MONTH YEAR].
[TOOL 2] ... The text of this paper was [written without AI assistance /
copy-edited with TOOL (VERSION)]. All AI-assisted outputs were reviewed, edited
and validated by the human authors, who made the core design decisions, verified
the software through [the automated test suite / comparison against scikit-maad
reference results / manual review], and take full responsibility for the
software and the paper. A detailed, per-change record is kept in `AI_USAGE.md`
in the repository.
```

If no AI was used anywhere: "No generative AI tools were used in the development
of this software or in the writing of this paper."

## 2. Research paper using maui: Methods or Software paragraph

**EN.** "Acoustic indices were computed with maui-software [VERSION] [citation],
which uses scikit-maad [VERSION]. Parts of maui-software were developed with the
assistance of generative AI tools ([TOOLS AND VERSIONS]) for [NATURE], under the
review and validation of its maintainers. The full record is in the
`AI_USAGE.md` file of the release used. [If applicable: generative AI ([TOOL,
VERSION, DEVELOPER]) was also used in this study's analysis to [PURPOSE]; [HOW
THE OUTPUT WAS VALIDATED].]"

**PT.** "Os índices acústicos foram calculados com o maui-software [VERSÃO]
[citação], que usa o scikit-maad [VERSÃO]. Partes do maui-software foram
desenvolvidas com o auxílio de ferramentas de IA generativa ([FERRAMENTAS E
VERSÕES]) para [NATUREZA], sob revisão e validação dos mantenedores. O registro
completo está no arquivo `AI_USAGE.md` da versão utilizada. [Se aplicável: IA
generativa ([FERRAMENTA, VERSÃO, DESENVOLVEDOR]) também foi usada na análise
deste estudo para [FINALIDADE]; [COMO O RESULTADO FOI VALIDADO].]"

## 3. Manuscript-preparation declaration (Elsevier-style; works for most journals)

**EN.** Title: _Declaration of generative AI and AI-assisted technologies in the
manuscript preparation process_

"During the preparation of this work the author(s) used [TOOL (VERSION),
DEVELOPER] in [MONTH YEAR] in order to [PURPOSE, e.g. improve the language of
sections X and Y / translate the manuscript from Portuguese / draft the first
version of section Z]. After using this tool, the author(s) reviewed and edited
the content as needed and take full responsibility for the content of the
publication. AI tools are not authors of this work."

**PT.** Título: _Declaração de IA e tecnologias assistidas por IA no processo de
escrita_

"Durante a preparação deste trabalho, o(s) autor(es) utilizou(aram) [FERRAMENTA
(VERSÃO), DESENVOLVEDOR], em [MÊS E ANO], com a finalidade de [FINALIDADE]. Após
o uso, o(s) autor(es) revisou(aram) e editou(aram) o conteúdo conforme
necessário e assume(m) total responsabilidade pelo conteúdo da publicação.
Ferramentas de IA não são autoras deste trabalho."

## 4. Springer Nature additions

Append the usage dates, the extent and summarized prompts:

"[TOOL, VERSION] was used on [DATES] for [PURPOSE]. Representative prompts:
'[SUMMARY 1]'; '[SUMMARY 2]'. The AI contribution was limited to [EXTENT]."

## 5. IEEE: Acknowledgments sentence

"The authors used [TOOL, VERSION] to [PURPOSE] in [SECTIONS]. The authors
reviewed and verified all AI-generated content."

## 6. CNPq-funded work (reports, proposals, papers): PT

"Em conformidade com o Art. 9º, I, c da Portaria CNPq nº 2.664/2026, declara-se
o uso das seguintes ferramentas de IA generativa: [FERRAMENTA (VERSÃO)], na
etapa de [concepção / redação / análise de dados / desenvolvimento de software /
submissão], com a finalidade de [FINALIDADE]. Todo o conteúdo foi revisado pelos
autores, que assumem integral responsabilidade por ele, inclusive por eventuais
imprecisões."

## 7. Explicit "no AI" (when the venue requires a statement anyway)

**EN.** "No generative AI tools were used in the preparation of this
manuscript."

**PT.** "Não foram utilizadas ferramentas de IA generativa na preparação deste
manuscrito."

If maui itself was used in the research, keep the Methods paragraph from
template 2 even when the manuscript has no AI use.
