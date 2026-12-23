# Venue requirements for AI disclosure (snapshot 2026-12-23)

Policies change often. **Always open the venue's current author guidelines before drafting.** Each row says whether it was taken from the official page ("official") or from secondary sources only ("secondary, confirm").

## Common ground (every source agrees)

- **AI cannot be an author.** It cannot take responsibility for the work, hold conflicts of interest or sign licences (COPE 2023; ICMJE 2023).
- **Authors must disclose which tool was used and how.** They stay fully responsible for AI-assisted content, including errors, fabricated references and plagiarism.
- Undisclosed use can be treated as misconduct (ICMJE; JOSS; CNPq).
- **AI used in the research itself** (methods, data analysis, code written for the research) is described in **Methods**, in a reproducible way: tool, version and developer.
- **AI used to prepare the manuscript** goes in a dedicated declaration, or in the Acknowledgements, depending on the venue.
- Pure spell and grammar checking is usually exempt. It is **not** exempt at Springer Nature.

## By venue

| Venue | Where | What to include | Exempt | Source |
|---|---|---|---|---|
| **JOSS** (the likely venue for maui itself) | A required **"AI usage disclosure"** section in `paper.md`, even when no AI was used | Tools and models **with versions**; where they were used (code, paper, docs); the nature of the help (code generation, refactoring, test scaffolding, copy-editing, drafting); **an assertion that humans reviewed, edited and validated all AI output and made the core design decisions** | none. If no AI was used, say so explicitly | official: [JOSS policies](https://joss.readthedocs.io/en/latest/policies.html), [paper format](https://joss.readthedocs.io/en/latest/paper.html), [submitting](https://joss.readthedocs.io/en/latest/submitting.html). Reviewers rate "missing or vague/evasive" disclosures as unacceptable. AI may not be used to converse with editors or reviewers, except for translation. |
| **Elsevier** | Section before the References titled **"Declaration of generative AI and AI-assisted technologies in the manuscript preparation process"**; research and code use goes in **Methods** (tool, version, developer); AI-made explanatory figures are disclosed in the caption too | Tool or service, the reason, a confirmation of human review and editing, full responsibility | spelling and grammar checkers, basic reference-manager functions, accessibility tools | official: [Elsevier generative AI policies](https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals). AI-assisted code written for the research is described in Methods. Primary research images may not be AI-generated. |
| **Springer Nature / Nature Portfolio** | Research use in **Methods**; manuscript preparation in an **AI Use Declaration** (one version of the page says Introduction or Acknowledgements; check the journal) | Tool **versions, usage dates, prompts and extent** of the AI contribution | "AI assisted copy editing" should still be declared (the page is inconsistent; declare to be safe) | official: [Springer Nature AI guidance](https://group.springernature.com/gp/group/ai/ai-guidance-for-our-researchers-and-communities). Generative AI images are generally not allowed. |
| **IEEE** | **Acknowledgments** | The AI system, the sections affected and the level of use; covers text, figures, images and code | grammar and editing (disclosure still recommended) | secondary, confirm in the IEEE Author Center |
| **ACM** | A dedicated section on AI use | Which parts were AI-assisted, and the level of involvement | — | secondary, confirm in the ACM Policy on Authorship |
| **Wiley** | Per the journal | Disclose generative AI that substantially edits, develops or translates any part of the manuscript | basic spelling and grammar | secondary, confirm |
| **COPE** (cited by most journals) | Methods (or similar) | How the tool was used and which tool | — | official: [COPE, Authorship and AI tools](https://publicationethics.org/guidance/cope-position/authorship-and-ai-tools) |
| **ICMJE** (health journals) | Methods or the relevant section, **and the cover letter** | Tool and how it was used; review AI output carefully | — | official: [ICMJE, AI use by authors](https://www.icmje.org/recommendations/browse/artificial-intelligence/ai-use-by-authors.html) |
| **SciELO journals** | Varies by journal: Methods, Acknowledgements, or a closing section titled "Declaração de IA e tecnologias assistidas por IA no processo de escrita" | Tool **name, version and purpose**; all use of AI or of AI-generated content | per journal | secondary: [SciELO editorial (Acta Paul Enferm)](https://www.scielo.br/j/ape/a/6vTxbwTCLVswNx3LBPTStKG/?lang=pt), [SciELO blog 2025](https://blog.scielo.org/blog/2025/10/10/o-paradoxo-da-transparencia-no-uso-de-ia-generativa-na-pesquisa-academica/); the SciELO network guide is from 2023 |
| **CNPq** (CNPq-funded work, including reports and proposals) | In the texts and presentations themselves | **Any** generative AI use, **at any stage** (conception, writing, data analysis, submission): which tool and for what purpose. Presenting AI content as human-written is prohibited, and the authors are fully responsible. AI may not be used to write peer reviews of others' work. | none | Portaria CNPq nº 2.664, de 6/3/2026, Art. 9º, I, c–f ([DOU, via UFBA](https://ppgcs.ufba.br/sites/ppgcs.ufba.br/files/portaria_cnpq_no_2.664_de_6_de_marco_de_2026_-_portaria_cnpq_no_2.664_de_6_de_marco_de_2026_-_dou_-_imprensa_nacional.pdf)); summary in [Revista Pesquisa FAPESP](https://revistapesquisa.fapesp.br/arcabouco-consolidado/) |
| **FAPESP** | No AI-specific FAPESP rule was found on 2026-12-23. Follow the journal, the host institution and the FAPESP Código de Boas Práticas Científicas. Use the CNPq rules as the conservative baseline. | — | — | to confirm at the FAPESP site |
| **USP theses and dissertations** | A declaration form, varying by program; FAU-USP published a template citing the CNPq Portaria | Each tool, its version and its use, or an explicit "no AI used" | — | [FAU-USP template](https://www.fau.usp.br/wp-content/uploads/2026/10/DECLARACAO-PARA-USO-DE-IA-CPG.pdf); check the program's own form |

## Things that trip authors up

- **Software built with AI is a research tool.** If the paper's results depend on maui, the AI history of maui (from `AI_USAGE.md`) belongs in Methods or Software, separate from the manuscript-writing declaration. Elsevier says so explicitly for code. JOSS counts software creation as AI use.
- **Translation by AI must be disclosed** (Elsevier, Wiley), and a person fluent in both languages must check it.
- **Figures:** most publishers forbid AI-generated primary research images. Plots made by maui from data are fine: they are reproducible and derived from the data.
- **AI review bots** (CodeRabbit on this repo) are AI use in software development. Include them under (a).
- **Peer review:** do not upload someone else's manuscript or proposal to an AI tool (COPE, ICMJE, CNPq).
