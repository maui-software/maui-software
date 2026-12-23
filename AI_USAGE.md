# AI usage declaration

This file is the **living record of generative AI use in maui-software**. It is the source for the AI disclosure statements required by journals, funders and theses that use or describe this software. Examples are the JOSS "AI usage disclosure" section, the Elsevier and Springer Nature AI declarations, and the CNPq Portaria nº 2.664/2026, Art. 9.

**Rules**

- **Every merge into `development` or `main` updates this file in the same pull request.**
  - This includes merges where no AI was used: say so explicitly.
  - The new entry's first line names the pull request as `#<number>`.
  - The CI check `.github/workflows/ai_usage.yml` fails the PR otherwise.
- **Agents** follow `.claude/skills/maui-ai-disclosure/SKILL.md`. It is plain Markdown that any agent can read.
- **Humans** add their entry by hand, in the same format.
- **AI tools are never authors.** The human contributors who reviewed and merged the work are responsible for all content, including AI-assisted content.
- **Never guess.** If something is unknown, write `not recorded` (when it can no longer be found out) or `to be confirmed` (when someone can still answer). List the latter under *Open items*.
- **No personal data.** No e-mails and no prompts that contain private data. Full conversation transcripts stay on the contributor's machine and are **not** committed.

## Current summary

Update this section whenever an entry changes the picture.

| Area | AI use so far | Tools | Human oversight |
|---|---|---|---|
| Library code (`maui/`) | **Written by hand** up to 2026-12-23 (maintainer's statement). That includes the uncommitted Parquet and dask changes in the working tree on that date. Exception: AI-generated docstrings and code edits in `visualizations` (commit `6ccdf2c`, 2025-07-16). | CodeRabbit | Merged by the maintainer |
| Tests (`tests/`) | Written by hand, except the edits in commit `6ccdf2c` | CodeRabbit | Merged by the maintainer |
| Code review on PRs | An AI review bot commented on 64 pull requests, created between 2023-09-16 and 2025-08-22 | CodeRabbit | The maintainer decided what to apply |
| Documentation (`docs/`, README) | Written by hand (maintainer's statement) | — | — |
| Agent configuration (`AGENTS.md`, `CLAUDE.md`, `.claude/`) | **Written by an AI agent** on 2026-12-23 | Claude Opus 5.5 in Claude Code | Requested and directed by the maintainer |
| Audit and refactor proposals (`review/`) | AI-drafted on 2026-12-23 | Claude Opus 5.5 in Claude Code | The maintainer set the scope and made every design decision; the report is to be reviewed before use |
| CI check for this record (`.github/workflows/ai_usage.yml`, `.github/scripts/check_ai_usage.sh`) | AI-written on 2026-12-23 | Claude Opus 5.5 in Claude Code | Requested by the maintainer |
| JOSS paper (`paper/paper.md`, branch `paper`) | **ChatGPT was used**, model GPT-4.1 (maintainer's statement, 2026-12-23); purpose to be confirmed, see open item 1 | ChatGPT (GPT-4.1) | The maintainer wrote and edited the paper |
| Research analyses or results produced with maui | Not covered here. Declare them in each paper's Methods. | — | — |

## Tools inventory

| Tool | Model / version | Developer | Interface | Period |
|---|---|---|---|---|
| CodeRabbit | not recorded (hosted service) | CodeRabbit Inc. | GitHub app on pull requests | comments on PRs created 2023-09-16 → 2025-08-22; the exact enablement period is not recorded |
| ChatGPT | GPT-4.1 (maintainer's statement, 2026-12-23) | OpenAI | ChatGPT (web) | not recorded; the paper commits are dated 2025-09-01 → 2025-09-02 |
| Claude Code | Claude Opus 5.5 (`claude-opus-5-5`) | Anthropic | Claude Code VS Code extension, with web search and fetch tools | 2026-12-23 → |

## Log

Newest first. One entry per merged pull request, or per unmerged body of work that is about to be merged. Use the format of the first entry. Its first line names the PR as `#<number>`.

### 2026-12-23 · PyInstaller + dask.distributed spike report (R.1)

- **Pull request / branch:** #90 (same PR as the entries below), `chore/ai-usage-process-and-audit`.
- **Files:**
  - `review/13-prototipo-pyinstaller.md` (new);
  - status notes in `review/09-paralelismo.md` (`PAR-06`), `review/11-execucao-distribuida.md` (`EXE-07`), `review/12-plano.md` (`R.1`) and `review/README.md`.
  - The prototype code itself lives in the `maui-software-ui` repository, branch `spike/pyinstaller-distributed`, and is not merged anywhere.
- **Tools:** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic) in Claude Code (VS Code extension).
- **Nature of assistance:** writing the prototype app, the check script and the CI workflow; building the PyInstaller bundles and running the checks on Linux locally and on Linux, Windows and macOS in GitHub Actions; writing the report.
- **Extent:** majority. AI-written; the maintainer approved the task as part of the plan.
- **Human oversight:** the maintainer approved the development plan, which defines the task and its success criteria.
- **Verification:** the checks were run on the unfrozen script, the `--onedir` bundle, the `--onefile` bundle and a build without `freeze_support`, locally and in the `maui-software-ui` Actions runs 51341842768 and 51345349484; the numbers in the report are copied from those runs' JSON reports.

### 2026-12-23 · Project audit, refactor proposals, AI usage process and CI check

- **Pull request / branch:** #90, `chore/ai-usage-process-and-audit`.
- **Files:**
  - `review/` (audit report and development plan `review/12-plano.md`, in Portuguese);
  - `AI_USAGE.md`;
  - `AGENTS.md` (the "AI usage declaration" section, the top notice and the skill list);
  - `.claude/skills/maui-ai-disclosure/`;
  - `.claude/skills/maui-release/SKILL.md` (step 1b);
  - `.github/workflows/ai_usage.yml` and `.github/scripts/check_ai_usage.sh`.
- **Tools:** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic) in Claude Code (VS Code extension).
- **Nature of assistance:**
  - reading and reviewing the whole code base, the tests, CI, docs and the `maui-software-ui` repository;
  - running the test suite, lint, the docs build, and probe and benchmark scripts. The scripts stayed in a scratch directory and were not committed;
  - drafting the audit report and the architecture proposals;
  - drafting the development plan (`review/12-plano.md`) from the audit and the maintainer's decisions, and adding premise corrections to `review/` after re-running the test suite on the committed `HEAD` without the uncommitted changes;
  - analysing the repository's 181 open Dependabot alerts against the lock file, the runtime dependency tree and the Python versions each fix requires (finding `DEP-13`, task `F0.10`);
  - researching publisher and funder AI disclosure policies;
  - writing this file, the `maui-ai-disclosure` skill and the CI check.
- **Extent:** substantial for the files listed above, which were AI-written. **No library source (`maui/`) or test was changed.**
- **Human oversight:**
  - the maintainer defined the scope and requirements;
  - they also made every design decision, recorded in `review/README.md` ("Decisões do usuário");
  - they answered the open questions of this record;
  - the report must be reviewed by the maintainer before a development plan is built from it;
  - the development plan is a proposal until the maintainer approves it.
- **Verification:**
  - findings marked ✅ in the report were reproduced by running code; 🔎 come from reading; ⚠️ are unverified;
  - the CI script was tested locally against 5 simulated PR cases (no change, entry without a number, a wrong number, the correct number, the file removed);
  - policy summaries cite their sources, dated 2026-12-23.

### 2026-12-23 · Agent configuration for the repository

- **Pull request / branch:** #90 (same PR as the entry above), `chore/ai-usage-process-and-audit`.
- **Files:**
  - `AGENTS.md`, `CLAUDE.md`;
  - `.claude/settings.json`, `.claude/hooks/python-lint.sh`;
  - `.claude/skills/maui-public-api/SKILL.md`, `.claude/skills/maui-release/SKILL.md`.
- **Tools:** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic) in Claude Code. The session ran 10:27–10:40 UTC; the model is confirmed from the local session log.
- **Nature of assistance:** writing the agent instructions, the lint hook and the two project skills.
- **Extent:** majority. AI-written, reviewed by the maintainer.
- **Human oversight:** requested and directed by the maintainer.

### 2025-09 · JOSS paper draft (branch `paper`)

- **Files:** `paper/paper.md` and `paper/paper.bib`, on branch `paper`; not merged into `development` or `main`.
- **Tools:** ChatGPT (OpenAI), model GPT-4.1 (maintainer's statement, 2026-12-23).
- **Nature of assistance:** to be confirmed (open item 1).
- **Extent:** to be confirmed (open item 1).
- **Human oversight:** the maintainer wrote, edited and approved the paper.
- **Note:** the paper still needs the "AI usage disclosure" section that JOSS requires (`review/04-documentacao.md`, `DOC-11`). The statement names the model as "ChatGPT (OpenAI), model GPT-4.1", as stated by the maintainer.

### 2025-07-16 · CodeRabbit docstrings for `parallel-coordinates-plot` (commit `6ccdf2c`)

- **Files:** `maui/visualizations/visualizations.py` and `tests/test_visualizations.py` (+74/−160 in total).
- **Tools:** CodeRabbit (AI code review bot). Its commit is authored by `coderabbitai[bot]`.
- **Nature of assistance:** generated docstrings, with accompanying edits to code and tests.
- **Extent:** one commit.
- **Human oversight:** merged by the maintainer.

### Up to 2026-12-23 · History before this record

- 384 commits by the maintainer, 8 by the account `CaioFerreiraB` and 1 by `coderabbitai[bot]` (above). No commit carries an AI `Co-Authored-By` trailer.
- **Maintainer's statement (2026-12-23):** apart from the uses listed in this file, everything was written by hand. That covers the library, tests, docs and the uncommitted changes in the working tree. The maintainer chose not to look for other earlier tools.
- CodeRabbit reviewed pull requests over this period (see the Tools inventory). Its comments were suggestions; only the commit above was authored by the bot.

## Open items (to be confirmed by the maintainer)

1. **The ChatGPT use in the JOSS paper:**
   - what it was used for (drafting, editing, translation, summarising) and in which sections;
   - roughly when.
   - JOSS needs both for the "AI usage disclosure" section.
   - The model is known (GPT-4.1, maintainer's statement on 2026-12-23); only the purpose and the period are open.
