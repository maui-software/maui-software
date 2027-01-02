# AI usage declaration

This file is the **living record of generative AI use in maui-software**. It is
the source for the AI disclosure statements required by journals, funders and
theses that use or describe this software. Examples are the JOSS "AI usage
disclosure" section, the Elsevier and Springer Nature AI declarations, and the
CNPq Portaria nº 2.664/2026, Art. 9.

## Rules

- **Every merge into `development` or `main` updates this file in the same pull
  request.**
  - This includes merges where no AI was used: say so explicitly.
  - The one exception is Dependabot's version-bump PRs: the bot cannot edit this
    file and uses no generative AI, so the CI check skips them. A human who adds
    commits to such a PR adds an entry as usual.
  - The new entry's first line names the pull request as `#<number>`.
  - The CI check `.github/workflows/ai_usage.yml` fails the PR otherwise.
- **Agents** follow `.claude/skills/maui-ai-disclosure/SKILL.md`. It is plain
  Markdown that any agent can read.
- **Humans** add their entry by hand, in the same format.
- **AI tools are never authors.** The human contributors who reviewed and merged
  the work are responsible for all content, including AI-assisted content.
- **Never guess.** If something is unknown, write `not recorded` (when it can no
  longer be found out) or `to be confirmed` (when someone can still answer).
  List the latter under _Open items_.
- **No personal data.** No e-mails and no prompts that contain private data.
  Full conversation transcripts stay on the contributor's machine and are
  **not** committed.

## Current summary

Update this section whenever an entry changes the picture.

| Area                                                                                             | AI use so far                                                                                                                                                                                                                                                                                                                                              | Tools                                                               | Human oversight                                                                                                                                                                                                                                                                                       |
| ------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Library code (`maui/`)                                                                           | **Written by hand** up to 2026-12-23 (maintainer's statement). That includes the uncommitted Parquet and dask changes in the working tree on that date. Exceptions: AI-generated docstrings and code edits in `visualizations` (commit `6ccdf2c`, 2025-07-16); from 2026-12-23 on, AI-written fixes under the development plan, starting with `eda` (#91). | CodeRabbit, Claude Opus 5.5 and (from #108) Opus 5.6 in Claude Code | Merged by the maintainer up to #101; #102 to #104 and the 0.2.8 release merged by the agent, which the maintainer authorized for Phase 0; in Phase 1, merged by the agent: the maintainer approved each merge up to #120, and on 2027-01-01 authorized the rest of the phase when all the checks pass |
| Tests (`tests/`)                                                                                 | Written by hand, except the edits in commit `6ccdf2c` and the AI-written tests added with each plan task from #91 on                                                                                                                                                                                                                                       | CodeRabbit, Claude Opus 5.5 and (from #108) Opus 5.6 in Claude Code | Merged by the maintainer up to #101; then by the agent, as for the library code                                                                                                                                                                                                                       |
| Code review on PRs                                                                               | An AI review bot commented on 64 pull requests, created between 2023-09-16 and 2025-08-22, and has reviewed most pull requests from #90 (2026-12-23) on                                                                                                                                                                                                    | CodeRabbit                                                          | The maintainer decided what to apply                                                                                                                                                                                                                                                                  |
| Documentation (`docs/`, README, CHANGELOG)                                                       | Written by hand up to 2026-12-23 (maintainer's statement). From 2026-12-23 on, AI-written README sections (sample data, Xeno-canto key, Python versions, quick start; #97, #98, #103, #104), the docs index quick start (#104) and `CHANGELOG.md` (#104)                                                                                                   | Claude Opus 5.5 and (from #108) Opus 5.6 in Claude Code             | Directed by the maintainer                                                                                                                                                                                                                                                                            |
| Agent configuration (`AGENTS.md`, `CLAUDE.md`, `.claude/`)                                       | **Written by an AI agent** from 2026-12-23 on; the design and pull request skills from 2027-01-01 (#121, #122)                                                                                                                                                                                                                                             | Claude Opus 5.5 and (from #108) Opus 5.6 in Claude Code             | Requested and directed by the maintainer                                                                                                                                                                                                                                                              |
| Audit and refactor proposals (`review/`)                                                         | AI-drafted on 2026-12-23                                                                                                                                                                                                                                                                                                                                   | Claude Opus 5.5 and (from #108) Opus 5.6 in Claude Code             | The maintainer set the scope and made every design decision; the report is to be reviewed before use                                                                                                                                                                                                  |
| CI check for this record (`.github/workflows/ai_usage.yml`, `.github/scripts/check_ai_usage.sh`) | AI-written on 2026-12-23                                                                                                                                                                                                                                                                                                                                   | Claude Opus 5.5 in Claude Code                                      | Requested by the maintainer                                                                                                                                                                                                                                                                           |
| JOSS paper (`paper/paper.md`, branch `paper`)                                                    | **ChatGPT was used**, model GPT-4.1, for grammar and language editing (maintainer's statement, 2026-12-23). The paper is no longer being pursued                                                                                                                                                                                                           | ChatGPT (GPT-4.1)                                                   | The maintainer wrote and edited the paper                                                                                                                                                                                                                                                             |
| Research analyses or results produced with maui                                                  | Not covered here. Declare them in each paper's Methods.                                                                                                                                                                                                                                                                                                    | —                                                                   | —                                                                                                                                                                                                                                                                                                     |

## Tools inventory

| Tool        | Model / version                              | Developer       | Interface                                                      | Period                                                                                                                                 |
| ----------- | -------------------------------------------- | --------------- | -------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| CodeRabbit  | not recorded (hosted service)                | CodeRabbit Inc. | GitHub app on pull requests                                    | comments on PRs created 2023-09-16 → 2025-08-22, and on most PRs from #90 (2026-12-23) on; the exact enablement period is not recorded |
| ChatGPT     | GPT-4.1 (maintainer's statement, 2026-12-23) | OpenAI          | ChatGPT (web)                                                  | 2025 (maintainer's recollection); the paper commits are dated 2025-09-01 → 2025-09-09                                                  |
| Claude Code | Claude Opus 5.5 (`claude-opus-5-5`)          | Anthropic       | Claude Code VS Code extension, with web search and fetch tools | 2026-12-23 → 2026-12-29                                                                                                                |
| Claude Code | Claude Opus 5.6 (`claude-opus-5-6`)          | Anthropic       | Claude Code VS Code extension                                  | 2026-12-29 →                                                                                                                           |

## Log

Newest first. One entry per merged pull request, or per unmerged body of work
that is about to be merged. Use the format of the first entry. Its first line
names the PR as `#<number>`.

### 2027-01-02 · Add maui.audio (F2.2)

- **Pull request / branch:** #125, `feat/audio`.
- **Files:** `maui/audio/`, `tests/test_audio.py`, `tests/test_contract.py`,
  `docs/source/`, `AGENTS.md`, `.claude/skills/maui-public-api/SKILL.md`,
  `CHANGELOG.md` and `review/12-plano.md`.
- **Tools:** Claude Opus 5.6 (`claude-opus-5-6`, Anthropic) in Claude Code (VS
  Code extension); CodeRabbit (model not recorded), for the review.
- **Nature of assistance:** design, code, tests and documentation; code review.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer set the task in the development plan
  (F2.2) and authorized the start of Phase 2. The maintainer also approves the
  merge. CodeRabbit reviewed the PR.
- **Verification:** 533 tests pass, and 1 fails as expected, on Python 3.12 with
  the lock, on 3.11 with the lowest declared versions, and on 3.14 with the
  newest versions (network test deselected). Also tried on a real recording of
  6.8 hours (2.1 GB, read only), for the memory and the speed.

### 2027-01-01 · Add maui.catalog (F2.1)

- **Pull request / branch:** #124, `feat/catalog`.
- **Files:** `maui/catalog/`, `maui/schema.py`, `maui/formats/`,
  `maui/io/io.py`, `maui/utils/utils.py`, `pyproject.toml`, `poetry.lock`,
  `tests/test_catalog.py`, `tests/test_contract.py`, `tests/test_schema.py`,
  `docs/source/`, `README.md`, `AGENTS.md`, `.claude/skills/`, `CHANGELOG.md`
  and `review/12-plano.md`.
- **Tools:** Claude Opus 5.6 (`claude-opus-5-6`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** design, code, tests and documentation.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer set the task in the development plan
  (F2.1) and authorized the start of Phase 2. The maintainer also approves the
  merge. CodeRabbit reviewed the PR.
- **Verification:** 486 tests pass, and 1 fails as expected, on Python 3.12 with
  the lock, on 3.11 with the lowest declared versions, and on 3.14 with the
  newest versions (network test deselected). Also tried on 847 real recordings
  (969 GB, read only) and on 100,000 synthetic ones.

### 2027-01-01 · Add an author to the citation file

- **Pull request / branch:** #123, `docs/citation-author`.
- **Files:** `CITATION.cff`.
- **Tools:** Claude Opus 5.6 (`claude-opus-5-6`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** a data entry in the citation file.
- **Extent:** minor.
- **Human oversight:** the maintainer directed the work, decided who the authors
  are, and approves the merge. CodeRabbit reviewed the PR.
- **Verification:** cffconvert validates the file, and the citation was read in
  APA and BibTeX.

### 2027-01-01 · Fix the docs build and the contributor guide (F1.12)

- **Pull request / branch:** #122, `docs/hygiene`.
- **Files:** `docs/`, `CONTRIBUTING.md`, `README.md`, `AGENTS.md`,
  `CITATION.cff`, `CHANGELOG.md`, `.gitignore`, `pyproject.toml`,
  `.github/workflows/`, `.claude/skills/maui-release/SKILL.md`,
  `.claude/skills/maui-pull-request/`, `review/12-plano.md`, and docstrings in
  `maui/eda/`, `maui/visualizations/`, `maui/acoustic_indices/` and
  `maui/samples/`. Also a fix in `maui/eda/_report.py`, with its test in
  `tests/test_eda.py`.
- **Tools:** Claude Opus 5.6 (`claude-opus-5-6`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** documentation, docstrings, the configuration of the
  docs build and of the release check, and the instructions and scripts for the
  pull requests of AI agents.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer set the task in the development plan
  (F1.12), approved the removal of the files, and authorized the agent to merge
  the PRs of Phase 1 when all the checks pass.
- **Verification:** the docs build from a clean clone with no warnings. 442
  tests pass, and 1 fails as expected, on Python 3.12 with the lock, on 3.11
  with the lowest declared versions, and on 3.14 with the newest versions
  (network test deselected).

### 2027-01-01 · Add eda.summary_report, as HTML or PDF (F1.11)

- **Pull request / branch:** #121, `feat/summary-report`.
- **Files:** `maui/eda/_report.py`, `maui/eda/eda.py`, `maui/eda/__init__.py`,
  `pyproject.toml`, `poetry.lock`, `tests/test_eda.py`,
  `tests/test_contract.py`, `tests/test_packaging.py`, `README.md`,
  `docs/source/index.rst`, `AGENTS.md`, `CHANGELOG.md`, `review/01-logica.md`,
  `review/12-plano.md`, `DESIGN.md`, `maui/_design.py`, `maui/data/design/`,
  `tests/test_design.py`, `.claude/skills/maui-design/`,
  `.github/scripts/smoke_test_wheel.sh`.
- **Tools:** Claude Opus 5.6 (`claude-opus-5-6`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** code (the HTML and PDF report, and the change from
  fpdf to fpdf2, with the brand colors), the design rules and the reusable
  design files, docstrings, documentation and tests.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer decided the function and its formats in
  the development plan (F1.11), and authorized the agent to merge the PRs of
  Phase 1 when all the checks pass. They reviewed two versions of the report,
  and chose its identity and its colors.
- **Verification:** 441 tests pass, and 1 fails as expected, on Python 3.12 with
  the lock, on 3.11 with the lowest declared versions and the text dtype of
  pandas 3, and on 3.14 with the newest versions (network test deselected). The
  AI also looked at the rendered PDF, and at the HTML on a phone, a tablet and a
  desktop size, with a script that checks the layout.

### 2027-01-01 · Fix the counts, days and axes of the eda plots (F1.10)

- **Pull request / branch:** #120, `fix/eda-plots`.
- **Files:** `maui/_columns.py`, `maui/eda/eda.py`, `maui/io/io.py`,
  `maui/visualizations/visualizations.py`, `tests/test_eda.py`,
  `tests/test_contract.py`, `CHANGELOG.md`, `review/01-logica.md`,
  `review/12-plano.md`.
- **Tools:** Claude Opus 5.6 (`claude-opus-5-6`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** code (the counts, the days, the categories and the
  axes of the exploratory plots), docstrings and tests.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer set the task in the development plan
  (F1.10) and reviews the PR before merging.
- **Verification:** 394 tests pass, and 1 fails as expected, on Python 3.12 with
  the lock, on 3.11 with the lowest declared versions and the text dtype of
  pandas 3, and on 3.14 with the newest versions (network test deselected). The
  AI also looked at rendered figures.

### 2026-12-31 · Fix the days, categories and axis of the polar bar plot (F1.9d)

- **Pull request / branch:** #119, `fix/polar-bar-plot`.
- **Files:** `maui/visualizations/visualizations.py`,
  `tests/test_visualizations.py`, `CHANGELOG.md`, `review/12-plano.md`.
- **Tools:** Claude Opus 5.6 (`claude-opus-5-6`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** code (the days, the categories and the radial axis
  of the polar bar plot), docstring and tests.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer set the task in the development plan
  (F1.9d) and reviews the PR before merging.
- **Verification:** 368 tests pass, and 3 fail as expected, on Python 3.12 with
  the lock, on 3.11 with the lowest declared versions and the text dtype of
  pandas 3, and on 3.14 with the newest versions (network test deselected). The
  AI also compared rendered figures from before and after.

### 2026-12-31 · Fix the axes, bins and parsing of the diel plot (F1.9c)

- **Pull request / branch:** #118, `fix/diel-plot`.
- **Files:** `maui/visualizations/visualizations.py`,
  `tests/test_visualizations.py`, `tests/test_contract.py`, `pyproject.toml`,
  `poetry.lock`, `README.md`, `docs/source/index.rst`, `CHANGELOG.md`,
  `review/12-plano.md`.
- **Tools:** Claude Opus 5.6 (`claude-opus-5-6`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** code (the grid, the bins and the parsing of dates
  and times of the diel plot), docstring and tests.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer set the task in the development plan
  (F1.9c) and reviews the PR before merging.
- **Verification:** 359 tests pass, and 3 fail as expected, on Python 3.12 with
  the lock, on 3.11 with the lowest declared versions and the text dtype of
  pandas 3, and on 3.14 with the newest versions (network test deselected). The
  AI also looked at a rendered figure.

### 2026-12-31 · Spectrogram plot (F1.9b)

- **Pull request / branch:** #117, `fix/spectrogram-plot`.
- **Files:** `maui/visualizations/visualizations.py`,
  `tests/test_visualizations.py`, `CHANGELOG.md`, `review/12-plano.md`.
- **Tools:** Claude Opus 5.6 (`claude-opus-5-6`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** code (the checks and the axes of the spectrogram
  plot), docstring and tests.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer set the task in the development plan
  (F1.9b) and reviews the PR before merging.
- **Verification:** 285 tests pass, and 4 fail as expected, on Python 3.12 with
  the lock, on 3.11 with the lowest declared versions and the text dtype of
  pandas 3, and on 3.14 with the newest versions (network test deselected).

### 2026-12-30 · Radar, histogram and violin plots (F1.9a)

- **Pull request / branch:** #116, `fix/radar-histogram-violin`.
- **Files:** `maui/visualizations/visualizations.py`,
  `tests/test_visualizations.py`, `CHANGELOG.md`.
- **Tools:** Claude Opus 5.6 (`claude-opus-5-6`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** code (the three plots, and the functions that
  prepare their data), docstrings and tests.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer set the task in the development plan
  (F1.9a) and reviews the PR before merging.
- **Verification:** 270 tests pass, and 4 fail as expected, on Python 3.12 with
  the lock, on 3.11 with the lowest declared versions and the text dtype of
  pandas 3, and on 3.14 with the newest versions (network test deselected). The
  AI also looked at the rendered figures.

### 2026-12-30 · Colors of missing values, and pandas 3 in CI (F1.7)

- **Pull request / branch:** #115, `fix/pandas-3`.
- **Files:** `maui/visualizations/visualizations.py`,
  `tests/test_visualizations.py`, `tests/test_contract.py`, `tests/conftest.py`,
  `.github/workflows/tests.yml`, `CHANGELOG.md`, `review/12-plano.md`.
- **Tools:** Claude Opus 5.6 (`claude-opus-5-6`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** code (the colors of the parallel coordinates plot),
  tests and CI configuration.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer set the task in the development plan
  (F1.7) and reviews the PR before merging.
- **Verification:** 254 tests pass, and 4 fail as expected, on Python 3.12 with
  the lock, on 3.11 with the lowest declared versions and the text dtype of
  pandas 3, and on 3.14 with the newest versions (network test deselected).

### 2026-12-30 · Parser of file name formats (F1.6)

- **Pull request / branch:** #114, `feat/formats`.
- **Files:** `maui/formats/` (new), `maui/io/io.py`, `maui/testing.py`,
  `tests/test_formats.py` (new), `tests/test_testing.py`,
  `tests/test_contract.py`, `docs/source/maui.formats.rst` (new),
  `docs/source/`, `.github/scripts/smoke_test_wheel.sh`, `pyproject.toml`,
  `CHANGELOG.md`, `AGENTS.md`, `review/12-plano.md`.
- **Tools:** Claude Opus 5.6 (`claude-opus-5-6`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** code (the parser and the built-in formats), tests,
  and documentation, including the guide to write a format.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer set the task in the development plan
  (F1.6) and reviews the PR before merging.
- **Verification:** 246 tests pass, and 5 fail as expected, on Python 3.12 with
  the lock, on 3.11 with the lowest declared versions and on 3.14 with the
  newest ones (network test deselected). The names of AudioMoth and Song Meter
  files follow the patterns in the development plan; they were not checked
  against real recordings.

### 2026-12-30 · Column names, units and typed errors (F1.5)

- **Pull request / branch:** #113, `feat/schema-errors`.
- **Files:** `maui/schema.py` (new), `maui/errors.py` (new),
  `maui/samples/audio_samples.py`, `maui/eda/eda.py`, `maui/utils/utils.py`,
  `maui/visualizations/visualizations.py`,
  `maui/acoustic_indices/acoustic_indices.py`, `tests/test_schema.py` (new),
  `tests/test_errors.py` (new), `tests/test_contract.py`,
  `tests/test_acoustic_indices.py`, `tests/test_utils.py`,
  `.github/scripts/smoke_test_wheel.sh`, `docs/source/`, `CHANGELOG.md`,
  `AGENTS.md`, `.claude/skills/maui-public-api/SKILL.md`, `review/12-plano.md`.
- **Tools:** Claude Opus 5.6 (`claude-opus-5-6`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** code (the two modules, and their use in the
  package), tests and documentation text.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer set the task in the development plan
  (F1.5) and reviews the PR before merging.
- **Verification:** 191 tests pass, and 5 fail as expected, on Python 3.12 with
  the lock, on 3.11 with the lowest declared versions and on 3.14 with the
  newest ones (network test deselected).

### 2026-12-30 · Synthetic datasets and contract tests (F1.4)

- **Pull request / branch:** #112, `feat/test-infrastructure`.
- **Files:** `maui/testing.py` (new), `tests/test_contract.py` (new),
  `tests/test_testing.py` (new), `tests/conftest.py`, `tests/test_io.py`,
  `tests/test_utils.py`, `tests/test_files_metadata.py` (renamed),
  `pyproject.toml`, `.github/scripts/smoke_test_wheel.sh`, `docs/source/`,
  `CHANGELOG.md`, `AGENTS.md`, `.claude/skills/maui-public-api/SKILL.md`,
  `review/06-testes.md`, `review/12-plano.md`.
- **Tools:** Claude Opus 5.6 (`claude-opus-5-6`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** code (the generator of synthetic recordings), tests,
  test configuration and documentation text.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer set the task in the development plan
  (F1.4) and reviews the PR before merging.
- **Verification:** 175 tests pass, and 5 fail as expected, on Python 3.12 with
  the lock, on 3.11 with the lowest declared versions and on 3.14 with the
  newest ones (network test deselected). The tests read the synthetic files back
  with maui, scipy and the standard library.

### 2026-12-30 · Support plotly 7 and kaleido 1 (F1.8)

- **Pull request / branch:** #111, `feat/plotly-7-kaleido-1`.
- **Files:** `maui/eda/eda.py`, `tests/test_eda.py`, `tests/test_packaging.py`,
  `pyproject.toml`, `poetry.lock`, `.github/workflows/tests.yml`,
  `.pre-commit-config.yaml`, `README.md`, `docs/source/index.rst`,
  `CHANGELOG.md`, `AGENTS.md`, `CONTRIBUTING.md`,
  `review/05-dependencias-build-ci.md`.
- **Tools:** Claude Opus 5.6 (`claude-opus-5-6`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** code (the duration plot and the image export of the
  PDF report), dependency changes, tests, CI configuration and documentation
  text.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer set the task in the development plan
  (F1.8) and reviews the PR before merging.
- **Verification:** 135 tests pass on Python 3.12 with the lock and on 3.11 with
  the lowest declared versions (network test deselected); the agent checked the
  pages of a report made from synthetic data.

### 2026-12-30 · CI: test Windows, macOS and unlocked dependencies (F1.2)

- **Pull request / branch:** #110, `ci/full-matrix`.
- **Files:** `.github/workflows/tests.yml`, `docs/requirements.txt` (removed),
  `.github/workflows/documentation.yml`, `.github/dependabot.yml` (new),
  `AGENTS.md`, `.claude/skills/maui-release/SKILL.md`, `review/12-plano.md`,
  `review/05-dependencias-build-ci.md`, `pyproject.toml`, `tests/test_eda.py`.
- **Tools:** Claude Opus 5.6 (`claude-opus-5-6`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** CI configuration, and its documentation.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer set the task in the development plan
  (F1.2) and reviews the PR before merging.
- **Verification:** the new test jobs ran in the CI of the PR; `actionlint`
  passes. Dependabot is not tested: it starts only when its file reaches `main`.

### 2026-12-29 · Format with ruff, normalize to LF and add pre-commit checks (F1.3)

- **Pull request / branch:** #109, `ci/ruff-pre-commit-lf`.
- **Files:** `.gitattributes`, `.git-blame-ignore-revs` (new),
  `.pre-commit-config.yaml` (new), `pyproject.toml`, `poetry.lock`,
  `.github/workflows/tests.yml`, `.github/workflows/main_pr_from_dev.yml`,
  `.claude/hooks/python-lint.sh`, `.claude/settings.json`, `AGENTS.md`,
  `CONTRIBUTING.md`, `CHANGELOG.md`, `review/12-plano.md`; small lint fixes in
  `maui/` and `tests/`; line endings and formatting of the text and Python
  files, made by git, sed and ruff.
- **Tools:** Claude Opus 5.6 (`claude-opus-5-6`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** lint and CI configuration, small code fixes,
  documentation text. The formatting itself is the output of ruff, not of a
  model.
- **Extent:** majority. AI-written, except for the mechanical formatting.
- **Human oversight:** the maintainer set the task in the development plan
  (F1.3) and reviews the PR before merging.
- **Verification:** 129 tests pass on Python 3.12 (network test deselected); all
  the pre-commit checks pass, and each one was seen to fail on a module with
  deliberate defects, except `ruff format`; the wheel smoke test passes.

### 2026-12-29 · Move to PEP 621, require Python 3.11 and clean up dependencies (F1.1)

- **Pull request / branch:** #108, `build/pep621-python-311`.
- **Files:** `pyproject.toml`, `poetry.lock`, `docs/requirements.txt`,
  `docs/source/conf.py`, `docs/source/index.rst`, `maui/utils/`,
  `maui/visualizations/visualizations.py` (an unused import),
  `tests/test_packaging.py` (new), `.github/workflows/tests.yml`, `README.md`,
  `CONTRIBUTING.md`, `CHANGELOG.md`, `AGENTS.md`, `.claude/skills/`,
  `review/05-dependencias-build-ci.md`, `review/12-plano.md`.
- **Tools:** Claude Opus 5.6 (`claude-opus-5-6`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** build configuration, dependency changes, removal of
  an unused public function, tests, CI configuration, documentation text, and
  premise corrections in the review notes.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer set the task and its decisions in the
  development plan (F1.1) and reviews the PR before merging.
- **Verification:** locally, 129 tests pass with the lock on Python 3.11, 3.12
  and 3.14, and with the lowest declared versions on 3.11 (network test
  deselected); `poetry check --lock`, `pylint -E` and the wheel smoke test pass;
  the docs build from a clean venv gives the same 5 warnings as before.

### 2026-12-29 · CI: skip the AI usage check only for Dependabot-only PRs

- **Pull request / branch:** #107, `ci/ai-usage-dependabot-only`.
- **Files:** `.github/workflows/ai_usage.yml`.
- **Tools:** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic) in Claude Code (VS
  Code extension). The issue was found by CodeRabbit on the same workflow in
  maui-software-ui#2.
- **Nature of assistance:** CI fix.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer asked for this PR and reviews it before
  merging.
- **Verification:** the commit filter was run locally on a branch with only
  Dependabot commits and on one with a human commit; `actionlint` passes.

### 2026-12-29 · Review notes: U0.1 findings in the UI repository

- **Pull request / branch:** #106, `docs/review-ui-u01-notes`.
- **Files:** `review/08-lib-e-ui.md`, `review/12-plano.md`.
- **Tools:** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** review notes (a premise correction found while doing
  U0.1 in maui-software-ui#2).
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer reviews the PR before merging.
- **Verification:** the finding was checked in the UI's Poetry environment
  (`waitress` not installed) and against Dash 3.2, which has no `run_server`.

### 2026-12-26 · Release 0.2.8

- **Pull request / branch:** #105, `development` → `main`.
- Release 0.2.8 (PR #105 development → main): entries #85…#104.
- **Tools:** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic) in Claude Code (VS
  Code extension) wrote the release pull request, this entry and the GitHub
  release; the release notes are generated by GitHub from the pull requests.
- **Extent:** minor. No code changes beyond the entries above.
- **Human oversight:** the maintainer authorized the agent to publish 0.2.8.

### 2026-12-26 · Prepare 0.2.8: changelog, quick start and version (F0.9)

- **Pull request / branch:** #104, `release/prep-0.2.8`.
- **Files:** `CHANGELOG.md` (new), `README.md`, `docs/source/index.rst`,
  `docs/source/conf.py`, `pyproject.toml`, `AI_USAGE.md` (this entry and the
  entries for #85 and #86).
- **Tools:** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** release notes, documentation text, version bump, and
  the record entries for #85 and #86, written from the maintainer's statement of
  2026-12-23.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer approved the task in the development plan
  (F0.9) and authorized the agent to merge the Phase 0 pull requests and publish
  0.2.8 without a review of each step.
- **Verification:** the new quick start was run on the bundled LEEC sample; the
  changelog was checked against the merged pull requests and the public API diff
  from v0.2.7; tests, `poetry check --lock` and the docs build pass.

### 2026-12-25 · Uncap pyarrow, update the lock and run on pandas 3 (F0.10)

- **Pull request / branch:** #103, `fix/deps-0.2.8`.
- **Files:** `pyproject.toml`, `poetry.lock`, `README.md`,
  `maui/visualizations/visualizations.py`, `maui/samples/audio_samples.py`,
  `tests/test_visualizations.py`, `.github/scripts/smoke_test_wheel.sh`,
  `review/01-logica.md`, `review/05-dependencias-build-ci.md`,
  `review/12-plano.md`.
- **Tools:** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** dependency update, bug fixing (pandas 3
  compatibility), tests, a CI check, README text, and review notes.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer approved the task in the development plan
  (F0.10) and authorized the agent to merge the Phase 0 pull requests without a
  review of each one.
- **Verification:** the three tests that failed with the new lock pass after the
  fixes; locally on Python 3.12 with pandas 3.1.2, 126 tests pass with the
  network test deselected; the wheel smoke test installs pyarrow 27.0.0 in a
  clean venv.

### 2026-12-25 · Fix spectrogram defaults, aggregation and polar angles (F0.8b)

- **Pull request / branch:** #102, `fix/visualizations-quick-fixes`.
- **Files:** `maui/visualizations/visualizations.py`,
  `tests/test_visualizations.py`, `review/01-logica.md`, `review/12-plano.md`.
- **Tools:** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** bug fixing (`spectrogram_plot` modes and size,
  `_aggregate_dataframe`, `polar_bar_plot` angles and categories), docstrings,
  tests, and a premise correction in the review notes.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer approved the task in the development plan
  (F0.8b) and authorized the agent to merge the Phase 0 pull requests without a
  review of each one.
- **Verification:** the spectrogram values are compared with scikit-maad's own
  output; 13 of the new tests fail on the previous code and all pass with the
  fix; locally on Python 3.12, 122 tests pass with the network test deselected.

### 2026-12-25 · Match file name tags by name, not by position (F0.8a)

- **Pull request / branch:** #101, `fix/metadata-named-groups`.
- **Files:** `maui/files_metadata/files_metadata.py`,
  `tests/test_files__metadata.py`, `review/12-plano.md`.
- **Tools:** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** bug fixing (named regex groups, single-pass template
  substitution), docstrings and tests.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer approved the task in the development plan
  (F0.8a) and reviews the PR before merging.
- **Verification:** the four new tests fail on the previous code and pass with
  the fix; locally on Python 3.12, 108 tests pass with the network test
  deselected. In CI, `pylint -E`, the package checks and the tests on Python
  3.9, 3.10, 3.11 and 3.12 pass, and a Codacy docstring finding was fixed.

### 2026-12-25 · CI: compare the docs version as text in the publish check

- **Pull request / branch:** #100, `fix/publish-version-check`.
- **Files:** `.github/workflows/publish_pypi.yml`.
- **Tools:** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic) in Claude Code (VS
  Code extension); CodeRabbit (AI review bot) found the bug in its review of
  #99.
- **Nature of assistance:** bug fixing in CI configuration.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer reviews the PR before merging.
- **Verification:** the shell code, run locally, passes for the current version
  and rejects a different one and a look-alike (`0.217` for `0.2.7`);
  `actionlint` is clean.

### 2026-12-25 · Lean wheel and package checks before publishing (F0.7)

- **Pull request / branch:** #99, `build/lean-wheel-and-publish-checks`.
- **Files:** `pyproject.toml` (`exclude`), `.gitignore`,
  `.github/scripts/smoke_test_wheel.sh` (new), `.github/workflows/tests.yml`,
  `.github/workflows/publish_pypi.yml`, `AGENTS.md`,
  `.claude/skills/maui-release/SKILL.md`, `review/12-plano.md`; `dist/`,
  `docs/build/`, `.pyc` files and a notebook checkpoint removed from the git
  index (kept on disk).
- **Tools:** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** build configuration, CI configuration, a shell
  script, and documentation of the release checks.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer approved the task in the development plan
  (F0.7) and reviews the PR before merging.
- **Verification:** locally, the wheel built from this branch is 0.05 MB and
  passes the smoke test; the same import check fails on the published 0.2.7
  (`pkg_resources`), as intended; 104 tests pass; `actionlint` and `shellcheck`
  are clean. The publish workflow can only run on a release, so its first real
  run will be 0.2.8. In CI, the new `package` job passes (twine check, 0.05 MB
  wheel, clean install and imports), as do `pylint -E`, the tests on Python 3.9,
  3.10, 3.11 and 3.12, and the docs build.

### 2026-12-25 · Xeno-canto API v3 with the user's key (F0.6)

- **Pull request / branch:** #98, `feat/xeno-canto-api-v3`.
- **Files:** `maui/samples/audio_samples.py`, `maui/samples/__init__.py`,
  `tests/test_audio_samples.py`, `tests/data/record_xc_v3.py` (new),
  `tests/data/xc_v3_*.json` (new), `README.md`,
  `review/05-dependencias-build-ci.md`, `review/12-plano.md`.
- **Tools:** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** code (API v3 client with pagination, retries and key
  redaction), docstrings, README text, tests with mocked responses, and the
  script that records real responses. The Xeno-canto documentation page blocks
  automated access, so the agent based the request and response format on two
  open-source v3 clients (scikit-maad's `maad.util.xeno_canto` and
  `bghani/xcapi`).
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer approved the task, ran the recording
  script with a personal API key (the key never reached the agent or the
  repository) and reviews the PR before merging.
- **Verification:** the maintainer's run against the real API confirmed the
  pagination fields (213 recordings in 3 pages of 100, all collected by maui),
  quoting of values with spaces, the error format for an invalid key (HTTP 401)
  and an unknown tag (HTTP 400), and two file downloads. The recorded responses
  are checked by the script not to contain the key. Locally on Python 3.12, 104
  tests pass with the network test deselected. In CI, `pylint -E` and the tests
  on Python 3.9, 3.10, 3.11 and 3.12 pass, the docs build, and Codacy's
  docstring findings were fixed.

### 2026-12-24 · Download the LEEC sample from the samples-v1 release with pooch (F0.5)

- **Pull request / branch:** #97, `feat/leec-sample-from-release`.
- **Files:** `maui/samples/audio_samples.py`, `tests/test_audio_samples.py`,
  `pyproject.toml`, `poetry.lock`, `docs/requirements.txt`, `README.md`,
  `AGENTS.md`, `.claude/skills/maui-public-api/SKILL.md`, `review/12-plano.md`.
  Outside the repository: the `samples-v1` GitHub release, created by the agent
  with the maintainer's approval of its text.
- **Tools:** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** code (download through pooch with a hash and a
  cache), dependency changes, docstrings, tests, and the release text. The
  citation is the one published by the LEEC dataset authors; the agent compared
  the sample with that dataset and reported that the sample's file names are not
  in the dataset's label list, so the release does not claim the dataset's
  GPL-3.0 license for these files.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer approved the task, pointed to the LEEC
  repository for the citation, approved the release text and its creation, and
  reviews the PR before merging.
- **Verification:** locally on Python 3.12, 99 tests pass with the network test
  deselected and the working tree stays clean; the network test passes against
  the real release asset (hash checked, 120 files) and a second run uses the
  cache; the asset downloaded from the public URL has the expected SHA-256; the
  PyPI workflow run for the `samples-v1` release was skipped. In CI, `pylint -E`
  and the tests on Python 3.9, 3.10, 3.11 and 3.12 pass and the docs build.

### 2026-12-24 · CI: publish to PyPI only for version releases

- **Pull request / branch:** #96, `ci/pypi-only-version-tags`.
- **Files:** `.github/workflows/publish_pypi.yml` (one condition),
  `review/12-plano.md`.
- **Tools:** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** analysis (found that a data-only release would run
  the PyPI upload) and CI configuration.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer reviews the PR before merging and confirms
  the `samples-v1` release before it is created.
- **Verification:** `actionlint` reports no problem with the new condition.

### 2026-12-24 · Parallel acoustic indices without hangs or leftover processes (F0.4)

- **Pull request / branch:** #95, `fix/parallel-no-hang`.
- **Files:** `maui/acoustic_indices/acoustic_indices.py`,
  `tests/test_acoustic_indices.py`, `review/12-plano.md`.
- **Tools:** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** bug fixing (process pool that survives a killed
  worker, shutdown that leaves no processes, one temporary directory per run),
  docstrings and test writing (a worker killed with SIGKILL, an error and a
  Ctrl-C during a long task, concurrent runs).
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer approved the task in the development plan
  (F0.4) and reviews the PR before merging.
- **Verification:** locally on Python 3.12, 95 tests pass with the network test
  deselected and the working tree stays clean; a manual run on the 5 bundled
  LEEC recordings with maad's ACI gives identical results in serial and parallel
  mode, with no processes or temporary files left. In CI, `pylint -E` and the
  tests on Python 3.9, 3.10, 3.11 and 3.12 pass and the docs build.

### 2026-12-23 · Isolate per-file failures and keep index dtypes in acoustic indices (F0.3)

- **Pull request / branch:** #94, `fix/acoustic-indices-per-file-errors`.
- **Files:** `maui/acoustic_indices/acoustic_indices.py`,
  `tests/test_acoustic_indices.py`, `tests/conftest.py` (new),
  `review/01-logica.md`, `review/12-plano.md`.
- **Tools:** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** bug fixing (per-file error handling, index dtypes),
  docstrings, test writing (a synthetic WAV fixture and tests on the real code),
  and analysis: probing how `maad.sound.load` fails on damaged WAVs, which
  corrected the evidence of audit finding `LOG-A01` and added `LOG-A12`.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer approved the task in the development plan
  (F0.3) and reviews the PR before merging.
- **Verification:** locally on Python 3.12, 89 tests pass with the network test
  deselected and the working tree stays clean; the new tests run in serial and
  parallel mode on real synthetic WAV files; `pylint` reports no errors or
  warnings in the changed module. In CI, `pylint -E` and the tests on Python
  3.9, 3.10, 3.11 and 3.12 pass and the docs build. A Codacy docstring-style
  issue on the new test helper was fixed. Two CodeRabbit comments were applied:
  failed rows are NaN even when their whole chunk failed and the index column
  already existed, and the docstring says which damaged files are reported. A
  third (nullable `Int64` for integer indices with a failed row) was declined
  and the float result documented. When every file fails, the warning now says
  that no index was calculated. 91 tests pass after these changes.

### 2026-12-23 · CI: test Python 3.9-3.12, gate on pylint errors, keep tests out of the repo (F0.1)

- **Pull request / branch:** #93, `ci/fix-ci-matrix-and-gates`.
- **Files:** `.github/workflows/tests.yml`,
  `.github/workflows/documentation.yml`, `pyproject.toml` (pytest configuration
  only), `.gitignore`, `tests/test_utils.py`, `tests/test_acoustic_indices.py`,
  `tests/test_audio_samples.py`, two `pylint: disable` comments in
  `maui/utils/utils.py` and `maui/visualizations/visualizations.py`,
  `AGENTS.md`, `review/12-plano.md`.
- **Tools:** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** CI configuration, test fixes (temporary paths, a
  global mock removed, a network marker) and documentation of the new CI. Two
  CodeRabbit comments were applied: the clean-tree check now also sees ignored
  files, and the plan moves the `mean` fix into F0.8b.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer approved the task in the development plan
  (F0.1) and reviews the PR before merging.
- **Verification:** locally on Python 3.12, 83 tests pass with the network test
  deselected and the working tree stays clean; `pylint -E maui` and `actionlint`
  are clean. In CI (on ubuntu-24.04), `pylint -E` and the tests on Python 3.9,
  3.10, 3.11 and 3.12 pass, the tree stays clean and the docs build. While the
  marker was not yet configured, one local run executed the network test, which
  downloaded the 359 MB sample into `maui/samples/data`; the files were
  untracked and were deleted.

### 2026-12-23 · Review notes: P.2/P.3 done, docs/build tracked, CRLF line endings

- **Pull request / branch:** #92, `docs/review-repo-hygiene-notes`.
- **Files:** `review/05-dependencias-build-ci.md`, `review/12-plano.md`,
  `AGENTS.md`, `AI_USAGE.md`.
- **Tools:** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** status notes in the plan, a new audit finding
  (`REPO-05`, line endings) and an addition to `REPO-01`, and agent guidance in
  `AGENTS.md`. Documentation only.
- **Extent:** majority. AI-written.
- **Human oversight:** the maintainer reviews the PR before merging.
- **Verification:** the file counts come from `git ls-files --eol` and
  `git ls-files docs/build`; the whole-file diff was observed while implementing
  #91.

### 2026-12-23 · Make maui.eda importable and fix the PDF report (F0.2)

- **Pull request / branch:** #91, `fix/eda-import-and-pdf-report`.
- **Files:** `maui/eda/eda.py`, `maui/eda/__init__.py`, `tests/test_eda.py`;
  also `.github/scripts/check_ai_usage.sh` and the `maui-ai-disclosure` skill.
- **Tools:** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** bug fixing (`importlib.resources` in place of
  `pkg_resources`, the `NameError` in the PDF report), a deprecated alias with
  its numpydoc docstring, and three new tests. Also a fix to the AI usage check
  merged in #90: awk compared the first line number of each diff hunk as text
  (`"61" <= "226"` is false), so valid entries were rejected.
- **Extent:** majority for the changed lines. This is the first AI-written
  change to the library code (`maui/`).
- **Human oversight:** the maintainer approved the task in the development plan
  (`review/12-plano.md`, F0.2) and reviews the PR before merging.
- **Verification:**
  - the three new tests fail on the unfixed code (`ModuleNotFoundError`, no
    warning, `NameError`) and pass with the fix;
  - the full suite passes locally (83 tests, the network test deselected);
  - `fpdf.image` was probed with a `str` and a `Path` (fpdf 1.7.2) before
    choosing `str(path)`;
  - the Sphinx build generates the `maui.eda.histogram_analysis` page;
  - the check fix was tested on this PR and on simulated PRs with a Log longer
    than 300 lines (valid entries pass; a mention outside the Log, a PR line
    without a new heading, a renumbered old entry and `#910` fail).

### 2026-12-23 · PyInstaller + dask.distributed spike report (R.1)

- **Pull request / branch:** #90 (same PR as the entries below),
  `chore/ai-usage-process-and-audit`.
- **Files:**
  - `review/13-prototipo-pyinstaller.md` (new);
  - status notes in `review/09-paralelismo.md` (`PAR-06`),
    `review/11-execucao-distribuida.md` (`EXE-07`), `review/12-plano.md` (`R.1`)
    and `review/README.md`.
  - The prototype code itself lives in the `maui-software-ui` repository, branch
    `spike/pyinstaller-distributed`, and is not merged anywhere.
- **Tools:** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:** writing the prototype app, the check script and the
  CI workflow; building the PyInstaller bundles and running the checks on Linux
  locally and on Linux, Windows and macOS in GitHub Actions; writing the report.
- **Extent:** majority. AI-written; the maintainer approved the task as part of
  the plan.
- **Human oversight:** the maintainer approved the development plan, which
  defines the task and its success criteria.
- **Verification:** the checks were run on the unfrozen script, the `--onedir`
  bundle, the `--onefile` bundle and a build without `freeze_support`, locally
  and in the `maui-software-ui` Actions runs 51341842768 and 51345349484; the
  numbers in the report are copied from those runs' JSON reports.

### 2026-12-23 · Project audit, refactor proposals, AI usage process and CI check

- **Pull request / branch:** #90, `chore/ai-usage-process-and-audit`.
- **Files:**
  - `review/` (audit report and development plan `review/12-plano.md`, in
    Portuguese);
  - `AI_USAGE.md`;
  - `AGENTS.md` (the "AI usage declaration" section, the top notice and the
    skill list);
  - `.claude/skills/maui-ai-disclosure/`;
  - `.claude/skills/maui-release/SKILL.md` (step 1b);
  - `.github/workflows/ai_usage.yml` and `.github/scripts/check_ai_usage.sh`;
  - `.markdownlint.yaml`.
- **Tools:** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic) in Claude Code (VS
  Code extension).
- **Nature of assistance:**
  - reading and reviewing the whole code base, the tests, CI, docs and the
    `maui-software-ui` repository;
  - running the test suite, lint, the docs build, and probe and benchmark
    scripts. The scripts stayed in a scratch directory and were not committed;
  - drafting the audit report and the architecture proposals;
  - drafting the development plan (`review/12-plano.md`) from the audit and the
    maintainer's decisions, and adding premise corrections to `review/` after
    re-running the test suite on the committed `HEAD` without the uncommitted
    changes;
  - analysing the repository's 181 open Dependabot alerts against the lock file,
    the runtime dependency tree and the Python versions each fix requires
    (finding `DEP-13`, task `F0.10`);
  - researching publisher and funder AI disclosure policies;
  - writing this file, the `maui-ai-disclosure` skill and the CI check;
  - formatting this PR's Markdown files (prose wrapped at 80 columns with
    Prettier, markdownlint fixes, `.markdownlint.yaml`) and fixing a shellcheck
    warning (SC2337) in the CI script;
  - addressing CodeRabbit's 18 review comments on #90: the CI check now requires
    the number on a new entry's first line or a release line, inside the Log;
    the lint hook no longer needs `jq` or `realpath`; the Dependabot exemption
    is documented; `AGENTS.md` and the audit no longer describe the uncommitted
    WIP as the current API; and the plan's F0.2, F0.4, F1.11, F2.5, F3.2, F4.6
    and F5.5 were corrected.
- **Extent:** substantial for the files listed above, which were AI-written.
  **No library source (`maui/`) or test was changed.**
- **Human oversight:**
  - the maintainer defined the scope and requirements;
  - they also made every design decision, recorded in `review/README.md`
    ("Decisões do usuário");
  - they answered the open questions of this record;
  - the report must be reviewed by the maintainer before a development plan is
    built from it;
  - the development plan is a proposal until the maintainer approves it.
- **Verification:**
  - findings marked ✅ in the report were reproduced by running code; 🔎 come
    from reading; ⚠️ are unverified;
  - the CI script was tested locally against 5 simulated PR cases (no change,
    entry without a number, a wrong number, the correct number, the file
    removed), and again after the shellcheck fix;
  - the reformatted Markdown files render to the same HTML as before the
    formatting (compared file by file);
  - after the review fixes, the CI check was re-run on simulated PRs (a mention
    outside an entry or outside the Log fails, `#910` does not match `#91`, a
    file without a Log fails, an entry line and a release line pass); the hook
    was also run with `python3` or `poetry` missing from `PATH`; the hook was
    run on a file outside the repository, a Markdown file and `maui/io/io.py`;
    `fpdf.image` was probed with a `str` and a `Path` (fpdf 1.7.2), and
    `ProcessPoolExecutor` shutdown with running tasks was probed on Python 3.12;
  - policy summaries cite their sources, dated 2026-12-23.

### 2026-12-23 · Agent configuration for the repository

- **Pull request / branch:** #90 (same PR as the entry above),
  `chore/ai-usage-process-and-audit`.
- **Files:**
  - `AGENTS.md`, `CLAUDE.md`;
  - `.claude/settings.json`, `.claude/hooks/python-lint.sh`;
  - `.claude/skills/maui-public-api/SKILL.md`,
    `.claude/skills/maui-release/SKILL.md`.
- **Tools:** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic) in Claude Code. The
  session ran 10:27–10:40 UTC; the model is confirmed from the local session
  log.
- **Nature of assistance:** writing the agent instructions, the lint hook and
  the two project skills.
- **Extent:** majority. AI-written, reviewed by the maintainer.
- **Human oversight:** requested and directed by the maintainer.

### 2025-09 · JOSS paper draft (branch `paper`)

- **Files:** `paper/paper.md` and `paper/paper.bib`, on branch `paper`; not
  merged into `development` or `main`.
- **Tools:** ChatGPT (OpenAI), model GPT-4.1 (maintainer's statement,
  2026-12-23).
- **Nature of assistance:** grammar and language editing of text the maintainer
  wrote (maintainer's statement, 2026-12-23). The sections were not recorded.
- **Extent:** minor (language editing only, as the maintainer describes it).
- **Human oversight:** the maintainer wrote, edited and approved the paper.
- **Note:** on 2026-12-23 the maintainer stated that this paper is no longer
  relevant, so no "AI usage disclosure" section will be added to it (`DOC-11`
  closed as not applicable). A future paper that reuses this text must declare
  this use.

### 2025-08-22 · change visualization name from histogram to stacked bar

- **Pull request / branch:** #86, `change-histogram-name`.
- **Files:** `maui/eda/eda.py`, `maui/eda/__init__.py`, `tests/test_eda.py`.
- **Tools:** none for the code. CodeRabbit (AI code review bot) reviewed the PR.
- **Nature of assistance:** code review comments only.
- **Extent:** none for the code (maintainer's statement of 2026-12-23: apart
  from the uses listed in this file, everything before that date was written by
  hand; see "History before this record").
- **Human oversight:** written and merged by the maintainer.
- **Note:** merged after the v0.2.7 tag, so it first ships in 0.2.8. Entry added
  on 2026-12-26 for the 0.2.8 release check.

### 2025-08-22 · fix polar bar plot legend colors

- **Pull request / branch:** #85, `fix-polar-bar-plot`.
- **Files:** `maui/visualizations/visualizations.py`.
- **Tools:** none for the code. CodeRabbit (AI code review bot) reviewed the PR.
- **Nature of assistance:** code review comments only.
- **Extent:** none for the code (maintainer's statement of 2026-12-23, as for
  #86).
- **Human oversight:** written and merged by the maintainer.
- **Note:** merged after the v0.2.7 tag, so it first ships in 0.2.8. Entry added
  on 2026-12-26 for the 0.2.8 release check.

### 2025-07-16 · CodeRabbit docstrings for `parallel-coordinates-plot` (commit `6ccdf2c`)

- **Files:** `maui/visualizations/visualizations.py` and
  `tests/test_visualizations.py` (+74/−160 in total).
- **Tools:** CodeRabbit (AI code review bot). Its commit is authored by
  `coderabbitai[bot]`.
- **Nature of assistance:** generated docstrings, with accompanying edits to
  code and tests.
- **Extent:** one commit.
- **Human oversight:** merged by the maintainer.

### Up to 2026-12-23 · History before this record

- 384 commits by the maintainer, 8 by the account `CaioFerreiraB` and 1 by
  `coderabbitai[bot]` (above). No commit carries an AI `Co-Authored-By` trailer.
- **Maintainer's statement (2026-12-23):** apart from the uses listed in this
  file, everything was written by hand. That covers the library, tests, docs and
  the uncommitted changes in the working tree. The maintainer chose not to look
  for other earlier tools.
- CodeRabbit reviewed pull requests over this period (see the Tools inventory).
  Its comments were suggestions; only the commit above was authored by the bot.

## Open items (to be confirmed by the maintainer)

None. (The ChatGPT use in the JOSS paper was answered on 2026-12-23: see its Log
entry.)
