# AGENTS.md

This file provides guidance to AI coding agents (Claude Code and others) when
working with code in this repository.

> **Required on every merge: update `AI_USAGE.md`.** This is research software,
> and papers that use it must declare AI use. Every pull request into
> `development` or `main` adds an entry to `AI_USAGE.md` in the same PR: which
> AI tools and models were used, where, for what, to what extent, and how humans
> reviewed the result. Write "No generative AI was used" when that is the case.
> Do not open a PR for review, or merge one, without that entry. The procedure
> is in `.claude/skills/maui-ai-disclosure/SKILL.md`, which is plain Markdown
> that any agent can follow. See the "AI usage declaration" section below.

## Project

`maui-software` (imported as `maui`) is a Python library for eco-acoustics: it
loads sets of field audio recordings, extracts metadata from their file names,
computes acoustic indices (via `scikit-maad`), and produces
exploratory/analytical visualizations (mostly Plotly). It is published to PyPI
as `maui-software`.

## Commands

Dependencies are managed with Poetry (`pyproject.toml` / `poetry.lock`). Python
`>=3.11`.

```bash
poetry install --with dev --all-extras    # install package + dev and docs tools + PDF report
poetry run plotly_get_chrome               # only without Chrome or Chromium: the PDF report test needs it
poetry run pytest                         # full test suite (run from repo root); network tests deselected
poetry run pytest -m network              # only the network tests (download ~375 MB; avoid)
poetry run pytest tests/test_io.py        # one test file
poetry run pytest tests/test_eda.py::test_card_summary   # one test
poetry run pytest --cov=maui              # with coverage (what CI runs)
poetry run pre-commit run --all-files     # the CI lint gate: ruff, numpydoc lint, mypy, pylint -E
poetry run pre-commit install             # run the same checks on every commit
poetry run ruff format maui/io/io.py      # format
poetry run ruff check maui/io/io.py       # lint
cd docs && make clean-generated-rst clean html   # build Sphinx docs into docs/build/html
```

Add dependencies with `poetry add <pkg>` (or `--group dev`), remove any cap it
writes in `pyproject.toml`, then run `poetry lock`. Use lower bounds only
(`>=`), because maui is a library (`DEP-03`). JupyterLab is in the optional
`notebooks` group (`poetry install --with notebooks`).

Tests must be run from the repository root: they reference the bundled sample by
relative path (`./maui/data/audio_samples/leec_data_test_sample.zip`, about 20
MB, stored in plain git, not Git LFS).

## Architecture

The public API is organized as subpackages, each with a single implementation
module and an `__init__.py` that re-exports the public functions:

| Subpackage              | Implementation                             | Role                                                                                                        |
| ----------------------- | ------------------------------------------ | ----------------------------------------------------------------------------------------------------------- |
| `maui.files_metadata`   | `files_metadata.py` + `files_formats.yaml` | Parse metadata out of audio file names                                                                      |
| `maui.formats`          | `parser.py` + `formats.yaml`               | Read metadata from file names; replaces `maui.files_metadata`                                               |
| `maui.catalog`          | `catalog.py`                               | Scan folders into a `Catalog` (names, headers, errors, coverage), saved as Parquet; replaces `maui.io`      |
| `maui.audio`            | `audio.py`                                 | Read recordings in windows of time with constant memory; export them as WAV files                           |
| `maui.io`               | `io.py`                                    | Scan a file/dir of `.wav` → metadata DataFrame; `store_df` (csv/pickle)                                     |
| `maui.samples`          | `audio_samples.py`                         | Download sample datasets (LEEC from a GitHub Release via `pooch`, cached; Xeno-canto via API)               |
| `maui.acoustic_indices` | `acoustic_indices.py`                      | Compute acoustic indices per file, chunked and optionally multiprocess                                      |
| `maui.utils`            | `utils.py`                                 | Audio segmentation and dataset prep for false-color spectrograms                                            |
| `maui.eda`              | `eda.py` + `_report.py`                    | Exploratory plots over file metadata and the HTML or PDF summary report                                     |
| `maui.visualizations`   | `visualizations.py`                        | Plots over acoustic indices (radar, histogram, violin, diel, polar bar, parallel coordinates, spectrograms) |
| `maui.schema`           | `schema.py` (module)                       | Canonical column names, and `UNITS`, the time units of the false-color spectrograms                         |
| `maui.errors`           | `errors.py` (module)                       | `MauiError` and its subclasses, `MauiWarning`                                                               |
| `maui.testing`          | `testing.py` (a module, not a subpackage)  | Write synthetic datasets of recordings for tests, docs and bug reports                                      |

**Public API registration:** a function is public only if it is imported and
listed in `__all__` in its subpackage `__init__.py`. The `__init__.py` docstring
also contains the Sphinx `autosummary` list that generates the API docs, so
new/renamed public functions must be added in both places. Private helpers are
prefixed with `_`.

**Data flow.** Everything passes around a pandas DataFrame with one row per
audio file:

1. `io.get_audio_info(path, format_name)` globs `*.wav` and, for each file, uses
   one `formats.FileNameParser` to turn the file name into columns. It adds
   `file_path` and optionally `duration`.
2. `acoustic_indices.calculate_acoustic_indices(df, file_path_col, acoustic_indices_methods, pre_calculation_method, parallel)`
   is user-pluggable. `pre_calculation_method(s, fs)` runs once per file
   (typically computing spectrograms) and each method in
   `acoustic_indices_methods` takes its output and returns a `dict` of index
   name → value. Values may be arrays (per-frequency-bin indices). The DataFrame
   is split into chunks, each chunk is written to a temporary CSV file in
   `temp_dir`, and the results are read back into one pandas DataFrame.
   `_convert_string_to_list` turns the per-bin arrays, stored as strings in the
   CSV, back into lists. The uncommitted `use_dask` work (Parquet temporary
   files, dask DataFrames) lives on branch `wip-dask`. It is not part of the API
   and will not be published (`review/12-plano.md`).
3. `visualizations` / `eda` functions take the DataFrame plus column names. Most
   accept `show_plot`/`display` and return the Plotly figure, which lets tests
   run headless.

**File-name metadata formats** are declared in
`maui/files_metadata/files_formats.yaml`:

- `file_name_format` is a template whose tag names are replaced by each tag's
  regex `format`.
- Users can pass their own YAML via `format_file_path`. `verify_yaml_format`
  validates its structure.
- `LEEC_FILE_FORMAT` is special-cased in code to build `timestamp_init` from
  `date` + `time`. Other formats need a `date_time_func` callback.

**False-color spectrogram pipeline:**

- `utils.false_color_spectrogram_prepare_dataset` checks that recordings are
  contiguous (no overlaps, no gaps) and longer than the chosen `unit`. It then
  segments them into fixed-length `.wav` pieces (`unit` = `scale_02` …
  `scale_60`, the segment length in seconds) and calls
  `calculate_acoustic_indices` on the segments.
- `visualizations.false_color_spectrogram_plot` maps three per-bin indices to
  the R/G/B channels.

## Conventions

- NumPy-style docstrings, which the docs build renders with `numpydoc`. Each
  module starts with a long module docstring.
- Tests live in `tests/test_<module>.py` and use pytest fixtures,
  `tmpdir`/`tmp_path`, and `unittest.mock`. For example, they patch
  `plotly.graph_objects.Figure.show` and mock network downloads.
- For recordings in a test, use `maui.testing.make_synthetic_dataset` or the
  session fixtures of `tests/conftest.py`, not the 20 MB sample.
- `tests/test_contract.py` has a case for every public function and checks that
  it does not change the DataFrame it receives. A new public function needs a
  case there. When you fix a function in `CHANGES_INPUT`, remove its entry.
- `tests-local/`, `docs/build/` and `tmp_maui_ac_files/` are local/scratch
  outputs, so don't treat them as source. `dist/` holds built wheels (ignored by
  git). Sphinx writes `docs/source/generated/`, which git ignores. Tests write
  only to `tmp_path`; CI fails if a test run leaves files in the repository.
- The wheel ships only the code, `files_formats.yaml`, the PDF letterheads and
  the design files (`exclude` in `pyproject.toml`). A new data file the code
  reads at run time must be kept out of that list and added to the required
  files in `.github/scripts/smoke_test_wheel.sh`.
- **Anything visual follows [`DESIGN.md`](DESIGN.md)**: HTML pages, reports, PDF
  files, plot styles. It has the colors, the components and the rules, and
  `maui/data/design/` has the reusable files. Never write a color in the code.
- **Every HTML page must look good on a phone and on a desktop.** Check it with
  `.claude/skills/maui-design/scripts/check_html.py` and look at its
  screenshots. Show visual work to the maintainer before merging it.
- Text files use LF (`.gitattributes`). `.git-blame-ignore-revs` lists the
  commits that reformat the code.
- `mypy` and `numpydoc lint` skip the modules from before 0.3.0, listed in
  `pyproject.toml`, and check every other one. Do not add a new module to those
  lists.
- Keep code minimal, but numpydoc docstrings and tests for public functions are
  required. They are the user documentation and the CI gate, not
  over-engineering.

## AI usage declaration (`AI_USAGE.md`)

maui-software is used in academic research. Journals (JOSS, Elsevier, Springer
Nature, IEEE, ...) and funders (the CNPq Portaria nº 2.664/2026 requires
declaring AI use at any stage of a research project) require authors to disclose
AI use. That includes the AI used to build the software their results depend on.
`AI_USAGE.md` is the record those statements are built from.

- **Before opening or merging a PR into `development` or `main`:**
  - add a Log entry for the PR to `AI_USAGE.md`, whose first line names the PR
    as `#<number>`, and update the Current summary and the Tools inventory when
    they change;
  - the CI workflow `ai_usage.yml` fails the PR without that entry. Run it
    locally with `bash .github/scripts/check_ai_usage.sh development <number>`;
  - commit it in the same PR;
  - include PRs with no AI use. Their entry says so explicitly;
  - the only exception is Dependabot's version-bump PRs, which the check skips
    (the bot cannot edit the file and uses no generative AI). If you add commits
    to one, add an entry.
- **Record the exact model name and ID** (for example
  `Claude Opus 5.5 (claude-opus-5-5)`), the interface, the files or areas, the
  nature of the help (code, tests, docs, review, analysis, text), the extent
  (`none` / `minor` / `substantial` / `majority`) and how the output was
  verified.
- **Ask the human** about AI use you did not witness. Write `to be confirmed`
  rather than guessing.
- **Keep the `Co-Authored-By` trailer** on AI-assisted commits. It is the
  evidence the record is checked against.
- **Never put e-mails, keys or prompts containing private data** in the file.
- **For a paper, thesis or grant report:** draft the statement from
  `AI_USAGE.md` with the same skill (task B and `references/`). Always check the
  venue's current policy first.
- **Releases:** `maui-release` checks that every PR merged since the last tag
  has an entry (Dependabot PRs excepted).

## Claude Code setup (`.claude/`)

- A `PostToolUse` hook (`.claude/hooks/python-lint.sh`) runs `ruff format` on
  every `.py` file Claude writes or edits, then feeds the `ruff check` output
  back into context. Fix what it reports in the code you touched.
- Project skills (plain Markdown and scripts, so any agent can follow them):
  - `maui-pull-request` is the whole procedure of a change: the checks before
    the push, the reviews, and what needs the authorization of the maintainer.
    Read it before you open, update or merge a PR.
  - `maui-public-api` is the checklist for adding, renaming or removing a public
    function.
  - `maui-design` is how to make anything visual: the steps, and the script that
    checks an HTML page on a phone, a tablet and a desktop.
  - `maui-release` covers the release steps.
  - `maui-ai-disclosure` updates `AI_USAGE.md` for each merge and writes AI
    statements for publications (required on every PR).
- The ponytail plugin (`ponytail@ponytail`) is enabled in
  `.claude/settings.json`.

## Branches and releases

- Work on feature branches that merge into `development`, one small PR per task,
  with the `maui-pull-request` skill. Merges, tags, releases, GitHub settings
  and deletions need the authorization of the maintainer. Every PR updates
  `AI_USAGE.md` (see above). CI (`.github/workflows/main_pr_from_dev.yml`)
  rejects any PR into `main` whose head isn't `development`.
- `tests.yml` runs on pushes and PRs to `main`/`development`: a `lint` job
  (`.pre-commit-config.yaml`), a `package` job (build, `twine check`, wheel
  contents, install in a clean venv and import every subpackage,
  `.github/scripts/smoke_test_wheel.sh`), and pytest on Python 3.11 to 3.14 on
  Ubuntu and Windows, and on 3.11 and 3.14 on macOS with a check that the run
  leaves the working tree clean. Coverage goes to Codacy from the Ubuntu 3.12
  job. Two more jobs ignore `poetry.lock`: the lowest declared versions on 3.11
  and the newest ones on 3.14.
- To release, bump the version in `pyproject.toml` (the docs read it from the
  installed package), then merge `development` into `main` and create a GitHub
  tag `vX.Y.Z` and release. Publishing the release triggers the PyPI publish
  (`publish_pypi.yml`), which runs only for `v*` tags, fails if the tag does not
  match the version, and runs the same package checks before uploading. The
  upload uses the `PYPI_API_TOKEN` secret; Trusted Publishing is pending
  (`CI-07`). The docs build and deploy to GitHub Pages (`documentation.yml`)
  builds on PRs into `development` and `main` and deploys only from `main`, so
  the merge into `main` deploys them, not the release.
- The docs CI installs `.[docs]`, the `docs` extra of `pyproject.toml`, so a
  dependency is declared in one place.
- Dependabot (`.github/dependabot.yml`) opens monthly PRs into `development`
  that update `poetry.lock` and the GitHub Actions. GitHub reads that file from
  `main`.
