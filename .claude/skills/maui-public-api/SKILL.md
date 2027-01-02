---
name: maui-public-api
description:
  Checklist for adding, renaming or removing a public function in the maui
  package (maui.catalog, maui.audio, maui.io, maui.eda, maui.visualizations,
  maui.acoustic_indices, maui.utils, maui.samples, maui.files_metadata,
  maui.testing). Use whenever a change creates a new user-facing function,
  changes a public function's name or signature, or deletes one — it covers the
  __init__ exports, Sphinx autosummary, numpydoc docstring, tests, and
  dependency files that are easy to miss.
---

# Adding, renaming or removing a public maui function

A function is public only when its subpackage `__init__.py` exports it. The
docs, the tests and CI each depend on a different file, so a change is complete
only when all of these agree.

## 1. Implementation

- Put the code in the subpackage's single module, such as `maui/eda/eda.py`.
  Prefix private helpers with `_`.
- For a missing column, call `maui.schema._require_columns`. For other errors,
  use a class of `maui.errors` or a standard exception, never `assert` or a bare
  `Exception`. Warnings use `MauiWarning`.
- Write a NumPy-style docstring with `Parameters`, `Returns`, `Raises` and
  `Examples`. Sphinx renders it with numpydoc, so it is the user documentation,
  not optional.
- A plotting function takes `show_plot` (or `display`), defaulting to `True`,
  and returns the figure. This is what lets tests run headless.

## 2. Export (`maui/<subpackage>/__init__.py`)

Update all three places:

1. The `from .<module> import (...)` list.
2. `__all__`.
3. The `.. autosummary::` list in the module docstring. This generates the page
   in `docs/source/generated/`.

## 3. On rename or removal

Search for the old name before finishing:

```bash
grep -rn "old_name" maui tests docs/source --include=*.py --include=*.rst
```

Internal callers break silently. For example,
`export_file_names_summary_pdf_leec` in `eda.py` kept calling
`histogram_analysis` after it was renamed to `stacked_bar_analysis`, and only
pylint caught it (`E0602`). Stale
`docs/source/generated/maui.<sub>.<old_name>.rst` files are cleaned up by
`make clean-generated-rst`.

Usage examples live in the external repository
maui-software/maui-software-examples. Tell the user when a public name changes,
because those examples will need updating.

## 4. Tests (`tests/test_<module>.py`)

- Cover the main path and each explicit `raise`.
- For plots, call with `show_plot=False` or patch
  `plotly.graph_objects.Figure.show`.
- Add the function to `CASES` in `tests/test_contract.py`, or to `NO_DATAFRAME`
  if it takes no DataFrame. The test fails when a public function is missing,
  and when a function changes the DataFrame it receives.
- For recordings, use `maui.testing.make_synthetic_dataset` or the fixtures of
  `tests/conftest.py` (`duty_cycle_dataset`, `contiguous_dataset`). For real
  recordings, use the `leec_sample_dir` fixture.
- Mock network downloads (`pooch.retrieve`, Xeno-canto requests).

## 5. New dependency

1. Run `poetry add <pkg>`.
2. In `pyproject.toml`, keep only the lower bound (`>=`): `poetry add` may write
   a cap. `tests/test_packaging.py` fails on a cap or on an import that is not
   declared.
3. Run `poetry lock`, so the lock matches the final constraint.

## 6. Verify

```bash
poetry run pytest tests/test_<module>.py
cd docs && make clean-generated-rst clean html   # autosummary must find the function
```

Check that `docs/build/html/generated/maui.<sub>.<name>.html` exists and renders
the docstring sections.
