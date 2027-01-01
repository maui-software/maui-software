#!/usr/bin/env bash
# Check the built package before it can reach PyPI (CI-07, REPO-02):
#   - twine check on the wheel and the sdist;
#   - the wheel has the data files the code needs, and no test data, logos,
#     notebook checkpoints or bytecode, and stays under 1 MB;
#   - the wheel installs in a clean virtual environment (no setuptools, so no
#     pkg_resources) and every subpackage imports from it (DEP-01);
#   - pip resolves a pyarrow with the fix for GHSA-rgxp-2hwp-jwgg (DEP-13), so a
#     new version cap cannot pin users to a vulnerable one.
#
# Usage: bash .github/scripts/smoke_test_wheel.sh [dist directory]
# Run it with Python 3.12 or later, whose venv has no setuptools.
set -euo pipefail

dist="${1:-dist}"
shopt -s nullglob
wheels=("$dist"/*.whl)
sdists=("$dist"/*.tar.gz)
if [ "${#wheels[@]}" -ne 1 ] || [ "${#sdists[@]}" -ne 1 ]; then
  echo "::error::Expected one wheel and one sdist in $dist"
  exit 1
fi
wheel="$(cd "$(dirname "${wheels[0]}")" && pwd)/$(basename "${wheels[0]}")"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

echo "== twine check"
python -m venv "$work/tools"
"$work/tools/bin/python" -m pip install --quiet twine
"$work/tools/bin/python" -m twine check --strict "${wheels[0]}" "${sdists[0]}"

echo "== wheel contents"
python - "$wheel" <<'EOF'
import os
import sys
import zipfile

wheel = sys.argv[1]
names = zipfile.ZipFile(wheel).namelist()
required = [
    "maui/files_metadata/files_formats.yaml",
    "maui/formats/formats.yaml",
    "maui/data/letterhead.png",
    "maui/data/letterhead_cover.png",
    "maui/data/design/logo_white.svg",
    "maui/data/design/page.css",
    "maui/data/design/page.js",
    "maui/data/design/tokens.css",
    "maui/data/design/tokens.json",
]
forbidden = (".zip", ".ipynb", ".pyc", "/logo/", "/audio_samples/", "__pycache__")
missing = [name for name in required if name not in names]
unwanted = [name for name in names if any(part in name for part in forbidden)]
size = os.path.getsize(wheel)
print(f"{len(names)} files, {size / 1e6:.2f} MB")
errors = []
if missing:
    errors.append(f"missing from the wheel: {missing}")
if unwanted:
    errors.append(f"should not be in the wheel: {unwanted}")
if size > 1_000_000:
    errors.append(f"the wheel is {size / 1e6:.1f} MB, more than 1 MB")
for error in errors:
    print(f"::error::{error}")
sys.exit(1 if errors else 0)
EOF

echo "== install in a clean virtual environment"
python -m venv "$work/venv"
"$work/venv/bin/python" -m pip install --quiet "$wheel"

# Import from outside the repository, so the installed package is used.
cd "$work"
"$work/venv/bin/python" - <<'EOF'
import importlib
import importlib.util

if importlib.util.find_spec("pkg_resources") is not None:
    raise SystemExit("::error::setuptools is in the clean venv; the import check would not catch DEP-01")

import maui

modules = [
    "maui.acoustic_indices",
    "maui.eda",
    "maui.errors",
    "maui.files_metadata",
    "maui.formats",
    "maui.io",
    "maui.samples",
    "maui.schema",
    "maui.testing",
    "maui.utils",
    "maui.visualizations",
]
for name in modules:
    module = importlib.import_module(name)
    for public in getattr(module, "__all__", []):
        getattr(module, public)
    print(f"import {name}: ok")
print(f"maui imported from {maui.__file__}")

from importlib.metadata import version

pyarrow_version = version("pyarrow")
release = tuple(int(part) for part in pyarrow_version.split(".")[:3])
if release < (23, 0, 1):
    raise SystemExit(f"::error::pip installed pyarrow {pyarrow_version}; 23.0.1 or later fixes GHSA-rgxp-2hwp-jwgg")
print(f"pyarrow {pyarrow_version}: ok")
EOF
