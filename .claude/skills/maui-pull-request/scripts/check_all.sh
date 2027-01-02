#!/usr/bin/env bash
# Runs the checks of CI on this computer, at the same time: lint, the tests with the
# lock, with the lowest and with the newest versions, the wheel and the docs.
# Usage, from the root of the repository: check_all.sh [working-directory]
# The first run creates two environments there, and the next ones reuse them.
# Delete the directory after a change in the dependencies. Needs uv and Poetry.
# shellcheck disable=SC2329 # the loop at the end calls the functions by name
set -euo pipefail

work=${1:-${TMPDIR:-/tmp}/maui-checks}
mkdir -p "$work"
work=$(cd "$work" && pwd)
export PYTHONPATH=$PWD # the two environments test this source, not an installed copy

environment() { # <name> <python> <resolution>
  [[ -f $work/$1/ready ]] && return
  uv venv -q --clear --python "$2" "$work/$1"
  uv pip compile -q pyproject.toml --extra report --python-version "$2" \
    --resolution "$3" -o "$work/$1.txt" >/dev/null
  uv pip install -q --python "$work/$1/bin/python" -r "$work/$1.txt" "pytest>=8.2.1"
  touch "$work/$1/ready"
}

lint() { poetry check --lock && env -u PYTHONPATH poetry run pre-commit run --all-files; }
tests_lock() { poetry run pytest -q -p no:cacheprovider; }
tests_lowest() {
  environment lowest 3.11 lowest-direct
  MAUI_TEST_INFER_STRING=1 "$work/lowest/bin/python" -m pytest -q -p no:cacheprovider \
    -W "ignore:Dtype inference on a pandas object:FutureWarning"
}
tests_newest() {
  environment newest 3.14 highest
  "$work/newest/bin/python" -m pytest -q -p no:cacheprovider
}
wheel() {
  rm -rf "$work/dist"
  poetry build -q -o "$work/dist"
  env -u PYTHONPATH bash .github/scripts/smoke_test_wheel.sh "$work/dist"
}
docs() { # in a copy, because the build writes files next to the sources
  rm -rf "$work/docs-copy"
  mkdir "$work/docs-copy"
  git ls-files -z --cached --others --exclude-standard | while IFS= read -r -d '' f; do [[ ! -e $f ]] || printf '%s\0' "$f"; done |
    tar --null -T - -cf - | tar -xf - -C "$work/docs-copy"
  poetry run make -C "$work/docs-copy/docs" clean html SPHINXOPTS="-W --keep-going"
}

declare -A pids
for check in lint tests_lock tests_lowest tests_newest wheel docs; do
  (set -e; "$check") >"$work/$check.log" 2>&1 &
  pids[$check]=$!
done
failed=0
for check in "${!pids[@]}"; do
  if wait "${pids[$check]}"; then
    echo "ok      $check: $(grep -E '[0-9]+ passed' "$work/$check.log" | tail -n 1 || true)"
  else
    echo "FAILED  $check: see $work/$check.log"
    failed=1
  fi
done
exit $failed
