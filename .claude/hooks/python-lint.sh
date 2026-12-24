#!/usr/bin/env bash
# PostToolUse hook: format the edited .py file with black, then hand pylint's findings back to Claude.
# Needs bash, python3 and poetry (no jq or realpath). Files that are not .py, or are outside the
# repository, are skipped silently; a missing tool is reported only for a file that would be linted.
payload=$(cat)
root="${CLAUDE_PROJECT_DIR:-$PWD}"
if command -v python3 >/dev/null; then
  # Prints the resolved path of an existing .py file inside the repository; nothing otherwise.
  f=$(python3 -c '
import json, os, sys
d = json.loads(sys.stdin.read() or "{}")
p = (d.get("tool_input") or {}).get("file_path") or (d.get("tool_response") or {}).get("filePath") or ""
root = os.path.realpath(sys.argv[1])
p = os.path.realpath(p) if p else ""
if p.endswith(".py") and os.path.isfile(p) and p.startswith(root + os.sep):
    print(p)
' "$root" <<<"$payload")
  [[ -n "$f" ]] || exit 0
else
  # Without python3, find the path with a regex, only to decide whether to report the missing tool.
  [[ $payload =~ \"file_path\"[[:space:]]*:[[:space:]]*\"([^\"]+\.py)\" && ${BASH_REMATCH[1]} == "$root"/* ]] || exit 0
  echo "python-lint hook: python3 is required; ${BASH_REMATCH[1]} was not linted." >&2
  exit 2
fi
if ! command -v poetry >/dev/null; then
  echo "python-lint hook: poetry is required; $f was not linted." >&2
  exit 2
fi
cd "$root" || exit 0

report=""
if ! fmt=$(poetry run black -q "$f" 2>&1); then
  report+="black failed on $f:"$'\n'"$fmt"$'\n'
fi
lint=$(poetry run pylint --score=n "$f" 2>&1)
[ -n "$lint" ] && report+="pylint $f:"$'\n'"$lint"

[ -z "$report" ] && exit 0
python3 -c 'import json, sys; print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": sys.stdin.read()}}))' <<<"$report"
