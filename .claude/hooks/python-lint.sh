#!/usr/bin/env bash
# PostToolUse hook: format the edited .py file with black, then hand pylint's findings back to Claude.
# Needs only bash, python3 and poetry (no jq or realpath), so it cannot skip silently on a missing tool.
if ! command -v python3 >/dev/null || ! command -v poetry >/dev/null; then
  echo "python-lint hook: python3 and poetry are required; Python files are not being linted." >&2
  exit 2
fi
root="${CLAUDE_PROJECT_DIR:-$PWD}"
# Prints the edited file's resolved path when it is an existing .py file inside the repository
# (scratch files elsewhere are left alone); prints nothing otherwise.
f=$(python3 -c '
import json, os, sys
d = json.load(sys.stdin)
p = (d.get("tool_input") or {}).get("file_path") or (d.get("tool_response") or {}).get("filePath") or ""
root = os.path.realpath(sys.argv[1])
p = os.path.realpath(p) if p else ""
if p.endswith(".py") and os.path.isfile(p) and p.startswith(root + os.sep):
    print(p)
' "$root")
[[ -n "$f" ]] || exit 0
cd "$root" || exit 0

report=""
if ! fmt=$(poetry run black -q "$f" 2>&1); then
  report+="black failed on $f:"$'\n'"$fmt"$'\n'
fi
lint=$(poetry run pylint --score=n "$f" 2>&1)
[ -n "$lint" ] && report+="pylint $f:"$'\n'"$lint"

[ -z "$report" ] && exit 0
python3 -c 'import json, sys; print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": sys.stdin.read()}}))' <<<"$report"
