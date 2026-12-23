#!/usr/bin/env bash
# PostToolUse hook: format the edited .py file with black, then hand pylint's findings back to Claude.
f=$(jq -r '.tool_input.file_path // .tool_response.filePath // empty')
[[ "$f" == *.py && -f "$f" ]] || exit 0
root=$(realpath "${CLAUDE_PROJECT_DIR:-.}")
# Only lint files inside this repository (scratch files elsewhere are left alone).
[[ "$(realpath "$f")" == "$root"/* ]] || exit 0
cd "$root" || exit 0

report=""
if ! fmt=$(poetry run black -q "$f" 2>&1); then
  report+="black failed on $f:"$'\n'"$fmt"$'\n'
fi
lint=$(poetry run pylint --score=n "$f" 2>&1)
[ -n "$lint" ] && report+="pylint $f:"$'\n'"$lint"

[ -z "$report" ] && exit 0
jq -n --arg ctx "$report" '{hookSpecificOutput: {hookEventName: "PostToolUse", additionalContext: $ctx}}'
