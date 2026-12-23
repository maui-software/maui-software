#!/usr/bin/env bash
# Fails when a pull request does not record its AI usage in AI_USAGE.md.
# Usage: check_ai_usage.sh <base-branch> <pr-number>
# The PR must change AI_USAGE.md, and at least one added line must mention "#<pr-number>".
# See AGENTS.md ("AI usage declaration") and .claude/skills/maui-ai-disclosure/SKILL.md.
set -euo pipefail

base="${1:?base branch required}"
pr="${2:?pull request number required}"
file="AI_USAGE.md"
range="origin/${base}...HEAD"

if [[ ! -f "$file" ]]; then
  echo "::error::${file} is missing from the repository root."
  exit 1
fi

changed=$(git diff --name-only "$range")
if ! grep -qx "$file" <<<"$changed"; then
  echo "::error file=${file}::This pull request does not update ${file}. Every merge into ${base} must add a Log entry for this PR (#${pr}): AI tools and model IDs, files, nature, extent and human review, or 'No generative AI was used'. See AGENTS.md."
  exit 1
fi

# Added lines only; read into a variable so grep -q cannot cut the pipe short.
added=$(git diff -U0 "$range" -- "$file" | sed -n '/^+++/d; /^+/p')
if ! grep -Eq "#${pr}([^0-9]|$)" <<<"$added"; then
  echo "::error file=${file}::${file} changed, but no added line mentions this pull request as #${pr}. Put '#${pr}' in the first line of the new Log entry (or in the release line for a development -> main PR)."
  exit 1
fi

echo "${file} has an entry for #${pr}."
