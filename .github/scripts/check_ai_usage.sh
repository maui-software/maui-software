#!/usr/bin/env bash
# Fails when a pull request does not record its AI usage in AI_USAGE.md.
# Usage: check_ai_usage.sh <base-branch> <pr-number>
# The PR must change AI_USAGE.md and add a Log entry (or release line) naming "#<pr-number>".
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

# Line range of the Log section in the new file: from "## Log" to the line
# before the next "## " heading (or the end of the file).
read -r log_start log_end < <(awk '
  inlog && /^## / { print start, NR - 1; found = 1; exit }
  /^## Log$/ { inlog = 1; start = NR }
  END { if (inlog && !found) print start, NR }' "$file") || true
if [[ -z "${log_start:-}" ]]; then
  echo "::error file=${file}::${file} has no '## Log' section."
  exit 1
fi

# Added lines that fall inside the Log section, as "<new line number>\t<text>".
# New-file line numbers come from the -U0 hunk headers ("@@ -a,b +c,d @@");
# "+ 0" makes them numbers, or awk would compare "61" <= "226" as strings.
# Read into a variable so grep -q cannot cut a pipe short.
added=$(git diff -U0 "$range" -- "$file" | awk -v s="$log_start" -v e="$log_end" '
  /^@@/ { match($0, /\+[0-9]+/); n = substr($0, RSTART + 1, RLENGTH - 1) + 0; hunk = 1; next }
  !hunk { next }
  /^\+/ { if (n >= s && n <= e) print n "\t" substr($0, 2); n++ }')
# The number must sit where the Log format puts it: the first line of a new
# entry, right after its new "### " heading (only added blank lines in between,
# so an unchanged line breaks the chain), or the release line ("Release X.Y.Z (PR #N development → main): ...").
entry="^- [*][*]Pull request / branch:[*][*] #${pr}([^0-9]|$)"
release="^Release [^ ]+ [(]PR #${pr}([^0-9]|$)"
found=$(awk -F '\t' -v entry="$entry" -v release="$release" '
  { line = substr($0, length($1) + 2) }
  $1 != prev + 1 { heading = 0 }
  { prev = $1 }
  line ~ release { ok = 1 }
  line ~ /^### / { heading = 1; next }
  line ~ /^[[:space:]]*$/ { next }
  { if (heading && line ~ entry) ok = 1; heading = 0 }
  END { print ok + 0 }' <<<"$added")
if [[ "$found" != 1 ]]; then
  echo "::error file=${file}::${file} changed, but no new entry under '## Log' names this pull request. Start the entry with '- **Pull request / branch:** #${pr}, <branch>' (or, for a development -> main PR, add the line 'Release X.Y.Z (PR #${pr} development → main): ...' at the top of the Log). A mention of #${pr} elsewhere does not count."
  exit 1
fi

echo "${file} has an entry for #${pr}."
