#!/usr/bin/env bash
# Says if a pull request is ready to merge: CI, Codacy, CodeRabbit and open threads.
# Usage: pr_status.sh <pr-number>
# Exit code: 0 ready, 1 something to fix or answer, 2 something still running or missing.
# It only reads. Needs gh (logged in), jq and curl.
set -euo pipefail

pr=${1:?pull request number required}
repo=maui-software/maui-software
problem=0
waiting=0

checks=$(gh pr checks "$pr" --repo "$repo" --json name,bucket 2>/dev/null) || true
[[ -n $checks ]] || checks='[]'
bad=$(jq -r '[.[] | select(.bucket == "fail" or .bucket == "cancel") | .name] | join(", ")' <<<"$checks")
pending=$(jq '[.[] | select(.bucket == "pending")] | length' <<<"$checks")
total=$(jq length <<<"$checks")
echo "CI: $total checks, $pending running, failed or cancelled: ${bad:-none}"
[[ -z $bad ]] || problem=1
[[ $pending == 0 && $total != 0 ]] || waiting=1

head=$(gh pr view "$pr" --repo "$repo" --json headRefOid --jq .headRefOid)
codacy=$(curl -sf "https://app.codacy.com/api/v3/analysis/organizations/gh/maui-software/repositories/maui-software/pull-requests/$pr") || codacy='{}'
if [[ $(jq -r '"\(.pullRequest.headCommitSha) \(.isAnalysing)"' <<<"$codacy") == "$head false" ]]; then
  new=$(jq -r '.newIssues // 0' <<<"$codacy")
  echo "Codacy: $new new issues"
  [[ $new == 0 ]] || problem=1
else
  echo "Codacy: no result for the last commit yet"
  waiting=1
fi

# shellcheck disable=SC2016 # the $ are GraphQL variables
threads=$(gh api graphql --paginate -F pr="$pr" -f query='
  query($pr: Int!, $endCursor: String) {
    repository(owner: "maui-software", name: "maui-software") {
      pullRequest(number: $pr) {
        reviewThreads(first: 100, after: $endCursor) {
          pageInfo { hasNextPage endCursor }
          nodes { id isResolved path line comments(first: 1) { nodes { databaseId } } }
        }
      }
    }
  }' --jq '.data.repository.pullRequest.reviewThreads.nodes[] | select(.isResolved | not)
    | "  \(.path):\(.line) thread \(.id) comment \(.comments.nodes[0].databaseId)"')
echo "Open review threads: $(grep -c . <<<"$threads" || true)"
if [[ -n $threads ]]; then
  echo "$threads"
  problem=1
fi

# CodeRabbit writes a review, or a comment when it has nothing to say. Both name the
# commit that it read. Its answers in the threads are reviews without a body.
read_commits=$(
  gh api --paginate "repos/$repo/pulls/$pr/reviews" \
    --jq '.[] | select(.user.login == "coderabbitai[bot]" and .body != "") | .commit_id'
  gh pr view "$pr" --repo "$repo" --json comments --jq '.comments[]
    | select(.author.login == "coderabbitai" and (.body | test("No actionable comments"))) | .body'
)
if grep -q "$head" <<<"$read_commits"; then
  echo "CodeRabbit: reviewed the last commit"
else
  echo "CodeRabbit: $([[ -n $read_commits ]] && echo "reviewed only an earlier commit" || echo "no review yet")"
  waiting=1
fi

if [[ $problem == 1 ]]; then exit 1; fi
if [[ $waiting == 1 ]]; then exit 2; fi
echo "Ready. Merging still needs the authorization of the maintainer."
