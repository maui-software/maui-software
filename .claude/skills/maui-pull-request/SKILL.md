---
name: maui-pull-request
description:
  How to take a change in maui-software from a branch to a merge - one small
  pull request per task, the checks to run before the push, the texts to update,
  CI, Codacy and CodeRabbit, and what needs the authorization of the maintainer.
  Use before opening, updating or merging a pull request, and when working on a
  task of the development plan (review/12-plano.md).
---

# A pull request, from the branch to the merge

## What needs a "yes" from the maintainer

Ask before you merge, create a tag or a release, publish to PyPI, change a
GitHub setting, delete files or branches, or push to `main` or `development`.
You can push a feature branch and open a draft PR without asking. An
authorization is for what it says: a "yes" to one merge is not a "yes" to the
next one.

Never write a key, an e-mail or other personal data in a file, a commit or a PR.
The key of Xeno-canto stays in the variable `XENO_CANTO_API_KEY`. Do not run the
network tests.

## 1. Start

- One small PR per task, in a branch from an updated `development`.
- For a task of `review/12-plano.md`, read its text there and the findings that
  it names (`LOG-E03`, for example) in the other files of `review/`.
- Confirm each finding in the code before fixing it. If `review/` is wrong,
  correct it in the same PR, and say it in the PR and to the maintainer.

## 2. Change

- Write a failing test first. Its name has the ID of the finding:
  `test_LOG_E03_counts_each_day_once`.
- For a public function, follow the `maui-public-api` skill. For anything
  visual, follow the `maui-design` skill.
- Tell the maintainer when a public name or a default changes. It also affects
  the `maui-software-examples` and `maui-software-ui` repositories.
- Update `CHANGELOG.md` if a user can see the change.

Code, docstrings, commits and PRs are in English, and `review/` is in
Portuguese. Format the Markdown, except `README.md` and `CONTRIBUTING.md`, with
`npx --yes prettier@3 --prose-wrap always --print-width 80 --write <file>`.

## 3. Check before the push

```bash
bash .claude/skills/maui-pull-request/scripts/check_all.sh
```

It runs what CI runs: lint, the tests in three environments, the wheel and the
docs. Then look at `git status` and `git diff --stat`. A file with every line
changed has the wrong line endings (they are LF). Add files by name, and leave
out the ones you did not create. After a merge with conflicts, search for
`<<<<<<<` before the commit.

## 4. Open the PR, as a draft

1. Commit, with a `Co-Authored-By` trailer that names the AI model, and push.
2. `gh pr create --draft --base development`. The text says what changed and
   why, what the user will notice, the limits, and the checks that you ran with
   their results.
3. Add the entry to `AI_USAGE.md` with the number of the PR
   (`maui-ai-disclosure` skill), check it with
   `bash .github/scripts/check_ai_usage.sh development <number>`, and push.

To change the text later, if `gh pr edit` fails, use
`gh api -X PATCH repos/maui-software/maui-software/pulls/<number> -F body=@file.md`.

## 5. Reviews

```bash
bash .claude/skills/maui-pull-request/scripts/pr_status.sh <number>
```

It shows CI, Codacy, CodeRabbit and the open threads.

- **CI:** read the log of a failed job (`gh run view --log-failed`) and fix the
  cause. A macOS job that GitHub cancelled can run again:
  `gh run rerun <id> --failed`.
- **Codacy:** it accepts no new issue. To list them, add `/issues?status=new` to
  the address in the script.
- **CodeRabbit:** it does not review drafts by itself. Comment
  `@coderabbitai review`. It has to read the last commit, so ask again after a
  push. It has a limit of about one review every 30 to 40 minutes, so ask again
  later.
- **Threads:** check if each comment is right. Fix it, or explain why not,
  answer in the thread, and only then resolve it:

  ```bash
  gh api repos/maui-software/maui-software/pulls/<number>/comments/<comment>/replies -f body="Fixed in <commit>: ..."
  gh api graphql -f query='mutation { resolveReviewThread(input: {threadId: "<thread>"}) { thread { isResolved } } }'
  ```

## 6. Merge

Mark the PR as ready first, `gh pr ready <number>`, because it starts a check
again. If you merge at once, that check runs after the merge and fails.

Merge only when `pr_status.sh` says "Ready" for the last commit **and** the
maintainer authorized it. Run the status in a separate step, and stop if it
fails.

```bash
gh pr merge <number> --merge --admin
gh pr view <number> --json state   # MERGED
```

`--admin` is there because the branch asks for an approval that the maintainer
cannot give to their own PR. It also skips failed checks, so never use it to go
around one.

Then update `development` and the branches that depend on it. Report the results
as they are: what passed, what failed and what you did not check.
