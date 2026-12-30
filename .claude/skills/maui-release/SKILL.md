---
name: maui-release
description:
  Prepare a new maui-software release (version bump, development → main merge
  that deploys the docs, tag and GitHub release that publishes to PyPI). Use
  when the user asks to release, publish, bump the version, cut a new version or
  ship maui to PyPI.
---

# Releasing maui-software

Two workflows ship a release, on different triggers:

- `publish_pypi.yml` builds with Poetry and uploads to PyPI. It runs when the
  GitHub release is published, only for `v*` tags. Before uploading it fails if
  the tag is not `v` + the version in `pyproject.toml` and
  `docs/source/conf.py`, and runs `.github/scripts/smoke_test_wheel.sh`
  (`twine check`, wheel contents, clean install and imports). The `package` job
  of `tests.yml` runs the same checks on every PR, so they should already pass.
  The upload uses PyPI Trusted Publishing: the PyPI project must list this
  repository, the workflow `publish_pypi.yml` and the environment `pypi` as a
  trusted publisher. If the `publish` job fails with `invalid-publisher`, ask
  the maintainer to check that setting, then re-run the job.
- `documentation.yml` builds the Sphinx docs and pushes them to GitHub Pages. It
  runs on pushes and pull requests to `main` (and by hand, `workflow_dispatch`),
  not on the release. Merging `development` into `main` builds and deploys the
  docs; publishing the release does not start another docs build.

A version already on PyPI can't be uploaded again. Only project admins can
create releases.

Confirm the new version number with the user before changing anything. Each step
after the version bump is outward-facing (push, PR, tag, release), so ask before
each one.

## 1. Pre-flight on `development`

```bash
git checkout development && git pull
git status                          # must be clean
poetry run pytest                   # whole suite green
poetry check --lock                 # pyproject and lock agree
cd docs && make clean-generated-rst clean html && cd ..   # docs build locally
```

## 1b. AI usage declaration is complete

Follow part A.4 of `.claude/skills/maui-ai-disclosure/SKILL.md`:

- every PR merged into `development` since the last tag has an entry in
  `AI_USAGE.md`, except Dependabot's version-bump PRs (the CI check skips them);
- the Current summary matches the Log;
- add the line
  `Release X.Y.Z (PR #<number> development → main): entries <first>…<last>` at
  the top of the Log, after opening the release PR. The `ai_usage.yml` check
  needs the release PR's number.

```bash
git log --merges --format='%h %s' $(git describe --tags --abbrev=0)..development
```

If an entry is missing, stop and ask the user. Do not release with gaps, because
the tag's `AI_USAGE.md` is what papers cite.

## 2. Bump the version in both files

- `pyproject.toml`: `version = "X.Y.Z"` under `[project]`
- `docs/source/conf.py`: both `release = 'X.Y.Z'` and `version = 'X.Y.Z'`

```bash
grep -n '^version' pyproject.toml; grep -nE '^(release|version) =' docs/source/conf.py
```

Commit on `development`, for example `bump version to X.Y.Z`, and push.

## 3. Merge `development` into `main`

Open a PR from `development` to `main`. The `main_pr_from_dev.yml` check rejects
PRs from any other branch. Wait for the `tests.yml` run to pass, then merge.

## 4. Tag and release from `main`

```bash
git checkout main && git pull
gh release create vX.Y.Z --target main --title "vX.Y.Z" --generate-notes
```

Tags follow the `vX.Y.Z` format, for example `v0.2.7`.

## 5. Confirm

```bash
gh run list --workflow=publish_pypi.yml --limit 1
gh run list --workflow=documentation.yml --branch main --limit 1   # the run from the merge into main
```

Both runs must succeed. Check the new version at
<https://pypi.org/project/maui-software/>.
