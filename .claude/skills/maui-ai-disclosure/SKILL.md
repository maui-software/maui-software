---
name: maui-ai-disclosure
description: Keep the maui-software AI usage declaration (AI_USAGE.md) current and write AI-use statements for papers, theses and grant reports. Use before opening, updating or merging any pull request into development or main (every merge must update AI_USAGE.md, even when no AI was used), when preparing a release, and whenever someone asks for an AI disclosure, AI declaration, "declaração de uso de IA", an AI statement for a journal (JOSS, Elsevier, Springer Nature, IEEE, ACM, Wiley, SciELO) or for CNPq/FAPESP.
---

# AI usage declaration for maui-software

maui-software is academic research software. Papers that use or describe it must
declare how generative AI was used, both in the software and in the paper.
`AI_USAGE.md` at the repository root is the single record that those statements
are built from. It is only useful if it is complete, so:

> **Every pull request merged into `development` or `main` updates `AI_USAGE.md`
> in the same PR.** A PR with no AI involvement still gets an entry that says
> "No generative AI was used". The CI check `.github/workflows/ai_usage.yml`
> (script `.github/scripts/check_ai_usage.sh`) fails the PR when the file is
> unchanged, or when no new entry under **Log** starts with
> `- **Pull request / branch:** #<number>` right after its new `### ` heading (a
> development → main PR can add the release line instead).

There are two tasks:

- **A.** Update the record for a merge.
- **B.** Write a statement for a publication.

## A. Update `AI_USAGE.md` for a merge

Do this before asking for review, and again if the PR changes after review.

### 1. Collect the facts

```bash
BASE=development          # or main for a development → main PR
git log --format='%h %an | %s' $BASE..HEAD
git log --format='%h%n%b' $BASE..HEAD | grep -i -B1 'co-authored-by'   # AI co-author trailers
git diff --stat $BASE...HEAD
```

For each commit or area of the PR, record:

| Field           | What to write                                                                                                                                                                                                         |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Tools           | The product, the exact model name and ID (for example `Claude Opus 5.5 (claude-opus-5-5)`), the developer and the interface (CLI, IDE extension, web chat, review bot). Agents write their own model ID, not a guess. |
| Files / areas   | The modules, tests, docs or config touched with AI help                                                                                                                                                               |
| Nature          | code generation, refactoring, bug fixing, test writing, docstrings and docs, code review, data analysis, benchmark scripts, translation, text drafting or editing, research and literature search                     |
| Extent          | `none`, `minor` (small edits or suggestions), `substantial` (AI drafted a meaningful part, humans edited it) or `majority` (AI wrote most of it, humans reviewed it)                                                  |
| Human oversight | who directed the work, who made the design decisions and who reviewed it, using a role or the git author name, never an e-mail                                                                                        |
| Verification    | how the output was checked: tests run, benchmarks, manual review, comparison against reference results (for example maad outputs)                                                                                     |

**Ask the human** about anything an agent cannot know. Examples: AI tools they
used outside this session (Copilot, ChatGPT, an editor assistant), and
AI-written commits by other contributors. Do not assume "no AI" for work you did
not see.

### 2. Write the entry

- Add a new entry at the top of **Log**, using the same format as the existing
  entries. Its title is `YYYY-MM-DD · <PR title>`, and its first line is
  `- **Pull request / branch:** #<number>, <branch>`.
- **The PR number is needed for the CI check.** It only exists after the PR is
  opened, so open the PR (as a draft if you like), then commit the entry with
  the number. Running the check locally:
  `bash .github/scripts/check_ai_usage.sh development <number>` (after
  `git fetch origin`).
- Update **Current summary** and **Tools inventory** (the "last used" date, new
  tools and new model versions) if the picture changed.
- Move resolved items out of **Open items**, and add new unknowns there.
- If no AI was used, write a short entry with `Extent: none` and "No generative
  AI was used in this PR".

### 3. Rules

- Never invent a version, a date or an extent. Write `to be confirmed` and add
  an open item.
- No e-mails, tokens, API keys or private data. Do not paste prompts. A one-line
  summary of what was asked is enough. Full transcripts stay local.
- Keep entries factual and specific. JOSS reviewers reject "vague or evasive"
  disclosures.
- Commit `AI_USAGE.md` in the same PR. Commits made with AI keep their
  `Co-Authored-By` trailer, because that trailer is the evidence step 1 relies
  on.

### 4. At release time

`maui-release` calls this check. Every PR merged since the last tag has an entry
(except Dependabot's version-bump PRs, which the CI check skips), and the
**Current summary** matches the log. Add a line
`Release X.Y.Z (PR #<number> development → main): entries <first>…<last>` at the
top of the Log. The release PR's number satisfies the CI check.

## B. Write an AI statement for a paper, thesis or report

1. **Ask:**
   - Which venue (journal, conference, thesis program or funder report)?
   - Which language (PT or EN)?
   - What does the work cover? Separate three different uses:
     - **(a) AI used to develop maui itself**, the software the research relies
       on. Read it from `AI_USAGE.md`, filtered to the maui version that was
       used.
     - **(b) AI used in the research methods or data analysis** of the paper
       (for example an AI model applied to the recordings).
     - **(c) AI used to write, edit or translate the manuscript.**
   - The author must give you (b) and (c). They are not in this repository.
2. **Check the venue's current policy:** fetch the venue's author guidelines,
   because policies change. `references/venues.md` is a snapshot dated
   2026-12-23 with links; use it as a starting point, not as the final word.
3. **Place each part where the venue wants it.** The typical pattern:
   - (a) and (b) go in **Methods** (or "Software"), reproducibly: tool, model
     and version, developer, purpose and verification;
   - (c) goes in the venue's **AI declaration** section or in the
     Acknowledgements;
   - JOSS wants everything in one **"AI usage disclosure"** section.
4. **Draft from `references/templates.md`.** Every statement covers:
   - the tool and its version or model ID, and the developer;
   - the dates or period of use;
   - the purpose and the parts affected;
   - the extent;
   - that the humans reviewed, edited and validated the output and take full
     responsibility for it;
   - that the AI is not an author.
   - Add representative prompts only if the venue asks for them (Springer Nature
     lists "prompts"). Summarize them, and include no private data.
5. **Handle software versions precisely.** Cite the maui version used in the
   research. If AI involvement changed between versions, say which. Add a
   sentence pointing to `AI_USAGE.md` at that version's tag for the full record.
6. Hand the draft to the author with a short list of anything still marked
   `to be confirmed`. The author signs off. Never submit a statement for them.

## Files

- `AI_USAGE.md`: the record (repository root).
- `references/venues.md`: what each venue requires, with sources.
- `references/templates.md`: statement templates in Portuguese and English.
