---
name: maui-design
description:
  The maui look for anything visual - HTML pages, reports, PDFs, plots, the web
  interface. Use before creating or changing any page, report, plot style, color
  or logo in this repository. Every HTML page must work on phone and desktop,
  and this skill has the script that checks it.
---

# Making something visual for maui

Read [`DESIGN.md`](../../../DESIGN.md) first. It has the rules, and the files
with the values. Do not choose colors, fonts or layouts that are not there.

## Steps

1. **Start from what exists.** `maui/_design.py` in Python, `tokens.css` and
   `page.css` in a page. `maui/eda/_report.py` is the example.
2. **Write no new values.** If you need a color or a size that does not exist,
   add a token to `tokens.json` and `tokens.css`, and explain it in `DESIGN.md`.
3. **Run the tests:** `poetry run pytest tests/test_design.py`. They check the
   contrast of the texts and of the plots, color blindness, and that the files
   agree.
4. **For an HTML page, check it on every screen:**

   ```bash
   uvx --with playwright python .claude/skills/maui-design/scripts/check_html.py page.html screenshots/
   ```

   It needs Google Chrome. It fails for a page wider than the screen, small
   text, text that is cut, script errors, and plots that stop the finger from
   scrolling.

5. **Look at the result**, including `phone.png`, `tablet.png` and
   `desktop.png`. For a PDF, convert the pages to images:
   `pdftoppm -r 75 -png report.pdf page`. Look for text on top of text, names
   that are cut, empty spaces and small letters.
6. **Try hard data:** 20 categories with long names, missing values, accents,
   one recording.
7. **Show it to the maintainer before merging.** Passing checks do not mean that
   it looks right. The look is their decision.
