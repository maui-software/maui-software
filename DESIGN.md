# The look of maui

Everything that maui shows or writes has the same look: reports, HTML pages, PDF
files and, over time, the plots and the web interface. This file has the rules,
and `maui/data/design/` has the values, ready to use. People and AI agents that
change something visual start here.

## Files

| File                                                                 | What it is                                                                            |
| -------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| [`maui/data/design/tokens.json`](maui/data/design/tokens.json)       | The values: colors, fonts, spaces and sizes, in the format of the Design Tokens group |
| [`maui/data/design/tokens.css`](maui/data/design/tokens.css)         | The same values as CSS variables, `--maui-<group>-<name>`                             |
| [`maui/data/design/page.css`](maui/data/design/page.css)             | The components of an HTML page: header, stripe, numbers, sections, figures            |
| [`maui/data/design/page.js`](maui/data/design/page.js)               | What the plots of a page need on a touch screen                                       |
| [`maui/data/design/logo_white.svg`](maui/data/design/logo_white.svg) | The logo for a navy background                                                        |
| [`maui/_design.py`](maui/_design.py)                                 | The same values for Python: `COLORS`, `CHART_COLORS`, `plot_layout()`, `read_css()`   |
| [`check_html.py`](.claude/skills/maui-design/scripts/check_html.py)  | Checks a page on a phone, a tablet and a desktop                                      |
| [`tests/test_design.py`](tests/test_design.py)                       | Checks the contrast, the color blindness and that the two token files agree           |

To change a value, change it in `tokens.json` and `tokens.css`, and run the
tests. Never write a color in the code: use a token.

[`maui/eda/_report.py`](maui/eda/_report.py) uses all of it, for HTML and PDF.
Use it as an example.

## Brand

The four brand colors come from the letterhead of the first maui report. In a
stripe, they are always in this order, in equal parts.

| Token   | Value     | Use                                                                           |
| ------- | --------- | ----------------------------------------------------------------------------- |
| `navy`  | `#1b407f` | Header, headings and main numbers                                             |
| `blue`  | `#1b76db` | Accents: the rule above a card or below a heading, links, plots of one series |
| `olive` | `#73911b` | Color blocks and plots                                                        |
| `lime`  | `#92b706` | Color blocks and plots. Never text on white: the contrast is only 2.3:1       |

- **Logo:** in white, on navy. The color logo in `maui/data/logo/` has other
  colors (`#272f51` and `#1cbd9f`). Use it only on white, where there are no
  color blocks, and never take colors from it.
- **The logo of someone else**, such as the institution of the user, goes next
  to the title, never in the navy header.
- **Text** is `text`, or `text-muted` for labels, dates and notes. Text on navy
  or blue is white.

## Layout

- White page, with a lot of space. Color is in the header, the stripe and the
  thin rules, not behind the content.
- Order: header with the logo, stripe, title, date, one short paragraph, the
  numbers, and then numbered sections.
- The main numbers are cards (`maui-numbers`): a small label and a large value,
  with a blue rule on top. Do not use a table with borders for them.
- No shadows, gradients, rounded boxes or icons for decoration.
- **PDF:** A4 and Helvetica, or DejaVu if the text has letters that Helvetica
  does not. The cover has the blocks of the four colors, and the other pages
  have the stripe. The text of a plot has about 8 pt on the page.

## Plots

- Use `maui._design.plot_layout()` and `CHART_COLORS`.
- **One series:** blue. **Categories:** `CHART_COLORS`, always in that order.
  The four brand colors come first.
- When color shows the categories, each one has the same color in every plot of
  the page. If the axis already has their names, as in the box plots, the plot
  is one series, in blue.
- There are eight colors. With more categories, show the largest seven and put
  the rest in "(other)", in gray. Never repeat a color. Rows without a category
  are "(missing)", in light gray.
- Lime has little contrast with white, so a plot that uses it also writes the
  values, or shows them on hover, and has a white line between the parts of a
  wide bar. Thin bars, such as one per day, have no line: on a phone it would
  make their colors pale. Navy is darker than a fill should be, which is
  accepted because it is a brand color.
- The title goes outside the plot, as text of the page (`h3`), so it wraps on a
  phone. It says what the plot shows: "Recordings per day, by site".
- The legend is above the plot, horizontal, without a title.
- Axes have units. Leave out the title of an axis of dates or categories.
- Long names lose their middle, not their end, because names of sites often end
  with a number.

## HTML pages

**Every HTML page must look good on a phone and on a desktop.** This is a
requirement, for reports, documentation, prototypes and anything else.

1. Start from `page.css`, which is written for a phone first. Put the style
   sheet, the script and the images inside the page, so that it is one file that
   works without internet.
2. Have `<meta name="viewport" content="width=device-width, initial-scale=1">`,
   a `lang` and a `title`.
3. Nothing is wider than the screen: no horizontal scroll at 360 px.
4. Text has 11 px or more in plots, and 14 px or more in the page.
5. Plots are responsive, and a finger on a plot scrolls the page (`page.js`).
6. Nothing depends only on hover or on color.
7. Text that comes from the data, such as the name of a site, is escaped.
8. Check it, and look at the screenshots:

   ```bash
   uvx --with playwright python .claude/skills/maui-design/scripts/check_html.py page.html screenshots/
   ```

   Try it with long names, many categories and missing values too.
