"""The summary report of a set of recordings, as an HTML page or a PDF file."""

import base64
import html
import mimetypes
import tempfile
import time
import warnings
from collections.abc import Iterator, Sequence
from os import PathLike
from pathlib import Path
from typing import Literal

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from maui.eda.eda import (
    _read_days,
    _require_report_extra,
    daily_distribution_analysis,
    duration_analysis,
    duration_distribution,
    stacked_bar_analysis,
)
from maui.errors import MauiWarning
from maui.schema import DATE, DURATION, _require_columns

# Title and figures of each section.
_Sections = list[tuple[str, list[go.Figure]]]

_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body {{ font-family: system-ui, sans-serif; color: #222; background: #fff;
  max-width: 1000px; margin: 0 auto; padding: 24px 16px; }}
.logo {{ max-width: 240px; max-height: 120px; }}
h1 {{ margin-bottom: 4px; }}
h2 {{ margin-top: 40px; border-bottom: 1px solid #ccc; padding-bottom: 4px; }}
.note {{ color: #595959; }}
dl {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 12px; }}
dl div {{ border: 1px solid #ccc; border-radius: 6px; padding: 12px; }}
dt {{ color: #595959; }}
dd {{ margin: 4px 0 0; font-size: 1.4em; overflow-wrap: anywhere; }}
@media print {{ .figure {{ break-inside: avoid; }} }}
</style>
</head>
<body>
{body}
</body>
</html>
"""


def _format_duration(seconds: float) -> str:
    """Return a duration in the unit that suits its size."""
    if pd.isna(seconds):
        return "unknown"
    if seconds < 60:
        return f"{seconds:.3g} s"
    if seconds < 3600:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:,.1f} h"


def _summarize(
    df: pd.DataFrame, days: pd.Series, categories: Sequence[str], duration_column: str
) -> dict[str, str]:
    """Return the numbers at the top of the report: label to text."""
    durations = df[duration_column]
    summary = {"Recordings": f"{len(df):,}", "Days": f"{days.nunique():,}"}
    if days.notna().any():
        summary["First day"] = f"{days.min():%Y-%m-%d}"
        summary["Last day"] = f"{days.max():%Y-%m-%d}"
    summary["Total duration"] = _format_duration(durations.sum(min_count=1))
    summary["Mean duration"] = _format_duration(durations.mean())
    for column in categories:
        summary[f"Values of {column}"] = f"{df[column].nunique():,}"
    for label, missing in {"date": days, "duration": durations}.items():
        if missing.isna().any():
            summary[f"Without a valid {label}"] = f"{missing.isna().sum():,}"
    return summary


def _make_sections(
    df: pd.DataFrame,
    dated: pd.DataFrame,
    categories: Sequence[str],
    date_column: str,
    duration_column: str,
) -> _Sections:
    """Return the sections of the report. `dated` has the rows with a valid date."""
    sections: _Sections = [
        (
            "Overview",
            [
                daily_distribution_analysis(dated, date_column, None, show_plot=False),
                duration_distribution(
                    df, show_plot=False, duration_column=duration_column
                ),
            ],
        )
    ]
    for i, column in enumerate(categories):
        # Each category is divided by the next one.
        other = categories[(i + 1) % len(categories)] if len(categories) > 1 else None
        figures = [
            stacked_bar_analysis(df, column, other, show_plot=False),
            duration_analysis(df, column, duration_column, show_plot=False),
            daily_distribution_analysis(dated, date_column, column, show_plot=False),
        ]
        sections.append((f"By {column}", figures))
    return sections


def _write_html(
    path: Path,
    title: str,
    logo: Path | None,
    summary: dict[str, str],
    sections: _Sections,
    include_plotlyjs: bool | str,
) -> None:
    """Write the report as one HTML file."""

    def body() -> Iterator[str]:
        if logo is not None:
            kind = mimetypes.guess_type(logo.name)[0]
            data = base64.b64encode(logo.read_bytes()).decode()
            yield f'<img class="logo" alt="" src="data:{kind};base64,{data}">'
        yield f"<h1>{html.escape(title)}</h1>"
        yield f'<p class="note">{time.strftime("%Y-%m-%d")}</p>'
        yield "<dl>"
        for label, value in summary.items():
            yield f"<div><dt>{html.escape(label)}</dt><dd>{html.escape(value)}</dd></div>"
        yield "</dl>"
        # Only the first figure brings plotly.js.
        script: bool | str = include_plotlyjs
        for heading, figures in sections:
            yield f"<h2>{html.escape(heading)}</h2>"
            for figure in figures:
                plot = pio.to_html(
                    figure,
                    config={"responsive": True},
                    full_html=False,
                    include_plotlyjs=script,
                    default_height=420,
                )
                yield f'<div class="figure">{plot}</div>'
                script = False
        yield '<p class="note">Generated by maui-software</p>'

    page = _PAGE.format(title=html.escape(title), body="\n".join(body()))
    path.write_text(page, encoding="utf-8")


def _write_pdf(
    path: Path,
    title: str,
    logo: Path | None,
    summary: dict[str, str],
    sections: _Sections,
) -> None:
    """Write the report as a PDF file."""
    # They are in the `report` extra.
    import matplotlib
    from fpdf import FPDF

    class Report(FPDF):
        """A PDF with the number of each page."""

        def footer(self) -> None:
            """Write the number of the page."""
            self.set_y(-15)
            self.set_font("DejaVu", size=8)
            self.set_text_color(89)
            self.cell(
                0, 10, f"Generated by maui-software - Page {self.page_no()}", align="C"
            )
            self.set_text_color(0)

    pdf = Report()
    # The fonts of PDF readers have no accents outside Latin-1. matplotlib, which
    # scikit-maad installs, comes with DejaVu, which has most alphabets.
    fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    pdf.add_font("DejaVu", fname=fonts / "DejaVuSans.ttf")
    pdf.add_font("DejaVu", style="B", fname=fonts / "DejaVuSans-Bold.ttf")
    pdf.set_title(title)

    def write(text: str, size: int, style: Literal["", "B"] = "") -> None:
        pdf.set_font("DejaVu", style=style, size=size)
        pdf.multi_cell(0, size * 0.5, text, align="L", new_x="LMARGIN", new_y="NEXT")

    pdf.add_page()
    if logo is not None:
        pdf.image(logo, h=25)
        pdf.ln(5)
    write(title, 20, "B")
    write(time.strftime("%Y-%m-%d"), 11)
    pdf.ln(5)
    pdf.set_font("DejaVu", size=11)
    with pdf.table(first_row_as_headings=False, line_height=8) as table:
        for row in summary.items():
            table.row(row)

    figures = [figure for _, group in sections for figure in group]
    with tempfile.TemporaryDirectory() as directory:
        images = [Path(directory) / f"{i}.png" for i in range(len(figures))]
        # One call for all the images, so Chrome starts only once.
        # At this width, the text of the plots is about 8 pt on the page.
        pio.write_images(figures, images, width=800, height=330, scale=2.5)
        remaining = iter(images)
        for heading, group in sections:
            pdf.add_page()
            write(heading, 14, "B")
            for _ in group:
                pdf.ln(4)
                pdf.image(next(remaining), w=pdf.epw)
    pdf.output(path)


def summary_report(
    df: pd.DataFrame,
    path: str | PathLike[str],
    categories: Sequence[str] = (),
    title: str = "Summary of the recordings",
    logo: str | PathLike[str] | None = None,
    format: Literal["html", "pdf"] = "html",  # pylint: disable=redefined-builtin
    *,
    date_column: str = DATE,
    duration_column: str = DURATION,
    include_plotlyjs: Literal[True, "cdn"] = True,
) -> Path:
    """
    Write a report with the numbers and the main plots of a set of recordings.

    It has the number of recordings and of days, the durations, and the recordings
    of each day. For each column of `categories`, it also has the number of
    recordings, the durations and the recordings of each day by category. It works
    with any format of file name.

    Parameters
    ----------
    df : pandas.DataFrame
        One row per recording, such as the table that
        :func:`maui.io.get_audio_info` returns with ``store_duration=True``.
    path : str or path-like
        The file to write. Its extension must be the one of `format`.
    categories : sequence of str, optional
        Columns to divide the recordings by, such as the site. Without them, the
        report has only the plots of all the recordings.
    title : str, default "Summary of the recordings"
        Title of the report.
    logo : str or path-like, optional
        Image file to show above the title.
    format : {"html", "pdf"}, default "html"
        "html" writes one page with interactive plots, which opens in any browser.
        "pdf" needs the `report` extra (``pip install "maui-software[report]"``)
        and Google Chrome or Chromium. Without Chrome, the ``plotly_get_chrome``
        command installs one.
    date_column : str, default "date"
        Column with the date, or the date and time, of each recording.
    duration_column : str, default "duration"
        Column with the durations, in seconds.
    include_plotlyjs : {True, "cdn"}, default True
        With True, the HTML page works without internet, and has about 5 MB more.
        With "cdn", the page downloads plotly.js when it opens.

    Returns
    -------
    pathlib.Path
        The file that was written.

    Raises
    ------
    SchemaError
        If `df` does not have one of the columns.
    ValueError
        If `df` has no rows, `format` or `include_plotlyjs` is not valid, the
        extension of `path` is not the one of `format`, or `logo` is not an image.
    ImportError
        If the report is a PDF and the `report` extra is not installed.
    RuntimeError
        If the report is a PDF and there is no Chrome or Chromium.

    Warns
    -----
    MauiWarning
        If some dates are missing or not valid. These recordings are not in the
        plots of the days.

    Examples
    --------
    >>> from maui import eda, io
    >>> df = io.get_audio_info(
    ...     "recordings", store_duration=True, format_name="SONG_METER"
    ... )  # doctest: +SKIP
    >>> eda.summary_report(df, "report.html", categories=["site"])  # doctest: +SKIP
    """
    path = Path(path)
    logo = None if logo is None else Path(logo)
    categories = list(dict.fromkeys(categories))
    _check_arguments(path, logo, format, include_plotlyjs)
    _require_columns(df, [date_column, duration_column, *categories])
    if df.empty:
        raise ValueError("The DataFrame has no recordings.")
    if format == "pdf":
        _require_report_extra()  # Checked before the plots, which can take long.

    days = pd.Series(_read_days(df[date_column]), index=df.index)
    if days.isna().any():
        warnings.warn(
            f"{days.isna().sum()} of {len(df)} recordings have no valid date. They "
            "are not in the plots of the days.",
            MauiWarning,
            stacklevel=2,
        )
    summary = _summarize(df, days, categories, duration_column)
    dated = df[days.notna()]
    sections = _make_sections(df, dated, categories, date_column, duration_column)
    if format == "pdf":
        _write_pdf(path, title, logo, summary, sections)
    else:
        _write_html(path, title, logo, summary, sections, include_plotlyjs)
    return path


def _check_arguments(
    path: Path, logo: Path | None, file_format: str, include_plotlyjs: bool | str
) -> None:
    """Raise a ValueError if an argument of `summary_report` is not valid."""
    if file_format not in ("html", "pdf"):
        raise ValueError(f'format must be "html" or "pdf", not {file_format!r}.')
    if path.suffix.lower() != f".{file_format}":
        raise ValueError(
            f"The report is a {file_format} file, so path must end in "
            f".{file_format}: {path}"
        )
    if include_plotlyjs is not True and include_plotlyjs != "cdn":
        raise ValueError('include_plotlyjs must be True or "cdn".')
    if logo is not None:
        kind = mimetypes.guess_type(logo.name)[0] or ""
        if not kind.startswith("image/"):
            raise ValueError(f"logo must be an image file: {logo}")
