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
from typing import Any, Literal

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from maui._columns import _label_groups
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

# The package is always a directory: matplotlib and plotly also need it.
_MAUI_LOGO = Path(__file__).parent.parent / "data" / "logo_white.svg"

# Title and figures of each section.
_Sections = list[tuple[str, list[go.Figure]]]

# The colors of the maui logo, and two between them.
_NAVY = "#272f51"
_TEAL = "#1cbd9f"
_DARK_TEAL = "#12977f"
_BLUE = "#4656b0"
_STRIPE = (_NAVY, _BLUE, _DARK_TEAL, _TEAL)
_GRAY = "#5b6178"

# Colors of the categories, in this order. Neighbors are easy to tell apart, also
# with color blindness, and all have a contrast of 3:1 with white.
_CATEGORY_COLORS = (
    _DARK_TEAL,
    _BLUE,
    "#cc7a1a",
    "#b04a8f",
    "#7d9b1e",
    "#3b92d6",
    "#c8503f",
    "#8468c9",
)
_OTHER = "(other)"
_DAY = "(day)"  # a name that no column of the user has

_INTRODUCTION = (
    "An overview of this set of recordings: how many there are, when they were made "
    "and how long they are. It comes from their metadata, not from their sound."
)

_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body {{ font-family: "Helvetica Neue", Arial, sans-serif; color: {navy};
  background: #fff; margin: 0; line-height: 1.5; }}
.band {{ background: {navy}; padding: 20px 16px; }}
.band img {{ display: block; height: 110px; max-width: 1000px; margin: 0 auto;
  object-position: left; object-fit: contain; width: 100%; }}
.stripe {{ height: 8px; background: linear-gradient(to right, {stripe}); }}
main {{ max-width: 1000px; margin: 0 auto; padding: 24px 16px; }}
.logo {{ float: right; max-width: 200px; max-height: 90px; margin-left: 16px; }}
h1 {{ margin: 0; font-size: 2em; line-height: 1.2; overflow-wrap: anywhere; }}
h2 {{ margin: 48px 0 8px; border-bottom: 3px solid {teal}; padding-bottom: 6px; }}
.note {{ color: {gray}; }}
dl {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 16px; clear: both; }}
dl div {{ border-top: 3px solid {teal}; background: #f4f6f9; padding: 10px 12px; }}
dt {{ color: {gray}; font-size: 0.85em; }}
dd {{ margin: 2px 0 0; font-size: 1.5em; font-weight: bold; }}
@media print {{ * {{ print-color-adjust: exact; }}
  .figure {{ break-inside: avoid; }} }}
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


def _color_groups(values: pd.Series) -> tuple[pd.Series, dict[str, str]]:
    """Return the group of each value and the color of each group.

    The largest groups have a color each. If there are more groups than colors, the
    smallest ones are together in one.
    """
    labels = pd.Series(_label_groups(values), index=values.index)
    missing = labels[values.isna()].unique().tolist()
    counts = labels[values.notna()].value_counts()
    largest = counts.index[counts > 0].tolist()
    if len(largest) > len(_CATEGORY_COLORS):
        largest = largest[: len(_CATEGORY_COLORS) - 1]
    colors = dict(zip(largest, _CATEGORY_COLORS, strict=False))
    groups = labels.astype(object).where(labels.isin([*largest, *missing]), _OTHER)
    if (groups == _OTHER).any():
        colors.setdefault(_OTHER, "#8b90a3")
    return groups, colors | dict.fromkeys(missing, "#c3c7d3")


def _style_figure(
    figure: go.Figure, title: str, y_title: str, colors: dict[str, str] | None = None
) -> go.Figure:
    """Give the figure the look of the report, and return it."""
    if colors:
        # The same order in the bars, the legend and every figure.
        names = list(colors)
        figure.data = sorted(figure.data, key=lambda trace: names.index(trace.name))
    for trace in figure.data:
        color = (colors or {}).get(trace.name, _DARK_TEAL)
        if trace.type == "scatter":
            trace.line = {"color": _NAVY, "width": 2}
        else:
            trace.marker.color = color
            trace.opacity = 1
        if trace.type in ("bar", "histogram"):
            trace.marker.opacity = 1
            trace.marker.line = {"color": "white", "width": 1}
    figure.update_layout(
        template="plotly_white",
        title={"text": f"<b>{html.escape(title)}</b>", "x": 0, "xref": "container"},
        title_font_size=16,
        font={"family": "Helvetica Neue, Arial, sans-serif", "color": _NAVY},
        margin={"l": 60, "r": 20, "t": 50, "b": 50},
        colorway=_CATEGORY_COLORS,
    )
    figure.update_xaxes(title=None, showgrid=False, linecolor="#c3c7d3")
    figure.update_yaxes(title=y_title, gridcolor="#e6e8ee", zeroline=False)
    return figure


def _make_sections(
    df: pd.DataFrame,
    has_date: pd.Series,
    categories: Sequence[str],
    date_column: str,
    duration_column: str,
) -> _Sections:
    """Return the sections of the report. `has_date` is False for invalid dates."""
    seconds = "Duration (s)"
    dates = pd.DataFrame({_DAY: df[date_column]})
    daily = daily_distribution_analysis(dates[has_date], _DAY, None, show_plot=False)
    durations = duration_distribution(
        df, show_plot=False, duration_column=duration_column
    )
    _style_figure(durations, "Distribution of the durations", "Probability density")
    durations.update_xaxes(title=seconds)
    sections: _Sections = [
        (
            "Overview",
            [_style_figure(daily, "Recordings per day", "Recordings"), durations],
        )
    ]
    groups = {column: _color_groups(df[column]) for column in categories}
    for i, column in enumerate(categories):
        bars, title, colors = df, f"Recordings by {column}", None
        other = None
        if len(categories) > 1:
            # Each category is divided by the next one.
            other = categories[(i + 1) % len(categories)]
            title += f", divided by {other}"
            bars = df[[column]].copy()
            bars[other], colors = groups[other]
        days = dates.copy()
        days[column], day_colors = groups[column]
        figures = [
            _style_figure(
                stacked_bar_analysis(bars, column, other, show_plot=False),
                title,
                "Recordings",
                colors,
            ),
            _style_figure(
                duration_analysis(df, column, duration_column, show_plot=False),
                f"Durations by {column}",
                seconds,
            ),
            _style_figure(
                daily_distribution_analysis(
                    days[has_date], _DAY, column, show_plot=False
                ),
                f"Recordings per day, by {column}",
                "Recordings",
                day_colors,
            ),
        ]
        # The largest category first, as in the bars.
        figures[1].update_xaxes(
            categoryorder="array", categoryarray=figures[0].layout.xaxis.categoryarray
        )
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

    def image(name: str, data: bytes) -> str:
        kind = mimetypes.guess_type(name)[0]
        return f"data:{kind};base64,{base64.b64encode(data).decode()}"

    def body() -> Iterator[str]:
        maui_logo = image(_MAUI_LOGO.name, _MAUI_LOGO.read_bytes())
        yield f'<div class="band"><img alt="maui-software" src="{maui_logo}"></div>'
        yield '<div class="stripe"></div><main>'
        if logo is not None:
            yield f'<img class="logo" alt="" src="{image(logo.name, logo.read_bytes())}">'
        yield f"<h1>{html.escape(title)}</h1>"
        yield f'<p class="note">{time.strftime("%Y-%m-%d")}</p>'
        yield f"<p>{_INTRODUCTION}</p>"
        yield "<dl>"
        for label, value in summary.items():
            yield f"<div><dt>{html.escape(label)}</dt><dd>{html.escape(value)}</dd></div>"
        yield "</dl>"
        # Only the first figure brings plotly.js.
        script: bool | str = include_plotlyjs
        for number, (heading, figures) in enumerate(sections, start=1):
            yield f"<h2>{number}. {html.escape(heading)}</h2>"
            for figure in figures:
                plot = pio.to_html(
                    figure,
                    config={"responsive": True, "displaylogo": False},
                    full_html=False,
                    include_plotlyjs=script,
                    default_height=400,
                )
                yield f'<div class="figure">{plot}</div>'
                script = False
        yield '<p class="note">Generated by maui-software</p></main>'

    size = 100 / len(_STRIPE)
    page = _PAGE.format(
        title=html.escape(title),
        body="\n".join(body()),
        navy=_NAVY,
        teal=_TEAL,
        gray=_GRAY,
        stripe=", ".join(
            f"{color} {i * size}% {(i + 1) * size}%" for i, color in enumerate(_STRIPE)
        ),
    )
    path.write_text(page, encoding="utf-8")


def _create_pdf(texts: Sequence[str]) -> Any:
    """Return an empty PDF, with a font that can write `texts`."""
    # They are in the `report` extra.
    import matplotlib
    from fpdf import FPDF

    class Report(FPDF):
        """A PDF with the header and the footer of the report."""

        text_font = "Helvetica"

        def header(self) -> None:
            """Draw the color stripe, except on the cover."""
            if self.page_no() == 1:
                return
            width = self.w / len(_STRIPE)
            for i, color in enumerate(_STRIPE):
                self.set_fill_color(color)
                self.rect(i * width, 0, width, 5, style="F")
            self.set_y(16)

        def footer(self) -> None:
            """Write the name of maui and the number of the page."""
            self.set_y(-14)
            self.set_font(self.text_font, size=8)
            self.set_text_color(_GRAY)
            self.cell(self.epw / 2, 6, "Generated by maui-software")
            self.cell(self.epw / 2, 6, str(self.page_no()), align="R")

    pdf = Report()
    try:
        "".join(texts).encode("latin-1")
    except UnicodeEncodeError:
        # Helvetica has no other letters. matplotlib, which scikit-maad installs,
        # comes with DejaVu, which has most alphabets.
        fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        pdf.add_font("DejaVu", fname=fonts / "DejaVuSans.ttf")
        pdf.add_font("DejaVu", style="B", fname=fonts / "DejaVuSans-Bold.ttf")
        pdf.text_font = "DejaVu"
    pdf.set_margin(15)
    pdf.set_auto_page_break(True, margin=18)
    return pdf


def _write_cover(
    pdf: Any, title: str, logo: Path | None, summary: dict[str, str]
) -> None:
    """Write the first page: the color blocks, the title and the numbers."""
    pdf.add_page()
    for color, x, y, width, height in (
        (_NAVY, 0, 0, 126, 84),
        (_TEAL, 126, 0, 84, 42),
        (_DARK_TEAL, 126, 42, 42, 42),
        (_BLUE, 168, 42, 42, 42),
    ):
        pdf.set_fill_color(color)
        pdf.rect(x, y, width, height, style="F")
    pdf.image(_MAUI_LOGO, x=15, y=12, h=60)
    pdf.set_y(98)
    if logo is not None:
        pdf.image(logo, x=pdf.l_margin, h=22)
        pdf.ln(6)

    def write(text: str, size: int, style: Literal["", "B"], color: str) -> None:
        pdf.set_font(pdf.text_font, style=style, size=size)
        pdf.set_text_color(color)
        pdf.multi_cell(0, size * 0.5, text, align="L", new_x="LMARGIN", new_y="NEXT")

    write(title, 24, "B", _NAVY)
    pdf.ln(2)
    write(time.strftime("%Y-%m-%d"), 11, "", _GRAY)
    pdf.ln(5)
    write(_INTRODUCTION, 11, "", _NAVY)
    pdf.ln(8)

    columns, gap, height = 4, 4, 20
    width = (pdf.epw - gap * (columns - 1)) / columns
    for i, (label, value) in enumerate(summary.items()):
        column = i % columns
        if column == 0 and i > 0:
            pdf.ln(height + gap)
        if column == 0 and pdf.will_page_break(height):
            pdf.add_page()
        x, y = pdf.l_margin + column * (width + gap), pdf.get_y()
        pdf.set_fill_color("#f4f6f9")
        pdf.rect(x, y, width, height, style="F")
        pdf.set_fill_color(_TEAL)
        pdf.rect(x, y, width, 1, style="F")
        for text, size, style, color, top in (
            (label, 8, "", _GRAY, 3),
            (value, 15, "B", _NAVY, 9),
        ):
            pdf.set_font(pdf.text_font, style=style, size=size)
            pdf.set_text_color(color)
            # Long names of columns get smaller, to fit.
            available = width - 6
            pdf.set_font_size(
                min(size, size * available / max(pdf.get_string_width(text), 1))
            )
            pdf.set_xy(x + 2, y + top)
            pdf.cell(width - 4, 8 if size > 8 else 5, text)
        pdf.set_y(y)


def _write_pdf(
    path: Path,
    title: str,
    logo: Path | None,
    summary: dict[str, str],
    sections: _Sections,
) -> None:
    """Write the report as a PDF file."""
    pdf = _create_pdf([title, *summary, *(heading for heading, _ in sections)])
    pdf.set_title(title)
    _write_cover(pdf, title, logo, summary)

    figures = [figure for _, group in sections for figure in group]
    with tempfile.TemporaryDirectory() as directory:
        images = [Path(directory) / f"{i}.png" for i in range(len(figures))]
        # One call for all the images, so Chrome starts only once. At this width, the
        # text of the plots is about 8 pt on the page.
        pio.write_images(figures, images, width=800, height=320, scale=2.5)
        remaining = iter(images)
        for number, (heading, group) in enumerate(sections, start=1):
            pdf.add_page()
            pdf.set_font(pdf.text_font, style="B", size=16)
            pdf.set_text_color(_NAVY)
            pdf.multi_cell(
                0, 8, f"{number}. {heading}", align="L", new_x="LMARGIN", new_y="NEXT"
            )
            pdf.set_fill_color(_TEAL)
            pdf.rect(pdf.l_margin, pdf.get_y() + 1, 25, 1, style="F")
            pdf.ln(3)
            for _ in group:
                pdf.ln(5)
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
        Image file to show next to the title, such as the one of your institution.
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
    sections = _make_sections(
        df, days.notna(), categories, date_column, duration_column
    )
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
