"""The summary report of a set of recordings, as an HTML page or a PDF file."""

import base64
import html
import mimetypes
import tempfile
import time
import warnings
from collections.abc import Iterable, Iterator, Sequence
from os import PathLike
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from maui._columns import _label_groups, _sort_categories, _unused_label
from maui._design import (
    CHART_COLORS,
    COLORS,
    LOGO,
    STRIPE,
    plot_layout,
    read_css,
    read_js,
)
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

# Title and figures of each section. Each figure has its own title.
_Sections = list[tuple[str, list[tuple[str, go.Figure]]]]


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
{css}</style>
</head>
<body>
{body}
<script>
{js}</script>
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
    if len(largest) > len(CHART_COLORS):
        largest = largest[: len(CHART_COLORS) - 1]
    colors = dict(zip(largest, CHART_COLORS, strict=False))
    shown = [*largest, *missing]
    other = _unused_label("(other)", shown)
    groups = labels.astype(object).where(labels.isin(shown), other)
    if (groups == other).any():
        colors[other] = COLORS["other"]
    return groups, colors | dict.fromkeys(missing, COLORS["missing"])


def _shorten(text: str, length: int = 20) -> str:
    """Return the text without its middle, if it is longer than `length`.

    The names of sites often start the same way and end with a number.
    """
    if len(text) <= length:
        return text
    end = (length - 3) // 2
    return f"{text[: length - 3 - end].rstrip()}...{text[-end:].lstrip()}"


def _shorten_all(names: Iterable[str]) -> dict[str, str]:
    """Return the short form of each name. Different names stay different."""
    names = set(names)
    length = 20
    while len(short := {name: _shorten(name, length) for name in names}) > len(
        set(short.values())
    ):
        length += 4
    return short


def _style_figure(
    figure: go.Figure,
    y_title: str,
    colors: dict[str, str] | None = None,
    short: dict[str, str] | None = None,
) -> go.Figure:
    """Give the figure the look of maui, and return it."""
    if colors:
        # The same order in the bars, the legend and every figure.
        names = list(colors)
        figure.data = sorted(figure.data, key=lambda trace: names.index(trace.name))
    for trace in figure.data:
        if trace.type == "scatter":
            trace.line = {"color": COLORS["navy"], "width": 2}
            continue
        trace.marker.color = (colors or {}).get(trace.name, CHART_COLORS[0])
        trace.opacity = 1
        if trace.type != "box":
            trace.marker.opacity = 1
            # A white line around thin bars, on a phone, would make them pale.
            trace.marker.line = {"width": 0}
    figure.update_layout(plot_layout(), bargap=0.1)
    short = short or {}
    figure.for_each_trace(lambda t: t.update(name=short.get(t.name, t.name)))
    figure.update_xaxes(title=None)
    figure.update_yaxes(title=y_title)
    return figure


def _write_totals(figure: go.Figure, values: pd.Series) -> None:
    """Write the number of recordings above each bar, if there is room for it."""
    totals = _sort_categories(values)[0].value_counts()
    totals = totals[totals > 0]
    if len(totals) <= 12:
        figure.add_scatter(
            x=totals.index,
            y=totals,
            text=[f"{total:,}" for total in totals],
            mode="text",
            textposition="top center",
            cliponaxis=False,
            showlegend=False,
            hoverinfo="skip",
        )
        # Plotly leaves no room for text above the bars.
        figure.update_yaxes(range=[0, totals.max() * 1.12])


def _style_categories(figure: go.Figure, order: list, short: dict[str, str]) -> None:
    """Put the categories on the axis in this order, with their short names."""
    figure.update_xaxes(type="category", categoryorder="array", categoryarray=order)
    if any(short[name] != name for name in order):
        figure.update_xaxes(
            tickmode="array", tickvals=order, ticktext=[short[name] for name in order]
        )


def _make_sections(
    df: pd.DataFrame,
    has_date: pd.Series,
    categories: Sequence[str],
    date_column: str,
    duration_column: str,
) -> _Sections:
    """Return the sections of the report. `has_date` is False for invalid dates."""
    seconds = "Duration (s)"
    day = _unused_label("(day)", categories)
    dates = pd.DataFrame({day: df[date_column]})
    daily = daily_distribution_analysis(dates[has_date], day, None, show_plot=False)
    durations = duration_distribution(
        df, show_plot=False, duration_column=duration_column
    )
    _style_figure(durations, "Probability density").update_xaxes(title=seconds)
    sections: _Sections = [
        (
            "Overview",
            [
                ("Recordings per day", _style_figure(daily, "Recordings")),
                ("Distribution of the durations", durations),
            ],
        )
    ]
    # As text: plotly would put the numbers of near sites in the same bar.
    texts = {column: df[column].map(str, na_action="ignore") for column in categories}
    # The durations stay numbers, also when they are one of the categories.
    values = _unused_label(seconds, categories)
    df = df.assign(**texts, **{values: df[duration_column]})
    groups = {column: _color_groups(df[column]) for column in categories}
    # One short name per category, the same in every plot.
    short = _shorten_all(
        name
        for column in categories
        for name in [*_label_groups(df[column]).categories, *groups[column][1]]
    )
    for i, column in enumerate(categories):
        data, title, colors = df, f"Recordings by {column}", None
        other = None
        if len(categories) > 1:
            # Each category is divided by the next one.
            other = categories[(i + 1) % len(categories)]
            title += f", divided by {other}"
            data = df[[column]].copy()
            data[other], colors = groups[other]
        days = dates.copy()
        days[column], day_colors = groups[column]

        bars = stacked_bar_analysis(data, column, other, show_plot=False)
        _style_figure(bars, "Recordings", colors, short)
        bars.update_traces(marker_line={"color": COLORS["background"], "width": 1})
        _write_totals(bars, df[column])
        boxes = duration_analysis(df, column, values, show_plot=False)
        _style_figure(boxes, seconds)
        # The largest category first, in both.
        order = list(bars.layout.xaxis.categoryarray)
        _style_categories(bars, order, short)
        _style_categories(boxes, order, short)
        daily = daily_distribution_analysis(
            days[has_date], day, column, show_plot=False
        )
        _style_figure(daily, "Recordings", day_colors, short)
        figures = [
            (title, bars),
            (f"Durations by {column}", boxes),
            (f"Recordings per day, by {column}", daily),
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

    def image(name: str, data: bytes) -> str:
        kind = mimetypes.guess_type(name)[0]
        return f"data:{kind};base64,{base64.b64encode(data).decode()}"

    def body() -> Iterator[str]:
        maui_logo = image(LOGO.name, LOGO.read_bytes())
        yield f'<header class="maui-header"><img alt="maui-software" src="{maui_logo}"></header>'
        yield '<div class="maui-stripe"></div><main class="maui-page">'
        if logo is not None:
            yield f'<img class="maui-logo" alt="" src="{image(logo.name, logo.read_bytes())}">'
        yield f"<h1>{html.escape(title)}</h1>"
        yield f'<p class="maui-note">{time.strftime("%Y-%m-%d")}</p>'
        yield f"<p>{_INTRODUCTION}</p>"
        yield '<dl class="maui-numbers">'
        for label, value in summary.items():
            yield f"<div><dt>{html.escape(label)}</dt><dd>{html.escape(value)}</dd></div>"
        yield "</dl>"
        # Only the first figure brings plotly.js.
        script: bool | str = include_plotlyjs
        for number, (heading, figures) in enumerate(sections, start=1):
            yield f"<h2>{number}. {html.escape(heading)}</h2>"
            for caption, figure in figures:
                plot = pio.to_html(
                    figure,
                    config={"responsive": True, "displaylogo": False},
                    full_html=False,
                    include_plotlyjs=script,
                    # Room for the legend, with two entries per row on a phone.
                    default_height=360 + 10 * len(figure.data),
                )
                yield '<section class="maui-figure">'
                yield f"<h3>{html.escape(caption)}</h3>{plot}</section>"
                script = False
        yield '<p class="maui-note">Generated by maui-software</p></main>'

    page = _PAGE.format(
        title=html.escape(title), css=read_css(), js=read_js(), body="\n".join(body())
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
            width = self.w / len(STRIPE)
            for i, color in enumerate(STRIPE):
                self.set_fill_color(color)
                self.rect(i * width, 0, width, 5, style="F")
            self.set_y(16)

        def footer(self) -> None:
            """Write the name of maui and the number of the page."""
            self.set_y(-14)
            self.set_font(self.text_font, size=8)
            self.set_text_color(COLORS["text-muted"])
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
        (COLORS["navy"], 0, 0, 126, 84),
        (COLORS["blue"], 126, 0, 84, 42),
        (COLORS["lime"], 126, 42, 42, 42),
        (COLORS["olive"], 168, 42, 42, 42),
    ):
        pdf.set_fill_color(color)
        pdf.rect(x, y, width, height, style="F")
    pdf.image(LOGO, x=15, y=12, h=60)
    pdf.set_y(98)
    if logo is not None:
        pdf.image(logo, x=pdf.l_margin, h=22)
        pdf.ln(6)

    def write(text: str, size: int, style: Literal["", "B"], color: str) -> None:
        pdf.set_font(pdf.text_font, style=style, size=size)
        pdf.set_text_color(color)
        pdf.multi_cell(0, size * 0.5, text, align="L", new_x="LMARGIN", new_y="NEXT")

    write(title, 24, "B", COLORS["navy"])
    pdf.ln(2)
    write(time.strftime("%Y-%m-%d"), 11, "", COLORS["text-muted"])
    pdf.ln(5)
    write(_INTRODUCTION, 11, "", COLORS["text"])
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
        pdf.set_fill_color(COLORS["surface"])
        pdf.rect(x, y, width, height, style="F")
        pdf.set_fill_color(COLORS["blue"])
        pdf.rect(x, y, width, 1, style="F")
        for text, size, style, color, top in (
            (_shorten(label, 28), 8, "", COLORS["text-muted"], 3),
            (value, 15, "B", COLORS["navy"], 9),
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

    figures = [figure for _, group in sections for _, figure in group]
    with tempfile.TemporaryDirectory() as directory:
        images = [Path(directory) / f"{i}.png" for i in range(len(figures))]
        # One call for all the images, so Chrome starts only once. At this width, the
        # text of the plots is about 8 pt on the page.
        pio.write_images(figures, images, width=800, height=290, scale=2.5)
        remaining = iter(images)
        for number, (heading, group) in enumerate(sections, start=1):
            pdf.add_page()
            pdf.set_font(pdf.text_font, style="B", size=16)
            pdf.set_text_color(COLORS["navy"])
            pdf.multi_cell(
                0, 8, f"{number}. {heading}", align="L", new_x="LMARGIN", new_y="NEXT"
            )
            pdf.set_fill_color(COLORS["blue"])
            pdf.rect(pdf.l_margin, pdf.get_y() + 1, 25, 1, style="F")
            pdf.ln(3)
            for caption, _ in group:
                pdf.ln(4)
                pdf.set_font(pdf.text_font, style="B", size=11)
                pdf.cell(0, 7, caption, new_x="LMARGIN", new_y="NEXT")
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
