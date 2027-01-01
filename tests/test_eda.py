"""
Module for testing the EDA functions from the `maui` library.

This module contains tests for various EDA (Exploratory Data Analysis)
functions in the `maui` library, ensuring that these functions work
correctly with sample data and produce the expected output.

Functions
---------
sample_df()
    Fixture to provide a sample DataFrame for testing.

test_card_summary(sample_df)
    Test the `card_summary` function with valid and invalid categories.

test_heatmap_analysis(sample_df)
    Test the `heatmap_analysis` function with the sample DataFrame.

test_stacked_bar_analysis(sample_df)
    Test the `stacked_bar_analysis` function with the sample DataFrame.

test_duration_analysis(sample_df)
    Test the `duration_analysis` function with the sample DataFrame.

test_daily_distribution_analysis(sample_df)
    Test the `daily_distribution_analysis` function with the sample
    DataFrame.

test_duration_distribution(sample_df)
    Test the `duration_distribution` function with the sample DataFrame.
"""

import importlib
import importlib.metadata
import os
import re
import sys
import warnings
from html.parser import HTMLParser

import numpy as np
import pandas as pd
import plotly.graph_objs as go
import pytest

from maui import eda
from maui._design import COLORS
from maui.eda._report import _color_groups, _make_sections, _shorten_all
from maui.errors import CategoryLimitError, MauiWarning, SchemaError
from maui.testing import make_synthetic_dataset


def _cannot_write_pdf():
    """Return whether the extra or Chrome is missing. CI must have both."""
    if os.environ.get("CI"):
        return False
    try:
        chromium = importlib.import_module("choreographer.browsers.chromium")
        importlib.import_module("fpdf")
    except ImportError:
        return True
    return chromium.Chromium.find_browser(skip_local=False) is None


NEEDS_REPORT = pytest.mark.skipif(
    _cannot_write_pdf(), reason="needs the report extra and Chrome or Chromium"
)


@pytest.fixture(name="sample_df_fixt")
def sample_df():
    """
    Provide a sample DataFrame for testing.

    Returns
    -------
    pd.DataFrame
        Sample DataFrame with predefined data.
    """
    data = {
        "file_path": ["file1", "file2", "file3", "file4"],
        "dt": ["2023-01-01", "2023-01-02", "2023-01-01", "2023-01-02"],
        "duration": [100, 200, 300, 400],
        "landscape": ["urban", "rural", "urban", "rural"],
        "environment": ["indoor", "outdoor", "indoor", "outdoor"],
    }
    return pd.DataFrame(data)


def test_card_summary(sample_df_fixt):
    """
    Test the `card_summary` function with valid and invalid categories.

    Parameters
    ----------
    sample_df_fixt : pd.DataFrame
        Sample DataFrame provided by the fixture.

    Assertions
    ----------
    AssertionError
        If the `card_summary` function does not return the expected
        dictionary and figure.
    CategoryLimitError
        If more than two categories are passed to the `card_summary`
        function.
    """
    categories = ["landscape", "environment"]
    card_dict, fig = eda.card_summary(sample_df_fixt, categories, show_plot=False)

    assert isinstance(card_dict, dict)
    assert isinstance(fig, go.Figure)
    assert card_dict["n_samples"] == 4
    assert card_dict["distinct_days"] == 2
    assert card_dict["total_time_duration"] == 1000 / 60
    assert card_dict["mean_time_duration"] == 250 / 60
    assert card_dict["landscape"] == 2
    assert card_dict["environment"] == 2

    with pytest.raises(CategoryLimitError) as excinfo:
        eda.card_summary(
            sample_df_fixt,
            ["landscape", "environment", "extra_category"],
            show_plot=False,
        )
    assert str(excinfo.value) == "At most two categories should be selected."


def test_heatmap_analysis(sample_df_fixt):
    """
    Test the `heatmap_analysis` function with the sample DataFrame.

    Parameters
    ----------
    sample_df_fixt : pd.DataFrame
        Sample DataFrame provided by the fixture.

    Assertions
    ----------
    AssertionError
        If the `heatmap_analysis` function does not return the expected
        DataFrame and figure.
    """
    df_group, fig = eda.heatmap_analysis(
        sample_df_fixt, "landscape", "environment", show_plot=False
    )

    assert isinstance(df_group, pd.DataFrame)
    assert isinstance(fig, go.Figure)
    assert df_group.shape == (4, 3)
    assert "landscape" in df_group.columns
    assert "environment" in df_group.columns
    assert "count" in df_group.columns


def test_stacked_bar_analysis(sample_df_fixt):
    """
    Test the `stacked_bar_analysis` function with the sample DataFrame.

    Parameters
    ----------
    sample_df_fixt : pd.DataFrame
        Sample DataFrame provided by the fixture.

    Assertions
    ----------
    AssertionError
        If the `stacked_bar_analysis` function does not return the expected
        figure.
    """
    fig = eda.stacked_bar_analysis(
        sample_df_fixt, "landscape", "environment", show_plot=False
    )

    assert isinstance(fig, go.Figure)
    assert fig.layout.title.text == (
        "Amount of samples by landscape and segmented by environment"
    )


def test_duration_analysis(sample_df_fixt):
    """
    Test the `duration_analysis` function with the sample DataFrame.

    Parameters
    ----------
    sample_df_fixt : pd.DataFrame
        Sample DataFrame provided by the fixture.

    Assertions
    ----------
    AssertionError
        If the `duration_analysis` function does not return the expected
        figure.
    """
    fig = eda.duration_analysis(
        sample_df_fixt, "landscape", "duration", show_plot=False
    )

    assert isinstance(fig, go.Figure)
    assert fig.layout.title.text == "Duration distribution by landscape"


def test_daily_distribution_analysis(sample_df_fixt):
    """
    Test the `daily_distribution_analysis` function with the sample
    DataFrame.

    Parameters
    ----------
    sample_df_fixt : pd.DataFrame
        Sample DataFrame provided by the fixture.

    Assertions
    ----------
    AssertionError
        If the `daily_distribution_analysis` function does not return the
        expected figure.
    """
    fig = eda.daily_distribution_analysis(
        sample_df_fixt, "dt", "landscape", show_plot=False
    )

    assert isinstance(fig, go.Figure)
    assert fig.layout.title.text == ("Amount of samples by Day and landscape")


def test_duration_distribution(sample_df_fixt):
    """
    Test the `duration_distribution` function with the sample DataFrame.

    Parameters
    ----------
    sample_df_fixt : pd.DataFrame
        Sample DataFrame provided by the fixture.

    Assertions
    ----------
    AssertionError
        If the `duration_distribution` function does not return the expected
        figure.
    """
    fig = eda.duration_distribution(sample_df_fixt, show_plot=False)

    assert isinstance(fig, go.Figure)
    assert fig.layout.title.text == "Duration distribution"


def test_import_without_pkg_resources(monkeypatch):
    """
    `maui.eda` imports even when `pkg_resources` is unavailable (DEP-01).

    setuptools 81+ no longer ships `pkg_resources`; a `None` entry in
    `sys.modules` makes any `import pkg_resources` raise `ImportError`.
    """
    monkeypatch.setitem(sys.modules, "pkg_resources", None)
    # Re-importing rebinds the `maui.eda` attribute; restore it afterwards too.
    monkeypatch.setattr(sys.modules["maui"], "eda", sys.modules["maui"].eda)
    monkeypatch.delitem(sys.modules, "maui.eda", raising=False)
    monkeypatch.delitem(sys.modules, "maui.eda.eda", raising=False)

    module = importlib.import_module("maui.eda")

    assert callable(module.export_file_names_summary_pdf_leec)


def test_histogram_analysis_alias(sample_df_fixt):
    """`histogram_analysis` is a deprecated alias of `stacked_bar_analysis` (UI-01)."""
    with pytest.warns(DeprecationWarning, match="stacked_bar_analysis"):
        fig = eda.histogram_analysis(
            sample_df_fixt, "landscape", "environment", show_plot=False
        )

    expected = eda.stacked_bar_analysis(
        sample_df_fixt, "landscape", "environment", show_plot=False
    )
    assert fig.to_json() == expected.to_json()


@NEEDS_REPORT
@pytest.mark.report
def test_export_file_names_summary_pdf_leec(sample_df_fixt, tmp_path):
    """
    The LEEC PDF report is written without errors (LOG-E01, DEP-01).

    Before 0.2.8 it raised `NameError` (call to the renamed
    `histogram_analysis`) and needed `pkg_resources`.
    """
    out = tmp_path / "report.pdf"

    with (
        pytest.warns(DeprecationWarning, match="summary_report"),
        warnings.catch_warnings(),
    ):
        # The report must not go through the deprecated alias.
        warnings.filterwarnings(
            "error", message=".*histogram_analysis.*", category=DeprecationWarning
        )
        eda.export_file_names_summary_pdf_leec(
            sample_df_fixt, str(out), analysis_title="Test"
        )

    assert out.read_bytes().startswith(b"%PDF")


def _leec_report(df, path):
    with pytest.deprecated_call():
        eda.export_file_names_summary_pdf_leec(df, str(path))


def _pdf_summary_report(df, path):
    eda.summary_report(df, path, format="pdf", date_column="dt")


PDF_REPORTS = pytest.mark.parametrize("report", [_leec_report, _pdf_summary_report])


@PDF_REPORTS
@pytest.mark.parametrize("missing", ["fpdf2", "kaleido", "matplotlib"])
def test_DEP_04_report_without_the_extra_names_it(
    sample_df_fixt, monkeypatch, tmp_path, report, missing
):
    """Without a package of the extra, the error says how to install it."""

    def version(name):
        if name == missing:
            raise importlib.metadata.PackageNotFoundError(name)
        return "1"

    monkeypatch.setattr(importlib.metadata, "version", version)

    with pytest.raises(ImportError, match=rf"{missing}.*maui-software\[report\]"):
        report(sample_df_fixt, tmp_path / "unused.pdf")


@PDF_REPORTS
def test_DEP_04_report_without_chrome_says_so(
    sample_df_fixt, monkeypatch, tmp_path, report
):
    """Without Chrome, the error says how to install it, and no PDF is written."""
    pytest.importorskip("kaleido", reason="needs the report extra")
    chromium = importlib.import_module("choreographer.browsers.chromium")
    monkeypatch.setattr(chromium.Chromium, "find_browser", lambda *_, **__: None)
    out = tmp_path / "report.pdf"

    with pytest.raises(RuntimeError, match="plotly_get_chrome"):
        report(sample_df_fixt, out)

    assert not out.exists()


def test_DEP_11_duration_distribution_traces():
    """The histogram and the density estimate are both probability densities."""
    durations = np.random.default_rng(0).normal(60, 5, 300)
    df = pd.DataFrame({"duration": [*durations, np.nan]})

    histogram, density = eda.duration_distribution(df, show_plot=False).data

    assert histogram.histnorm == "probability density"
    np.testing.assert_allclose(histogram.x, durations)
    # The curve covers the range of the data, so nearly all of the probability.
    assert np.trapezoid(density.y, density.x) == pytest.approx(1, abs=0.02)
    assert density.x[np.argmax(density.y)] == pytest.approx(60, abs=2)


@pytest.mark.parametrize("durations", [[60.0, 60.0, 60.0], [60.0], []])
def test_LOG_E06_duration_distribution_without_spread(durations):
    """Equal durations, one file or no file have no density curve, not an error."""
    df = pd.DataFrame({"duration": durations})

    fig = eda.duration_distribution(df, show_plot=False)

    assert [trace.type for trace in fig.data] == ["histogram"]
    assert fig.layout.yaxis.title.text == "Probability density"


def _eda_table(**columns):
    """Return a table of five recordings, one of them without site."""
    return pd.DataFrame(
        {
            "file_path": list("abcde"),
            "dt": [
                "2024-01-01",
                "2024-01-01",
                "2024-01-02",
                "2024-01-20",
                "2024-03-01",
            ],
            "duration": [60.0, 60.0, 120.0, 60.0, 60.0],
            "site": ["A", "A", "B", None, "B"],
            "hour": [9, 10, 9, 10, 10],
        }
        | columns
    )


def test_LOG_E03_card_summary_ignores_other_columns():
    """Arrays in a column that is not used are not an error."""
    df = _eda_table(bins=[np.arange(3)] * 5)

    card, fig = eda.card_summary(df, ["site"], show_plot=False)

    assert card == {
        "n_samples": 5,
        "distinct_days": 4,
        "total_time_duration": 6,
        "mean_time_duration": pytest.approx(1.2),
        "site": 2,
    }
    assert all(trace.delta.reference is None for trace in fig.data)


def test_LOG_E03_card_summary_columns():
    """The columns can have other names, and the days are days, not timestamps."""
    df = pd.DataFrame(
        {
            "file_path": list("abc"),
            "start": pd.to_datetime(
                ["2024-01-01 09:00", "2024-01-01 10:00", "2024-01-02 09:00"]
            ),
            "seconds": [60, 60, 60],
        }
    )

    card, _ = eda.card_summary(
        df, [], show_plot=False, date_column="start", duration_column="seconds"
    )

    assert card["distinct_days"] == 2
    assert card["total_time_duration"] == 3


@pytest.mark.parametrize(
    "call",
    [
        lambda df: eda.card_summary(df, ["nope"], show_plot=False),
        lambda df: eda.heatmap_analysis(df, "site", "nope", show_plot=False),
        lambda df: eda.stacked_bar_analysis(df, "site", "nope", show_plot=False),
        lambda df: eda.duration_analysis(df, "site", "nope", show_plot=False),
        lambda df: eda.daily_distribution_analysis(df, "nope", "site", show_plot=False),
        lambda df: eda.duration_distribution(
            df, show_plot=False, duration_column="nope"
        ),
    ],
)
def test_UX_05_missing_column(call):
    """The error names the column that the DataFrame does not have."""
    with pytest.raises(SchemaError, match="nope"):
        call(_eda_table())


def test_LOG_E05_one_bar_per_day():
    """Each day has its own bar, also when there are days without recordings."""
    fig = eda.daily_distribution_analysis(_eda_table(), "dt", "site", show_plot=False)

    bars = {
        trace.name: dict(
            zip(pd.to_datetime(trace.x).strftime("%m-%d"), trace.y, strict=True)
        )
        for trace in fig.data
    }
    assert bars == {
        "A": {"01-01": 2},
        "B": {"01-02": 1, "03-01": 1},
        "(missing)": {"01-20": 1},
    }
    # Less than a day, in milliseconds, so the bars of two days never overlap.
    assert {trace.width for trace in fig.data} == {0.9 * 86_400_000}
    assert fig.layout.xaxis.title.text == "dt"


def test_LOG_E05_times_are_in_the_bar_of_their_day():
    """Timestamps count in the day they belong to."""
    df = _eda_table(
        dt=pd.to_datetime(
            [
                "2024-01-01 00:00",
                "2024-01-01 23:59",
                "2024-01-02 00:01",
                "2024-01-02 12:00",
                "2024-01-02 23:00",
            ]
        ),
        site="A",
    )

    (bars,) = eda.daily_distribution_analysis(df, "dt", "site", show_plot=False).data

    assert list(bars.y) == [2, 3]


def test_LOG_E05_dates_in_another_format():
    """Dates that are not ISO ones still work."""
    df = _eda_table(
        dt=["01/15/2024", "01/15/2024", "01/16/2024", "01/17/2024", "01/18/2024"],
        site="A",
    )

    (bars,) = eda.daily_distribution_analysis(df, "dt", "site", show_plot=False).data

    assert list(bars.y) == [2, 1, 1, 1]


@pytest.mark.parametrize("date", ["not a date", None, "2024-02-30"])
def test_LOG_E04_invalid_dates_are_left_out(date):
    """An invalid date leaves only its row out, with a warning."""
    df = _eda_table(dt=[date, *_eda_table()["dt"][1:]])

    with pytest.warns(MauiWarning, match="Found 1 invalid dates out of 5") as caught:
        fig = eda.daily_distribution_analysis(df, "dt", "site", show_plot=False)

    assert sum(sum(trace.y) for trace in fig.data) == 4
    assert caught[0].filename == __file__


def test_LOG_E06_duration_column():
    """The durations can be in a column with another name."""
    df = pd.DataFrame({"seconds": [1.0, 2.0, 4.0]})

    histogram, _ = eda.duration_distribution(
        df, show_plot=False, duration_column="seconds"
    ).data

    assert histogram.name == "seconds"
    assert list(histogram.x) == [1, 2, 4]


def test_LOG_E07_E10_heatmap_counts_rows_with_x_on_the_x_axis():
    """It needs no file_path column, and x_axis is the horizontal axis."""
    df = _eda_table(site=list("AABBB"), hour=[9, 9, 9, 10, 10]).drop(
        columns="file_path"
    )

    table, fig = eda.heatmap_analysis(df, "site", "hour", show_plot=False)

    assert table.to_dict("list") == {
        "site": ["A", "A", "B", "B"],
        "hour": [9, 10, 9, 10],
        "count": [2, 0, 1, 2],
    }
    assert fig.layout.xaxis.title.text == "site"
    assert fig.layout.yaxis.title.text == "hour"
    assert list(fig.data[0].x) == ["A", "B"]
    np.testing.assert_array_equal(fig.data[0].z, [[2, 1], [0, 2]])
    # Complete numbers keep their numeric axis.
    assert fig.layout.yaxis.type is None
    assert fig.layout.title.text == ("Heatmap - Number of audio files by site and hour")


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["A", None, "B", "B", None], {"A": 1, "B": 2, "(missing)": 2}),
        ([10, 9, "x", 9, "x"], {"10": 1, "9": 2, "x": 2}),
        ([10, 9, np.nan, 9, 9], {"9.0": 3, "10.0": 1, "(missing)": 1}),
        (
            pd.to_datetime(["2024-01-02", None, "2024-01-01", None, None]),
            {"2024-01-01 00:00:00": 1, "2024-01-02 00:00:00": 1, "(missing)": 3},
        ),
        (pd.Categorical(["b", "a", "a", "a", None]), {"a": 3, "b": 1, "(missing)": 1}),
    ],
    ids=["missing", "mixed", "numbers", "dates", "categorical"],
)
def test_LOG_E07_heatmap_missing_and_mixed_values(values, expected):
    """Missing values are the last category, and mixed types are text."""
    df = _eda_table(site=values, hour=1)

    table, fig = eda.heatmap_analysis(df, "site", "hour", show_plot=False)

    assert list(zip(table["site"], table["count"], strict=True)) == list(
        expected.items()
    )
    assert list(fig.data[0].x) == list(expected)
    assert fig.layout.xaxis.type == "category"


def test_LOG_E09_bars_and_boxes_show_rows_without_category():
    """Rows without a category were left out, with no warning."""
    bars = eda.stacked_bar_analysis(_eda_table(), "site", "hour", show_plot=False)
    colors = eda.stacked_bar_analysis(_eda_table(), "hour", "site", show_plot=False)
    boxes = eda.duration_analysis(_eda_table(), "site", "duration", show_plot=False)

    assert bars.layout.xaxis.categoryarray == ("A", "B", "(missing)")
    assert sum(len(trace.x) for trace in bars.data) == 5
    assert [trace.name for trace in colors.data] == ["A", "B", "(missing)"]
    assert list(boxes.data[0].x) == ["A", "A", "B", "(missing)", "B"]
    assert {bars.layout.xaxis.type, boxes.layout.xaxis.type} == {"category"}


def test_LOG_E08_plots_without_category():
    """The bars can have no category: one color, and one legend entry less."""
    df = _eda_table()

    (daily,) = eda.daily_distribution_analysis(df, "dt", None, show_plot=False).data
    fig = eda.stacked_bar_analysis(df, "site", None, show_plot=False)

    assert list(daily.y) == [2, 1, 1, 1]
    assert len(fig.data) == 1
    assert fig.layout.title.text == "Amount of samples by site"


class _Resources(HTMLParser):
    """Collect what a page loads, and its text outside scripts."""

    def __init__(self, page):
        super().__init__()
        self.urls, self.text, self.figures, self._tag = [], [], 0, None
        self.feed(page)

    def handle_starttag(self, tag, attrs):
        """Keep the URLs of the tag."""
        self._tag = tag
        self.urls += [value for key, value in attrs if key in ("src", "href")]
        self.figures += ("class", "maui-figure") in attrs

    def handle_data(self, data):
        """Keep the text that the page shows."""
        if self._tag not in ("script", "style") and data.strip():
            self.text.append(data.strip())


def test_LOG_E08_html_report_of_audiomoth_names(tmp_path):
    """A format without site has a report, which loads nothing from outside."""
    df = make_synthetic_dataset(
        tmp_path / "wav", 5, format_name="AUDIOMOTH", interval=12 * 3600
    )
    df.loc[1, "duration"] = np.nan

    path = eda.summary_report(df, tmp_path / "report.html")

    page = path.read_text(encoding="utf-8")
    parsed = _Resources(page)
    (maui_logo,) = parsed.urls
    assert maui_logo.startswith("data:image/svg+xml;base64,")
    assert "@import" not in page.split("</style>")[0]
    assert parsed.figures == page.count('class="plotly-graph-div"') == 2
    values = dict(re.findall(r"<dt>(.*?)</dt><dd>(.*?)</dd>", page))
    assert values["Recordings"] == "5"
    assert values["Days"] == "3"
    assert values["First day"] == "2024-01-01"
    assert values["Last day"] == "2024-01-03"
    assert values["Total duration"] == "4 s"
    assert values["Mean duration"] == "1 s"
    assert values["Without a valid duration"] == "1"


def test_LOG_E08_html_report_by_category(tmp_path):
    """Each category has a section; names are text, never HTML of the page."""
    df = _eda_table(site=["São João", "São João", "</script><b>x", None, "B"])
    logo = tmp_path / "logo.png"
    logo.write_bytes(b"not read")

    path = eda.summary_report(
        df,
        str(tmp_path / "report.html"),
        ["site", "hour"],
        title="Relatório <2024> & ação",
        logo=logo,
        date_column="dt",
        include_plotlyjs="cdn",
    )

    page = path.read_text(encoding="utf-8")
    parsed = _Resources(page)
    _, image, script = parsed.urls
    assert script.startswith("https://cdn.plot.ly/")
    assert image == "data:image/png;base64,bm90IHJlYWQ="
    assert parsed.text[:2] == ["Relatório <2024> & ação"] * 2
    assert parsed.figures == 8
    assert {"1. Overview", "2. By site", "3. By hour", "Values of site"} <= set(
        parsed.text
    )
    assert "</script><b>x" not in page


def test_LOG_E08_report_with_invalid_dates(tmp_path):
    """One warning counts them, and the page does too."""
    df = _eda_table(dt=[None, "2024-02-30", *["2024-01-02"] * 3])

    with pytest.warns(MauiWarning) as caught:
        path = eda.summary_report(
            df, tmp_path / "report.html", ["site"], date_column="dt"
        )

    assert [str(warning.message)[:42] for warning in caught] == [
        "2 of 5 recordings have no valid date. They"
    ]
    assert caught[0].filename == __file__
    assert re.search(r"Without a valid date</dt><dd>2<", path.read_text("utf-8"))


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"format": "docx"}, 'must be "html" or "pdf"'),
        ({"format": "pdf"}, r"must end in \.pdf"),
        ({"path": "report.pdf"}, r"must end in \.html"),
        ({"include_plotlyjs": False}, "include_plotlyjs"),
        ({"logo": "logo.txt"}, "must be an image"),
        ({"categories": ["nope"]}, "nope"),
        ({"df": _eda_table().iloc[:0]}, "no recordings"),
    ],
)
def test_LOG_E08_report_arguments(tmp_path, arguments, message):
    """Invalid arguments are a ValueError, and no file is written."""
    arguments = {"df": _eda_table(), "path": "report.html"} | arguments
    arguments["path"] = tmp_path / arguments["path"]

    with pytest.raises(ValueError, match=message):
        eda.summary_report(**arguments, date_column="dt")

    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (0.25, "0.25 s"),
        (60, "1.0 min"),
        (5400, "1.5 h"),
        (3.6e7, "10,000.0 h"),
        (np.nan, "unknown"),
    ],
)
def test_LOG_E08_report_durations(tmp_path, seconds, text):
    """The unit suits the size of the duration."""
    df = _eda_table(duration=seconds)

    path = eda.summary_report(df, tmp_path / "report.html", date_column="dt")

    assert f"Mean duration</dt><dd>{text}</dd>" in path.read_text("utf-8")


@NEEDS_REPORT
@pytest.mark.report
def test_LOG_E08_DEP_05_pdf_report(tmp_path):
    """The PDF has a page per section, and accents outside Latin-1."""
    long_name = "name_of_the_place_of_the_recorder"
    df = _eda_table().rename(columns={"site": long_name})

    path = eda.summary_report(
        df,
        tmp_path / "report.pdf",
        [long_name],
        title="Relatório: Łódź, Ωμέγα",
        logo="maui/data/letterhead.png",
        format="pdf",
        date_column="dt",
    )

    data = path.read_bytes()
    assert data.startswith(b"%PDF")
    assert len(re.findall(rb"/Type /Page\b", data)) == 3
    assert b"DejaVuSans" in data

    eda.summary_report(df, path, [long_name], format="pdf", date_column="dt")

    assert b"DejaVuSans" not in path.read_bytes()


@pytest.mark.parametrize("values", [[True, False, True, True, False], [True] * 5])
def test_LOG_E07_heatmap_boolean_categories(values):
    """pandas must not take the categories for a mask of rows."""
    df = _eda_table(site=values, hour=values[::-1])

    table, fig = eda.heatmap_analysis(df, "site", "hour", show_plot=False)

    size = len(set(values))
    assert fig.data[0].z.shape == (size, size)
    assert fig.data[0].z.sum() == table["count"].sum() == 5


def test_LOG_E08_report_colors_follow_the_category():
    """Each category has one color in all the figures; the small ones share one."""
    sizes = {f"s{i:02}": 20 - i for i in range(10)}
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=sum(sizes.values())),
            "duration": 60.0,
            "site": [site for site, size in sizes.items() for _ in range(size)],
            "env": "forest",
        },
        index=[0] * sum(sizes.values()),
    )
    df.iloc[-1, 2] = None
    dated = df["date"] > "2024-01-05"

    sections = dict(_make_sections(df, dated, ["site", "env"], "date", "duration"))

    by_site = sections["By site"][2][1].data
    by_env = sections["By env"][0][1].data[:-1]
    colors = {trace.name: trace.marker.color for trace in by_site}
    assert list(colors) == [*list(sizes)[:7], "(other)", "(missing)"]
    assert len(set(colors.values())) == 9
    assert {trace.name: trace.marker.color for trace in by_env} == colors
    assert sum(sum(trace.y) for trace in by_site) == dated.sum()
    bars, boxes = (figure for _, figure in sections["By site"][:2])
    assert list(bars.data[-1].text) == [
        "20",
        "19",
        *map(str, range(18, 11, -1)),
        "10",
        "1",
    ]
    assert bars.layout.xaxis.categoryarray == boxes.layout.xaxis.categoryarray


def test_LOG_E08_report_shortens_long_names():
    """Long names keep their end, where the number of a site is."""
    site = "Fazenda Santa Maria do Rio "
    df = _eda_table(site=[f"{site}1", f"{site}1", f"{site}2", f"{site}2", "short"])
    has_date = pd.Series(True, df.index)

    sections = dict(_make_sections(df, has_date, ["site"], "dt", "duration"))

    (_, bars), _, (_, daily) = sections["By site"]
    expected = {"Fazenda S...do Rio 1", "Fazenda S...do Rio 2", "short"}
    assert set(bars.layout.xaxis.ticktext) == expected
    assert {trace.name for trace in daily.data} == expected


def test_LOG_E08_report_has_no_line_around_thin_bars():
    """A white line around the bars of the days makes them pale on a phone."""
    df = _eda_table()
    has_date = pd.Series(True, df.index)

    sections = dict(_make_sections(df, has_date, ["site"], "dt", "duration"))

    thin = [figure for _, figure in sections["Overview"]] + [sections["By site"][2][1]]
    bars = [t for figure in thin for t in figure.data if t.type != "scatter"]
    assert {trace.marker.line.width for trace in bars} == {0}


def test_LOG_E08_report_with_names_that_it_uses():
    """A category called "(other)" or "(day)" is not mixed with those of the report."""
    sites = ["(other)", *"ABCDEFGH"]
    values = pd.Series([site for i, site in enumerate(sites) for _ in range(10 - i)])

    groups, colors = _color_groups(values)

    assert (groups == "(other)").sum() == 10
    assert (groups == "((other))").sum() == 3 + 2
    assert colors["(other)"] != colors["((other))"] == COLORS["other"]

    df = _eda_table().rename(columns={"site": "(day)"})
    has_date = pd.Series(True, df.index)
    sections = dict(_make_sections(df, has_date, ["(day)"], "dt", "duration"))
    daily = sections["By (day)"][2][1]
    assert sum(sum(trace.y) for trace in daily.data) == len(df)


def test_LOG_E08_short_names_stay_different():
    """Names that differ only in the middle keep the part that differs."""
    names = ["ABCDEFGHI_one_KLMNOPQR", "ABCDEFGHI_two_KLMNOPQR", "A"]

    assert len(set(_shorten_all(names).values())) == 3


def test_LOG_E11_report_has_a_bar_for_each_numeric_site():
    """Plotly does not add up the sites with near numbers."""
    df = _eda_table(site=[101, 102, 103, 103, 250])
    has_date = pd.Series(True, df.index)

    sections = dict(_make_sections(df, has_date, ["site"], "dt", "duration"))

    for _, figure in sections["By site"][:2]:
        assert figure.layout.xaxis.type == "category"
        assert figure.layout.xaxis.categoryarray == ("103", "101", "102", "250")
        assert set(figure.data[0].x) == {"101", "102", "103", "250"}


def test_LOG_E11_report_keeps_the_durations_as_numbers():
    """The boxes have a numeric axis, also when the duration is a category."""
    df = _eda_table(duration=[60, 5, 300, 5, 5])
    has_date = pd.Series(True, df.index)

    sections = dict(
        _make_sections(df, has_date, ["site", "duration"], "dt", "duration")
    )

    for column in ["site", "duration"]:
        _, boxes = sections[f"By {column}"][1]
        assert list(boxes.data[0].y) == [60, 5, 300, 5, 5]
    assert list(boxes.data[0].x) == ["60", "5", "300", "5", "5"]


def test_LOG_E08_short_names_are_the_same_in_every_plot():
    """A site without a valid date does not change the name of another one."""
    one, two = "ABCDEFGHI_one_KLMNOPQR", "ABCDEFGHI_two_KLMNOPQR"
    df = _eda_table(site=[one, one, one, two, two])
    has_date = df["site"] == one

    sections = dict(_make_sections(df, has_date, ["site"], "dt", "duration"))

    (_, bars), _, (_, daily) = sections["By site"]
    assert bars.layout.xaxis.ticktext is None  # the full names
    assert daily.data[0].name == one
