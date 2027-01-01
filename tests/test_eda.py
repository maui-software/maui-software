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
import importlib.util
import sys
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objs as go
import pytest

from maui import eda
from maui.errors import CategoryLimitError, MauiWarning, SchemaError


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


def test_export_file_names_summary_pdf_leec(sample_df_fixt, tmp_path):
    """
    The LEEC PDF report is written without errors (LOG-E01, DEP-01).

    Before 0.2.8 it raised `NameError` (call to the renamed
    `histogram_analysis`) and needed `pkg_resources`.
    """
    pytest.importorskip("kaleido", reason="needs the report extra")
    out = tmp_path / "report.pdf"

    with warnings.catch_warnings():
        # The report must not go through the deprecated alias.
        warnings.filterwarnings(
            "error", message=".*histogram_analysis.*", category=DeprecationWarning
        )
        eda.export_file_names_summary_pdf_leec(
            sample_df_fixt, str(out), analysis_title="Test"
        )

    assert out.read_bytes().startswith(b"%PDF")


def test_DEP_04_report_without_kaleido_names_the_extra(sample_df_fixt, monkeypatch):
    """Without kaleido, the error says how to install it."""
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)

    with pytest.raises(ImportError, match=r"maui-software\[report\]"):
        eda.export_file_names_summary_pdf_leec(sample_df_fixt, "unused.pdf")


def test_DEP_04_report_without_chrome_says_so(sample_df_fixt, monkeypatch, tmp_path):
    """Without Chrome, the error says how to install it, and no PDF is written."""
    pytest.importorskip("kaleido", reason="needs the report extra")
    chromium = importlib.import_module("choreographer.browsers.chromium")
    monkeypatch.setattr(chromium.Chromium, "find_browser", lambda *_, **__: None)
    out = tmp_path / "report.pdf"

    with pytest.raises(RuntimeError, match="plotly_get_chrome"):
        eda.export_file_names_summary_pdf_leec(sample_df_fixt, str(out))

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


@pytest.mark.parametrize("values", [[True, False, True, True, False], [True] * 5])
def test_LOG_E07_heatmap_boolean_categories(values):
    """pandas must not take the categories for a mask of rows."""
    df = _eda_table(site=values, hour=values[::-1])

    table, fig = eda.heatmap_analysis(df, "site", "hour", show_plot=False)

    size = len(set(values))
    assert fig.data[0].z.shape == (size, size)
    assert fig.data[0].z.sum() == table["count"].sum() == 5
