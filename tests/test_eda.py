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
from maui.eda.eda import CategoryLimitError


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
