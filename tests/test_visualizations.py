"""
Module for testing the visualizations module in the `maui` library.

This module contains tests for various visualization functions in the
`maui` library, ensuring that these functions work correctly with sample
data and produce the expected output.

Fixtures
--------
sample_df_fixt()
    Provides a sample DataFrame for testing.

sample_wav_file_fixt(tmp_path)
    Provides a sample .wav file for testing.

Tests
-----
test_indices_radar_plot(sample_df_fixt)
    Tests the `indices_radar_plot` function with valid parameters.

test_indices_radar_plot_invalid_agg_type(sample_df_fixt)
    Tests the `indices_radar_plot` function with an invalid aggregation
    type.

test_indices_radar_plot_empty_indices(sample_df_fixt)
    Tests the `indices_radar_plot` function with empty indices.

test_indices_histogram_plot(sample_df_fixt)
    Tests the `indices_histogram_plot` function with valid parameters.

test_indices_histogram_plot_invalid_group_by(sample_df_fixt)
    Tests the `indices_histogram_plot` function with an invalid group
    parameter.

test_indices_histogram_plot_empty_indices(sample_df_fixt)
    Tests the `indices_histogram_plot` function with empty indices.

test_indices_violin_plot(sample_df_fixt)
    Tests the `indices_violin_plot` function with valid parameters.

test_indices_violin_plot_invalid_group_by(sample_df_fixt)
    Tests the `indices_violin_plot` function with an invalid group
    parameter.

test_indices_violin_plot_empty_indices(sample_df_fixt)
    Tests the `indices_violin_plot` function with empty indices.

test_spectrogram_plot(sample_wav_file_fixt)
    Tests the `spectrogram_plot` function with a valid .wav file.

test_spectrogram_plot_invalid_mode(sample_wav_file_fixt)
    Tests the `spectrogram_plot` function with an invalid mode.
"""

import re
import wave
from unittest import mock

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from maad import sound, util
from plotly.colors import qualitative
from plotly.graph_objs import Figure
from scipy.io import wavfile

from maui import visualizations
from maui.errors import CategoryLimitError, MauiWarning, SchemaError


@pytest.fixture(name="sample_df_fixt")
def sample_dataframe():
    """
    Provides a sample DataFrame for testing.

    Returns
    -------
    pd.DataFrame
        Sample DataFrame with predefined data.
    """
    data = {
        "index1": [0.1, 0.3, 0.5, 0.7, 0.9],
        "index2": [0.2, 0.4, 0.6, 0.8, 1.0],
        "group": ["A", "A", "B", "B", "C"],
    }
    return pd.DataFrame(data)


@pytest.fixture(name="sample_wav_file_fixt")
def sample_wav_file(tmp_path):
    """
    Provides a sample .wav file for testing.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory path provided by pytest.

    Returns
    -------
    pathlib.Path
        Path to the created .wav file.
    """
    file_path = tmp_path / "test.wav"

    # Parameters for the WAV file
    n_channels = 1  # Mono
    sampwidth = 2  # 2 bytes per sample
    framerate = 44100  # Sampling rate in Hz

    # Generate a dummy sine wave
    t = np.linspace(0, 1, framerate)
    data = (np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)

    # Write the WAV file
    with wave.open(str(file_path), "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(framerate)
        wf.writeframes(data.tobytes())

    return file_path


def test_indices_radar_plot(sample_df_fixt):
    """
    Tests the `indices_radar_plot` function with valid parameters.

    Parameters
    ----------
    sample_df_fixt : pd.DataFrame
        Sample DataFrame provided by the fixture.

    Assertions
    ----------
    AssertionError
        If the `indices_radar_plot` function does not return the expected
        figure.
    """
    fig = visualizations.indices_radar_plot(
        sample_df_fixt, indices=["index1", "index2"], agg_type="mean", show_plot=False
    )
    assert isinstance(fig, go.Figure)
    assert "Radar Plot - Comparison between indices" in fig.layout.title.text


def test_indices_radar_plot_invalid_agg_type(sample_df_fixt):
    """
    Tests the `indices_radar_plot` function with an invalid aggregation type.

    Parameters
    ----------
    sample_df_fixt : pd.DataFrame
        Sample DataFrame provided by the fixture.

    Assertions
    ----------
    ValueError
        If the `indices_radar_plot` function raises a ValueError for
        invalid aggregation type.
    """
    with pytest.raises(ValueError):
        visualizations.indices_radar_plot(
            sample_df_fixt,
            indices=["index1", "index2"],
            agg_type="invalid",
            show_plot=False,
        )


def test_indices_radar_plot_empty_indices(sample_df_fixt):
    """
    Tests the `indices_radar_plot` function with empty indices.

    Parameters
    ----------
    sample_df_fixt : pd.DataFrame
        Sample DataFrame provided by the fixture.

    Assertions
    ----------
    ValueError
        If the `indices_radar_plot` function raises a ValueError for empty
        indices.
    """
    with pytest.raises(ValueError):
        visualizations.indices_radar_plot(
            sample_df_fixt, indices=[], agg_type="mean", show_plot=False
        )


def test_indices_histogram_plot(sample_df_fixt):
    """
    Tests the `indices_histogram_plot` function with valid parameters.

    Parameters
    ----------
    sample_df_fixt : pd.DataFrame
        Sample DataFrame provided by the fixture.

    Assertions
    ----------
    AssertionError
        If the `indices_histogram_plot` function does not return the
        expected figure.
    """
    fig = visualizations.indices_histogram_plot(
        sample_df_fixt, indices=["index1", "index2"], show_plot=False
    )
    assert isinstance(fig, go.Figure)
    assert "Histogram Plot - Distribution of selected indices" in fig.layout.title.text


def test_indices_histogram_plot_invalid_group_by(sample_df_fixt):
    """
    Tests the `indices_histogram_plot` function with an invalid group
    parameter.

    Parameters
    ----------
    sample_df_fixt : pd.DataFrame
        Sample DataFrame provided by the fixture.

    Assertions
    ----------
    SchemaError
        If the `indices_histogram_plot` function raises a SchemaError for
        invalid group parameter.
    """
    with pytest.raises(SchemaError):
        visualizations.indices_histogram_plot(
            sample_df_fixt, indices=["index1"], group_by="index3", show_plot=False
        )


def test_indices_histogram_plot_empty_indices(sample_df_fixt):
    """
    Tests the `indices_histogram_plot` function with empty indices.

    Parameters
    ----------
    sample_df_fixt : pd.DataFrame
        Sample DataFrame provided by the fixture.

    Assertions
    ----------
    ValueError
        If the `indices_histogram_plot` function raises a ValueError for
        empty indices.
    """
    with pytest.raises(ValueError, match="must not be empty"):
        visualizations.indices_histogram_plot(sample_df_fixt, indices=[])


def test_indices_violin_plot(sample_df_fixt):
    """
    Tests the `indices_violin_plot` function with valid parameters.

    Parameters
    ----------
    sample_df_fixt : pd.DataFrame
        Sample DataFrame provided by the fixture.

    Assertions
    ----------
    AssertionError
        If the `indices_violin_plot` function does not return the expected
        figure.
    """
    fig = visualizations.indices_violin_plot(
        sample_df_fixt, indices=["index1", "index2"], show_plot=False
    )
    assert isinstance(fig, go.Figure)
    assert "Violin Plot - Distribution of selected indices" in fig.layout.title.text


def test_indices_violin_plot_invalid_group_by(sample_df_fixt):
    """
    Tests the `indices_violin_plot` function with an invalid group parameter.

    Parameters
    ----------
    sample_df_fixt : pd.DataFrame
        Sample DataFrame provided by the fixture.

    Assertions
    ----------
    SchemaError
        If the `indices_violin_plot` function raises a SchemaError for
        invalid group parameter.
    """
    with pytest.raises(SchemaError):
        visualizations.indices_violin_plot(
            sample_df_fixt, indices=["index1"], group_by="invalid", show_plot=False
        )


def test_indices_violin_plot_empty_indices(sample_df_fixt):
    """
    Tests the `indices_violin_plot` function with empty indices.

    Parameters
    ----------
    sample_df_fixt : pd.DataFrame
        Sample DataFrame provided by the fixture.

    Assertions
    ----------
    ValueError
        If the `indices_violin_plot` function raises a ValueError for
        empty indices.
    """
    with pytest.raises(ValueError):
        visualizations.indices_violin_plot(sample_df_fixt, indices=[], show_plot=False)


def test_spectrogram_plot(sample_wav_file_fixt):
    """
    Test if spectrogram plot is generated correctly from a WAV file.

    Parameters
    ----------
    sample_wav_file_fixt : str
        Path to the sample WAV file.

    Assertions
    ----------
    AssertionError
        If the generated plot is not an instance of go.Figure
        or if the plot title does not contain expected text.
    """
    fig = visualizations.spectrogram_plot(
        file_path=str(sample_wav_file_fixt), mode="psd", show_plot=False
    )

    assert isinstance(fig, go.Figure)
    assert "Spectrogram generated from the file test.wav" in fig.layout.title.text


def test_spectrogram_plot_invalid_mode(sample_wav_file_fixt):
    """
    Test if an error is raised for invalid mode parameter.

    Parameters
    ----------
    sample_wav_file_fixt : str
        Path to the sample WAV file.

    Assertions
    ----------
    AssertionError
        If the call to spectrogram_plot with an invalid mode
        parameter does not raise ValueError.
    """
    with pytest.raises(ValueError):
        visualizations.spectrogram_plot(
            file_path=str(sample_wav_file_fixt), mode="invalid", show_plot=False
        )


def test_false_color_spectrogram_plot_valid_input():
    """
    Test the `false_color_spectrogram_plot` function with valid input.

    This test creates a DataFrame with 1D arrays for each index column,
    runs the `false_color_spectrogram_plot` function, and verifies
    that the output spectrogram has the expected shape and dtype.

    Assertions
    ----------
    - The shape of the resulting spectrogram should be (10, 100, 3).
    - The spectrogram values should be normalized to uint8 dtype, in the range [0, 255].

    Raises
    ------
    AssertionError
        If the shape or dtype of the spectrogram is not as expected.
    """
    # Create a sample dataframe
    data = {
        "timestamp": pd.date_range("2023-01-01", periods=100, freq="s"),
        "index1": [np.random.rand(10) for _ in range(100)],
        "index2": [np.random.rand(10) for _ in range(100)],
        "index3": [np.random.rand(10) for _ in range(100)],
    }
    df = pd.DataFrame(data)

    print(df)

    indices = ["index1", "index2", "index3"]

    # Run the function with valid input
    spectrogram = visualizations.false_color_spectrogram_plot(
        df, "timestamp", indices, display=False
    )

    # Assertions
    assert spectrogram.shape == (
        10,
        100,
        3,
    ), "The spectrogram should have a shape of (100, 10, 3)."
    assert spectrogram.dtype == np.uint8, (
        "The spectrogram values should be in the range of [0, 255]."
    )


def test_false_color_spectrogram_plot_empty_indices():
    """
    Test the `false_color_spectrogram_plot` function with an empty indices list.

    This test verifies that the function raises an `IndexError` when called
    with an empty list of acoustic indices.

    Raises
    ------
    IndexError
        If the indices list is empty.
    """
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2023-01-01", periods=100, freq="s"),
            "index1": np.random.rand(100),
        }
    )

    with pytest.raises(IndexError):
        visualizations.false_color_spectrogram_plot(df, "timestamp", [], display=False)


def test_false_color_spectrogram_plot_invalid_index():
    """
    Test the `false_color_spectrogram_plot` function with an invalid index.

    This test verifies that the function raises an `AssertionError` when the
    specified index is not found in the DataFrame columns.

    Raises
    ------
    AssertionError
        If the specified index is not present in the DataFrame.
    """
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2023-01-01", periods=100, freq="s"),
            "index1": np.random.rand(100),
        }
    )

    with pytest.raises(AssertionError):
        visualizations.false_color_spectrogram_plot(
            df, "timestamp", ["invalid_index"], display=False
        )


def test_false_color_spectrogram_plot_invalid_unit():
    """
    Test the `false_color_spectrogram_plot` function with an invalid unit.

    This test checks that the function raises an `Exception` when an invalid
    unit is passed for truncating timestamps.

    Raises
    ------
    Exception
        If the unit is not one of the accepted time units.
    """
    data = {
        "timestamp": pd.date_range("2023-01-01", periods=100, freq="s"),
        "index1": [np.random.rand(10) for _ in range(100)],
        "index2": [np.random.rand(10) for _ in range(100)],
        "index3": [np.random.rand(10) for _ in range(100)],
    }
    df = pd.DataFrame(data)

    with pytest.raises(Exception, match="invalid_unit is not available"):
        visualizations.false_color_spectrogram_plot(
            df,
            "timestamp",
            ["index1", "index2", "index3"],
            unit="invalid_unit",
            display=False,
        )


@mock.patch("plotly.graph_objects.Figure.show")
def test_display_false_color_spectrogram_plot(mock_show):
    """
    Test the display functionality of `false_color_spectrogram_plot`.

    This test creates a DataFrame with 1D arrays for the index columns,
    runs the `false_color_spectrogram_plot` function with `display=True`,
    and checks if the plot is displayed using Plotly.

    Parameters
    ----------
    mock_show : mock.Mock
        Mock object for Plotly's `Figure.show` function to prevent
        actual display during the test.

    Assertions
    ----------
    - Verifies that the `show` function was called exactly once.
    """
    # Create a sample dataframe
    data = {
        "timestamp": pd.date_range("2023-01-01", periods=100, freq="s"),
        "index1": [np.random.rand(10) for _ in range(100)],
        "index2": [np.random.rand(10) for _ in range(100)],
        "index3": [np.random.rand(10) for _ in range(100)],
    }
    df = pd.DataFrame(data)

    indices = ["index1", "index2", "index3"]

    # Test the display functionality with valid data
    visualizations.false_color_spectrogram_plot(
        df, "timestamp", indices, display=True, fig_size={"width": 1000, "height": 500}
    )

    # Assert that the show function was called to display the plot
    mock_show.assert_called_once()


# ------------ Test visualizations.diel_plot -------------------------------------
def _filled_cells(fig):
    """Return the cells of a diel plot that have a value: {(day, time): value}."""
    heatmap = fig.data[0]
    return {
        (str(day)[:10], time): value
        for day, row in zip(heatmap.y, heatmap.z, strict=True)
        for time, value in zip(heatmap.x, row, strict=True)
        if not np.isnan(value)
    }


def test_diel_plot_time_parsing():
    """
    Test that the 'time' column is correctly parsed into a 24-hour format.

    This function verifies that the diel_plot function correctly converts
    time strings in different formats (e.g., '9am', '10:30 PM') to the
    'HH:MM' 24-hour format. It also checks if the returned object is a
    Plotly figure.

    Parameters
    ----------
    None

    Returns
    -------
    None

    Raises
    ------
    AssertionError
        If the 'time' column is not correctly parsed or the returned object
        is not a Plotly figure.
    """
    df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-01"],
            "time": ["9am", "10:30 PM"],  # These times should be parsed
            "length": [10, 15],
            "group": ["1", "2"],
        }
    )

    fig = visualizations.diel_plot(
        df, "date", "time", "length", 15, "group", show_plot=False
    )

    # Check that the returned object is a Plotly figure
    assert isinstance(fig, Figure)

    # Ensure that time is correctly parsed into 24-hour format
    assert _filled_cells(fig) == {
        ("2024-01-01", "09:00"): 1,
        ("2024-01-01", "22:30"): 1,
    }


def test_diel_plot_time_truncation():
    """
    Test that the 'time' column is truncated based on the time_bin_size.

    This function verifies that the diel_plot function truncates the time
    values to the nearest bin, as defined by the time_bin_size parameter.

    Parameters
    ----------
    None

    Returns
    -------
    None

    Raises
    ------
    AssertionError
        If the 'time' column is not correctly truncated based on the
        time_bin_size.
    """
    df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-01"],
            "time": [
                "09:07",
                "10:44",
            ],  # These times should be truncated based on time_bin_size
            "length": [10, 15],
            "group": ["1", "2"],
        }
    )

    fig = visualizations.diel_plot(
        df, "date", "time", "length", 20, "group", show_plot=False
    )

    # Check that the times have been truncated to the start of their bin
    assert _filled_cells(fig) == {
        ("2024-01-01", "09:00"): 1,
        ("2024-01-01", "10:40"): 1,
    }


def test_diel_plot_aggregation():
    """
    Test that aggregation by mean is correctly applied in diel_plot.

    This function checks that the diel_plot function correctly aggregates
    values by the 'mean' when the agg_type parameter is set to 'mean'.
    It ensures that the result is not based on counts.

    Parameters
    ----------
    None

    Returns
    -------
    None

    Raises
    ------
    AssertionError
        If the aggregation is not correctly performed or the plot is
        counting samples instead.
    """
    df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-01", "2024-01-02"],
            "time": ["09:00", "09:00", "10:00"],
            "length": [10, 20, 30],
            "group": [1, 2, 3],
        }
    )

    # Check aggregation by mean
    fig = visualizations.diel_plot(
        df, "date", "time", "length", 40, "group", agg_type="mean", show_plot=False
    )

    # The mean of group values for 2024-01-01 09:00 should be calculated
    assert (
        "Number of samples" not in fig.data[0].colorbar.title.text
    )  # Verify it's not counting


def test_diel_plot_invalid_time_bin_size():
    """
    Test that a ValueError is raised for invalid time_bin_size.

    This function checks that the diel_plot function raises a ValueError
    when an invalid time_bin_size (not between 1 and 60) is provided.

    Parameters
    ----------
    None

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If time_bin_size is not an integer between 1 and 60.
    """
    df = pd.DataFrame(
        {"date": ["2024-01-01"], "time": ["09:00"], "length": [5], "group": ["1"]}
    )

    with pytest.raises(
        ValueError, match="time_bin_size must be an integer between 1 and 60"
    ):
        _ = visualizations.diel_plot(df, "date", "time", "length", 65, "group")


def test_diel_plot_none_agg_type():
    """
    Test that a ValueError is raised when agg_type is None.

    This function checks that the diel_plot function raises a ValueError
    when agg_type is None, which is not a valid value.

    Parameters
    ----------
    None

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If agg_type is set to None.
    """
    df = pd.DataFrame(
        {"date": ["2024-01-01"], "time": ["09:00"], "length": [5], "group": [1]}
    )

    with pytest.raises(ValueError, match="agg_type should not be None"):
        _ = visualizations.diel_plot(df, "date", "time", "length", 30, "group")


def test_diel_plot_warning_duration_greater_than_time_bin_size():
    """
    Test that a UserWarning is raised when duration exceeds time_bin_size.

    This function checks that the diel_plot function raises a UserWarning
    when a row has a duration greater than the time_bin_size parameter.

    Parameters
    ----------
    None

    Returns
    -------
    None

    Raises
    ------
    UserWarning
        If rows have a duration greater than the time_bin_size.
    """
    df = pd.DataFrame(
        {
            "date": ["2024-01-01"],
            "time": ["09:00"],
            "length": [3000],  # Greater than time_bin_size
            "group": ["1"],
        }
    )

    with pytest.warns(
        UserWarning, match="rows have a duration greater than the time_bin_size"
    ):
        _ = visualizations.diel_plot(
            df, "date", "time", "length", 15, "group", show_plot=False
        )


# ------------ Test visualizations.polar_bar_plot -------------------------------------
def test_polar_bar_plot_valid_input():
    """
    Test the `polar_bar_plot` function with valid input.

    This test verifies that the function generates a valid plotly figure
    when provided with a valid DataFrame. Specifically, it checks that the
    returned object is a `plotly.graph_objects.Figure`.

    Parameters
    ----------
    None

    Raises
    ------
    AssertionError
        If the returned object is not a plotly Figure.
    """
    # Create a valid DataFrame for testing
    df = pd.DataFrame(
        {
            "date": pd.date_range(start="2023-01-01", periods=366, freq="D"),
            "category": ["A", "B", "C"] * 122,
        }
    )

    # Test the function with valid input
    fig = visualizations.polar_bar_plot(
        df, "date", "category", percent=False, show_plot=False
    )

    # Check if the returned object is a plotly figure
    assert isinstance(fig, go.Figure)


def test_missing_column():
    """
    Test the `polar_bar_plot` function with valid input.

    This test verifies that the function generates a valid plotly figure
    when provided with a valid DataFrame. Specifically, it checks that the
    returned object is a `plotly.graph_objects.Figure`.

    Parameters
    ----------
    None

    Raises
    ------
    SchemaError
        If the returned object is not a plotly Figure.

    """
    # Create a DataFrame missing the required columns
    df = pd.DataFrame(
        {
            "date": pd.date_range(start="2023-01-01", periods=366, freq="D"),
            "wrong_category": ["A", "B", "C"] * 122,
        }
    )

    # Expect a SchemaError due to the missing category column
    with pytest.raises(SchemaError):
        visualizations.polar_bar_plot(
            df, "date", "category", percent=False, show_plot=False
        )


def test_invalid_category_type():
    """
    Test the `polar_bar_plot` function with invalid category types.

    This test checks that the function raises a `ValueError` when the
    `categories_col` contains continuous data instead of discrete categories.

    Parameters
    ----------
    None

    Raises
    ------
    ValueError
        If the `categories_col` contains continuous data instead of discrete categories.
    """
    # Create a DataFrame with invalid category type (continuous instead of discrete)
    df = pd.DataFrame(
        {
            "date": pd.date_range(start="2023-01-01", periods=365, freq="D"),
            "category": np.linspace(
                0, 1, 365
            ),  # Continuous values instead of categorical
        }
    )

    # Expect a ValueError due to continuous data in the category column
    with pytest.raises(ValueError):
        visualizations.polar_bar_plot(
            df, "date", "category", percent=False, show_plot=False
        )


def test_invalid_dates_warning():
    """
    Test the `polar_bar_plot` function with invalid date values.

    This test checks that the function raises a `UserWarning` when invalid
    date values are present in the DataFrame. Rows with invalid dates should
    be ignored in the plot.

    Parameters
    ----------
    None

    Raises
    ------
    UserWarning
        If invalid dates are found in the `date_time_col`.
    """
    # Create a DataFrame with invalid dates
    df = pd.DataFrame(
        {
            "date": ["2023-01-01", "invalid_date", "2023-01-03"],
            "category": ["A", "B", "C"],
        }
    )

    # Expect a warning due to the invalid date
    with pytest.warns(UserWarning, match="1 rows have invalid dates"):
        visualizations.polar_bar_plot(
            df, "date", "category", percent=False, show_plot=False
        )


def test_percentage_mode():
    """
    Test the `polar_bar_plot` function with percentage mode enabled.

    This test verifies that the function returns a valid plotly figure when
    the `percent` parameter is set to True. The plot should display data as
    percentages rather than raw counts.

    Parameters
    ----------
    None

    Raises
    ------
    AssertionError
        If the returned object is not a plotly Figure.
    """
    # Create a valid DataFrame for testing
    df = pd.DataFrame(
        {
            "date": pd.date_range(start="2023-01-01", periods=366, freq="D"),
            "category": ["A", "B", "C"] * 122,
        }
    )

    # Test the function with percent=True
    fig = visualizations.polar_bar_plot(
        df, "date", "category", percent=True, show_plot=False
    )

    # Check if the returned object is a plotly figure
    assert isinstance(fig, go.Figure)


def test_figure_custom_dimensions():
    """
    Test the `polar_bar_plot` function with custom figure dimensions.

    This test verifies that the function correctly applies custom height and
    width dimensions to the plot layout when passed as keyword arguments.

    Parameters
    ----------
    None

    Raises
    ------
    AssertionError
        If the figure layout height or width does not match the expected values.
    """
    # Create a valid DataFrame for testing
    df = pd.DataFrame(
        {
            "date": pd.date_range(start="2023-01-01", periods=366, freq="D"),
            "category": ["A", "B", "C"] * 122,
        }
    )

    # Test with custom figure dimensions
    fig = visualizations.polar_bar_plot(
        df, "date", "category", percent=False, show_plot=False, height=500, width=700
    )

    # Check if the layout has the correct height and width
    assert fig.layout.height == 500
    assert fig.layout.width == 700


# ------------ Test visualizations.parallel_coordinates_plot -------------------------------------
def test_returns_figure(sample_df_fixt):
    """
    Test that the parallel_coordinates_plot function returns a Figure.

    Parameters
    ----------
    sample_df_fixt : pandas.DataFrame
        A fixture providing a sample DataFrame to use as plot input.

    Returns
    -------
    None

    Raises
    ------
    AssertionError
        If the returned object is not an instance of Figure.

    Notes
    -----
    Asserts that the figure returned by the plot function is of the correct type.
    """
    fig = visualizations.parallel_coordinates_plot(
        sample_df_fixt, ["index1", "index2"], color_col="group", show_plot=False
    )
    assert isinstance(fig, Figure)


def test_axes_labels(sample_df_fixt):
    """
    Test that dimension labels in the parallel coordinates plot match input columns.

    Parameters
    ----------
    sample_df_fixt : pandas.DataFrame
        A fixture with data columns used for plotting.

    Returns
    -------
    None

    Raises
    ------
    AssertionError
        If the plot labels do not match the specified input indices.

    Notes
    -----
    Ensures that the correct labels are displayed on the plot axes.
    """
    fig = visualizations.parallel_coordinates_plot(
        sample_df_fixt, ["index1", "index2"], color_col="group", show_plot=False
    )
    labels = [dim["label"] for dim in fig.data[0]["dimensions"]]
    assert set(labels) == {"index1", "index2"}


def test_color_array_length(sample_df_fixt):
    """
    Test that the color array length matches the number of DataFrame rows.

    Parameters
    ----------
    sample_df_fixt : pandas.DataFrame
        Input data for plotting.

    Returns
    -------
    None

    Raises
    ------
    AssertionError
        If the color array length is not equal to the number of rows in the DataFrame.

    Notes
    -----
    Verifies correct mapping between data and coloring.
    """
    fig = visualizations.parallel_coordinates_plot(
        sample_df_fixt, ["index1", "index2"], color_col="group", show_plot=False
    )
    color_arr = fig.data[0]["line"]["color"]
    assert len(color_arr) == len(sample_df_fixt)


def test_numeric_coloring(sample_df_fixt):
    """
    Test support for numeric coloring in the parallel coordinates plot.

    Parameters
    ----------
    sample_df_fixt : pandas.DataFrame
        Input data, extended with a numeric coloring column.

    Returns
    -------
    None

    Raises
    ------
    AssertionError
        If the returned object is not a Figure or labels are incorrect.

    Notes
    -----
    Confirms that numeric features can be used for plot coloring and that labels remain accurate.
    """
    sample_df_fixt["numeric_group"] = [1, 2, 1, 2, 3]
    fig = visualizations.parallel_coordinates_plot(
        sample_df_fixt, ["index1", "index2"], color_col="numeric_group", show_plot=False
    )
    assert isinstance(fig, Figure)
    labels = [dim["label"] for dim in fig.data[0]["dimensions"]]
    assert set(labels) == {"index1", "index2"}


def test_empty_indices_raises(sample_df_fixt):
    """
    Test that providing an empty list of indices raises IndexError.

    Parameters
    ----------
    sample_df_fixt : pandas.DataFrame
        Input data for plotting.

    Returns
    -------
    None

    Raises
    ------
    IndexError
        If indices list is empty.

    Notes
    -----
    Checks input validation for the expected minimum number of indices.
    """
    with pytest.raises(IndexError):
        visualizations.parallel_coordinates_plot(
            sample_df_fixt, [], color_col="group", show_plot=False
        )


def test_one_index_raises(sample_df_fixt):
    """
    Test that providing a single index for parallel coordinates raises IndexError.

    Parameters
    ----------
    sample_df_fixt : pandas.DataFrame
        Input data for plotting.

    Returns
    -------
    None

    Raises
    ------
    IndexError
        If only one index is provided.

    Notes
    -----
    Verifies enforcement of the minimum required number of plotting dimensions.
    """
    with pytest.raises(IndexError):
        visualizations.parallel_coordinates_plot(
            sample_df_fixt, ["index1"], color_col="group", show_plot=False
        )


def test_index_not_in_df_raises(sample_df_fixt):
    """
    Test that referencing a non-existent index column raises AssertionError.

    Parameters
    ----------
    sample_df_fixt : pandas.DataFrame
        Input data for plotting.

    Returns
    -------
    None

    Raises
    ------
    AssertionError
        If an index is not present in the DataFrame columns.

    Notes
    -----
    Ensures robust handling of invalid column references.
    """
    with pytest.raises(AssertionError):
        visualizations.parallel_coordinates_plot(
            sample_df_fixt, ["index2", "not_found"], color_col="group", show_plot=False
        )


def test_color_col_missing_raises(sample_df_fixt):
    """
    Test that specifying a missing color column raises AssertionError.

    Parameters
    ----------
    sample_df_fixt : pandas.DataFrame
        Input DataFrame for plotting.

    Returns
    -------
    None

    Raises
    ------
    AssertionError
        If the specified color_col does not exist in the DataFrame.

    Notes
    -----
    Ensures proper validation and error reporting for the coloring column argument.
    """
    with pytest.raises(AssertionError):
        visualizations.parallel_coordinates_plot(
            sample_df_fixt,
            ["index1", "index2"],
            color_col="missing_col",
            show_plot=False,
        )


# --- F0.8b: spectrogram modes, aggregation, polar angles ----------------------


def _maad_spectrogram(file_path, mode):
    """The spectrogram maad computes with spectrogram_plot's defaults."""
    s, fs = sound.load(str(file_path))
    sxx, _, _, _ = sound.spectrogram(s, fs, nperseg=1024, mode=mode, window="hann")
    return sxx


def test_LOG_V08_default_mode_is_psd(sample_wav_file_fixt):
    """Without a mode, the plot shows the PSD in dB, at the default size."""
    fig = visualizations.spectrogram_plot(str(sample_wav_file_fixt), show_plot=False)

    expected = util.power2dB(_maad_spectrogram(sample_wav_file_fixt, "psd"))
    np.testing.assert_allclose(np.asarray(fig.data[0].z), expected)
    assert (fig.layout.height, fig.layout.width) == (500, 1200)


def test_LOG_V08_amplitude_mode(sample_wav_file_fixt):
    """The documented amplitude mode is accepted and shows the amplitude in dB."""
    fig = visualizations.spectrogram_plot(
        str(sample_wav_file_fixt), mode="amplitude", show_plot=False
    )

    expected = util.amplitude2dB(_maad_spectrogram(sample_wav_file_fixt, "amplitude"))
    np.testing.assert_allclose(np.asarray(fig.data[0].z), expected)


def test_LOG_V08_complex_mode_is_real(sample_wav_file_fixt):
    """The complex mode shows the dB of the magnitude, a real array."""
    fig = visualizations.spectrogram_plot(
        str(sample_wav_file_fixt), mode="complex", show_plot=False
    )

    z = np.asarray(fig.data[0].z)
    expected = util.amplitude2dB(
        np.abs(_maad_spectrogram(sample_wav_file_fixt, "complex"))
    )
    assert np.isrealobj(z)
    np.testing.assert_allclose(z, expected)


def test_LOG_V08_mean_mode_rejected(sample_wav_file_fixt):
    """The mean mode, which scikit-maad does not have, fails at the check."""
    with pytest.raises(ValueError, match="'mean' is not in"):
        visualizations.spectrogram_plot(
            str(sample_wav_file_fixt), mode="mean", show_plot=False
        )


def test_LOG_V08_fig_size_is_used(sample_wav_file_fixt):
    """The size given by the user is not overwritten."""
    fig = visualizations.spectrogram_plot(
        str(sample_wav_file_fixt),
        fig_size={"height": 300, "width": 400},
        show_plot=False,
    )

    assert (fig.layout.height, fig.layout.width) == (300, 400)


@pytest.mark.parametrize(
    "agg_type, pandas_name",
    [
        ("mean", "mean"),
        ("median", "median"),
        ("stddev", "std"),
        ("var", "var"),
        ("max", "max"),
        ("min", "min"),
    ],
)
def test_LOG_V12_aggregation(agg_type, pandas_name):
    """Every aggregation works and aggregates only the requested column."""
    df = pd.DataFrame(
        {
            "date": ["2024-01-01"] * 3 + ["2024-01-02"] * 2,
            "time": ["09:00"] * 5,
            "value": [1.0, 2.0, 4.0, 3.0, 5.0],
        }
    )

    fig = visualizations.diel_plot(
        df, "date", "time", None, 60, "value", agg_type, show_plot=False
    )

    assert _filled_cells(fig) == pytest.approx(
        {
            ("2024-01-01", "09:00"): df["value"][:3].agg(pandas_name),
            ("2024-01-02", "09:00"): df["value"][3:].agg(pandas_name),
        }
    )


def test_LOG_V12_diel_plot_stddev():
    """diel_plot with agg_type='stddev' plots the standard deviation."""
    df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"],
            "time": ["09:00", "09:00", "10:00", "10:00"],
            "length": [10, 20, 30, 30],
            "value": [1.0, 3.0, 2.0, 6.0],
        }
    )

    fig = visualizations.diel_plot(
        df, "date", "time", "length", 40, "value", agg_type="stddev", show_plot=False
    )

    assert _filled_cells(fig) == pytest.approx(
        {
            ("2024-01-01", "08:40"): np.std([1, 3], ddof=1),
            ("2024-01-02", "10:00"): np.std([2, 6], ddof=1),
        }
    )


def _polar_df():
    """A non-leap year with two categories, one of them missing on many days."""
    days = pd.date_range(start="2023-01-01", end="2023-12-31", freq="D")
    rows = [{"date": day, "category": "A"} for day in days]
    rows += [{"date": day, "category": "B"} for day in days[::7]]
    return pd.DataFrame(rows)


def test_LOG_V30_angles_are_fractions_of_the_year():
    """Every day gets its own angle below 360, and month ticks sit on day 1 of each month."""
    fig = visualizations.polar_bar_plot(
        _polar_df(), "date", "category", show_plot=False
    )

    trace_a = next(trace for trace in fig.data if trace.name == "A")
    theta = np.asarray(trace_a.theta, dtype=float)
    assert len(np.unique(theta)) == 365
    assert theta.min() == 0
    assert theta.max() < 360

    month_starts = pd.date_range(start="2023-01-01", periods=12, freq="MS").day_of_year
    angle_of_day = dict(zip(range(1, 366), theta, strict=True))
    expected_ticks = [angle_of_day[day] for day in month_starts]
    np.testing.assert_allclose(fig.layout.polar.angularaxis.tickvals, expected_ticks)


def test_LOG_V31_no_phantom_category():
    """Days without data do not add a category "0"."""
    fig = visualizations.polar_bar_plot(
        _polar_df(), "date", "category", show_plot=False
    )

    assert sorted(trace.name for trace in fig.data) == ["A", "B"]


@pytest.mark.parametrize("dtype", ["object", "string", "category"])
def test_LOG_V41_text_colors_are_categories(dtype):
    """Text colors get one code per category whatever the pandas string dtype."""
    df = pd.DataFrame(
        {
            "index1": [0.1, 0.2, 0.3, 0.4],
            "index2": [1.0, 2.0, 3.0, 4.0],
            "group": pd.Series(["b", "a", "b", "c"], dtype=dtype),
        }
    )

    fig = visualizations.parallel_coordinates_plot(
        df, ["index1", "index2"], color_col="group", show_plot=False
    )

    assert list(fig.data[0].line.color) == [1, 0, 1, 2]
    assert (fig.data[0].line.cmin, fig.data[0].line.cmax) == (0, 2)


def test_LOG_V41_numeric_categories_are_categories():
    """A categorical column of numbers is colored by category, not as a number."""
    df = pd.DataFrame(
        {
            "index1": [0.1, 0.2, 0.3],
            "index2": [1.0, 2.0, 3.0],
            "site": pd.Categorical([30, 10, 30]),
        }
    )

    fig = visualizations.parallel_coordinates_plot(
        df, ["index1", "index2"], color_col="site", show_plot=False
    )

    assert list(fig.data[0].line.color) == [1, 0, 1]


def _colors(values):
    """Return the figure, and the color of each legend entry, for a color column."""
    df = pd.DataFrame({"a": [0.1, 0.2, 0.3], "b": [1.0, 2.0, 3.0], "color": values})
    fig = visualizations.parallel_coordinates_plot(
        df, ["a", "b"], color_col="color", show_plot=False
    )
    legend = {
        re.search(r">([^<>]+)</span>$", item.text)[1]: re.search(
            r"color:([^;]+);", item.text
        )[1]
        for item in fig.layout.annotations
    }
    return fig.data[0].line, legend


@pytest.mark.parametrize("dtype", ["object", "string", "category"])
def test_LOG_V42_missing_category_has_its_own_color(dtype):
    """A missing value does not move the colors of the other categories."""
    line, legend = _colors(pd.Series(["b", None, "a"], dtype=dtype))

    assert list(line.color) == [1, 2, 0]
    assert (line.cmin, line.cmax) == (0, 2)
    assert list(legend) == ["a", "b", "(missing)"]
    assert legend["(missing)"] == "lightgray"
    # The color of each line is the one in the legend.
    assert [color for _, color in line.colorscale] == list(legend.values())


def test_LOG_V42_missing_label_is_not_a_category():
    """A category named like the missing values keeps its own legend entry."""
    line, legend = _colors(["(missing)", None, "a"])

    assert list(line.color) == [0, 2, 1]
    assert list(legend) == ["(missing)", "a", "((missing))"]
    assert legend["((missing))"] == "lightgray"


@pytest.mark.parametrize("dtype", ["bool", "boolean"])
def test_LOG_V42_booleans_are_categories(dtype):
    """True and False get a legend, not a color bar."""
    line, legend = _colors(pd.Series([True, False, True], dtype=dtype))

    assert list(line.color) == [1, 0, 1]
    assert list(legend) == ["False", "True"]
    assert not line.showscale


def test_LOG_V42_missing_number():
    """A missing number does not hide the limits of the color bar."""
    line, legend = _colors([float("nan"), 5.0, 2.0])

    assert (line.cmin, line.cmax) == (2, 5)
    assert not legend


def _grouped(groups):
    """Return a DataFrame with two indices and the given groups."""
    return pd.DataFrame(
        {
            "b": [0.0, 1.0, 3.0, 4.0],
            "a": [10.0, 20.0, 20.0, 10.0],
            "site": pd.Series(groups),
        }
    )


@pytest.mark.parametrize(
    "plot",
    [
        lambda df: visualizations.indices_radar_plot(df, ["a"], "mean", ["no"]),
        lambda df: visualizations.indices_histogram_plot(df, ["a"], "no"),
        lambda df: visualizations.indices_violin_plot(df, ["a"], "no"),
    ],
    ids=["radar", "histogram", "violin"],
)
def test_LOG_V01_missing_column_is_named(plot):
    """The error names the grouping column that the DataFrame does not have."""
    with pytest.raises(SchemaError, match=r"\['no'\]"):
        plot(_grouped(["x", "y", "x", "y"]))


def test_radar_plot_limits_the_grouping_columns():
    """The radar plot groups by two columns at most."""
    with pytest.raises(CategoryLimitError):
        visualizations.indices_radar_plot(
            _grouped(["x"] * 4), ["a"], "mean", ["site", "a", "b"]
        )


@pytest.mark.parametrize("dtype", ["object", "string", "category"])
def test_LOG_V02_radar_missing_group(dtype):
    """Rows without a group are a group of their own, not an IndexError."""
    df = _grouped(pd.Series(["y", None, "x", "y"], dtype=dtype))

    fig = visualizations.indices_radar_plot(
        df, ["b", "a"], "mean", ["site"], show_plot=False
    )

    assert [trace.name for trace in fig.data] == ["y", "x", "(missing)"]
    assert [list(trace.r) for trace in fig.data] == [
        [0.5, 0, 0.5],
        [0.75, 1, 0.75],
        [0.25, 1, 0.25],
    ]
    assert list(fig.data[0].theta) == ["b", "a", "b"]


def test_radar_plot_two_groups():
    """There is a panel per first group, and one legend entry per second group."""
    df = _grouped(["x", "x", "y", None]).assign(hour=[1, 2, 2, 2])

    fig = visualizations.indices_radar_plot(
        df, ["b", "a"], "max", ["site", "hour"], max_cols=2, show_plot=False
    )

    assert [title.text for title in fig.layout.annotations] == ["x", "y", "(missing)"]
    traces = [(t.subplot, t.name, t.showlegend, t.line.color) for t in fig.data]
    blue, red = qualitative.Plotly[:2]
    assert traces == [
        ("polar", "1", True, blue),
        ("polar", "2", True, red),
        ("polar2", "2", False, red),
        ("polar3", "2", False, red),
    ]


@pytest.mark.parametrize("agg_type", ["mean", "stddev", "max"])
def test_LOG_V03_radar_constant_index(agg_type):
    """An index with one value is 0 in the plot, instead of missing."""
    df = _grouped(["x"] * 4).assign(a=7.0)

    fig = visualizations.indices_radar_plot(df, ["a", "b"], agg_type, show_plot=False)

    assert fig.data[0].r[0] == 0
    assert fig.data[0].r[1] > 0


def test_LOG_V04_histogram_groups_have_their_names():
    """Each panel, and its legend entry, has the name of its group."""
    df = _grouped([5, None, 3, 5])

    fig = visualizations.indices_histogram_plot(df, ["b"], "site", show_plot=False)

    names = ["5.0", "3.0", "(missing)"]
    assert [trace.name for trace in fig.data] == names
    assert [title.text for title in fig.layout.annotations] == names
    assert [list(trace.x) for trace in fig.data] == [[0, 4], [3], [1]]


def test_LOG_V05_layout_has_only_the_axes_of_the_plot():
    """The histogram has no polar axis."""
    fig = visualizations.indices_histogram_plot(
        _grouped(["x"] * 4), ["a", "b"], show_plot=False
    )

    assert "polar" not in fig.layout.to_plotly_json()
    assert [trace.name for trace in fig.data] == ["a", "b"]


def test_violin_plot_groups():
    """Each index has a violin per group, and each group one legend entry."""
    df = _grouped([5, None, 3, 5])

    fig = visualizations.indices_violin_plot(df, ["b", "a"], "site", show_plot=False)

    names = ["5.0", "3.0", "(missing)"]
    assert [trace.name for trace in fig.data] == names * 2
    assert [trace.showlegend for trace in fig.data] == [True] * 3 + [False] * 3
    assert [list(trace.y) for trace in fig.data[:3]] == [[0, 4], [3], [1]]
    assert list(fig.data[0].x) == ["5.0", "5.0"]
    # Numbers as names would be positions on a numeric axis.
    assert fig.layout.xaxis.type == fig.layout.xaxis2.type == "category"


def test_PERF_V01_radar_copies_only_its_columns():
    """The radar plot does not copy the other columns, such as arrays per bin."""
    df = _grouped(["x", "y", "x", "y"]).assign(bins=[[0.0, 1.0]] * 4)
    copied = []
    copy = pd.DataFrame.copy

    def record(self, *args, **kwargs):
        copied.extend(self.columns)
        return copy(self, *args, **kwargs)

    # copy.deepcopy(df) also calls DataFrame.copy.
    with mock.patch.object(pd.DataFrame, "copy", record):
        visualizations.indices_radar_plot(
            df, ["a", "b"], "mean", ["site"], show_plot=False
        )

    assert "bins" not in copied


def test_groups_with_the_same_text_are_one_group():
    """The number 1 and the text "1" have one label, so they are one group."""
    df = _grouped(pd.Series([1, "1", "(missing)", None], dtype=object))

    fig = visualizations.indices_histogram_plot(df, ["b"], "site", show_plot=False)

    assert [trace.name for trace in fig.data] == ["1", "(missing)", "((missing))"]
    assert list(fig.data[0].x) == [0, 1]


def test_spectrogram_plot_finds_the_tone(sample_wav_file_fixt):
    """The loudest frequency is that of the recording, on axes with units."""
    fig = visualizations.spectrogram_plot(str(sample_wav_file_fixt), show_plot=False)

    heatmap = fig.data[0]
    assert heatmap.z.shape == (len(heatmap.y), len(heatmap.x))
    loudest = heatmap.y[heatmap.z.mean(axis=1).argmax()]
    assert loudest == pytest.approx(440, abs=44100 / 1024)
    assert 0 < heatmap.x[0] < heatmap.x[-1] < 1
    assert fig.layout.xaxis.title.text == "Time (s)"
    assert fig.layout.yaxis.title.text == "Frequency (Hz)"
    assert heatmap.colorbar.title.text == "dB"


@pytest.mark.parametrize("noverlap", [-1, 1024, 2000])
def test_LOG_V08_invalid_overlap(sample_wav_file_fixt, noverlap):
    """An overlap as long as the block is not a ZeroDivisionError."""
    with pytest.raises(ValueError, match="noverlap must be from 0 to 1023"):
        visualizations.spectrogram_plot(
            str(sample_wav_file_fixt), noverlap=noverlap, show_plot=False
        )


@pytest.mark.parametrize("noverlap, shortest", [(None, 96), (0, 192), (48, 80)])
def test_LOG_V08_short_recording(tmp_path, noverlap, shortest):
    """A recording that is too short gives a clear error, not an IndexError."""
    path = tmp_path / "short.wav"

    def plot(n_samples):
        samples = (np.sin(np.arange(n_samples)) * 10000).astype(np.int16)
        wavfile.write(path, 8000, samples)
        return visualizations.spectrogram_plot(
            str(path), nperseg=64, noverlap=noverlap, show_plot=False
        )

    assert plot(shortest).data[0].z.shape[1] >= 2
    with pytest.raises(ValueError, match=f"at least {shortest}"):
        plot(shortest - 1)


@pytest.mark.parametrize("fig_size", [{"height": 300}, {"width": 400}])
@pytest.mark.parametrize(
    "plot, args",
    [
        (visualizations.indices_radar_plot, (["a"], "mean")),
        (visualizations.indices_histogram_plot, (["a"],)),
        (visualizations.indices_violin_plot, (["a"],)),
        (visualizations.spectrogram_plot, ()),
    ],
)
def test_incomplete_fig_size(sample_wav_file_fixt, plot, args, fig_size):
    """A figure size without a height or a width is a ValueError."""
    is_spectrogram = plot is visualizations.spectrogram_plot
    data = str(sample_wav_file_fixt) if is_spectrogram else _grouped(["x"] * 4)

    with pytest.raises(ValueError, match="'height' and 'width'"):
        plot(data, *args, fig_size=fig_size, show_plot=False)


def _diel(dates, times, time_bin_size=60):
    """Return the diel plot that counts the recordings at these dates and times."""
    df = pd.DataFrame({"date": dates, "time": times, "site": "x"})
    return visualizations.diel_plot(
        df, "date", "time", None, time_bin_size, "site", show_plot=False
    )


@pytest.mark.parametrize(
    "time_bin_size, times, bins",
    [
        (45, ["09:50", "10:10", "23:59"], ["09:45", "23:15"]),
        (7, ["00:06", "00:07", "23:59"], ["00:00", "00:07", "23:55"]),
    ],
)
def test_LOG_V11_bins_have_the_same_size(time_bin_size, times, bins):
    """The bins count from midnight, not from the start of each hour."""
    fig = _diel(["2024-01-01"] * 3, times, time_bin_size)

    assert [time for _, time in _filled_cells(fig)] == bins
    starts = [int(t[:2]) * 60 + int(t[3:]) for t in fig.data[0].x]
    assert set(np.diff(starts)) == {time_bin_size}


def test_LOG_V13_times_and_days_are_in_order():
    """The axes have the whole day, in order, whatever the order of the rows."""
    fig = _diel(["2024-01-02", "2024-01-01", "2024-01-02"], ["12:00", "18:00", "06:00"])

    heatmap = fig.data[0]
    assert list(heatmap.x) == [f"{hour:02d}:00" for hour in range(24)]
    assert [str(day)[:10] for day in heatmap.y] == ["2024-01-01", "2024-01-02"]
    assert np.shape(heatmap.z) == (2, 24)
    assert _filled_cells(fig) == {
        ("2024-01-01", "18:00"): 1,
        ("2024-01-02", "06:00"): 1,
        ("2024-01-02", "12:00"): 1,
    }


def test_LOG_V13_days_without_recordings_are_blank():
    """A gap has blank days next to its ends, but not a row for every day."""
    fig = _diel(["1970-01-01", "2024-01-01", "2024-01-03"], ["12:00"] * 3)

    assert [str(day)[:10] for day in fig.data[0].y] == [
        "1970-01-01",
        "1970-01-02",
        "2023-12-31",
        "2024-01-01",
        "2024-01-02",
        "2024-01-03",
    ]
    assert len(_filled_cells(fig)) == 3


START = pd.Timestamp("2024-01-31 21:30:15")


@pytest.mark.parametrize(
    "date",
    ["2024-01-31", "2024-01-31 23:00", "2024-01-31T23:00:00Z", START, START.date()],
)
@pytest.mark.parametrize(
    "time",
    [
        "21:30",
        "21:30:15",
        "9:30pm",
        "9:30 PM",
        str(START),
        "2024-01-31T21:30",
        "2024-01-31 21:30:15.123",
        "2024-01-31T21:30:15Z",
        "2024-01-31T21:30:15.123-03:00",
        START,
        START.time(),
    ],
)
def test_LOG_V14_dates_and_times(date, time):
    """Dates and times can be text, timestamps, or the columns of get_audio_info."""
    fig = _diel([date], [time], 30)

    assert _filled_cells(fig) == {("2024-01-31", "21:30"): 1}


def test_LOG_V14_local_timestamps():
    """The day and time of a timestamp with a time zone are the local ones."""
    local = pd.Series([START.tz_localize("America/Sao_Paulo")])

    assert _filled_cells(_diel(local, local)) == {("2024-01-31", "21:00"): 1}


def test_LOG_V14_same_instant_in_two_time_zones():
    """Two local dates of the same instant stay apart."""
    dates = [
        pd.Timestamp("2024-01-31 23:30:00-02:00"),
        pd.Timestamp("2024-02-01 01:30:00+00:00"),
    ]
    column = pd.Series(dates, dtype=object)

    assert _filled_cells(_diel(column, column)) == {
        ("2024-01-31", "23:00"): 1,
        ("2024-02-01", "01:00"): 1,
    }


@pytest.mark.parametrize("dtype", ["boolean", "Int64", "Float64"])
def test_LOG_V12_nullable_numbers(dtype):
    """A missing value in a nullable column is left out of the aggregation."""
    df = pd.DataFrame(
        {
            "date": "2024-01-31",
            "time": "09:00",
            "value": pd.Series([1, 0, None], dtype=dtype),
        }
    )

    fig = visualizations.diel_plot(
        df, "date", "time", None, 60, "value", "stddev", show_plot=False
    )

    assert _filled_cells(fig) == pytest.approx(
        {("2024-01-31", "09:00"): np.std([1, 0], ddof=1)}
    )


@pytest.mark.parametrize("invalid", ["?", "am", "9", "25:00", "2024-01-31", None])
def test_LOG_V14_invalid_times_are_left_out(invalid):
    """An invalid or ambiguous time is a warning, not an error or midnight."""
    with pytest.warns(MauiWarning, match="1 rows have invalid times"):
        fig = _diel(["2024-01-31"] * 2, ["09:00", invalid])

    assert _filled_cells(fig) == {("2024-01-31", "09:00"): 1}


def test_LOG_V14_invalid_dates_are_left_out():
    """An invalid date is a warning, and an error if there is no other."""
    with pytest.warns(MauiWarning, match="1 rows have invalid dates"):
        fig = _diel(["2024-01-31", "2024-00-00"], ["09:00"] * 2)
    assert _filled_cells(fig) == {("2024-01-31", "09:00"): 1}

    with (
        pytest.warns(MauiWarning),
        pytest.raises(ValueError, match="No row has a valid date"),
    ):
        _diel(["?"], ["09:00"])


def test_LOG_V14_count_includes_missing_categories():
    """The count does not depend on the content of the color column."""
    df = pd.DataFrame(
        {"date": "2024-01-31", "time": ["09:00", "09:10"], "site": ["x", None]}
    )

    fig = visualizations.diel_plot(
        df, "date", "time", None, 60, "site", show_plot=False
    )

    assert _filled_cells(fig) == {("2024-01-31", "09:00"): 2}


def test_diel_plot_invalid_arguments():
    """Missing columns and unknown aggregations are named."""
    df = pd.DataFrame({"date": ["2024-01-31"], "time": ["09:00"], "value": [1.0]})

    with pytest.raises(SchemaError, match="'length'"):
        visualizations.diel_plot(df, "date", "time", "length", 60, "value", "mean")
    with pytest.raises(ValueError, match="'sum' is not in"):
        visualizations.diel_plot(df, "date", "time", None, 60, "value", "sum")
    with pytest.raises(ValueError, match="must be an integer"):
        visualizations.diel_plot(df, "date", "time", None, 7.5, "value", "mean")


def _polar(dates, categories, **kwargs):
    """Return the polar bar plot of these dates and categories."""
    df = pd.DataFrame({"date": dates, "category": categories})
    return visualizations.polar_bar_plot(
        df, "date", "category", show_plot=False, **kwargs
    )


def test_LOG_V32_dates_have_one_place_in_every_year():
    """A leap year does not move the dates after 29 February."""
    dates = ["2023-03-01", "2024-02-28", "2024-02-29", "2024-03-01", "2023-12-31"]

    trace = _polar(dates, "x").data[0]

    assert [day for day, _ in trace.customdata] == [
        "28 Feb",
        "29 Feb",
        "01 Mar",
        "31 Dec",
    ]
    assert list(trace.r) == [1, 1, 2, 1]
    np.testing.assert_allclose(trace.theta, np.array([58, 59, 60, 365]) / 366 * 360)


@pytest.mark.parametrize("date", ["2024-01-31 10:00:00", START, START.date()])
def test_LOG_V33_dates_with_a_time(date):
    """A date with a time is not dropped."""
    trace = _polar([date], "x").data[0]

    assert [day for day, _ in trace.customdata] == ["31 Jan"]


def test_LOG_V34_missing_category():
    """Rows without a category are a category, not an error about its type."""
    fig = _polar(["2024-01-01"] * 4, [2, None, 1, 2])

    assert [trace.name for trace in fig.data] == ["2.0", "1.0", "(missing)"]
    assert [list(trace.r) for trace in fig.data] == [[2], [1], [1]]


def test_LOG_V34_no_valid_date():
    """A column without dates is an error, not an empty plot."""
    with pytest.raises(ValueError, match="No row has a valid date in 'date'"):
        _polar(["?", None], "x")


@pytest.mark.parametrize("percent, highest", [(False, 4), (True, 100)])
def test_polar_bar_plot_axis_reaches_the_stacked_bars(percent, highest):
    """The radial axis fits the sum of the categories of a day, not the largest."""
    fig = _polar(["2024-01-01"] * 4 + ["2024-01-02"], list("xxyyx"), percent=percent)

    x, y = fig.data
    assert x.r[0] + y.r[0] == highest
    assert highest < fig.layout.polar.radialaxis.range[1] < highest * 1.1


def test_polar_bar_plot_category_named_like_a_column():
    """The name of the category column cannot clash with those of the plot."""
    df = pd.DataFrame({"count": ["2024-01-01"], "day_of_year": ["x"]})

    fig = visualizations.polar_bar_plot(df, "count", "day_of_year", show_plot=False)

    assert [trace.name for trace in fig.data] == ["x"]
    assert fig.layout.legend.title.text == "day_of_year"
