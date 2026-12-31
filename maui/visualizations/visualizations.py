"""
This module offers visualization tools for acoustic analysis, providing
functions to generate radar, histogram, violin, and spectrogram plots. These
visualizations aid in the comparison and analysis of acoustic indices
extracted from audio files, facilitating the understanding of soundscapes
and audio properties. The module leverages Plotly for generating interactive
plots, offering flexibility in exploring and presenting acoustic data.

These tools are designed for researchers, ecologists, and sound engineers
interested in analyzing audio data, particularly for environmental sound
analysis, bioacoustics, and similar fields.

Usage examples and parameters for each function are provided within their
respective docstrings, guiding their application in various analysis scenarios.

Dependencies:
- pandas for data manipulation.
- plotly for interactive plotting.
- maad for acoustic feature extraction and analysis.

Note:
- Ensure that audio files are accessible and properly formatted before analysis.
- Function parameters allow customization of plots, including aspects like
  figure size and grouping.
"""

import math
import os
import re
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from maad import sound, util
from plotly.colors import qualitative
from plotly.subplots import make_subplots

from maui.errors import CategoryLimitError, MauiWarning
from maui.schema import UNITS, _require_columns

# The value of `agg_type` -> the name of the aggregation in pandas.
_AGGREGATIONS = {
    "mean": "mean",
    "median": "median",
    "stddev": "std",
    "var": "var",
    "max": "max",
    "min": "min",
}


def _missing_label(labels) -> str:
    """Return a label for the missing values that none of `labels` has."""
    label = "(missing)"
    while label in labels:
        label = f"({label})"
    return label


def _label_groups(values: pd.Series) -> pd.Categorical:
    """Return the text label of each value, with missing values as the last group.

    The groups are in the order in which they first appear in `values`.
    """
    codes, uniques = pd.factorize(values)
    # 1 and "1" have the same label, so they are the same group.
    merged, labels = pd.factorize(np.array([str(v) for v in uniques], dtype=object))
    labels = list(labels)
    # The code of a missing value is -1, the last position.
    codes = np.append(merged, len(labels))[codes]
    if (codes == len(labels)).any():
        labels.append(_missing_label(labels))
    return pd.Categorical.from_codes(codes, labels)


def _check_fig_size(fig_size) -> None:
    """Raise a ValueError if `fig_size` does not have a height and a width."""
    if fig_size is not None and not {"height", "width"} <= set(fig_size):
        raise ValueError("fig_size must have the keys 'height' and 'width'.")


def _check_index_plot(df, indices, group_by, fig_size) -> None:
    """Raise a ValueError if the arguments of a plot of indices are not valid."""
    if indices is None or len(indices) == 0:
        raise ValueError("The list of indices must not be empty.")
    _require_columns(df, [*indices, *group_by])
    _check_fig_size(fig_size)


def _warn_repeated_colors(n_groups: int, colors: list) -> None:
    """Warn the caller of the plot if there are more groups than colors."""
    if n_groups > len(colors):
        warnings.warn(
            "There are more categories than available colors, "
            "some categories may use the same color",
            MauiWarning,
            stacklevel=3,
        )


def _prepare_radar(df, indices: list, agg_type: str, group_by: list) -> pd.DataFrame:
    """Return the aggregated indices: one row per group, one column per index.

    Each index is first scaled to 0-1 over all the rows. The row labels are the
    groups, with one level per column of `group_by`.
    """
    values = df[list(dict.fromkeys(indices))]
    lowest = values.min()
    # A constant index has no range to divide by: it is 0 (LOG-V03).
    values = (values - lowest) / (values.max() - lowest).replace(0, 1)

    agg = _AGGREGATIONS[agg_type]
    if not group_by:
        return values.agg(agg).to_frame().T
    groups = [_label_groups(df[column]) for column in group_by]
    return values.groupby(groups, observed=True).agg(agg)


def _prepare_distributions(df, indices: list, group_by: str | None) -> dict:
    """Return the values of each index by group: ``{index: {group: values}}``.

    Without `group_by`, there is one group, whose label is empty.
    """
    if group_by is None:
        return {index: {"": df[index]} for index in indices}
    groups = _label_groups(df[group_by])
    return {
        index: dict(list(df[index].groupby(groups, observed=True))) for index in indices
    }


def indices_radar_plot(
    df,
    indices: list,
    agg_type: str,
    group_by: list = None,
    max_cols: int = 3,
    fig_size: dict = None,
    show_plot: bool = True,
):
    """
    Create a radar plot to compare indices in a DataFrame.

    This function generates a radar plot to compare multiple indices from a DataFrame.
    It allows aggregating data based on specified aggregation types and grouping by
    one or two columns from the DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        The input DataFrame containing the data.
    indices : list
        A list of column names in the DataFrame representing the indices to be compared.
    agg_type : str
        The type of aggregation to be applied ('mean', 'median', 'stddev', 'var', 'max', 'min').
    group_by : list, optional
        A list of one or two column names for grouping data (default is None).
    max_cols : int, optional
        Maximum number of columns for subplots (default is 3).
    fig_size : dict, optional
        A dictionary specifying the height and width of the plot (default is None).
    show_plot : bool, optional
        Whether to display the plot (default is True).

    Returns
    -------
    plotly.graph_objs._figure.Figure
        A Plotly Figure object representing the radar plot.

    Raises
    ------
    maui.errors.SchemaError
        If a column of `indices` or `group_by` is not in `df`.
    maui.errors.CategoryLimitError
        If `group_by` has more than two columns.
    ValueError
        If `agg_type` is not valid, `indices` is empty, or `fig_size` does not have both keys.

    Examples
    --------
    >>> from maui import samples, acoustic_indices, visualizations
    >>> df = samples.get_leec_audio_sample()
    >>> indices_list = ['median_amplitude_envelope', 'temporal_entropy']
    >>> df = acoustic_indices.calculate_acoustic_indices(df, indices_list, parallel=False)
    >>> fig = visualizations.indices_radar_plot(df, indices=['m', 'ht'],
            agg_type='mean', group_by=['environment'], max_cols=3)
    # Generates a radar plot comparing 'Index1' and 'Index2' aggregated by 'Category'.

    Notes
    -----
    - The 'agg_type' argument must be one of ['mean', 'median', 'stddev', 'var', 'max', 'min'].
    - Each index is scaled to 0-1 over all the rows before it is aggregated, so
      'stddev' and 'var' measure the spread relative to the range of the index.
      An index with the same value in all the rows is 0.
    - Rows with a missing value in a 'group_by' column form the group '(missing)'.
    - The 'group_by' argument can contain one or two columns for grouping data.
    - 'fig_size' should be a dictionary with 'height' and 'width' keys.
    """

    if agg_type not in _AGGREGATIONS:
        raise ValueError(f"'{agg_type}' is not in {list(_AGGREGATIONS)}")
    group_by = list(group_by or [])
    if len(group_by) > 2:
        raise CategoryLimitError("The maximum number of columns to group by is 2.")
    _check_index_plot(df, indices, group_by, fig_size)

    data = _prepare_radar(df, indices, agg_type, group_by)

    # One panel per group of the first column, when there are two.
    panels = list(data.index.levels[0]) if len(group_by) == 2 else [""]
    traces = list(data.index.levels[1] if len(group_by) == 2 else data.index)
    colors = px.colors.qualitative.Plotly
    _warn_repeated_colors(len(traces), colors)

    n_cols = min(len(panels), max_cols)
    n_rows = math.ceil(len(panels) / max_cols)
    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        specs=[[{"type": "polar"}] * n_cols] * n_rows,
        subplot_titles=panels,
    )
    fig.update_annotations(yshift=25)

    theta = [*data.columns, data.columns[0]]
    in_legend = set()
    for key, values in data.iterrows():
        panel, trace = key if len(group_by) == 2 else ("", key)
        position = panels.index(panel)
        fig.add_trace(
            go.Scatterpolar(
                name=trace if group_by else None,
                r=[*values, values.iloc[0]],
                theta=theta,
                mode="lines",
                legendgroup=trace if group_by else None,
                showlegend=bool(group_by) and trace not in in_legend,
                line_color=colors[traces.index(trace) % len(colors)],
            ),
            row=position // max_cols + 1,
            col=position % max_cols + 1,
        )
        in_legend.add(trace)

    fig.update_layout(title="Radar Plot - Comparison between indices", title_x=0.5)

    fig.layout.autosize = True
    if fig_size is not None:
        fig.update_layout(height=fig_size["height"], width=fig_size["width"])
    fig.update_polars(radialaxis_showticklabels=False)

    if show_plot:
        fig.show()
    return fig


# -----------------------------------------------------------------------


def indices_histogram_plot(
    df,
    indices: list,
    group_by: str = None,
    max_cols: int = 3,
    fig_size: dict = None,
    show_plot: bool = True,
):
    """
    Create histogram plots to visualize the distribution of indices in a DataFrame.

    This function generates histogram plots to visualize the distribution of one
    or more indices from a DataFrame. It provides the option to group data by a
    single category column.

    Parameters
    ----------
    df : pandas.DataFrame
        The input DataFrame containing the data.
    indices : list
        A list of column names in the DataFrame representing the indices to be plotted.
    group_by : str, optional
        A column name for grouping data (default is None).
    max_cols : int, optional
        Maximum number of columns for subplots (default is 3).
    fig_size : dict, optional
        A dictionary specifying the height and width of the plot (default is None).
    show_plot : bool, optional
        Whether to display the plot (default is True).

    Returns
    -------
    plotly.graph_objs._figure.Figure
        A Plotly Figure object representing the histogram plot.

    Raises
    ------
    maui.errors.SchemaError
        If a column of `indices` or `group_by` is not in `df`.
    ValueError
        If `indices` is empty, or has more than one index with `group_by`, or `fig_size` does not have both keys.

    Examples
    --------
    >>> from maui import samples, acoustic_indices, visualizations
    >>> df = samples.get_leec_audio_sample()
    >>> indices_list = ['median_amplitude_envelope', 'temporal_entropy']
    >>> df = acoustic_indices.calculate_acoustic_indices(df, indices_list, parallel=False)
    >>> fig = visualizations.indices_histogram_plot(df, indices=['m', 'ht'],
    group_by=None, max_cols=3)

    Notes
    -----
    - The 'group_by' argument is optional, but if provided, only one index can be plotted.
    - Rows with a missing value in the 'group_by' column form the group '(missing)'.
    - 'fig_size' should be a dictionary with 'height' and 'width' keys.
    """

    _check_index_plot(df, indices, [] if group_by is None else [group_by], fig_size)
    if group_by is not None and len(indices) > 1:
        raise ValueError("To group by a category, only one index is supported.")

    data = _prepare_distributions(df, indices, group_by)
    if group_by is None:
        panels = {index: values[""] for index, values in data.items()}
    else:
        panels = data[indices[0]]

    fig = make_subplots(
        rows=math.ceil(len(panels) / max_cols),
        cols=min(len(panels), max_cols),
        subplot_titles=list(panels),
    )
    fig.update_annotations(yshift=25)
    for i, (name, values) in enumerate(panels.items()):
        fig.add_trace(
            go.Histogram(name=name, x=values, showlegend=True),
            row=i // max_cols + 1,
            col=i % max_cols + 1,
        )

    fig.update_layout(
        title="Histogram Plot - Distribution of selected indices", title_x=0.5
    )

    fig.layout.autosize = True
    if fig_size is not None:
        fig.update_layout(height=fig_size["height"], width=fig_size["width"])

    if show_plot:
        fig.show()
    return fig


# -----------------------------------------------------------------------


def indices_violin_plot(
    df,
    indices: list,
    group_by: str = None,
    fig_size: dict = None,
    show_plot: bool = True,
):
    """
    Create violin plots to visualize the distribution of indices in a DataFrame.

    This function generates violin plots to visualize the distribution of one or
    more indices from a DataFrame. It provides the option to group data by a single
    category column.

    Parameters
    ----------
    df : pandas.DataFrame
        The input DataFrame containing the data.
    indices : list
        A list of column names in the DataFrame representing the indices to be plotted.
    group_by : str, optional
        A column name for grouping data (default is None).
    fig_size : dict, optional
        A dictionary specifying the height and width of the plot (default is None).
    show_plot : bool, optional
        Whether to display the plot (default is True).

    Returns
    -------
    plotly.graph_objs._figure.Figure
        A Plotly Figure object representing the violin plot.

    Raises
    ------
    maui.errors.SchemaError
        If a column of `indices` or `group_by` is not in `df`.
    ValueError
        If `indices` is empty, or `fig_size` does not have both keys.

    Examples
    --------
    >>> from maui import samples, acoustic_indices, visualizations
    >>> df = samples.get_leec_audio_sample()
    >>> indices_list = ['median_amplitude_envelope', 'temporal_entropy']
    >>> df = acoustic_indices.calculate_acoustic_indices(df, indices_list, parallel=False)
    >>> fig = visualizations.indices_violin_plot(df, indices=['m', 'ht'], group_by=None)

    Notes
    -----
    - The 'group_by' argument is optional and allows grouping data by a single category column.
    - Rows with a missing value in the 'group_by' column form the group '(missing)'.
    - 'fig_size' should be a dictionary with 'height' and 'width' keys.
    """

    _check_index_plot(df, indices, [] if group_by is None else [group_by], fig_size)

    data = _prepare_distributions(df, indices, group_by)
    groups = list(data[indices[0]])
    colors = px.colors.qualitative.Plotly
    _warn_repeated_colors(len(groups), colors)

    violin_width = 0
    if fig_size is not None:
        violin_width = 0.3 if group_by is None else 1 / len(groups)

    fig = make_subplots(rows=len(data), cols=1, subplot_titles=list(data))
    fig.update_annotations(yshift=25)
    for i, by_group in enumerate(data.values()):
        for j, (group, values) in enumerate(by_group.items()):
            color = colors[(i if group_by is None else j) % len(colors)]
            fig.add_trace(
                go.Violin(
                    x=None if group_by is None else [group] * len(values),
                    y=values,
                    name=group,
                    box_visible=True,
                    meanline_visible=True,
                    points="all",
                    scalemode="width",
                    width=violin_width,
                    legendgroup=group,
                    showlegend=group_by is not None and i == 0,
                    marker_color=color,
                    line_color=color,
                ),
                row=i + 1,
                col=1,
            )
    if group_by is not None:
        # Otherwise, groups with numbers as names are positions on the axis, and
        # the missing values do not appear.
        fig.update_xaxes(type="category")

    fig.update_layout(
        title="""Violin Plot - Distribution of selected indices""", title_x=0.5
    )

    fig.layout.autosize = True
    if fig_size is not None:
        fig.update_layout(height=fig_size["height"], width=fig_size["width"])

    if show_plot:
        fig.show()
    return fig


# -----------------------------------------------------------------------


def _prepare_spectrogram(s, fs, mode, window, nperseg, noverlap, verbose) -> tuple:
    """Return the spectrogram of a signal in dB, and its times and frequencies."""
    if noverlap is None:
        noverlap = nperseg // 2
    if not 0 <= noverlap < nperseg:
        raise ValueError(
            f"noverlap must be from 0 to {nperseg - 1} (nperseg - 1), not {noverlap}."
        )
    # scikit-maad needs two frames, and leaves out the last one without overlap.
    step = nperseg - noverlap
    shortest = max(nperseg + step, 3 * step)
    if len(s) < shortest:
        raise ValueError(
            f"The recording has {len(s)} samples, and its spectrogram needs at least "
            f"{shortest}. Use a smaller nperseg."
        )

    sxx, times, frequencies, _ = sound.spectrogram(
        s,
        fs,
        nperseg=nperseg,
        noverlap=noverlap,
        verbose=verbose,
        mode=mode,
        window=window,
    )
    if mode == "psd":
        return util.power2dB(sxx), times, frequencies
    # The dB of a complex number is complex, so it needs the magnitude (LOG-V08).
    return util.amplitude2dB(np.abs(sxx)), times, frequencies


def spectrogram_plot(
    file_path: str,
    mode: str = "psd",
    window: str = "hann",
    nperseg: int = 1024,
    noverlap: int = None,
    verbose: bool = False,
    fig_size: dict = None,
    show_plot: bool = True,
):
    """
    Create a spectrogram plot from an audio file.

    This function loads an audio file, computes its spectrogram, and generates a
    heatmap plot to visualize the frequency content over time.

    Parameters
    ----------
    file_path : str
        The path to the audio file.
    mode : str, optional
        The spectrogram mode: 'psd' (power spectral density, in dB), 'amplitude'
        (in dB) or 'complex' (the magnitude of the complex STFT, in dB). Default is
        'psd'.
    window : str, optional
        The window function to be used for the spectrogram calculation. Default is 'hann'.
    nperseg : int, optional
        The number of data points used in each block for the FFT. Default is 1024.
    noverlap : int, optional
        The number of points of overlap between blocks. Default is None, which is
        half of `nperseg`.
    verbose : bool, optional
        Whether to display verbose information during computation. Default is False.
    fig_size : dict, optional
        A dictionary specifying the height and width of the plot. Default is None,
        which gives a height of 500 and a width of 1200.
    show_plot : bool, optional
        Whether to display the plot. Default is True.

    Returns
    -------
    plotly.graph_objs._figure.Figure
        A Plotly Figure object representing the spectrogram plot.

    Raises
    ------
    ValueError
        If `mode` is not valid, `fig_size` does not have both keys, `noverlap` is
        not from 0 to ``nperseg - 1``, or the recording is too short for `nperseg`.

    Examples
    --------
    >>> from maui import samples, visualizations
    >>> df = samples.get_leec_audio_sample()
    >>> file_path = df.at[df.index[1],'file_path']
    >>> mode = 'psd'
    >>> fig = visualizations.spectrogram_plot(file_path, mode=mode)

    Notes
    -----
    - The 'mode' parameter specifies the type of spectrogram to be computed:
      Power Spectral Density ('psd'), Amplitude Spectrogram ('amplitude'),
      or Complex Spectrogram ('complex'). The 'mean' mode was listed before but
      never worked: scikit-maad has no such mode.
    - In dB, the three modes give the same values, except for rounding and for
      digital silence, whose very low value depends on the mode: the power is the
      square of the amplitude, which is the magnitude of the complex spectrogram.
    - 'fig_size' should be a dictionary with 'height' and 'width' keys.
    """

    mode_options = ["psd", "amplitude", "complex"]
    if mode not in mode_options:
        raise ValueError(f"'{mode}' is not in {mode_options}")
    _check_fig_size(fig_size)

    s, fs = sound.load(file_path)
    z, times, frequencies = _prepare_spectrogram(
        s, fs, mode, window, nperseg, noverlap, verbose
    )

    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=times,
            y=frequencies,
            colorscale="gray",
            colorbar_title="dB",
            hovertemplate="%{x:.3f} s<br>%{y:.0f} Hz<br>%{z:.1f} dB<extra></extra>",
        )
    )

    fig.update_layout(
        title=f"""Spectrogram generated from the file {os.path.basename(file_path)}""",
        title_x=0.5,
        xaxis_title="Time (s)",
        yaxis_title="Frequency (Hz)",
        height=500 if fig_size is None else fig_size["height"],
        width=1200 if fig_size is None else fig_size["width"],
    )

    if show_plot:
        fig.show()
    return fig


# -----------------------------------------------------------------------


def _parse_unique(values: pd.Series, parse) -> np.ndarray:
    """Return what `parse` makes of the text of each value.

    It parses each distinct value once. Missing values stay missing.
    """
    if values.dtype == object:
        # Timestamps of the same instant in two time zones are equal, but their
        # local days and times are not.
        values = values.map(str, na_action="ignore")
    codes, uniques = pd.factorize(values)
    # The code of a missing value is -1, which is not in the index.
    return parse(pd.Series(uniques).astype(str)).reindex(codes).to_numpy()


def _parse_days(dates: pd.Series) -> np.ndarray:
    """Return the day of each date, or NaT if it is not valid."""
    if isinstance(dates.dtype, pd.DatetimeTZDtype):
        dates = dates.dt.tz_localize(None)
    if pd.api.types.is_datetime64_dtype(dates):
        return dates.dt.normalize().to_numpy()

    def parse(text):
        day = text.str.split(r"[T ]", n=1, regex=True).str[0]
        return pd.to_datetime(day, format="%Y-%m-%d", errors="coerce")

    return _parse_unique(dates, parse)


_TIME_FORMATS = ["%H:%M", "%H:%M:%S", "%I%p", "%I:%M%p", "%I:%M:%S%p"]
# What a timestamp has around its local time: the date, and the fraction of a second
# with the time zone.
_BEFORE_TIME = r"^\d{4}-\d{2}-\d{2}[T ]"
_AFTER_TIME = r"(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?$"


def _parse_minutes(times: pd.Series) -> np.ndarray:
    """Return the minutes from midnight of each time, or NaN if it is not valid."""

    def minutes(parsed):
        return parsed.dt.hour * 60 + parsed.dt.minute

    if pd.api.types.is_datetime64_any_dtype(times):
        return minutes(times).to_numpy()

    def parse(text):
        text = text.str.replace(_BEFORE_TIME, "", regex=True).str.replace(" ", "")
        text = text.str.replace(_AFTER_TIME, "", regex=True)
        result = pd.Series(np.nan, index=text.index)
        for time_format in _TIME_FORMATS:
            parsed = pd.to_datetime(text, format=time_format, errors="coerce")
            result = result.fillna(minutes(parsed))
        return result

    return _parse_unique(times, parse)


def _diel_colors(colors: pd.Series, agg_type: str | None) -> tuple:
    """Return the values to aggregate, the pandas aggregation, and its title."""
    if not pd.api.types.is_numeric_dtype(colors):
        return 1, "size", "Number of samples"
    if agg_type is None:
        raise ValueError("agg_type should not be None when the colors are numbers")
    if agg_type not in _AGGREGATIONS:
        raise ValueError(f"'{agg_type}' is not in {list(_AGGREGATIONS)}")
    return colors.array, _AGGREGATIONS[agg_type], f"{agg_type} of {colors.name}"


def _prepare_diel(days, minutes, values, time_bin_size: int, agg: str) -> pd.DataFrame:
    """Return the aggregated values: one row per day, one column per time bin.

    There is a column for every bin of the day, and a cell without recordings is
    NaN. Rows whose day or time is missing are left out.
    """
    day_bin = minutes // time_bin_size * time_bin_size
    data = pd.DataFrame({"day": days, "bin": day_bin, "value": values})
    grid = data.groupby(["day", "bin"])["value"].agg(agg).unstack("bin")

    # plotly stretches the cells over the days that are not in the grid. The days
    # around each gap are enough to leave it blank, however long it is: a recorder
    # that lost its clock may put years between two days.
    one_day = pd.Timedelta(days=1)
    grid_days = grid.index.union(grid.index - one_day).union(grid.index + one_day)
    grid_days = grid_days[
        (grid_days >= grid.index.min()) & (grid_days <= grid.index.max())
    ]
    grid = grid.reindex(index=grid_days, columns=range(0, 24 * 60, time_bin_size))
    grid.columns = [f"{start // 60:02d}:{start % 60:02d}" for start in grid.columns]
    return grid


def diel_plot(
    df: pd.DataFrame,
    date_col: str,
    time_col: str,
    duration_col: str | None,
    time_bin_size: int,
    color_map_col: str,
    agg_type: str | None = None,
    show_plot: bool = True,
    **kwargs,
):
    """
    Create a diel plot (heatmap) based on time and date columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing date, time, and color mapping columns.
    date_col : str
        Column name for the date in the DataFrame: dates, timestamps, or text that
        starts with a date such as '2024-01-31'.
    time_col : str
        Column name for the time in the DataFrame: times, timestamps, or text such
        as '09:00', '21:30:00', '9am' or '9:30 PM'.
    duration_col : str or None
        Column name for the duration of each recording, in seconds. It only serves
        to warn about recordings longer than `time_bin_size`; None skips the check.
    time_bin_size : int
        The size of the time bin in minutes. Must be between 1 and 60. The bins
        start at midnight; if they do not divide the day, the last one is shorter.
    color_map_col : str
        Column used to color the plot. If it is numeric, the color is its value,
        aggregated with `agg_type`. Otherwise the color is the number of rows, and
        the content of the column is not used.
    agg_type : str, optional
        Aggregation of a numeric `color_map_col`, which requires it: 'mean',
        'median', 'stddev', 'var', 'max' or 'min'. Default is None.
    show_plot : bool, optional
        Whether to show the plot. Default is True.
    **kwargs : dict
        Additional arguments for plot customization, such as `height` and `width`.

    Returns
    -------
    plotly.graph_objects.Figure
        The generated diel plot as a Plotly figure.

    Raises
    ------
    maui.errors.SchemaError
        If one of the columns is not in `df`.
    ValueError
        If `time_bin_size` is not an integer between 1 and 60, `agg_type` is not
        valid, or no row has a valid date and time.

    Warnings
    --------
    MauiWarning
        If any rows have durations greater than the `time_bin_size`, or invalid
        dates or times, which are left out.

    Examples
    --------
    >>> from maui import samples, visualizations
    >>> df = samples.get_audio_sample(dataset="leec")
    >>> fig = visualizations.diel_plot(df, date_col='timestamp_init',
    ...                                time_col='timestamp_init',
    ...                                duration_col='duration', time_bin_size=30,
    ...                                color_map_col='landscape')
    """

    if not 1 <= time_bin_size <= 60 or time_bin_size != int(time_bin_size):
        raise ValueError(
            "time_bin_size must be an integer between 1 and 60, representing minutes"
        )
    time_bin_size = int(time_bin_size)
    columns = [date_col, time_col, color_map_col]
    _require_columns(df, columns if duration_col is None else [*columns, duration_col])

    values, agg, color_title = _diel_colors(df[color_map_col], agg_type)

    if duration_col is not None:
        n_long = (df[duration_col] > time_bin_size * 60).sum()
        if n_long > 0:
            warnings.warn(
                f"{n_long} rows have a duration greater than the time_bin_size of "
                f"{time_bin_size} minutes, and count only in the bin where they "
                "start. Consider segmenting the audio files so that none is longer "
                "than time_bin_size.",
                MauiWarning,
                stacklevel=2,
            )

    days = _parse_days(df[date_col])
    minutes = _parse_minutes(df[time_col])
    for name, parsed in [("dates", days), ("times", minutes)]:
        n_invalid = pd.isna(parsed).sum()
        if n_invalid > 0:
            warnings.warn(
                f"{n_invalid} rows have invalid {name}. They are not in the plot.",
                MauiWarning,
                stacklevel=2,
            )
    if (pd.isna(days) | pd.isna(minutes)).all():
        raise ValueError(
            f"No row has a valid date in '{date_col}' and a valid time in '{time_col}'."
        )

    grid = _prepare_diel(days, minutes, values, time_bin_size, agg)
    fig = go.Figure(
        go.Heatmap(
            z=grid.to_numpy(dtype=float, na_value=np.nan),
            x=grid.columns,
            y=grid.index,
            colorscale="Viridis",
            colorbar={"title": color_title},
        )
    )
    # Set axis labels
    fig.update_layout(
        title="Diel Plot", title_x=0.5, xaxis_title="Time of day", yaxis_title="Date"
    )
    fig.update_layout(height=kwargs.get("height"), width=kwargs.get("width"))

    if show_plot:
        fig.show()

    return fig


# -----------------------------------------------------------------------


def _display_false_color_spectrogram(
    df: pd.DataFrame,
    fc_spectrogram: np.array,
    indices: list,
    fig_size: dict,
    tick_interval: int,
):
    """
    Display a false color spectrogram using Plotly.

    This function visualizes a false color spectrogram generated from
    acoustic indices. The spectrogram is displayed using Plotly with
    customized hover text and axis formatting.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the timestamps for the spectrogram.

    fc_spectrogram : np.array
        A 3D numpy array representing the false color spectrogram,
        where the third dimension corresponds to the color channels (R, G, B).

    fig_size : dict
        Dictionary specifying the figure size with 'width' and 'height' keys.
        If None, default values {'width': 2000, 'height': 1000} are used.

    tick_interval : int
        Interval for selecting ticks on the x-axis. If None, the default value is 40.

    Raises
    ------
    AttributeError
        If `fig_size` does not contain both 'width' and 'height' keys.

    Notes
    -----
    - The spectrogram is displayed with customized hover text showing the timestamp
      for each pixel.
    - The function uses Plotly's `go.Figure` and `go.Image` for rendering the image.
    - The layout is updated to ensure the spectrogram is displayed correctly
      with proper scaling and formatting.
    """

    fig_size = {"width": 2000, "height": 1000} if fig_size is None else fig_size
    tick_interval = 40 if tick_interval is None else tick_interval
    if "height" not in fig_size.keys() or "width" not in fig_size.keys():
        raise AttributeError("fig_size must contain width and height keys.")

    # 3.1 Create the figure
    fig = go.Figure()

    # 3.2. Add the image trace with hover text
    hover_text = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist()

    # Create hover text for each pixel in the image
    customdata = np.array([hover_text] * fc_spectrogram.shape[0])

    fig.add_trace(
        go.Image(
            z=fc_spectrogram,
            customdata=customdata,
            hovertemplate="Timestamp: %{customdata}<extra></extra>",
        )
    )

    width = None
    height = None
    if fig_size is not None:
        width = fig_size["width"]
        height = fig_size["height"]

    # Create the x-axis values based on the timestamp
    x_axis_values = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist()

    # Select a subset of x ticks based on the tick_interval
    tick_indices = list(range(0, len(x_axis_values), tick_interval))
    tick_values = [x_axis_values[i] for i in tick_indices]

    # 3.3. Update layout for better visualization
    fig.update_layout(
        title=f"""{re.sub(r"_per_bin", "", indices[0])} (R), """
        f"""{re.sub(r"_per_bin", "", indices[1])} (G) and {indices[2]} """
        f"""(B) False Color Spectrogram""",
        xaxis={
            "showgrid": False,
            "zeroline": False,
            "tickvals": tick_indices,
            "ticktext": tick_values,
            "tickangle": 90,
        },
        yaxis={
            "showgrid": False,
            "zeroline": False,
            "scaleanchor": "x",
            "autorange": True,
            "range": [0, fc_spectrogram.shape[0]],
        },
        margin={"l": 0, "r": 0, "t": 30, "b": 0},
        width=width,
        height=height,
    )

    # Display the image
    fig.show()


def false_color_spectrogram_plot(
    df,
    datetime_col: str,
    indices: list,
    display: bool = True,
    unit: str = "scale_60",
    **kwargs,
) -> np.array:
    """
    Generate and optionally display a false color spectrogram from acoustic indices.

    This function creates a false color spectrogram by normalizing and combining
    selected acoustic indices from a DataFrame. The spectrogram can be displayed
    using Plotly and is returned as a 3D numpy array.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the acoustic indices and timestamp data.

    datetime_col : str
        Name of the column in `df` that contains datetime values.

    indices : list
        List of column names corresponding to the acoustic indices to be used
        for the R, G, and B channels of the spectrogram.

    display : bool, optional
        If True, the spectrogram is displayed using Plotly. Default is True.

    unit : str, optional
        The time unit to truncate the timestamps from 0.2 seconds to 60 seconds.
        Must be one of ['scale_02', 'scale_04', 'scale_06', 'scale_2', 'scale_4',
        'scale_6', 'scale_12', 'scale_24']. Default is 'scale_60'.

    **kwargs : dict, optional
        Additional arguments for customizing the display:

        - fig_size (dict): Dictionary specifying the figure size with 'width'
          and 'height' keys.
        - tick_interval (int): Interval for selecting ticks on the x-axis.

    Returns
    -------
    np.array
        A 3D numpy array representing the false color spectrogram,
        where the third dimension corresponds to the color channels (R, G, B).

    Raises
    ------
    IndexError
        If `indices` is None or empty.

    AssertionError
        If any of the specified `indices` are not found in the DataFrame columns.

    Exception
        If `unit` is not one of the available units.

    Notes
    -----
    - The function first checks that the selected indices are available in the DataFrame
      and that the specified time unit is valid.
    - The DataFrame is sorted by timestamp, and timestamps are truncated according
      to the specified unit.
    - Acoustic indices are normalized to the range [0, 255] and combined to form
      the false color spectrogram.
    - If `display` is True, the spectrogram is displayed using Plotly,
      with customizable figure size and tick interval.

    Examples
    --------
    >>> from maui import samples, utils, visualizations
    >>> df = samples.get_audio_sample(dataset="leec")
    >>> df["dt"] = pd.to_datetime(df["timestamp_init"]).dt.date
    >>> def pre_calculation_method(s, fs):
    >>>     Sxx_power, tn, fn, ext = maad.sound.spectrogram (s, fs)
    >>>     Sxx_noNoise= maad.sound.median_equalizer(Sxx_power, display=False, extent=ext)
    >>>     Sxx_dB_noNoise = maad.util.power2dB(Sxx_noNoise)
    >>>
    >>>     Sxx, tn, fn, ext = maad.sound.spectrogram(s, fs, mode='amplitude')
    >>>
    >>>     pre_calc_vars = {'Sxx': Sxx, 'tn':tn , 'fn':fn , 'ext':ext,
    >>>                      'Sxx_dB_noNoise':Sxx_dB_noNoise }
    >>>     return pre_calc_vars
    >>>
    >>> def get_aci(pre_calc_vars):
    >>>     aci_xx, aci_per_bin, aci_sum = (
    >>>             maad.features.acoustic_complexity_index(pre_calc_vars['Sxx']))
    >>>     indices = {'aci_xx': aci_xx, 'aci_per_bin':aci_per_bin , 'aci_sum':aci_sum}
    >>>     return indices
    >>>
    >>> def get_spectral_events(pre_calc_vars):
    >>>     EVNspFract_per_bin, EVNspMean_per_bin, EVNspCount_per_bin, EVNsp = (
    >>>             maad.features.spectral_events(
    >>>                 pre_calc_vars['Sxx_dB_noNoise'],
    >>>                 dt=pre_calc_vars['tn'][1] - pre_calc_vars['tn'][0],
    >>>                 dB_threshold=6,
    >>>                 rejectDuration=0.1,
    >>>                 display=False,
    >>>                 extent=pre_calc_vars['ext'])
    >>>             )
    >>>
    >>>     indices = {'EVNspFract_per_bin': EVNspFract_per_bin,
    >>>                'EVNspMean_per_bin':EVNspMean_per_bin,
    >>>                'EVNspCount_per_bin':EVNspCount_per_bin, 'EVNsp':EVNsp}
    >>>     return indices
    >>> def get_spectral_activity(pre_calc_vars):
    >>>     ACTspfract_per_bin, ACTspcount_per_bin, ACTspmean_per_bin = (
                        maad.features.spectral_activity(pre_calc_vars['Sxx_dB_noNoise']))
    >>>     indices = {'ACTspfract_per_bin': ACTspfract_per_bin,
    >>>                'ACTspcount_per_bin':ACTspcount_per_bin,
    >>>                'ACTspmean_per_bin':ACTspmean_per_bin}
    >>>     return indices
    >>> acoustic_indices_methods = [get_aci, get_spectral_activity, get_spectral_events]
    >>>
    >>> df_temp = df.iloc[0:1]
    >>> segmented_df = utils.false_color_spectrogram_prepare_dataset(
    >>>     df_temp,
    >>>     datetime_col = 'timestamp_init',
    >>>     duration_col = 'duration',
    >>>     file_path_col = 'file_path',
    >>>     indices = ['acoustic_complexity_index', 'spectral_activity', 'spectral_events'],
    >>>     output_dir = './segmented_indices',
    >>>     store_audio_segments = True,
    >>>     unit = 'scale_02',
    >>>     acoustic_indices_methods = acoustic_indices_methods,
    >>>     pre_calculation_method = pre_calculation_method,
    >>>     temp_dir = os.path.abspath('./temp_ac_files/'),
    >>>     parallel = True
    >>> )
    >>>
    >>> fcs = visualizations.false_color_spectrogram_plot(
    >>>             segmented_df,
    >>>             datetime_col = 'start_time',
    >>>             indices = ['aci_per_bin', 'ACTspfract_per_bin', 'EVNspCount_per_bin'],
    >>>             display = True,
    >>>             unit = 'scale_02'
    >>>         )

    """

    # 0. Initial configuration
    # 0.1. Verify if the select indices have been already calculated
    if indices is None or len(indices) == 0:
        raise IndexError("Sorry, the indices list must be non empty.")
    for index in indices:
        assert index in df.columns, (
            f"'{index}' is not in {df.columns}. "
            "Verify if it is correctly spelled and if it have been calculated already."
        )

    # 0.2. Verify if the unity is accepted
    if unit not in UNITS:
        raise ValueError(
            f"""The unity {unit} is not available. """
            f"""The list of available unities is: {list(UNITS)}"""
        )

    # 1. Order original dataset by timestamp and create helper columns
    df = df.sort_values(by=datetime_col)
    trunc_unit = "min"
    if unit != "scale_60":
        trunc_unit = "s"
    df["timestamp"] = df[datetime_col].dt.floor(trunc_unit)

    # 2. Normalize index and create false color spectrogram

    fc_spectrogram = []
    for index in indices:
        ind = df[index].tolist()
        ind = np.asarray(
            ind
        ).T  # transpose the array to place frequencies are in y axis
        ind_normalized = (255 * (ind - ind.min()) / (ind.max() - ind.min())).astype(
            np.uint8
        )
        fc_spectrogram.append(ind_normalized)

    fc_spectrogram = np.asarray(fc_spectrogram)
    fc_spectrogram = np.transpose(fc_spectrogram, (1, 2, 0))

    # 3. Display false color spectrogram
    if display:
        _display_false_color_spectrogram(
            df,
            fc_spectrogram,
            indices,
            fig_size=kwargs["fig_size"] if "fig_size" in kwargs else None,
            tick_interval=(
                kwargs["tick_interval"] if "tick_interval" in kwargs else None
            ),
        )

    return fc_spectrogram


# ----------------------------------------------------------------------------------------


def _day_of_year_to_angle(day_of_year):
    """Return the angle in degrees of a day of the year (1 to 366) on a polar axis."""
    return (day_of_year - 1) / 366 * 360


def polar_bar_plot(
    df: pd.DataFrame,
    date_time_col: str,
    categories_col: str,
    percent: bool = False,
    show_plot: bool = True,
    **kwargs,
) -> go.Figure:
    """
    Generate a polar bar plot to visualize category occurrences over the year.
    It will group data by day of the year, keep this in mind if you have more than one
    year of data.

    Parameters
    ----------
    df : pandas.DataFrame
        The input dataframe containing the data to plot.
    date_time_col : str
        The name of the column in `df` containing date or datetime values.
    categories_col : str
        The name of the column in `df` representing the categorical variable.
    percent : bool, optional, default: False
        If True, the plot will display the data as percentages of total occurrences
        for each day. If False, raw counts will be used.
    show_plot : bool, optional, default: True
        If True, the plot will be displayed. If False, the plot will be returned
        without displaying it.
    **kwargs : dict, optional
        Additional keyword arguments passed to the plot layout, such as height and width
        for figure dimensions.

    Returns
    -------
    plotly.graph_objects.Figure
        The generated polar bar plot figure.

    Raises
    ------
    AssertionError
        If `date_time_col` or `categories_col` is not in `df`.
    AttributeError
        If `categories_col` contains continuous data instead of discrete categories.

    Warns
    -----
    UserWarning
        If `date_time_col` contains invalid date values, a warning is issued, and those rows
        are ignored in the plot.

    Notes
    -----
    - The `date_time_col` is converted to the day of the year
      (1 to 366, to account for leap years).
    - If `percent=True`, the data is normalized by day to represent the
      proportion of occurrences.

    Examples
    --------
    >>> df = pd.DataFrame({
    >>>     'date': pd.date_range(start='2023-01-01', periods=366, freq='D'),
    >>>     'category': ['A', 'B', 'C'] * 122
    >>> })
    >>> fig = polar_bar_plot(df, 'date', 'category', percent=True)
    >>> fig.show()

    """
    # 0. Verify columns
    for col in [date_time_col, categories_col]:
        assert col in df.columns, (
            f"'{col}' is not in {df.columns}. "
            "Verify if it is correctly spelled and if it has been calculated already."
        )

    # 0.2. Verify if categories_col is categoric
    # if not pd.api.types.is_string_dtype(df[categories_col]):
    if not df[categories_col].apply(lambda x: isinstance(x, (int, str, bool))).all():
        raise AttributeError(
            "The values of categories_col in the dataframe should be descrite, not continuous"
        )

    # 1. Convert datetime to day of the year
    # 1.1. Convert date_time_col to datetime if not already
    df = df.copy()
    df[date_time_col] = pd.to_datetime(
        df[date_time_col], format="%Y-%m-%d", errors="coerce"
    )
    invalid_dates = df[date_time_col].isna().sum()
    if invalid_dates > 0:
        warnings.warn(
            f"Warning: {invalid_dates} rows have invalid dates. This rows "
            "will be ignored in the visualization.",
            MauiWarning,
            stacklevel=2,
        )
    df = df.dropna(subset=[date_time_col])

    # 1.2. Create a 'day_of_year' column

    df["day_of_year"] = df[date_time_col].dt.day_of_year

    # 2. Aggregate dataframe by day of year and categories. Days without data get
    # no bar; they used to be merged in with every column filled with 0, which
    # added a category "0" to the plot (LOG-V31).
    df_full = (
        df.groupby(["day_of_year", categories_col]).size().reset_index(name="count")
    )
    df_full = df_full.sort_values(by="day_of_year")

    # 3. The angle is the fraction of the year: day 1 at 0 degrees, day 366 just
    # before 360. The day of the year itself, read as degrees, put days 361 to 366
    # on top of days 1 to 6 (LOG-V30).
    df_full["angle"] = _day_of_year_to_angle(df_full["day_of_year"])

    # 5. Create a new column for the day of the month
    df_full["date"] = pd.to_datetime(df_full["day_of_year"].astype(str), format="%j")
    df_full["day_of_month"] = df_full["date"].dt.day

    # 6. Calculate percentages if needed
    if percent:
        total_counts = df_full.groupby("day_of_year")["count"].transform("sum")
        df_full["percent"] = (
            df_full["count"] / total_counts * 100
        )  # Convert to percentage
        r_value = "percent"  # Use the 'percent' column for the plot
    else:
        r_value = "count"  # Use the 'count' column for the plot

    # 7. Create polar plot
    fig = px.bar_polar(
        df_full,
        r=r_value,
        theta="angle",
        color=categories_col,
        color_discrete_sequence=px.colors.qualitative.Plotly,
        hover_data={"day_of_year": True, "day_of_month": True, "count": True},
    )

    # 8. Set custom hover text
    # 8.1. Primary data
    hovertemplate = (
        "<b>Day of month</b>: %{customdata[1]}<br><b>Count</b>: %{customdata[2]}"
    )

    # 8.2. Add percentage to hovertemplate if percent=True
    if percent:
        hovertemplate += "<br><b>Percentage</b>: %{r:.2f}%"

    # 8.3. update hover template
    fig.update_traces(hovertemplate=hovertemplate)

    # 9. Final plot customization
    fig.update_layout(
        title=f"Polar Bar Plot - {categories_col} over the year",
        title_x=0.5,
        polar={
            "radialaxis": {
                "visible": True,
                "range": [
                    0,
                    (df_full["percent"] if percent else df_full["count"]).max() + 1,
                ],
            },
            "angularaxis": {
                # First day of each month (in a non-leap year), as an angle
                "tickvals": list(
                    _day_of_year_to_angle(
                        np.array(
                            [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
                        )
                    )
                ),
                "ticktext": [
                    "Jan",
                    "Feb",
                    "Mar",
                    "Apr",
                    "May",
                    "Jun",
                    "Jul",
                    "Aug",
                    "Sep",
                    "Oct",
                    "Nov",
                    "Dec",
                ],
                "rotation": 90,  # Align Jan at the top
            },
        },
    )

    # 9.2. Change fig size if custom fig size provided
    if "height" in kwargs and "width" in kwargs:
        fig.update_layout(height=kwargs["height"], width=kwargs["width"])

    # 10. Show plot
    if show_plot:
        fig.show()

    return fig


def parallel_coordinates_plot(
    df: pd.DataFrame, indices: list, color_col: str, show_plot: bool = True
) -> go.Figure:
    """
    Plots a parallel coordinates chart for comparing acoustic indices for some categorical variable.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame containing the data to plot.
    indices : list
        List of column names (strings) from `df` that represents the acoustic
        indices to be used as parallel axes. All must be numerical.
    color_col : str, optional
        Name of the column to use for coloring the lines. Can be categorical
        or numerical. Required.
    show_plot : bool, default True
        If True, the plot is displayed interactively. If False, the Plotly
        figure object is returned without displaying.


    Returns
    -------
    fig : plotly.graph_objects.Figure
        The Plotly Figure object containing the parallel coordinates plot.

    Raises
    ------
    IndexError
        If `indices` is empty or has fewer than two elements.
    AssertionError
        If any value in `indices` or `color_col` is not a column in `df`.

    Notes
    -----
    - For categorical colors, colors and legend associations are assigned
    automatically. Booleans are categories, and missing values are a gray one.
    - The legend for categories appears below the plot and is adjusted to
    avoid overlapping plot elements.
    - If the coloring column is numerical, a standard colorbar is shown.
    - Only numerical columns can be used for parallel axes.
    """

    if indices is None or len(indices) == 0:
        raise IndexError("The list of indices must be non-empty.")
    if len(indices) < 2:
        raise IndexError("At least two indices must be selected.")
    for index in indices:
        assert index in df.columns, f"'{index}' is not in {df.columns}."
    assert color_col in df.columns, f"'{color_col}' is not in {df.columns}."

    # Handle categorical coloring
    # Anything that is not a number is a category. Checking for the object dtype
    # missed strings in pandas 3, whose dtype is str (LOG-V41). pandas counts
    # booleans as numbers (LOG-V42).
    is_number = pd.api.types.is_numeric_dtype(df[color_col])
    if not is_number or pd.api.types.is_bool_dtype(df[color_col]):
        values = df[color_col].astype("category").cat
        color_column = values.codes.astype(int)
        categories = list(values.categories)
        palette = qualitative.Plotly
        colors = [palette[i % len(palette)] for i in range(len(categories))]
        if (color_column == -1).any():
            # The code of a missing value is -1, which moved the colors of all
            # the categories (LOG-V42). It gets its own color, after them.
            color_column = color_column.replace(-1, len(categories))
            categories.append(_missing_label(categories))
            colors.append("lightgray")
        n_cats = len(categories)
        if n_cats == 1:
            colorscale = [[0.0, colors[0]], [1.0, colors[0]]]
        else:
            colorscale = [[i / (n_cats - 1), color] for i, color in enumerate(colors)]
        showscale = False
    else:
        color_column = df[color_col]
        colorscale = "Viridis"
        showscale = True
        categories = []

    dimensions = [
        {
            "range": [df[column].min(), df[column].max()],
            "label": column,
            "values": df[column],
        }
        for column in indices
    ]

    fig = go.Figure(
        go.Parcoords(
            line={
                "color": color_column,
                "colorscale": colorscale,
                "cmin": color_column.min(),
                "cmax": color_column.max(),
                "showscale": showscale,
            },
            dimensions=dimensions,
        )
    )

    # Improved Legend: colored Unicode squares, non-overlapping, far below the plot
    if categories:
        annotations = []
        max_per_row = 4  # You can adjust, e.g., 5 or 7 for your layout
        total = len(categories)
        num_rows = (total + max_per_row - 1) // max_per_row
        x_padding = 0.09
        x_between = (1 - 2 * x_padding) / min(max_per_row, total)
        y_start = -0.36  # First row far below plot
        y_delta = 0.15  # Space between rows

        base_fig_height = 400  # Minimum figure height
        legend_row_height = 40  # Adjust for font/icon size
        fig_height = base_fig_height + (num_rows - 1) * legend_row_height

        base_margin_b = 220  # Works well for a 1-row legend
        extra_margin_per_row = 34  # Add for each additional legend row

        dynamic_bottom_margin = base_margin_b + extra_margin_per_row * max(
            0, num_rows - 1
        )

        for i, cat in enumerate(categories):
            row = i // max_per_row
            col = i % max_per_row
            x = x_padding + (col + 0.5) * x_between
            y = y_start - row * y_delta
            wrapped_label = (
                f"<span style='font-size:22px; color:{colors[i]}; vertical-align:middle'>■</span> "
                f"<span style='font-size:15px; display:inline-block; max-width:120px; "
                f"white-space:normal; word-break:break-all; vertical-align:middle'>{cat}</span>"
            )
            annotations.append(
                {
                    "x": x,
                    "y": y,
                    "xanchor": "center",
                    "yanchor": "top",
                    "xref": "paper",
                    "yref": "paper",
                    "showarrow": False,
                    "align": "center",
                    "text": wrapped_label,
                    "font": {"size": 15},
                }
            )
        fig.update_layout(
            height=fig_height,
            margin={"b": dynamic_bottom_margin, "r": 40, "t": 40, "l": 40},
            annotations=annotations,
        )
    else:
        fig.update_layout(margin={"r": 40, "t": 40, "l": 40, "b": 40})

    if show_plot:
        fig.show()
    return fig
