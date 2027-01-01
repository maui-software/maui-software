"""
This module provides utilities for Exploratory Data Analysis (EDA) with an
emphasis on visual and summary outputs for categorical data within a DataFrame.
Utilizing Plotly for dynamic visualizations, it supports the creation of summary cards and plots, enhancing data
understanding and presentation.

Features include:
- Generation of summary cards for data overview.
- Creation of various plots (scatter, bar, etc.) for data comparison and trend
  analysis.
- HTML and PDF report generation for easy sharing and presentation.

Exceptions:
- CategoryLimitError: Raised when an attempt is made to process more than the
  allowed number of categories.

Dependencies:
- plotly: For creating interactive plots.
- fpdf2: For generating PDF reports (in the `report` extra).
- pandas: Assumed for DataFrame manipulation and input.

Functions:
- card_summary(df, categories, show_plot=True): Generates a summary card and
  plots for specified categories.

Note:
- This module is designed to work with pandas DataFrames and expects a specific
  structure/format for input data.
"""

import contextlib
import importlib.metadata
import tempfile
import time
import warnings
from importlib import resources

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
from scipy.stats import gaussian_kde

from maui._columns import _label_groups, _parse_days, _sort_categories
from maui.errors import CategoryLimitError, MauiWarning
from maui.schema import _require_columns

_DAY_MS = 24 * 60 * 60 * 1000


def _require_report_extra() -> None:
    """Raise an ImportError if a package of the `report` extra is not installed."""
    for package in ("fpdf2", "kaleido", "matplotlib"):
        try:
            importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as error:
            raise ImportError(
                f"The PDF report needs {package}. Install it with: "
                'pip install "maui-software[report]"'
            ) from error


def _read_days(dates: pd.Series) -> np.ndarray:
    """Return the day of each date, or NaT if it is not valid."""
    days = _parse_days(dates)
    if pd.isna(days).all():
        # No ISO date: let pandas find out the format.
        days = _parse_days(pd.to_datetime(dates.astype(str), errors="coerce"))
    return days


def card_summary(
    df,
    categories,
    show_plot: bool = True,
    *,
    date_column: str = "dt",
    duration_column: str = "duration",
):
    """
    Generates a summary card and plots for specified categories from a
    DataFrame.
    This function processes the input DataFrame to compute various statistics, including the
    number of samples, distinct days, total and mean duration (in minutes) of some activities.
    It also dynamically incorporates additional specified categories into its computations and
    visualizations. If enabled, a plot is generated using Plotly to visually represent these
    statistics alongside the categories specified.

    Parameters
    ----------
    df : pandas.DataFrame
            The input DataFrame. It must have the column 'file_path', `date_column`,
            `duration_column` and the specified categories, if any.
    categories : list of str
            A list of category names (column names in `df`) to include in the summary and plot.
            At most two categories can be specified.
    show_plot : bool, optional
            If True (default), the function will generate and show a Plotly plot representing the
            calculated statistics and specified categories. If False, no plot will be displayed.
    date_column : str, optional
            The column with the date, or the date and time, of each recording. Default: 'dt'.
    duration_column : str, optional
            The column with the durations, in seconds. Default: 'duration'.

    Raises
    ------
    CategoryLimitError
            If more than two categories are specified, due to plotting limitations.
    SchemaError
            If the DataFrame does not have one of the columns.

    Returns
    -------
    tuple
            Returns a tuple containing:

            - card_dict (dict): A dictionary with keys for 'n_samples',
                'distinct_days', 'total_time_duration',
                'mean_time_duration', and one key per category specified.
                The values are the respective
                computed statistics.

            - fig (plotly.graph_objs._figure.Figure): A Plotly figure object with indicators
                for each of the statistics and categories specified.

    Notes
    -----
    The function is designed to work with data pertaining to
    durations and occurrences across
    different categories. It's particularly useful for analyzing time series or event data.
    'distinct_days' counts the days, not the times, and leaves out invalid dates.

    Examples
    --------
    >>> from maui import samples, eda
    >>> df = samples.get_audio_sample(dataset="leec")
    >>> categories = ['landscape', 'environment']
    >>> card_dict, fig = eda.card_summary(df, categories)
    """

    if len(categories) > 2:
        raise CategoryLimitError("At most two categories should be selected.")

    _require_columns(df, ["file_path", date_column, duration_column, *categories])
    duration_mean = df[duration_column].mean() / 60
    duration_total = df[duration_column].sum() / 60

    card_dict = {
        "n_samples": df["file_path"].nunique(),
        "distinct_days": pd.Series(_read_days(df[date_column])).nunique(),
        "total_time_duration": duration_total,
        "mean_time_duration": duration_mean,
    }

    subplot_titles = ["Distinct Days", "Total Duration", "Mean Duration", "Samples"]

    for category in categories:
        card_dict[category] = df[category].nunique()
        subplot_titles.append(category)

    specs = [
        [{"type": "indicator"}, {"type": "indicator"}, {"type": "indicator"}],
        [{"type": "indicator"}, {"type": "indicator"}, {"type": "indicator"}],
    ]

    fig = make_subplots(rows=2, cols=3, subplot_titles=subplot_titles, specs=specs)

    trace0 = go.Indicator(
        mode="number",
        value=card_dict["distinct_days"],
        number={"suffix": ""},
        domain={"x": [0, 1], "y": [0, 1]},
    )
    fig.add_trace(trace0, 1, 1)

    trace1 = go.Indicator(
        mode="number",
        value=card_dict["total_time_duration"],
        number={"suffix": " min"},
        domain={"x": [0, 1], "y": [0, 1]},
    )
    fig.add_trace(trace1, row=1, col=2)

    trace2 = go.Indicator(
        mode="number",
        value=card_dict["mean_time_duration"],
        number={"suffix": " min"},
        domain={"x": [0, 1], "y": [0, 1]},
    )
    fig.add_trace(trace2, row=1, col=3)

    trace3 = go.Indicator(
        mode="number",
        value=card_dict["n_samples"],
        number={"prefix": ""},
        domain={"x": [0, 1], "y": [0, 1]},
    )
    fig.add_trace(trace3, row=2, col=1)

    i = 2
    j = 2

    for category in categories:
        trace_tmp = go.Indicator(
            mode="number",
            value=card_dict[category],
            number={"prefix": ""},
            domain={"x": [0, 1], "y": [0, 1]},
        )
        fig.add_trace(trace_tmp, row=i, col=j)

        j = (j % 3) + 1
        if j == 1:
            i = i + 1

    if show_plot:
        fig.show()

    return card_dict, fig


# ----------------------------------------------------------------------------


def heatmap_analysis(
    df,
    x_axis: str,
    y_axis: str,
    color_continuous_scale="Viridis",
    show_plot: bool = True,
    **kwargs,
):
    """
    Generates a heatmap to analyze the relationship between two categorical
    variables in a DataFrame.

    This function groups the data by the specified `x_axis` and `y_axis`
    categories, counts the occurrences of each group, and then creates a
    heatmap visualization of these counts using Plotly Express. The heatmap
    intensity is determined by the count of occurrences, with an option to
    customize the color scale.

    Parameters
    ----------
    df : pandas.DataFrame
            The input DataFrame containing the data to be analyzed.
            Must include the columns specified by `x_axis` and `y_axis`.
    x_axis : str
            The name of the column in `df` to be used as the x-axis in the heatmap.
    y_axis : str
            The name of the column in `df` to be used as the y-axis in the heatmap.
    color_continuous_scale : str, optional
            The name of the color scale to use for the heatmap.
            Defaults to 'Viridis'. For more options, refer
            to Plotly's documentation on color scales.
    show_plot : bool, optional
            If True (default), displays the heatmap plot.
            If False, the plot is not displayed but is still returned.
    **kwargs : dict
            Additional arguments for plot customization, such as `height` and `width`.

    Returns
    -------
    tuple
            A tuple containing:
            - df_group (pandas.DataFrame): A DataFrame with the grouped counts
            for each combination of `x_axis` and `y_axis` values.
            - fig (plotly.graph_objs._figure.Figure): A Plotly figure object containing the heatmap.

    Raises
    ------
    SchemaError
            If the DataFrame does not have one of the columns.

    Notes
    -----
    Each row of the DataFrame counts as one audio file. Rows without a value in
    one of the columns are in the category "(missing)".
    This function is useful for visualizing the distribution and
    relationship between two categorical variables.

    Examples
    --------
    >>> from maui import samples, eda
    >>> df = samples.get_audio_sample(dataset="leec")
    >>> df_group, fig = eda.heatmap_analysis(df, 'landscape', 'environment')
    """

    _require_columns(df, [x_axis, y_axis])
    x, x_order, x_type = _sort_categories(df[x_axis])
    y, y_order, y_type = _sort_categories(df[y_axis])

    # All the combinations, with 0 for the ones without files.
    df_group_complete = (
        pd.DataFrame({x_axis: x, y_axis: y})
        .groupby([x_axis, y_axis], observed=True)
        .size()
        .reindex(
            pd.MultiIndex.from_product([x_order, y_order], names=[x_axis, y_axis]),
            fill_value=0,
        )
        .reset_index(name="count")
    )

    fig = px.imshow(
        df_group_complete.pivot(index=y_axis, columns=x_axis, values="count").reindex(
            index=y_order, columns=x_order
        ),
        color_continuous_scale=color_continuous_scale,
        text_auto=True,
        title=f"Heatmap - Number of audio files by {x_axis} and {y_axis}",
    )
    fig.update_xaxes(type=x_type)
    fig.update_yaxes(type=y_type)
    fig.update_layout(
        title_x=0.5,
        height=kwargs.get("height", 600),
        width=kwargs.get("width", 800),
    )

    if show_plot:
        fig.show()

    return df_group_complete, fig


# ----------------------------------------------------------------------------


def stacked_bar_analysis(
    df, x_axis: str, category_column: str | None, show_plot: bool = True
):
    """
    Generates a stacked bar plot for data distribution across a specified axis,
    optionally segmented by categories.

    This function creates a stacked bar to visualize the distribution of data
    in `df` along the `x_axis`, with data optionally segmented by
    `category_column`. The stacked bar's appearance, such as opacity and
    bar gap, is customizable. The plot is generated using Plotly Express
    and can be displayed in the notebook or IDE if `show_plot` is set to True.

    Parameters
    ----------
    df : pandas.DataFrame
            The DataFrame containing the data to plot.
            Must include the columns specified by `x_axis`
            and `category_column`.
    x_axis : str
            The name of the column in `df` to be used for the x-axis of the stacked bar.
    category_column : str or None
            The name of the column in `df` that contains categorical data for
            segmenting the stacked bar. Each category will be represented with
            a different color. With None, the bars are not segmented.
    show_plot : bool, optional
            If True (default), the generated plot will be immediately displayed.
            If False, the plot will not be displayed but will still be returned
            by the function.

    Returns
    -------
    plotly.graph_objs._figure.Figure
            The Plotly figure object for the generated stacked bar.
            This object can be further customized or saved after the function returns.

    Raises
    ------
    SchemaError
            If the DataFrame does not have one of the columns.

    Notes
    -----
    This function is designed to offer a quick and convenient way to visualize
    the distribution of data in a DataFrame along a specified axis.
    It is particularly useful for exploratory data analysis and
    for identifying patterns or outliers in dataset segments.
    Rows without a value in one of the columns are in the category "(missing)".

    Examples
    --------
    >>> from maui import samples, eda
    >>> df = samples.get_audio_sample(dataset="leec")
    >>> fig = eda.stacked_bar_analysis(df, 'landscape', 'environment')
    """

    _require_columns(df, [x_axis, category_column or x_axis])
    x, _, x_type = _sort_categories(df[x_axis])
    data = pd.DataFrame({x_axis: x})
    title = f"Amount of samples by {x_axis}"
    if category_column is not None:
        data[category_column] = _sort_categories(df[category_column])[0]
        title += f" and segmented by {category_column}"
    totals = data.groupby(x_axis, observed=True).size().sort_values(ascending=False)
    order = totals.index.tolist()

    fig = px.histogram(
        data,
        x=x_axis,
        color=category_column,
        opacity=0.7,
        title=title,
        category_orders={x_axis: order},
    )
    fig.update_layout(bargap=0.1, title_x=0.5)
    fig.update_xaxes(type=x_type)

    if show_plot:
        fig.show()

    return fig


def histogram_analysis(df, x_axis: str, category_column: str, show_plot: bool = True):
    """
    Deprecated alias of :func:`stacked_bar_analysis`.

    .. deprecated:: 0.2.8
        ``histogram_analysis`` was renamed to :func:`stacked_bar_analysis`.
        It will be removed in 0.3.0.

    Parameters
    ----------
    df : pandas.DataFrame
        The DataFrame containing the data to plot. Must include the columns
        specified by `x_axis` and `category_column`.
    x_axis : str
        The name of the column in `df` to be used for the x-axis.
    category_column : str
        The name of the column in `df` used to segment the bars by color.
    show_plot : bool, optional
        If True (default), the generated plot is displayed immediately.

    Returns
    -------
    plotly.graph_objs._figure.Figure
        The same figure that :func:`stacked_bar_analysis` returns.

    Warns
    -----
    DeprecationWarning
        Always, pointing to :func:`stacked_bar_analysis`.

    Examples
    --------
    >>> from maui import samples, eda
    >>> df = samples.get_audio_sample(dataset="leec")
    >>> fig = eda.stacked_bar_analysis(df, "landscape", "environment")  # use this
    """
    warnings.warn(
        "maui.eda.histogram_analysis is deprecated and will be removed in 0.3.0; "
        "use maui.eda.stacked_bar_analysis instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return stacked_bar_analysis(df, x_axis, category_column, show_plot=show_plot)


# ----------------------------------------------------------------------------


def duration_analysis(df, category_column: str, duration_column: str, show_plot=True):
    """
    Generates a box plot visualizing the distribution of durations across different categories.

    This function takes a DataFrame and creates a box plot to analyze
    the distribution of durations (or any numerical data) across specified
    categories. The box plot provides a visual representation of the central
    tendency, dispersion, and skewness of the data and identifies outliers.

    Parameters
    ----------
    df : pandas.DataFrame
            The DataFrame containing the data to be analyzed.
            It should include at least two columns:
            one for the category and one for the duration
            (or any numerical data to be analyzed).
    category_column : str
            The name of the column in `df` that contains the categorical data. This column will be
            used to group the numerical data into different categories for the box plot.
    duration_column : str
            The name of the column in `df` that contains the numerical data to
            be analyzed. This data will be distributed into boxes according to
            the categories specified by `category_column`.
    show_plot : bool, optional
            If True (default), the function will display the generated box plot. If False, the plot
            will not be displayed, but the figure object will still be returned.

    Returns
    -------
    plotly.graph_objs._figure.Figure
            The generated Plotly figure object containing the box plot.
            This object can be used for further customization or to display
            the plot at a later time if `show_plot` is False.

    Raises
    ------
    SchemaError
            If the DataFrame does not have one of the columns.

    Notes
    -----
    The box plot generated by this function can help identify the range, interquartile range,
    median, and potential outliers within each category. This visual analysis is crucial for
    understanding the distribution characteristics of numerical data across different groups.
    Rows without a category are in the category "(missing)".

    Examples
    --------
    >>> from maui import samples, eda
    >>> df = samples.get_audio_sample(dataset="leec")
    >>> fig = eda.duration_analysis(df, 'landscape', 'duration')
    """

    _require_columns(df, [category_column, duration_column])
    categories, _, x_type = _sort_categories(df[category_column])
    fig = px.box(
        pd.DataFrame(
            {
                category_column: categories,
                duration_column: df[duration_column],
            }
        ),
        x=category_column,
        y=duration_column,
        title=f"""Duration distribution by {category_column}""",
    )
    fig.update_layout(title_x=0.5)
    fig.update_xaxes(type=x_type)

    if show_plot:
        fig.show()

    return fig


# ----------------------------------------------------------------------------


def daily_distribution_analysis(
    df, date_column: str, category_column: str | None, show_plot=True
):
    """
    Analyzes and visualizes the daily distribution of samples by categories.

    This function generates a bar plot that shows the number of samples in each day, separated
    by a specified category. It provides insights into how the frequency of samples varies daily
    and according to the categories within the specified category column.

    Parameters
    ----------
    df : pandas.DataFrame
            The DataFrame containing the data to be analyzed.
            It must include the specified `date_column` and `category_column`.
    date_column : str
            The name of the column in `df` that contains date information. The values in this column
            should be in a date or datetime format.
    category_column : str or None
            The name of the column in `df` that contains categorical data,
            which will be used to color the bars. With None, there is one bar per day.
    show_plot : bool, optional
            If True (default), the function will display the generated plot. If False, the plot will
            not be displayed but will still be returned.

    Returns
    -------
    plotly.graph_objs._figure.Figure
            A Plotly figure object with one bar per day and category. The bars are colored
            based on the categories in the `category_column`.

    Warns
    -----
    MauiWarning
            If some dates are missing or invalid. Their rows are left out.

    Raises
    ------
    SchemaError
            If the DataFrame does not have one of the columns.

    Notes
    -----
    The function leverages Plotly for plotting, thus ensuring interactive plots that can be further
    explored in a web browser. It's particularly useful for time series data where understanding the
    distribution of events or samples over time and across different categories is crucial.
    Days without samples have no bar. Rows without a category are in the category "(missing)".

    Examples
    --------
    >>> from maui import samples, eda
    >>> df = samples.get_audio_sample(dataset="leec")
    >>> fig = eda.daily_distribution_analysis(df, 'dt', 'landscape')
    """

    _require_columns(df, [date_column, category_column or date_column])
    # Without a column, all the rows are in the same group.
    groups = pd.Series("", df.index) if category_column is None else df[category_column]
    data = pd.DataFrame(
        {"day": _read_days(df[date_column]), "group": _label_groups(groups)}
    )
    invalid_dates_count = data["day"].isna().sum()
    if invalid_dates_count > 0:
        warnings.warn(
            f"Found {invalid_dates_count} invalid dates out of {len(df)} total records. "
            f"These will be removed from the analysis.",
            MauiWarning,
            stacklevel=2,
        )

    # groupby leaves out the rows without a day.
    counts = (
        data.groupby(["day", "group"], observed=True).size().reset_index(name="count")
    )
    fig = px.bar(
        counts,
        x="day",
        y="count",
        color=None if category_column is None else "group",
        opacity=0.7,
        title="Amount of samples by Day"
        + ("" if category_column is None else f" and {category_column}"),
        labels={"day": date_column, "group": category_column},
        category_orders={"group": data["group"].cat.categories.tolist()},
    )
    fig.update_traces(width=0.9 * _DAY_MS)
    fig.update_layout(title_x=0.5)

    if show_plot:
        fig.show()

    return fig


# ----------------------------------------------------------------------------


def duration_distribution(
    df, time_unit="s", show_plot=True, *, duration_column: str = "duration"
):
    """
    Generates a distribution plot for the durations in the provided DataFrame.

    This function creates a distribution plot, including a
    histogram and a kernel density estimate (KDE),
    for `duration_column` in the input DataFrame.
    Missing durations are ignored. If all the durations are equal, there is no
    density to estimate, and the plot has only the histogram.
    It is designed to give a visual understanding of the
    distribution of duration values across the dataset.

    Parameters
    ----------
    df : pandas.DataFrame
            The DataFrame containing the data to be analyzed.
            It must include `duration_column`, which contains numeric data.
    time_unit: string
            The time unit of the audio duration column. It is used to make it explicit in the
            visualization which is the time unit. Default: 's'
    show_plot : bool, optional
            If True (default), the function will display the generated plot. If False, the plot will
            not be displayed but will still be returned.
    duration_column : str, optional
            The column with the durations. Default: 'duration'.

    Returns
    -------
    plotly.graph_objs._figure.Figure
            A Plotly figure object representing the distribution plot of
            the durations. The plot includes both a histogram of
            the data and a kernel density estimate (KDE) curve.

    Raises
    ------
    SchemaError
            If the DataFrame does not have one of the columns.

    Notes
    -----
    It's particularly useful for
    analyzing the spread and skewness of numeric data. The KDE curve provides insight into the
    probability density of the durations, complementing the histogram's discrete bins.

    Examples
    --------
    >>> from maui import samples, eda
    >>> df = samples.get_audio_sample(dataset="leec")
    >>> fig = eda.duration_distribution(df)
    """

    _require_columns(df, [duration_column])
    durations = df[duration_column].dropna().to_numpy(dtype=float)
    fig = go.Figure(
        go.Histogram(
            x=durations,
            histnorm="probability density",
            name=duration_column,
            opacity=0.7,
        )
    )
    # The density estimate needs at least two different values.
    if len(np.unique(durations)) > 1:
        grid = np.linspace(durations.min(), durations.max(), 500)
        fig.add_trace(
            go.Scatter(
                x=grid,
                y=gaussian_kde(durations)(grid),
                mode="lines",
                name="density estimate",
            )
        )
    fig.update_layout(
        bargap=0.005,
        title_text="Duration distribution",
        title_x=0.5,
        xaxis_title=f"""Duration ({time_unit})""",
        yaxis_title="Probability density",
    )

    if show_plot:
        fig.show()

    return fig


# ----------------------------------------------------------------------------


def _create_pdf():
    """Return an empty PDF with the footer of the LEEC report."""
    from fpdf import FPDF  # in the `report` extra

    class PDF(FPDF):
        """A PDF with the number of each page."""

        def footer(self):
            """Generate footer of the PDF."""
            self.set_y(-15)
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(128)
            text = f"Generated with <3 by Maui Software - Page {self.page_no()}"
            self.cell(0, 10, text, align="C")

    return PDF()  # A4 (210 by 297 mm)


def create_letterhead(pdf, width, image):
    """
    Generate title of the PDF.
    """
    pdf.image(image, 0, 0, width)


def create_title(pdf, title, subtitle=None):
    """
    Generate title of the PDF.
    """

    # Add main title
    pdf.set_font("Helvetica", "b", 20)
    pdf.ln(100)
    pdf.write(5, title)
    pdf.ln(15)

    if subtitle is not None:
        # Add subtitle
        pdf.set_font("Helvetica", "b", 16)
        pdf.write(5, subtitle)
        pdf.ln(10)

    # Add date of report
    pdf.set_font("Helvetica", "", 14)
    pdf.set_text_color(r=128, g=128, b=128)
    today = time.strftime("%d/%m/%Y")
    pdf.write(4, f"{today}")

    # Add line break
    pdf.ln(30)


def write_to_pdf(pdf, words):
    """
    Write data.
    """

    # Set text colour, font size, and font type
    pdf.set_text_color(r=0, g=0, b=0)
    pdf.set_font("Helvetica", "", 12)

    pdf.write(5, words)


def write_subtitle(pdf, words):
    """
    Write subtitle.
    """

    # Set text colour, font size, and font type
    pdf.set_text_color(r=0, g=0, b=0)
    pdf.set_font("Helvetica", "b", 14)

    pdf.write(5, words)


def export_file_names_summary_pdf_leec(
    df, file_name: str, analysis_title=None, width=210
):
    """
    Export a summary PDF report with analysis of file names for LEEC project.

    .. deprecated:: 0.3.0
        Use :func:`summary_report`, which works with any format of file name.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing the data to be analyzed.
    file_name : str
        Name of the output PDF file.
    analysis_title : str, optional
        Title of the analysis section in the PDF.
    width : int, optional
        Width of the PDF document in millimeters.

    Returns
    -------
    None

    Raises
    ------
    ImportError
        If the `report` extra is not installed.
    RuntimeError
        If Chrome or Chromium is not found.

    Warns
    -----
    DeprecationWarning
        Always, pointing to :func:`summary_report`.

    Notes
    -----
    This function exports a summary PDF report with various analyses of file
    names for the LEEC project.
    It includes landscape analysis, environment analysis, and duration
    analysis.
    The PDF is created using the provided DataFrame `df` and saved with
    the specified `file_name`.

    The report needs the `report` extra
    (``pip install "maui-software[report]"``) and Google Chrome or Chromium. If
    there is no Chrome, the ``plotly_get_chrome`` command installs one.

    Examples
    --------
    >>> export_file_names_summary_pdf_leec(df, 'summary_report.pdf',
                                           analysis_title='Audio Files Analysis')
    """

    warnings.warn(
        "maui.eda.export_file_names_summary_pdf_leec is deprecated and will be removed "
        'in 0.3.0; use maui.eda.summary_report(df, "report.pdf", '
        'categories=["landscape", "environment"], format="pdf") instead.',
        DeprecationWarning,
        stacklevel=2,
    )
    _require_report_extra()  # Checked before the plots, which can take long.

    categories = ["landscape", "environment"]

    with tempfile.TemporaryDirectory() as temp_dir, contextlib.ExitStack() as stack:
        # One call for all the images, so Chrome starts only once.
        names = [
            "summary1",
            "landscape1",
            "landscape2",
            "landscape3",
            "environment1",
            "environment2",
            "environment3",
            "duration1",
        ]
        figures = [card_summary(df, categories, show_plot=False)[1]]
        for category, other in (categories, categories[::-1]):
            figures += [
                stacked_bar_analysis(df, category, other, show_plot=False),
                duration_analysis(df, category, "duration", show_plot=False),
                daily_distribution_analysis(df, "dt", category, show_plot=False),
            ]
        figures.append(duration_distribution(df, show_plot=False))
        pio.write_images(
            figures,
            [f"{temp_dir}/{name}.png" for name in names],
            width=1200,
            height=[300] + [400] * (len(figures) - 1),
        )

        # Global Variables
        title = "Audio Files Exploratory Data Analysis"
        subtitle = analysis_title

        # Create PDF
        pdf = _create_pdf()

        # First Page of PDF

        # Add Page
        pdf.add_page()

        # as_file keeps the paths valid until the end.
        data_dir = resources.files("maui") / "data"
        letterhead_cover = str(
            stack.enter_context(resources.as_file(data_dir / "letterhead_cover.png"))
        )
        letterhead = str(
            stack.enter_context(resources.as_file(data_dir / "letterhead.png"))
        )

        # Add lettterhead and title
        create_letterhead(pdf, width, letterhead_cover)
        create_title(pdf, title, subtitle)

        # Add table
        w = 200
        pdf.image(f"""{temp_dir}/summary1.png""", w=w, x=(width - w) / 2)
        pdf.ln(5)

        intro_text = (
            """
        This report contains a brief exploratory data analysis """
            "comprehending the data obtained by audio file names. "
            "The objective is to present an overview of the acoustic "
            ""
            "landscapes and environments of the recordings, as well as their duration. "
            "Further analysis such as false color spectrograms and acoustic indices "
            "summarization can be performed with Maui Software analysis and "
            "visualization tools."
        )
        write_to_pdf(pdf, intro_text)

        pdf.add_page()

        create_letterhead(pdf, width, letterhead)

        pdf.ln(20)
        write_subtitle(pdf, "1. Landscape Analysis")
        pdf.ln(20)
        pdf.image(f"""{temp_dir}/landscape1.png""", w=w, x=(width - w) / 2)
        pdf.ln(5)
        pdf.image(f"""{temp_dir}/landscape2.png""", w=w, x=(width - w) / 2)
        pdf.ln(5)
        pdf.image(f"""{temp_dir}/landscape3.png""", w=w, x=(width - w) / 2)
        pdf.ln(10)

        pdf.add_page()
        create_letterhead(pdf, width, letterhead)

        pdf.ln(20)
        write_subtitle(pdf, "2. Environment Analysis")
        pdf.ln(20)
        pdf.image(f"""{temp_dir}/environment1.png""", w=w, x=(width - w) / 2)
        pdf.ln(5)
        pdf.image(f"""{temp_dir}/environment2.png""", w=w, x=(width - w) / 2)
        pdf.ln(5)
        pdf.image(f"""{temp_dir}/environment3.png""", w=w, x=(width - w) / 2)
        pdf.ln(10)

        pdf.add_page()
        create_letterhead(pdf, width, letterhead)

        pdf.ln(20)
        write_subtitle(pdf, "3. Duration Analysis")
        pdf.ln(20)
        pdf.image(f"""{temp_dir}/duration1.png""", w=w, x=(width - w) / 2)

        pdf.output(file_name)
