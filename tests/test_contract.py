"""
Rules that every public function follows.

A new public function that takes a DataFrame needs a case in ``CASES``.
``test_every_public_function_has_a_case`` fails without it.
"""

import copy
import importlib
import inspect
import pkgutil
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from pandas.api.types import is_object_dtype

import maui
from maui import acoustic_indices, audio, eda, io, utils, visualizations

INDICES = ["aci", "ndsi"]
BINS = ["r_per_bin", "g_per_bin", "b_per_bin"]

# Public functions that take no DataFrame.
NO_DATAFRAME = {
    "catalog.read_catalog",
    "catalog.scan",
    "audio.iter_windows",
    "files_metadata.extract_metadata",
    "files_metadata.get_format_config",
    "files_metadata.verify_yaml_format",
    "formats.list_formats",
    "io.get_audio_info",
    "samples.get_audio_sample",
    "samples.get_xc_data",
    "testing.make_synthetic_dataset",
    "visualizations.spectrogram_plot",
}


class InputChanged(Exception):
    """A function changed the DataFrame it received."""


def _spectrum(s, fs):
    """Pre-calculation for the acoustic indices."""
    return np.abs(np.fft.rfft(s))


def _peak(spectrum):
    """Acoustic index: the largest value of the spectrum."""
    return {"peak": float(spectrum.max())}


def _pdf_report(df, tmp_path):
    """Run the PDF report up to the export of its images, which needs Chrome."""

    class ImagesReached(Exception):
        """All the work on the DataFrame is done."""

    with (
        pytest.deprecated_call(),
        patch("plotly.io.write_images", side_effect=ImagesReached),
        pytest.raises(ImagesReached),
    ):
        eda.export_file_names_summary_pdf_leec(df, str(tmp_path / "report.pdf"))


# One call per public function: name -> function(df, tmp_path).
CASES = {
    "acoustic_indices.calculate_acoustic_indices": lambda df, tmp_path: (
        acoustic_indices.calculate_acoustic_indices(
            df, "file_path", [_peak], _spectrum, False, temp_dir=str(tmp_path / "tmp")
        )
    ),
    "audio.export_segments": lambda df, tmp_path: audio.export_segments(
        df, tmp_path / "segments", "1s"
    ),
    "eda.card_summary": lambda df, _: eda.card_summary(
        df, ["landscape", "environment"], show_plot=False
    ),
    "eda.daily_distribution_analysis": lambda df, _: eda.daily_distribution_analysis(
        df, "dt", "landscape", show_plot=False
    ),
    "eda.duration_analysis": lambda df, _: eda.duration_analysis(
        df, "landscape", "duration", show_plot=False
    ),
    "eda.duration_distribution": lambda df, _: eda.duration_distribution(
        df, show_plot=False
    ),
    "eda.export_file_names_summary_pdf_leec": _pdf_report,
    "eda.heatmap_analysis": lambda df, _: eda.heatmap_analysis(
        df, "landscape", "environment", show_plot=False
    ),
    "eda.histogram_analysis": lambda df, _: eda.histogram_analysis(
        df, "landscape", "environment", show_plot=False
    ),
    "eda.summary_report": lambda df, tmp_path: eda.summary_report(
        df, tmp_path / "report.html", ["landscape"], include_plotlyjs="cdn"
    ),
    "eda.stacked_bar_analysis": lambda df, _: eda.stacked_bar_analysis(
        df, "landscape", "environment", show_plot=False
    ),
    "io.store_df": lambda df, tmp_path: io.store_df(df, "csv", str(tmp_path), "table"),
    "utils.false_color_spectrogram_prepare_dataset": lambda df, tmp_path: (
        utils.false_color_spectrogram_prepare_dataset(
            df,
            "timestamp_init",
            file_path_col="file_path",
            output_dir=str(tmp_path / "segments"),
            unit="scale_2",
            calculate_acoustic_indices=False,
        )
    ),
    "utils.segment_audio_files": lambda df, tmp_path: utils.segment_audio_files(
        df, 2, str(tmp_path / "segments"), "file_path", "timestamp_init"
    ),
    "visualizations.diel_plot": lambda df, _: visualizations.diel_plot(
        df, "dt", "time_of_day", "duration", 30, "aci", "mean", show_plot=False
    ),
    "visualizations.false_color_spectrogram_plot": lambda df, _: (
        visualizations.false_color_spectrogram_plot(
            df, "timestamp_init", BINS, display=False
        )
    ),
    "visualizations.indices_histogram_plot": lambda df, _: (
        visualizations.indices_histogram_plot(df, INDICES, show_plot=False)
    ),
    "visualizations.indices_radar_plot": lambda df, _: (
        visualizations.indices_radar_plot(
            df, INDICES, "mean", ["landscape"], show_plot=False
        )
    ),
    "visualizations.indices_violin_plot": lambda df, _: (
        visualizations.indices_violin_plot(df, INDICES, "landscape", show_plot=False)
    ),
    "visualizations.parallel_coordinates_plot": lambda df, _: (
        visualizations.parallel_coordinates_plot(
            df, INDICES, "landscape", show_plot=False
        )
    ),
    "visualizations.polar_bar_plot": lambda df, _: visualizations.polar_bar_plot(
        df, "dt", "landscape", show_plot=False
    ),
}

# Functions that still change the DataFrame they receive (UX-01), and the task
# that fixes each one. The fix removes the entry: the xfail is strict.
CHANGES_INPUT = {
    "utils.false_color_spectrogram_prepare_dataset": "F4.6",
}


@pytest.fixture(name="table")
def table_fixture(request, duty_cycle_dataset, contiguous_dataset):
    """Return the input for a public function, with the columns it reads."""
    if request.param.startswith("utils."):
        # No duration column, so that maui measures it.
        return contiguous_dataset.drop(columns="duration")
    df = duty_cycle_dataset
    rng = np.random.default_rng(0)
    df["dt"] = df["timestamp_init"].dt.date
    df["time_of_day"] = df["timestamp_init"].dt.strftime("%H:%M:%S")
    for index in INDICES:
        df[index] = rng.random(len(df))
    for index in BINS:
        df[index] = list(rng.random((len(df), 4)))
    # Neither sorted nor with a default index.
    return df.sample(frac=1, random_state=0)


@pytest.mark.filterwarnings("ignore:maui.eda.histogram_analysis:DeprecationWarning")
@pytest.mark.parametrize(
    ("name", "table"),
    [
        pytest.param(
            name,
            name,
            id=name,
            marks=pytest.mark.xfail(
                name in CHANGES_INPUT,
                reason=f"UX-01, fixed in {CHANGES_INPUT.get(name)}",
                raises=InputChanged,
                strict=True,
            ),
        )
        for name in CASES
    ],
    indirect=["table"],
)
def test_UX_01_input_is_not_changed(name, table, tmp_path):
    """A public function does not change the DataFrame it receives."""
    before = table.copy()
    # DataFrame.copy() shares the objects in the cells, such as per-bin arrays.
    for column in filter(lambda name: is_object_dtype(table[name]), table):
        before[column] = [copy.deepcopy(value) for value in table[column]]

    CASES[name](table, tmp_path)

    # Its own exception, so that the xfail does not accept a failure of the call.
    try:
        pd.testing.assert_frame_equal(table, before, check_exact=True)
    except AssertionError as error:
        raise InputChanged(name) from error


def test_every_public_function_has_a_case():
    """CASES and NO_DATAFRAME list every public function, and nothing else."""
    modules = {
        module.name: importlib.import_module(f"maui.{module.name}")
        for module in pkgutil.iter_modules(maui.__path__)
        if not module.name.startswith("_")
    }
    public = {
        f"{module_name}.{name}"
        for module_name, module in modules.items()
        for name in module.__all__
        if inspect.isfunction(getattr(module, name))
    }
    assert CASES.keys() | NO_DATAFRAME == public
    assert not CASES.keys() & NO_DATAFRAME
