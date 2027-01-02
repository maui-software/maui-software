"""Tests of the canonical names (UX-04) and of the column check (UX-05)."""

import pandas as pd
import pytest

from maui import schema, utils, visualizations
from maui.errors import ContiguityError, MauiWarning, SchemaError


def test_UX_04_column_names_are_unique():
    """Two constants never name the same column."""
    names = [getattr(schema, name) for name in schema.__all__ if name != "UNITS"]
    assert len(names) == 16
    assert len(set(names)) == len(names)


def test_UX_04_units_are_read_only():
    """A caller cannot change the units of the whole package."""
    assert schema.UNITS["scale_02"] == 0.2
    assert list(schema.UNITS.values()) == sorted(schema.UNITS.values())
    with pytest.raises(TypeError):
        schema.UNITS["scale_02"] = 1


def test_UX_05_require_columns():
    """The error names the missing columns and the ones there are."""
    df = pd.DataFrame(columns=["a", "b"])
    schema._require_columns(df, ["b", "a"])
    with pytest.raises(SchemaError, match=r"\['c', 'd'\].*It has: \['a', 'b'\]"):
        schema._require_columns(df, ["c", "a", "d"])


def test_LOG_U10_unknown_unit(contiguous_dataset, tmp_path):
    """Both functions refuse a unit that is not in the schema."""
    with pytest.raises(ValueError, match="scale_5 is not available"):
        utils.false_color_spectrogram_prepare_dataset(
            contiguous_dataset,
            "timestamp_init",
            file_path_col="file_path",
            output_dir=str(tmp_path / "out"),
            unit="scale_5",
        )
    with pytest.raises(ValueError, match="scale_5 is not available"):
        visualizations.false_color_spectrogram_plot(
            contiguous_dataset, "timestamp_init", ["duration"], unit="scale_5"
        )


@pytest.mark.parametrize("shift", [-1, 1], ids=["overlap", "gap"])
def test_UX_05_contiguity_error(contiguous_dataset, tmp_path, shift):
    """Overlaps and gaps raise the same typed error."""
    contiguous_dataset.loc[2, "timestamp_init"] += pd.Timedelta(seconds=shift)
    with pytest.raises(ContiguityError):
        utils.false_color_spectrogram_prepare_dataset(
            contiguous_dataset,
            "timestamp_init",
            duration_col="duration",
            file_path_col="file_path",
            output_dir=str(tmp_path / "out"),
            unit="scale_2",
        )


def test_UX_05_warnings_have_the_category_of_maui():
    """An invalid date gives a MauiWarning."""
    df = pd.DataFrame({"day": ["2024-01-01", "not a date"], "site": ["A", "B"]})
    with pytest.warns(MauiWarning, match="invalid dates"):
        visualizations.polar_bar_plot(df, "day", "site", show_plot=False)
