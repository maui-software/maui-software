"""Tests of the synthetic dataset generator (TEST-07)."""

import wave
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.io import wavfile

from maui import io
from maui.testing import make_synthetic_dataset
from maui.utils import false_color_spectrogram_prepare_dataset


def test_TEST_07_table_is_what_get_audio_info_reads(tmp_path):
    """The returned table equals the one maui reads back from the files."""
    df = make_synthetic_dataset(
        tmp_path / "new" / "dir", n_files=3, sites=["A1", "B2"], gaps=[2]
    )

    read = io.get_audio_info(
        str(tmp_path / "new" / "dir"), "LEEC_FILE_FORMAT", store_duration=True
    )
    read = read.sort_values("file_path", ignore_index=True)
    pd.testing.assert_frame_equal(df, read)
    assert df["landscape"].tolist() == ["A1"] * 3 + ["B2"] * 3
    assert df["environment"].nunique() == 2


@pytest.mark.parametrize("format_name", ["AUDIOMOTH", "SONG_METER"])
def test_TEST_07_other_formats(tmp_path, format_name):
    """The generator writes the names of every format of maui."""
    df = make_synthetic_dataset(tmp_path, n_files=2, format_name=format_name)

    read = io.get_audio_info(str(tmp_path), "auto", store_duration=True)
    read = read.sort_values("file_path", ignore_index=True)
    pd.testing.assert_frame_equal(df, read)


def test_TEST_07_schedule(tmp_path):
    """Files are contiguous by default; interval and gaps space them."""

    def seconds(df):
        return (df["timestamp_init"] - pd.Timestamp("2024-01-01")).dt.total_seconds()

    contiguous = make_synthetic_dataset(tmp_path / "a", n_files=3, duration=2)
    assert seconds(contiguous).tolist() == [0, 2, 4]
    spaced = make_synthetic_dataset(tmp_path / "b", n_files=4, interval=60, gaps=[1, 3])
    assert seconds(spaced).tolist() == [0, 120, 180, 300]


def test_TEST_07_gaps_are_found_by_maui(tmp_path):
    """A contiguous dataset is accepted for a false-color plot; a gap is not."""
    options = {
        "datetime_col": "timestamp_init",
        "file_path_col": "file_path",
        "output_dir": str(tmp_path / "segments"),
        "unit": "scale_2",
        "calculate_acoustic_indices": False,
    }
    whole = make_synthetic_dataset(tmp_path / "whole", n_files=3, duration=4)
    assert len(false_color_spectrogram_prepare_dataset(whole, **options)) == 6

    broken = make_synthetic_dataset(tmp_path / "gap", n_files=3, duration=4, gaps=[1])
    with pytest.raises(Exception, match="Time gaps found"):
        false_color_spectrogram_prepare_dataset(broken, **options)


@pytest.mark.parametrize(
    ("subtype", "dtype", "scale"),
    [
        ("PCM_16", np.int16, 2**15),
        ("PCM_24", np.int32, 2**31),  # scipy reads 24 bits into the high bytes
        ("PCM_32", np.int32, 2**31),
        ("FLOAT", np.float32, 1),
    ],
)
def test_TEST_07_subtypes_have_the_same_sound(tmp_path, subtype, dtype, scale):
    """Every subtype is a valid WAV with the same samples."""
    options = {"n_files": 1, "sr": 11025}
    reference = make_synthetic_dataset(tmp_path / "ref", subtype="FLOAT", **options)
    df = make_synthetic_dataset(tmp_path / "out", subtype=subtype, **options)

    sample_rate, samples = wavfile.read(df["file_path"][0])
    assert sample_rate == 11025
    assert samples.dtype == dtype
    assert samples.shape == (11025,)
    expected = wavfile.read(reference["file_path"][0])[1]
    assert 0.1 < np.abs(expected).max() < 1
    np.testing.assert_allclose(samples / scale, expected, atol=1e-4)


def test_TEST_07_corrupt_files_cannot_be_read(tmp_path):
    """Only the files at the given positions, in every site, are unreadable."""
    df = make_synthetic_dataset(tmp_path, n_files=3, corrupt=[1], sites=["A", "B"])

    readable = []
    for path in df["file_path"]:
        try:
            with wave.open(path) as wav:
                readable.append(wav.getnframes() == 8000)
        except (EOFError, wave.Error):
            readable.append(False)
    assert readable == [True, False, True] * 2


def test_TEST_07_same_arguments_same_files(tmp_path):
    """The sound depends on the seed and the file, not on the run."""

    def contents(name, **options):
        df = make_synthetic_dataset(
            tmp_path / name, n_files=2, sites=["A", "B"], **options
        )
        return [Path(path).read_bytes() for path in df["file_path"]]

    first = contents("a")
    assert first == contents("b")
    assert len(set(first)) == 4
    assert not set(first) & set(contents("c", seed=1))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"format_name": "OTHER"}, "format_name"),
        ({"subtype": "MP3"}, "subtype"),
        ({"n_files": 0}, "n_files"),
        ({"n_files": 1.0}, "n_files"),
        ({"duration": 0.5}, "duration"),
        ({"duration": 1.0}, "duration"),
        ({"interval": 2.0}, "interval"),
        ({"sr": -1}, "sr"),
        ({"sr": 8000.0}, "sr"),
        ({"duration": 2, "interval": 1}, "overlap"),
        ({"gaps": [0]}, "gaps"),
        ({"corrupt": [10]}, "corrupt"),
        ({"sites": []}, "sites"),
        ({"sites": "SITE1"}, "sites"),
        ({"sites": ["A", "A"]}, "sites"),
        ({"sites": ["A", "my_site"]}, "valid site name"),
        ({"sites": ["a/b"], "format_name": "SONG_METER"}, "valid site name"),
        ({"sites": ["A", "B"], "format_name": "AUDIOMOTH"}, "one site"),
    ],
)
def test_TEST_07_invalid_arguments(tmp_path, options, message):
    """Invalid arguments raise before anything is written."""
    with pytest.raises(ValueError, match=message):
        make_synthetic_dataset(tmp_path / "out", **options)
    assert not (tmp_path / "out").exists()
