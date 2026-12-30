"""Shared pytest fixtures: synthetic recordings, and the bundled LEEC sample."""

import os
import wave
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from maui.testing import make_synthetic_dataset

# CI also runs pandas 2 with the text dtype of pandas 3 (DEP-10).
if os.environ.get("MAUI_TEST_INFER_STRING"):
    pd.set_option("future.infer_string", True)

SAMPLE_RATE = 8000
LEEC_SAMPLE = Path("maui/data/audio_samples/leec_data_test_sample.zip")


def write_wav(path, seconds, freq=440.0, sample_rate=SAMPLE_RATE):
    """Write a mono 16-bit PCM sine wave (frequency in Hz) and return the path."""
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    samples = (0.3 * np.sin(2 * np.pi * freq * t) * 32767).astype("<i2")
    # pylint: disable=no-member
    # wave.open(..., "wb") returns a Wave_write; pylint infers Wave_read.
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(samples.tobytes())
    return path


@pytest.fixture(name="synthetic_wavs")
def synthetic_wavs_fixture(tmp_path):
    """Return synthetic WAVs by name: two valid, three that cannot be processed."""
    # good_1s and good_2s are valid. cut_in_header is cut inside the RIFF header
    # (loading raises), header_only keeps only the 44-byte header (loads with
    # zero samples) and missing does not exist.
    files = {
        "good_1s": write_wav(tmp_path / "good_1s.wav", 1.0),
        "good_2s": write_wav(tmp_path / "good_2s.wav", 2.0, freq=880.0),
    }

    cut = write_wav(tmp_path / "cut_in_header.wav", 1.0)
    with open(cut, "r+b") as handle:
        handle.truncate(20)
    files["cut_in_header"] = cut

    header_only = write_wav(tmp_path / "header_only.wav", 1.0)
    with open(header_only, "r+b") as handle:
        handle.truncate(44)
    files["header_only"] = header_only

    files["missing"] = tmp_path / "missing.wav"
    return files


# The fixtures below write their files once per run (TEST-07). Tests must not
# change the files; the DataFrames are copies, one per test.


@pytest.fixture(name="leec_sample_dir", scope="session")
def leec_sample_dir_fixture(tmp_path_factory):
    """Return a directory with the 5 real recordings of the bundled sample."""
    directory = tmp_path_factory.mktemp("leec_sample")
    with zipfile.ZipFile(LEEC_SAMPLE) as archive:
        archive.extractall(directory)
    return directory


@pytest.fixture(name="_duty_cycle_dataset", scope="session")
def _duty_cycle_dataset_fixture(tmp_path_factory):
    return make_synthetic_dataset(
        tmp_path_factory.mktemp("duty_cycle"),
        n_files=8,
        interval=6 * 3600,
        sites=["SITE1", "SITE2"],
    )


@pytest.fixture(name="duty_cycle_dataset")
def duty_cycle_dataset_fixture(_duty_cycle_dataset):
    """Return 2 days of 2 sites, with 1 s recorded every 6 hours."""
    return _duty_cycle_dataset.copy()


@pytest.fixture(name="_contiguous_dataset", scope="session")
def _contiguous_dataset_fixture(tmp_path_factory):
    return make_synthetic_dataset(
        tmp_path_factory.mktemp("contiguous"), n_files=3, duration=4
    )


@pytest.fixture(name="contiguous_dataset")
def contiguous_dataset_fixture(_contiguous_dataset):
    """Return 12 s of one site, in 3 files with no gap."""
    return _contiguous_dataset.copy()
