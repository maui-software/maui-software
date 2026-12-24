"""Shared pytest fixtures: small synthetic WAV files written into ``tmp_path``."""

import wave

import numpy as np
import pytest

SAMPLE_RATE = 8000


def write_wav(path, seconds, freq=440.0, sample_rate=SAMPLE_RATE):
    """
    Write a mono 16-bit PCM sine wave.

    Parameters
    ----------
    path : pathlib.Path
        Where to write the file.
    seconds : float
        Duration in seconds.
    freq : float, optional
        Frequency of the sine in Hz.
    sample_rate : int, optional
        Sampling rate in Hz.

    Returns
    -------
    pathlib.Path
        The path that was written.
    """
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
    """
    Synthetic recordings, two valid and three that cannot be processed.

    Returns
    -------
    dict of str to pathlib.Path
        ``good_1s`` and ``good_2s`` are valid. ``cut_in_header`` is cut inside
        the RIFF header (loading raises), ``header_only`` keeps only the 44-byte
        header (loads with zero samples) and ``missing`` does not exist.
    """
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
