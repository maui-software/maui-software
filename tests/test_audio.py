"""Tests of maui.audio: the windows of a recording, and the exported segments."""

import tracemalloc

import numpy as np
import pandas as pd
import pytest
import soundfile

from maui import audio, catalog, errors
from maui.testing import make_synthetic_dataset

SR = 8000


def _ramp(seconds, channels=1, sr=SR):
    """Return samples that are all different, so that each one has its place."""
    frames = round(seconds * sr)
    ramp = np.linspace(-0.9, 0.9, frames * channels, dtype="float32")
    return ramp.reshape(frames, channels)


def _write(path, samples, sr=SR, subtype="FLOAT"):
    """Write a recording and return its path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(path, samples, sr, subtype=subtype)
    return path


def _cut(path, part=0.5):
    """Remove the end of a file."""
    data = path.read_bytes()
    path.write_bytes(data[: int(len(data) * part) + 1])
    return path


def _offsets(path, *args, **kwargs):
    """Return the offset and the duration of each window."""
    return [(w.offset, w.duration) for w in audio.iter_windows(path, *args, **kwargs)]


@pytest.mark.parametrize("subtype", ["PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"])
def test_LOG_U05_every_wav_encoding(tmp_path, subtype):
    """The windows, put together, are the file, in every encoding."""
    ramp = _ramp(3)
    path = _write(tmp_path / "a.wav", ramp, subtype=subtype)

    windows = list(audio.iter_windows(path, "1s"))

    assert [window.offset for window in windows] == [0, 1, 2]
    assert all(w.samples.dtype == "float32" and w.sr == SR for w in windows)
    assert all(window.start is None for window in windows)
    joined = np.concatenate([window.samples for window in windows])
    np.testing.assert_allclose(joined, ramp[:, 0], atol=2**-15)


@pytest.mark.parametrize("extension", ["flac", "ogg", "mp3"])
@pytest.mark.parametrize("hop", [0.5, 1, 2])
def test_UX_18_windows_of_compressed_files(tmp_path, extension, hop):
    """Each window has the same sound as the complete file, wherever it starts."""
    sine = 0.5 * np.sin(2 * np.pi * 440 * np.arange(10 * SR) / SR)
    path = _write(tmp_path / f"a.{extension}", sine, subtype=None)
    full, _ = soundfile.read(path, dtype="float32")

    windows = list(audio.iter_windows(path, 1, hop))

    assert len(windows) >= 5
    for window in windows[: len(windows) // 2]:  # the end of an OGG may be shifted
        first = round(window.offset * SR)
        expected = full[first : first + SR]
        np.testing.assert_allclose(window.samples, expected, atol=1e-4)


def test_LOG_A08_channel(tmp_path):
    """Any channel can be read, or the mean of them."""
    left, right = _ramp(1)[:, 0], -0.5 * _ramp(1)[:, 0]
    path = _write(tmp_path / "a.wav", np.stack([left, right], axis=1))

    def read(channel):
        return next(iter(audio.iter_windows(path, 1, channel=channel))).samples

    np.testing.assert_array_equal(read(0), left)
    np.testing.assert_array_equal(read(1), right)
    np.testing.assert_allclose(read("mix"), (left + right) / 2, atol=1e-7)
    with pytest.raises(ValueError, match="2 channels"):
        read(2)


def test_LOG_A09_target_sr(tmp_path):
    """The windows of a resampled file have no borders in the sound."""
    sine = [
        0.5 * np.sin(2 * np.pi * 300 * np.arange(4 * sr) / sr) for sr in (11025, SR)
    ]
    path = _write(tmp_path / "a.wav", sine[0], sr=11025)

    windows = list(audio.iter_windows(path, 1, target_sr=SR))

    assert {(len(window.samples), window.sr) for window in windows} == {(SR, SR)}
    assert windows[0].samples.dtype == "float32"
    joined = np.concatenate([window.samples for window in windows])
    # The start and the end of the file are borders. The ones of the windows are not.
    np.testing.assert_allclose(joined[200:-200], sine[1][200:-200], atol=2e-3)


def test_LOG_U06_partial_windows(tmp_path):
    """The last window is left out, filled or kept, and its duration is its own."""
    ramp = _ramp(2.5)
    path = _write(tmp_path / "a.wav", ramp)

    padded = list(audio.iter_windows(path, 1, partial="pad"))

    assert _offsets(path, 1) == [(0, 1), (1, 1)]
    assert _offsets(path, 1, partial="keep") == [(0, 1), (1, 1), (2, 0.5)]
    assert [window.duration for window in padded] == [1, 1, 1]
    np.testing.assert_array_equal(padded[2].samples[: SR // 2], ramp[2 * SR :, 0])
    assert not padded[2].samples[SR // 2 :].any()


def test_LOG_U06_overlapping_windows(tmp_path):
    """Only one window at the end is partial, and a hop can leave gaps."""
    path = _write(tmp_path / "a.wav", _ramp(3.25))

    assert _offsets(path, 2, 0.5, partial="keep") == [
        (0, 2),
        (0.5, 2),
        (1, 2),
        (1.5, 1.75),
    ]
    assert _offsets(path, 1, 2) == [(0, 1), (2, 1)]
    numbers = np.array([1, 2])  # the numbers of NumPy are in seconds too
    assert _offsets(path, *numbers, channel=np.int64(0)) == [(0, 1), (2, 1)]


def test_LOG_U03_almost_complete_windows(tmp_path):
    """A file with a few samples less, or more, than a minute is one window."""
    short = _write(tmp_path / "short.wav", _ramp(9.9996))
    long = _write(tmp_path / "long.wav", _ramp(10.0005))
    tiny = _write(tmp_path / "tiny.wav", _ramp(0.05))

    for partial in ("drop", "keep"):
        assert len(_offsets(short, 10, partial=partial)) == 1
        assert _offsets(long, 10, partial=partial) == [(0, 10)]
    assert _offsets(short, 10, partial="pad") == [(0, 10)]
    assert _offsets(tiny, 10) == []
    assert _offsets(tiny, 10, partial="keep") == [(0, 0.05)]


def test_ARQ_02_windows_of_the_clock(tmp_path):
    """The windows of two recorders are at the same times."""
    ramp = _ramp(10)
    path = _write(tmp_path / "a.wav", ramp)
    options = {"window": 4, "align": "clock", "start": "2024-01-01 05:30:03-03:00"}

    drop = list(audio.iter_windows(path, **options))
    keep = list(audio.iter_windows(path, partial="keep", **options))
    pad = list(audio.iter_windows(path, partial="pad", **options))

    def describe(windows):
        return [(f"{w.start:%H:%M:%S}", w.offset, w.duration) for w in windows]

    assert describe(drop) == [("05:30:04", 1, 4), ("05:30:08", 5, 4)]
    assert describe(keep) == [
        ("05:30:03", 0, 1),
        *describe(drop),
        ("05:30:12", 9, 1),
    ]
    assert describe(pad) == [
        ("05:30:00", -3, 4),
        *describe(drop),
        ("05:30:12", 9, 4),
    ]
    np.testing.assert_array_equal(drop[0].samples, ramp[SR : 5 * SR, 0])
    assert not pad[0].samples[: 3 * SR].any()
    np.testing.assert_array_equal(pad[0].samples[3 * SR :], ramp[:SR, 0])
    assert drop[0].start.utcoffset() == pd.Timedelta("-3h")
    # Short windows with time between them: none of them is before the recording.
    assert _offsets(path, 1, 5, align="clock", start="2024-01-01 00:00:03") == [
        (2, 1),
        (7, 1),
    ]


def test_ARQ_02_windows_do_not_drift(tmp_path):
    """With a hop that is not a whole number of samples, the error does not grow."""
    path = _write(tmp_path / "a.wav", _ramp(100, sr=1001), sr=1001)

    offsets = [offset for offset, _ in _offsets(path, 0.1)]

    assert len(offsets) == 1000
    np.testing.assert_allclose(offsets, np.arange(1000) / 10)
    last = list(audio.iter_windows(path, 0.1))[-1].samples
    np.testing.assert_allclose(last[0], _ramp(100, sr=1001)[round(99.9 * 1001), 0])


@pytest.mark.parametrize("extension", ["wav", "flac", "mp3"])
def test_LOG_A12_cut_file(tmp_path, extension):
    """A file with less sound than its header says is noticed, and read."""
    noise = np.random.default_rng(0).uniform(-0.5, 0.5, 10 * SR)
    path = _write(tmp_path / f"a.{extension}", noise, subtype=None)
    assert len(_offsets(path, 1)) == 10  # a complete file gives no warning
    _cut(path)

    with pytest.warns(errors.MauiWarning, match=r"its header says 10\.0 s") as caught:
        windows = _offsets(path, 1, partial="keep")
    assert caught[0].filename == __file__
    assert 4 < sum(duration for _, duration in windows) < 6
    assert _offsets(path, 1, partial="keep", truncated="ignore") == windows
    with pytest.raises(errors.AudioReadError, match="was cut"):
        _offsets(path, 1, truncated="raise")


def test_LOG_A12_sound_before_the_cut_is_not_lost(tmp_path):
    """In a FLAC file, a long window has the sound until the damaged part."""
    noise = np.random.default_rng(0).uniform(-0.5, 0.5, 10 * SR)
    path = _cut(_write(tmp_path / "a.flac", noise, subtype="PCM_16"))

    (window,) = audio.iter_windows(path, 10, partial="keep", truncated="ignore")

    assert 4 < window.duration < 6
    expected = noise[: len(window.samples)]
    np.testing.assert_allclose(window.samples, expected, atol=2**-14)


def test_LOG_A12_unknown_size_is_not_a_cut(tmp_path):
    """Programs that write to a pipe do not know the size of the file."""
    path = _write(tmp_path / "a.wav", _ramp(2), subtype="PCM_16")
    data = bytearray(path.read_bytes())
    place = data.index(b"data") + 4
    data[place : place + 4] = b"\xff" * 4
    path.write_bytes(data)

    assert _offsets(path, 1, truncated="raise") == [(0, 1), (1, 1)]


def test_flac_without_the_duration(tmp_path):
    """A part of it is not returned as if it were the whole recording."""
    path = tmp_path / "a.flac"
    soundfile.write(path, _ramp(2), SR)
    data = bytearray(path.read_bytes())
    data[21] &= 0xF0  # the number of frames has 36 bits; 0 is for unknown
    data[22:26] = bytes(4)
    path.write_bytes(data)

    with pytest.raises(errors.AudioReadError, match="does not have its duration"):
        _offsets(path, 1)


def test_files_that_cannot_be_read(synthetic_wavs):
    """The error names the file and the reason."""
    for name, reason in (
        ("cut_in_header", "cannot be read"),
        ("header_only", "has no sound"),
        ("missing", "cannot be read"),
    ):
        with pytest.raises(errors.AudioReadError, match=f"{name}.*{reason}"):
            _offsets(synthetic_wavs[name])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"window": 0}, "window must be a positive"),
        ({"hop": "-1s"}, "hop must be a positive"),
        ({"align": "clock"}, "needs the start"),
        ({"align": "clock", "start": "2024-01-01", "hop": 7}, "whole number"),
        ({"align": "day"}, "align must be one of"),
        ({"partial": "zero"}, "partial must be one of"),
        ({"truncated": "skip"}, "truncated must be one of"),
        ({"dtype": "int16"}, "dtype must be one of"),
        ({"channel": "left"}, "channel must be"),
        ({"channel": -1}, "channel must be"),
        ({"target_sr": 0}, "target_sr must be positive"),
        ({"start": "NaT"}, "not a valid time"),
    ],
)
def test_wrong_arguments_fail_at_the_call(kwargs, message):
    """The error is in the call, before the first window and without the file."""
    with pytest.raises(ValueError, match=message):
        audio.iter_windows("none.wav", **kwargs)


def test_window_shorter_than_a_sample(tmp_path):
    """It would be an endless list of empty windows."""
    path = _write(tmp_path / "a.wav", _ramp(1))
    with pytest.raises(ValueError, match="shorter than a sample"):
        _offsets(path, "1us")


def test_PERF_A01_memory_does_not_depend_on_the_duration(tmp_path):
    """Ten minutes need the same memory as thirty seconds."""
    peaks = []
    for seconds in (30, 600):
        path = tmp_path / f"{seconds}.wav"
        _write(path, np.zeros((seconds * SR, 2), "int16"), subtype="PCM_16")
        tracemalloc.start()
        for window in audio.iter_windows(path, 10):
            assert len(window.samples) == 10 * SR
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()

    assert peaks[1] < 1.1 * peaks[0]
    assert peaks[1] < 4 * 10 * SR * 2 * 4  # a few windows of float32


def test_LOG_U07_export_segments(tmp_path):
    """Files with the same name do not overwrite each other, and times are right."""
    for folder in ("day1", "day2"):
        make_synthetic_dataset(tmp_path / "audio" / folder, n_files=1, duration=5)
    df = catalog.scan(tmp_path / "audio").df

    segments = audio.export_segments(df, tmp_path / "out", "2s", partial="keep")

    assert len(segments) == segments["file_path"].nunique() == 6
    assert list(segments["offset"]) == [0, 2, 4] * 2
    assert (
        list(segments["duration"]) == [2, 2, 1] * 2
    )  # LOG-U06: not the one of the file
    assert segments["start"][2] == pd.Timestamp("2024-01-01 00:00:04")
    assert segments["end"][2] == pd.Timestamp("2024-01-01 00:00:05")
    assert set(segments["source_path"]) == set(df["file_path"])
    assert {"site", "file_id"} <= set(segments)
    assert "size" not in segments
    source, _ = soundfile.read(df["file_path"][0], dtype="int16")
    saved = [soundfile.read(p, dtype="int16")[0] for p in segments["file_path"][:3]]
    np.testing.assert_array_equal(np.concatenate(saved), source)
    with pytest.raises(FileExistsError, match="Use another folder"):
        audio.export_segments(df, tmp_path / "out", "2s")


def test_PERF_A01_export_does_not_keep_the_sound(tmp_path):
    """The memory of an export does not grow with what was saved."""
    path = tmp_path / "a.wav"
    _write(path, np.zeros(600 * SR, "int16"), subtype="PCM_16")
    df = pd.DataFrame({"file_path": [path]})

    tracemalloc.start()
    segments = audio.export_segments(df, tmp_path / "out", 10)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    assert len(segments) == 60
    assert peak < 600 * SR * 4 / 3  # all the sound is 600 s of float32


def test_export_of_recordings_in_different_time_zones(tmp_path):
    """The error comes before any file is written."""
    path = _write(tmp_path / "a.wav", _ramp(1))
    starts = [pd.Timestamp("2024-01-01", tz=tz) for tz in ("-03:00", "UTC")]
    df = pd.DataFrame({"file_path": [path] * 2, "start": starts})

    with pytest.raises(ValueError, match="different time zones"):
        audio.export_segments(df, tmp_path / "out", 1)

    assert not (tmp_path / "out").exists()


def test_LOG_U07_export_of_other_files(tmp_path):
    """A compressed file gives PCM_16, and the start is not necessary."""
    path = _write(tmp_path / "a.mp3", _ramp(2, channels=2), subtype=None)
    df = pd.DataFrame({"file_path": [path]}, index=[7])

    segments = audio.export_segments(df, tmp_path / "out", 1, target_sr=4000)
    none = audio.export_segments(df, tmp_path / "out", 60)

    assert "start" not in segments
    row = segments.iloc[0]
    assert (row["sample_rate"], row["channels"], row["frames"]) == (4000, 1, 4000)
    assert soundfile.info(row["file_path"]).subtype == row["subtype"] == "PCM_16"
    assert none.empty
    assert set(none) == set(segments)
