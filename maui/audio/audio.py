"""Read recordings in windows of time, and save the windows as files."""

import datetime
import hashlib
import itertools
import math
import numbers
import os
import re
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeAlias

import numpy as np
import pandas as pd
import soundfile
from scipy import signal

from maui import schema
from maui.errors import AudioReadError, MauiWarning

_StrPath = str | os.PathLike[str]
_Duration: TypeAlias = str | float | pd.Timedelta
_SECOND = 10**9  # in nanoseconds
_DAY = 86400 * _SECOND
# Part of a window that may be missing, or left over, without being a partial
# window: the files of a recorder often have 59.9996 s instead of 60 s.
_TOLERANCE = 0.01
# Sizes that a program writes in a WAV file when it does not know the real one.
_UNKNOWN_SIZES = (0x7FFFFFFF, 0xFFFFFFFF)
# After a seek, the decoders of these formats need some frames before the sound is
# right. They must be in the same read: soundfile seeks again after each one.
_LOSSY_FORMATS = ("MP3", "OGG")
_PREROLL = 16384
# Encodings that a segment can keep. The others are saved as PCM_16.
_SUBTYPES = ("PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE")


@dataclass(frozen=True, eq=False)
class Window:
    """
    A piece of a recording.

    :func:`iter_windows` returns it.

    Attributes
    ----------
    samples : numpy.ndarray
        The sound, in one dimension, between -1 and 1.
    sr : int
        Sample rate of `samples`, in Hz.
    offset : float
        When the window starts, in seconds from the start of the file.
    start : pandas.Timestamp or None
        When the window starts, if the start of the recording was given.

    See Also
    --------
    iter_windows : Read a recording in windows.
    """

    samples: np.ndarray
    sr: int
    offset: float
    start: pd.Timestamp | None = None

    @property
    def duration(self) -> float:
        """
        Duration of the samples.

        Returns
        -------
        float
            The duration, in seconds.
        """
        return len(self.samples) / self.sr


@dataclass(frozen=True)
class _Options:
    """The arguments of `iter_windows`, after they are checked."""

    size: int  # of the window, in nanoseconds
    hop: int  # in nanoseconds
    first: int  # start of the first window, in nanoseconds; zero or negative
    start: pd.Timestamp | None
    channel: int | Literal["mix"]
    partial: str
    target_sr: int | None
    truncated: str
    dtype: str


def _to_ns(value: _Duration, name: str) -> int:
    """Return a duration in nanoseconds."""
    unit = "s" if isinstance(value, numbers.Real) else None
    duration = pd.Timedelta(value, unit=unit)
    if not duration > pd.Timedelta(0):
        raise ValueError(f"{name} must be a positive duration, not {value!r}")
    return duration.as_unit("ns").value


def _check_choice(value: Any, name: str, choices: tuple[str, ...]) -> None:
    """Raise ValueError if the value is not one of the choices."""
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}, not {value!r}")


def _find_first(start: pd.Timestamp | None, hop: int) -> int:
    """Return where the last window of the clock before the recording starts."""
    if start is None:
        raise ValueError('align="clock" needs the start of the recording')
    if _DAY % hop:
        raise ValueError(
            'With align="clock", a day must have a whole number of windows, so that '
            "they are the same in every file. Use another `hop`."
        )
    clock = start.tz_localize(None)
    return -((clock - clock.normalize()).as_unit("ns").value % hop)


def _open(path: str) -> soundfile.SoundFile:
    """Open an audio file that has some sound."""
    try:
        file = soundfile.SoundFile(path)
    except soundfile.SoundFileError as error:
        reason = getattr(error, "error_string", error)  # without the path
        raise AudioReadError(f"{path!r} cannot be read: {reason}") from error
    if not file.frames:
        file.close()
        raise AudioReadError(f"{path!r} has no sound")
    # A FLAC header may leave the duration out. libsndfile then says 2**63 - 1
    # frames, and cannot go to a position in the file.
    if file.frames / file.samplerate > 1e8:
        file.close()
        raise AudioReadError(
            f"{path!r} does not have its duration in the header. Encode it again, or "
            "convert it to WAV, with another program"
        )
    return file


def _count_declared(file: soundfile.SoundFile) -> int:
    """Return the number of frames in the header of a WAV file."""
    # libsndfile uses the real size, and only its log has the one of the header.
    found = re.search(r"^data : (\d+) \(should be (\d+)\)", file.extra_info, re.M)
    if not found or int(found[1]) in _UNKNOWN_SIZES:
        return file.frames
    return file.frames * int(found[1]) // max(int(found[2]), 1)


def _read_frames(
    file: soundfile.SoundFile, first: int, count: int, dtype: str
) -> np.ndarray:
    """Read frames from a position; fewer than `count` if the file was cut."""
    try:
        before = min(first, _PREROLL) if file.format in _LOSSY_FORMATS else 0
        file.seek(first - before)
        return file.read(before + count, dtype=dtype, always_2d=True)[before:]
    except soundfile.SoundFileError:
        pass
    # The sound before the error is lost in a long read, so read it again.
    blocks = [np.empty((0, file.channels), dtype)]
    try:
        file.seek(first)
        while len(block := file.read(1024, dtype=dtype, always_2d=True)):
            blocks.append(block)
    except soundfile.SoundFileError:
        pass
    return np.concatenate(blocks)[:count]


def _report_cut(path: str, frames: int, expected: int, sr: int, action: str) -> None:
    """Warn or raise if a file has less sound than its header says."""
    if action == "ignore" or expected - frames <= sr // 10:
        return
    message = (
        f"{path!r} was cut or is damaged: it has {frames / sr:.1f} s of sound, and "
        f"its header says {expected / sr:.1f} s"
    )
    if action == "raise":
        raise AudioReadError(message)
    warnings.warn(message, MauiWarning, stacklevel=3)


class _Converter:
    """Turn the frames of a file into the samples of a window."""

    def __init__(self, file: soundfile.SoundFile, options: _Options) -> None:
        channel = options.channel
        if channel != "mix" and channel >= file.channels:
            raise ValueError(
                f"{file.name!r} has {file.channels} channels, so there is no channel "
                f"{channel}. The first one is 0."
            )
        self.channel = 0 if file.channels == 1 else channel
        self.sr = options.target_sr or file.samplerate
        common = math.gcd(self.sr, file.samplerate)
        self.up, self.down = self.sr // common, file.samplerate // common
        # What the filter of resample_poly needs around the window, in a multiple of
        # `down`, so that the window starts at a sample of the result.
        reach = math.ceil(10 * max(self.up, self.down) / self.up) + 1
        self.margin = 0 if self.up == self.down else self.down * -(-reach // self.down)

    def scale(self, count: int) -> int:
        """Return how many samples these frames have at the new rate."""
        return round(count * self.up / self.down)

    def find_first(self, frame: int) -> int:
        """Return the first frame to read for a window."""
        return frame - min(self.margin, frame // self.down * self.down)

    def convert(self, frames: np.ndarray, before: int, count: int) -> np.ndarray:
        """Return the samples of `count` frames, after the `before` first ones."""
        if self.channel == "mix":
            samples = frames.mean(axis=1, dtype=frames.dtype)
        else:
            samples = np.ascontiguousarray(frames[:, self.channel])
        if self.margin:
            samples = signal.resample_poly(samples, self.up, self.down)
            samples = samples.astype(frames.dtype, copy=False)
        first = before * self.up // self.down
        return samples[first : first + self.scale(count)]


def _generate(path: str, options: _Options) -> Iterator[Window]:
    """Yield the windows of a file."""
    with _open(path) as file:
        sr, total = file.samplerate, file.frames
        size = round(options.size * sr / _SECOND)
        if not size:
            raise ValueError(f"The window is shorter than a sample of {path!r}")
        converter = _Converter(file, options)
        _report_cut(path, total, _count_declared(file), sr, options.truncated)

        for i in itertools.count():
            time = options.first + i * options.hop
            begin = round(time * sr / _SECOND)
            if begin >= total:
                break
            low, high = max(begin, 0), min(begin + size, total)
            if low >= high:  # a window of the clock before the recording
                continue
            first = converter.find_first(low)
            count = min(high + converter.margin, total) - first
            frames = _read_frames(file, first, count, options.dtype)
            if len(frames) < count:
                total = first + len(frames)
                high = min(high, total)
                _report_cut(path, total, file.frames, sr, options.truncated)
            length = high - low
            if _is_used(length, size, total, options.partial):
                samples = converter.convert(frames, low - first, length)
                if options.partial == "pad" and length < size:
                    padded = np.zeros(converter.scale(size), samples.dtype)
                    place = converter.scale(low - begin)
                    padded[place : place + len(samples)] = samples[
                        : len(padded) - place
                    ]
                    samples = padded
                else:
                    time = max(time, 0)
                start = options.start
                if start is not None:
                    start += pd.Timedelta(time, unit="ns")
                yield Window(samples, converter.sr, time / _SECOND, start)
            if begin + size >= total:
                break


def _is_used(length: int, size: int, total: int, partial: str) -> bool:
    """Tell whether a window with `length` of its `size` frames is returned."""
    if length >= size * (1 - _TOLERANCE):
        return True
    # A few samples after the last window are not one more window.
    is_rest = length < size * _TOLERANCE and length < total
    return partial != "drop" and length > 0 and not is_rest


def iter_windows(
    path: _StrPath,
    window: _Duration = "60s",
    hop: _Duration | None = None,
    *,
    start: str | datetime.datetime | None = None,
    align: Literal["file", "clock"] = "file",
    channel: int | Literal["mix"] = "mix",
    partial: Literal["drop", "pad", "keep"] = "drop",
    target_sr: int | None = None,
    truncated: Literal["warn", "raise", "ignore"] = "warn",
    dtype: Literal["float32", "float64"] = "float32",
) -> Iterator[Window]:
    """
    Read a recording in windows of time.

    Only one window is in the memory at a time, whatever the duration of the file.
    The file can be WAV, FLAC, OGG or MP3.

    Parameters
    ----------
    path : str or path-like
        The audio file.
    window : str, float or pandas.Timedelta, default "60s"
        Duration of each window. A number is in seconds.
    hop : str, float or pandas.Timedelta, optional
        Time from the start of a window to the start of the next one. By default,
        it is `window`, so the windows do not overlap and have no gaps.
    start : str or datetime.datetime, optional
        When the recording starts.
    align : {"file", "clock"}, default "file"
        Where the windows start: at the start of the file, or at the times of the
        clock that are a multiple of `hop` after midnight, such as each full
        minute. With "clock", which needs `start`, the windows of different
        recorders are at the same times.
    channel : int or "mix", default "mix"
        The channel to read, from 0, or "mix" for the mean of all of them.
    partial : {"drop", "pad", "keep"}, default "drop"
        What to do with a window that is only partly in the file, at its end or,
        with ``align="clock"``, at its start: leave it out, fill it with zeros, or
        return it shorter. A window that lacks less than 1 % of its duration is
        always returned, as it is, except with "pad", which fills it.
    target_sr : int, optional
        Sample rate of the windows, in Hz. By default, it is the one of the file.
        Use it when the recordings have different sample rates.
    truncated : {"warn", "raise", "ignore"}, default "warn"
        What to do with a file that has less sound than its header says, because
        the battery ended, for example: read what there is, with or without a
        warning, or raise an error.
    dtype : {"float32", "float64"}, default "float32"
        Type of the samples.

    Returns
    -------
    iterator of Window
        The windows, in order of time. Each one is read when it is needed.

    Raises
    ------
    AudioReadError
        If the file cannot be read or has no sound. With ``truncated="raise"``,
        also if it was cut.
    ValueError
        If an argument is not valid, or the file does not have the channel.

    Warns
    -----
    MauiWarning
        If the file was cut. In a WAV file, this is known at the start; in FLAC and
        MP3, after the last window. An OGG file does not say its duration, so the
        cut is not noticed.

    See Also
    --------
    export_segments : Save the windows as audio files.
    maui.catalog.scan : List the recordings in folders.

    Notes
    -----
    In the last seconds of an OGG file, the library that reads the sound may give
    it up to 20 ms early or late.

    With ``align="clock"``, the windows are at the same intervals in the whole file.
    If the clock changes for the daylight saving time during the recording, and the
    change is not a multiple of `hop`, the next windows leave the times of the clock.
    Recorders usually do not change their clocks: give `start` in a fixed difference
    to UTC, such as ``"-03:00"``.

    Examples
    --------
    The loudness of each second of a recording:

    >>> from maui import audio, testing
    >>> df = testing.make_synthetic_dataset("synthetic_audio", n_files=1, duration=3)
    >>> for window in audio.iter_windows(
    ...     df["file_path"][0], "1s", start="2024-01-01 05:30"
    ... ):
    ...     print(window.start, window.sr, window.samples.std() > 0)
    2024-01-01 05:30:00 8000 True
    2024-01-01 05:30:01 8000 True
    2024-01-01 05:30:02 8000 True
    """
    _check_choice(align, "align", ("file", "clock"))
    _check_choice(partial, "partial", ("drop", "pad", "keep"))
    _check_choice(truncated, "truncated", ("warn", "raise", "ignore"))
    _check_choice(dtype, "dtype", ("float32", "float64"))
    if channel != "mix" and (not isinstance(channel, numbers.Integral) or channel < 0):
        raise ValueError(f'channel must be "mix" or a number from 0, not {channel!r}')
    if target_sr is not None and target_sr <= 0:
        raise ValueError(f"target_sr must be positive, not {target_sr!r}")
    size = _to_ns(window, "window")
    step = size if hop is None else _to_ns(hop, "hop")
    begin = None if start is None else pd.Timestamp(start)
    if begin is pd.NaT:
        raise ValueError("start is not a valid time")
    first = _find_first(begin, step) if align == "clock" else 0
    options = _Options(
        size, step, first, begin, channel, partial, target_sr, truncated, dtype
    )
    return _generate(os.fspath(path), options)


def export_segments(
    recordings: pd.DataFrame,
    folder: _StrPath,
    window: _Duration = "60s",
    hop: _Duration | None = None,
    **options: Any,
) -> pd.DataFrame:
    """
    Save the windows of recordings as WAV files, to use in other programs.

    maui does not need these files: :func:`iter_windows` reads the windows from the
    recordings.

    Parameters
    ----------
    recordings : pandas.DataFrame
        The recordings, with the column ``file_path`` and, if it is known, ``start``,
        such as the ``df`` of a :class:`maui.catalog.Catalog`.
    folder : str or path-like
        Where to save the files. It is created if it does not exist.
    window : str, float or pandas.Timedelta, default "60s"
        Duration of each segment. A number is in seconds.
    hop : str, float or pandas.Timedelta, optional
        Time from the start of a segment to the start of the next one. By default,
        it is `window`.
    **options : Any
        The other arguments of :func:`iter_windows`, such as ``align="clock"``,
        ``channel=0`` or ``partial="keep"``.

    Returns
    -------
    pandas.DataFrame
        One row per segment, with the columns of its recording and:

        - ``file_path``, of the segment, and ``source_path``, of the recording;
        - ``offset``, when the segment starts in the recording, in seconds;
        - ``start`` and ``end`` of the segment, if the recording has a start;
        - ``duration``, ``sample_rate``, ``channels``, ``frames`` and ``subtype``
          of the segment.

    Raises
    ------
    AudioReadError
        If a recording cannot be read.
    FileExistsError
        If the folder already has one of the segments.
    SchemaError
        If there is no column ``file_path``.
    ValueError
        If an argument is not valid, or the recordings have starts in different time
        zones.

    Warns
    -----
    MauiWarning
        If a recording was cut.

    See Also
    --------
    iter_windows : Read the windows without saving them.

    Notes
    -----
    The name of a segment has the name of the recording, a code that tells apart
    recordings with the same name in different folders, and the number of the
    segment. The encoding is the one of the recording, or ``PCM_16`` if it is a
    compressed one.

    Examples
    --------
    >>> from maui import audio, testing
    >>> df = testing.make_synthetic_dataset("synthetic_long", n_files=1, duration=4)
    >>> df["start"] = df["timestamp_init"]
    >>> segments = audio.export_segments(df, "segments", "2s")
    >>> segments[["start", "offset", "duration"]]
                    start  offset  duration
    0 2024-01-01 00:00:00     0.0       2.0
    1 2024-01-01 00:00:02     2.0       2.0
    """
    schema._require_columns(recordings, [schema.FILE_PATH])
    has_start = schema.START in recordings
    starts: list[pd.Timestamp | None] = [None] * len(recordings)
    if has_start:
        starts = [
            None if pd.isna(start) else pd.Timestamp(start)
            for start in recordings[schema.START]
        ]
        zones = {str(start.tz) for start in starts if start is not None}
        if len(zones) > 1:
            raise ValueError(
                f"The recordings have starts in different time zones: {sorted(zones)}. "
                "Convert them to one."
            )
    os.makedirs(folder, exist_ok=True)
    positions, rows = [], []
    for position, path in enumerate(recordings[schema.FILE_PATH]):
        with _open(os.fspath(path)) as file:
            subtype = file.subtype if file.subtype in _SUBTYPES else "PCM_16"
        code = hashlib.blake2b(os.path.abspath(path).encode(), digest_size=4)
        name = f"{Path(path).stem}_{code.hexdigest()}"
        for i, item in enumerate(
            iter_windows(path, window, hop, start=starts[position], **options)
        ):
            target = os.path.join(folder, f"{name}_{i:05d}.wav")
            if os.path.exists(target):
                raise FileExistsError(f"{target!r} already exists. Use another folder.")
            soundfile.write(target, item.samples, item.sr, subtype=subtype)
            positions.append(position)
            # Not the window itself, which would keep its sound in the memory
            rows.append(
                {
                    schema.FILE_PATH: target,
                    "source_path": path,
                    "offset": item.offset,
                    schema.START: item.start,
                    schema.DURATION: item.duration,
                    schema.SAMPLE_RATE: item.sr,
                    schema.FRAMES: len(item.samples),
                    schema.SUBTYPE: subtype,
                }
            )

    stale = [schema.FILE_PATH, schema.END, schema.SIZE, schema.MTIME]
    df = recordings.drop(columns=stale, errors="ignore").iloc[positions]
    df = df.reset_index(drop=True)
    for name in (schema.FILE_PATH, "source_path", "offset", schema.DURATION):
        df[name] = [row[name] for row in rows]
    if has_start:
        df[schema.START] = pd.to_datetime(
            pd.Series([row[schema.START] for row in rows])
        )
        length = pd.to_timedelta(df[schema.DURATION], unit="s")
        df[schema.END] = df[schema.START] + length
    df[schema.CHANNELS] = 1
    for name in (schema.SAMPLE_RATE, schema.FRAMES, schema.SUBTYPE):
        df[name] = [row[name] for row in rows]
    return df
