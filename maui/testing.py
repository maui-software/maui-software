"""
The module ``testing`` creates small synthetic datasets of recordings.

They stand in for real recordings in tests, examples and bug reports: they are
written in milliseconds, need no download, and are the same in every run.

.. autosummary::
    :toctree: generated/

    make_synthetic_dataset
"""

import datetime
import struct
from collections.abc import Collection, Sequence
from os import PathLike
from pathlib import Path

import numpy as np
import pandas as pd

from maui.errors import FileNameFormatError
from maui.formats import FileNameParser
from maui.io.io import _read_name

__all__ = [  # testing
    "make_synthetic_dataset",
]

_START = datetime.datetime(2024, 1, 1)
_ENVIRONMENTS = ("forest", "pasture")
_FILE_NAMES = {
    "LEEC_FILE_FORMAT": "{site}__0__{start:%Y%m%d_%H%M%S}_{environment}",
    "AUDIOMOTH": "{start:%Y%m%d_%H%M%S}",
    "SONG_METER": "{site}_{start:%Y%m%d_%H%M%S}",
}
# WAV format tag (1 is PCM, 3 is IEEE float) and bytes per sample.
_SUBTYPES = {"PCM_16": (1, 2), "PCM_24": (1, 3), "PCM_32": (1, 4), "FLOAT": (3, 4)}


def _encode(samples, subtype):
    """Return float samples in [-1, 1) as the bytes of a WAV subtype."""
    if subtype == "FLOAT":
        return samples.astype("<f4").tobytes()
    size = _SUBTYPES[subtype][1]
    integers = np.round(samples * (2 ** (8 * size - 1) - 1)).astype("<i4")
    # Little endian: the first bytes of each 32-bit integer are the low ones.
    return integers.view(np.uint8).reshape(-1, 4)[:, :size].tobytes()


def _wav_bytes(samples, sr, subtype):
    """Return a mono WAV file; the standard library writes no float WAV."""
    tag, size = _SUBTYPES[subtype]
    data = _encode(samples, subtype)
    fmt = struct.pack("<HHIIHH", tag, 1, sr, sr * size, size, 8 * size)
    chunks = b"fmt " + struct.pack("<I", len(fmt)) + fmt
    if subtype == "FLOAT":
        chunks += b"fact" + struct.pack("<II", 4, len(samples))
    # Chunks have an even length; the size field does not count the padding.
    chunks += b"data" + struct.pack("<I", len(data)) + data + b"\0" * (len(data) % 2)
    return b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks


def _tone_and_noise(n_samples, sr, seed):
    """Return a tone in low noise; both depend on the seed."""
    rng = np.random.default_rng(seed)
    time = np.arange(n_samples) / sr
    tone = np.sin(2 * np.pi * rng.uniform(0.05, 0.4) * sr * time)
    return rng.uniform(0.1, 0.6) * tone + rng.uniform(-0.1, 0.1, n_samples)


def make_synthetic_dataset(
    output_dir: str | PathLike[str],
    n_files: int = 10,
    duration: int = 1,
    sr: int = 8000,
    format_name: str = "LEEC_FILE_FORMAT",
    *,
    interval: int | None = None,
    gaps: Collection[int] = (),
    corrupt: Collection[int] = (),
    sites: Sequence[str] = ("SITE1",),
    subtype: str = "PCM_16",
    seed: int = 0,
) -> pd.DataFrame:
    """
    Write a synthetic dataset of WAV recordings and return its metadata.

    Every site has the same schedule, which starts at 2024-01-01 00:00:00. Each
    recording is a tone in low noise, in one channel. The same arguments always
    write the same files.

    Parameters
    ----------
    output_dir : str or path-like
        Directory for the files. It is created if needed. Files with the same
        names are overwritten.
    n_files : int, default 10
        Number of files of each site.
    duration : int, default 1
        Duration of each file, in whole seconds, because file names store whole
        seconds.
    sr : int, default 8000
        Sample rate, in Hz.
    format_name : str, default "LEEC_FILE_FORMAT"
        Format of the file names, one of :func:`maui.formats.list_formats`. The
        names of "AUDIOMOTH" do not have the site, so it takes one site only.
    interval : int, optional
        Seconds from the start of a file to the start of the next one. The
        default is `duration`, which makes the recordings contiguous. A longer
        interval simulates a duty cycle.
    gaps : collection of int, optional
        Positions, in each site, of the files that start one `interval` late.
        The first file of a site is at position 0, and cannot have a gap.
    corrupt : collection of int, optional
        Positions, in each site, of the files that are cut inside the WAV
        header, so they cannot be read. The returned table lists them too.
    sites : sequence of str, default ("SITE1",)
        Names of the sites. In "LEEC_FILE_FORMAT", they have only letters,
        digits and hyphens.
    subtype : {"PCM_16", "PCM_24", "PCM_32", "FLOAT"}, default "PCM_16"
        Sample format of the files.
    seed : int, default 0
        Seed of the sound. Another seed gives other tones and noise.

    Returns
    -------
    pandas.DataFrame
        One row per file, by site and then by time, with the columns that
        :func:`maui.io.get_audio_info` returns with ``store_duration=True``.

    Raises
    ------
    ValueError
        If an argument is not valid.

    Examples
    --------
    Three days of recordings at two sites, one second every hour:

    >>> from maui import testing
    >>> df = testing.make_synthetic_dataset(
    ...     "synthetic", n_files=72, interval=3600, sites=["SITE1", "SITE2"]
    ... )
    >>> len(df)
    144
    """
    interval = duration if interval is None else interval
    if format_name not in _FILE_NAMES:
        raise ValueError(
            f"format_name must be one of {list(_FILE_NAMES)}, not {format_name!r}"
        )
    if subtype not in _SUBTYPES:
        raise ValueError(f"subtype must be one of {list(_SUBTYPES)}, not {subtype!r}")
    for name, value in {
        "n_files": n_files,
        "duration": duration,
        "sr": sr,
        "interval": interval,
    }.items():
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive int, not {value!r}")
    if interval < duration:
        raise ValueError(
            f"interval ({interval}) is shorter than duration ({duration}): "
            "the recordings would overlap"
        )
    for name, positions, first in (("gaps", gaps, 1), ("corrupt", corrupt, 0)):
        if not set(positions) <= set(range(first, n_files)):
            raise ValueError(
                f"{name} must have positions from {first} to {n_files - 1}, "
                f"not {sorted(positions)}"
            )
    if isinstance(sites, str) or not sites or len(set(sites)) < len(sites):
        raise ValueError(f"sites must be a list of different names, not {sites!r}")
    if format_name == "AUDIOMOTH" and len(sites) > 1:
        raise ValueError("the names of AUDIOMOTH do not have the site: use one site")

    parser = FileNameParser(format_name)
    files = []
    for site_number, site in enumerate(sites):
        environment = _ENVIRONMENTS[site_number % len(_ENVIRONMENTS)]
        start = _START
        for position in range(n_files):
            if position in gaps:
                start += datetime.timedelta(seconds=interval)
            stem = _FILE_NAMES[format_name].format(
                site=site, start=start, environment=environment
            )
            try:
                metadata = _read_name(parser, stem, None)
            except FileNameFormatError as error:
                raise ValueError(f"{site!r} is not a valid site name") from error
            if metadata.get("site", site) != site:
                raise ValueError(f"{site!r} is not a valid site name")
            files.append((stem, metadata, [seed, site_number, position]))
            start += datetime.timedelta(seconds=interval)

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for stem, metadata, file_seed in files:
        content = _wav_bytes(_tone_and_noise(duration * sr, sr, file_seed), sr, subtype)
        if file_seed[-1] in corrupt:
            content = content[:20]
        path = directory / f"{stem}.wav"
        path.write_bytes(content)
        rows.append(metadata | {"duration": float(duration), "file_path": str(path)})
    return pd.DataFrame(rows)
