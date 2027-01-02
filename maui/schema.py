"""
The module ``schema`` has the names that maui gives to its columns and units.

Use the constants instead of the text, so that a typing error in a column name
raises an error at once.
"""

from collections.abc import Iterable, Mapping
from types import MappingProxyType

import pandas as pd

from maui.errors import SchemaError

__all__ = [  # schema
    "FILE_ID",
    "PROJECT",
    "ROOT",
    "REL_PATH",
    "FILE_PATH",
    "START",
    "END",
    "DURATION",
    "DATE",
    "SAMPLE_RATE",
    "CHANNELS",
    "FRAMES",
    "SUBTYPE",
    "SIZE",
    "MTIME",
    "SITE",
    "UNITS",
]

#: Identifier of the recording, the same in every computer.
FILE_ID = "file_id"
#: Name of the project of the recording.
PROJECT = "project"
#: Name of the folder that was scanned.
ROOT = "root"
#: Path of the audio file inside its root, with ``/`` between the folders.
REL_PATH = "rel_path"
#: Path of the audio file.
FILE_PATH = "file_path"
#: When the recording starts.
START = "start"
#: When the recording ends.
END = "end"
#: Duration of the recording, in seconds.
DURATION = "duration"
#: Day in which the recording starts.
DATE = "date"
#: Sample rate, in Hz.
SAMPLE_RATE = "sample_rate"
#: Number of audio channels in the file.
CHANNELS = "channels"
#: Number of samples in each channel.
FRAMES = "frames"
#: Encoding of the samples, such as ``PCM_16``.
SUBTYPE = "subtype"
#: Size of the file, in bytes.
SIZE = "size"
#: When the file was changed for the last time.
MTIME = "mtime"
#: Name of the place where the recorder is.
SITE = "site"

#: Time units of the false-color spectrograms: name to duration, in seconds.
UNITS: Mapping[str, float] = MappingProxyType(
    {
        "scale_02": 0.2,
        "scale_04": 0.4,
        "scale_06": 0.6,
        "scale_2": 2.0,
        "scale_4": 4.0,
        "scale_6": 6.0,
        "scale_12": 12.0,
        "scale_24": 24.0,
        "scale_60": 60.0,
    }
)


def _require_columns(df: pd.DataFrame, columns: Iterable[str]) -> None:
    """Raise SchemaError, naming the missing columns, unless `df` has them all."""
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise SchemaError(
            f"The DataFrame does not have the columns {missing}. "
            f"It has: {list(df.columns)}"
        )
