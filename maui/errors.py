"""
The module ``errors`` has the exceptions and the warning category of maui.

Catch :class:`MauiError` to handle any of the exceptions below. Each
exception is also a standard one, such as ``ValueError``.
"""

__all__ = [  # errors
    "MauiError",
    "FileNameFormatError",
    "AudioReadError",
    "SchemaError",
    "ContiguityError",
    "CategoryLimitError",
    "XenoCantoKeyError",
    "XenoCantoError",
    "MauiWarning",
]


class MauiError(Exception):
    """Base class of the exceptions of maui."""


class FileNameFormatError(MauiError, ValueError):
    """A file name, or the definition of its format, is not valid."""


class AudioReadError(MauiError, OSError):
    """An audio file cannot be read."""


class SchemaError(MauiError, ValueError):
    """A DataFrame does not have the columns that a function needs."""


class ContiguityError(MauiError, ValueError):
    """Recordings that must be contiguous overlap or have gaps between them."""


class CategoryLimitError(MauiError, ValueError):
    """More categories were selected than the plot can show."""


class XenoCantoKeyError(MauiError, ValueError):
    """No Xeno-canto API key was given."""


class XenoCantoError(MauiError, RuntimeError):
    """The Xeno-canto API cannot be reached or returned an error."""


class MauiWarning(UserWarning):
    """Maui continued, but the result may not be what you expect."""
