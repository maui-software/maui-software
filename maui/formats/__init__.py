"""
The module ``formats`` reads metadata from the names of audio files.

.. autosummary::
    :toctree: generated/

    FileNameParser
    list_formats
"""

from .parser import FileNameParser, list_formats

__all__ = [  # formats
    "FileNameParser",
    "list_formats",
]
