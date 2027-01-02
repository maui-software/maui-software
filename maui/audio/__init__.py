"""
The module ``audio`` reads recordings of any duration in windows of time.

:func:`iter_windows` keeps only one window in the memory, so a file of several
hours needs as little memory as a short one. :func:`export_segments` saves the
windows as audio files, for other programs.

.. autosummary::
    :toctree: generated/

    iter_windows
    export_segments
    Window
"""

from maui.audio.audio import Window, export_segments, iter_windows

__all__ = [  # audio
    "Window",
    "export_segments",
    "iter_windows",
]
