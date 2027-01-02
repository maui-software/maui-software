"""
The module ``catalog`` lists the recordings of a project, with their metadata.

:func:`scan` looks for the audio files in folders of any size, and reads their
names and headers. The result is a :class:`Catalog`, which can be saved, updated
when there are new files, and checked for gaps and overlaps.

.. autosummary::
    :toctree: generated/

    scan
    read_catalog
    Catalog
"""

from maui.catalog.catalog import Catalog, read_catalog, scan

__all__ = [  # catalog
    "Catalog",
    "read_catalog",
    "scan",
]
