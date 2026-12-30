"""
The module ``files_metadata`` has a collection of functions to retrieve metadata from the file name


.. autosummary::
    :toctree: generated/

    verify_yaml_format
    get_format_config
    extract_metadata

"""

from .files_metadata import extract_metadata, get_format_config, verify_yaml_format

__all__ = [  # files_metadata
    "verify_yaml_format",
    "get_format_config",
    "extract_metadata",
]
