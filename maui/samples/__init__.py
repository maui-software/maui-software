"""
The module ``samples`` has a collection of data samples to be used as examples.


.. autosummary::
    :toctree: generated/

    get_audio_sample
    get_xc_data
    XenoCantoKeyError
    XenoCantoError

"""

from .audio_samples import (
    XenoCantoError,
    XenoCantoKeyError,
    get_audio_sample,
    get_xc_data,
)

__all__ = [  # visualizations
    "get_audio_sample",
    "get_xc_data",
    "XenoCantoKeyError",
    "XenoCantoError",
]
