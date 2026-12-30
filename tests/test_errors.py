"""Tests of the exceptions and the warning category of maui (UX-05)."""

import copy

import pytest

from maui import errors, samples


@pytest.mark.parametrize(
    ("name", "standard"),
    [
        ("FileNameFormatError", ValueError),
        ("AudioReadError", OSError),
        ("SchemaError", ValueError),
        ("ContiguityError", ValueError),
        ("CategoryLimitError", ValueError),
        ("XenoCantoKeyError", ValueError),
        ("XenoCantoError", RuntimeError),
    ],
)
def test_UX_05_errors_are_maui_and_standard_errors(name, standard):
    """Each error can be caught as MauiError or as the standard exception."""
    error = getattr(errors, name)
    assert issubclass(error, errors.MauiError)
    assert issubclass(error, standard)
    # copy uses the same protocol as pickle, which brings exceptions from workers.
    assert str(copy.copy(error("message"))) == "message"


def test_UX_05_warning_is_a_user_warning():
    """Filters for UserWarning still catch the warnings of maui."""
    assert issubclass(errors.MauiWarning, UserWarning)


def test_UX_05_samples_has_the_same_xeno_canto_errors():
    """Code written for 0.2.8 catches the same classes."""
    assert samples.XenoCantoKeyError is errors.XenoCantoKeyError
    assert samples.XenoCantoError is errors.XenoCantoError
