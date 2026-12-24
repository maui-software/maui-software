"""
Module for testing the `get_audio_sample` function from the `maui` library.

This module contains tests for the `get_audio_sample` function, which is used
to retrieve audio samples from specified datasets. The tests ensure that the
function behaves correctly with both valid and invalid dataset names.

Functions
---------
test_get_audio_sample_invalid_dataset()
    Test `get_audio_sample` with an invalid dataset.

test_get_audio_sample_valid_dataset_leec(tmp_path)
    Test `get_audio_sample` with a valid dataset (LEEC).
"""

import os
import zipfile
from unittest.mock import patch, MagicMock
from pathlib import Path

import pandas as pd
import pytest

from maui import samples


def test_get_audio_sample_invalid_dataset():
    """An unknown dataset name raises a ValueError that lists the datasets."""
    with pytest.raises(ValueError, match="available datasets are: leec"):
        samples.get_audio_sample(dataset="invalid_dataset")


LEEC_NAMES = [
    "LEEC40__0__20170110_213100_br.wav",
    "LEEC42__0__20161201_191500_ma.wav",
]
PACKAGE_DATA = Path(samples.__file__).parent / "data"


def _fake_retrieve(zip_content):
    """Return a stand-in for pooch.retrieve that writes `zip_content` to the cache."""

    def retrieve(fname, path, **_):
        os.makedirs(path, exist_ok=True)
        zip_path = os.path.join(path, fname)
        zip_content(zip_path)
        return zip_path

    return retrieve


def _leec_zip(synthetic_wavs):
    """Return a writer of a zip with two synthetic WAVs named like LEEC files."""

    def write(zip_path):
        with zipfile.ZipFile(zip_path, "w") as zip_file:
            for name in LEEC_NAMES:
                zip_file.write(synthetic_wavs["good_1s"], name)

    return write


def test_get_audio_sample_leec_from_cache(synthetic_wavs, tmp_path, monkeypatch):
    """The LEEC zip comes from the release, is hash-checked and cached in MAUI_CACHE_DIR."""
    cache = tmp_path / "cache"
    monkeypatch.setenv("MAUI_CACHE_DIR", str(cache))
    retrieve = MagicMock(side_effect=_fake_retrieve(_leec_zip(synthetic_wavs)))

    with patch("pooch.retrieve", retrieve):
        df = samples.get_audio_sample("leec")

    kwargs = retrieve.call_args.kwargs
    assert kwargs["url"].endswith("/releases/download/samples-v1/leec.zip")
    assert kwargs["known_hash"] == (
        "sha256:157be01d9c5d23c114d15d0cfbe18a7cc4dd623fe89b8f62d40a4fc7d4e46f66"
    )
    assert kwargs["path"] == str(cache)
    assert sorted(os.listdir(cache / "leec")) == sorted(LEEC_NAMES)
    assert len(df) == 2
    assert set(df["landscape"]) == {"LEEC40", "LEEC42"}
    assert not PACKAGE_DATA.exists()


def test_get_audio_sample_extract_path(synthetic_wavs, tmp_path, monkeypatch):
    """An explicit extract_path is used, also when it already exists."""
    monkeypatch.setenv("MAUI_CACHE_DIR", str(tmp_path / "cache"))
    target = tmp_path / "samples"
    target.mkdir()

    with patch("pooch.retrieve", side_effect=_fake_retrieve(_leec_zip(synthetic_wavs))):
        df = samples.get_audio_sample("leec", target)

    assert sorted(os.listdir(target)) == sorted(LEEC_NAMES)
    assert len(df) == 2


def test_get_audio_sample_default_cache_dir(synthetic_wavs, tmp_path, monkeypatch):
    """Without MAUI_CACHE_DIR, the user cache directory from platformdirs is used."""
    monkeypatch.delenv("MAUI_CACHE_DIR", raising=False)
    user_cache = tmp_path / "user_cache"
    retrieve = MagicMock(side_effect=_fake_retrieve(_leec_zip(synthetic_wavs)))

    with patch("platformdirs.user_cache_dir", return_value=str(user_cache)) as cache_fn:
        with patch("pooch.retrieve", retrieve):
            samples.get_audio_sample("leec")

    cache_fn.assert_called_once_with("maui")
    assert retrieve.call_args.kwargs["path"] == str(user_cache)
    assert (user_cache / "leec").is_dir()


def test_get_audio_sample_invalid_zip_raises(tmp_path, monkeypatch):
    """A file that is not a zip raises instead of returning None."""
    monkeypatch.setenv("MAUI_CACHE_DIR", str(tmp_path / "cache"))

    def not_a_zip(zip_path):
        with open(zip_path, "wb") as handle:
            handle.write(b"not a zip file")

    with patch("pooch.retrieve", side_effect=_fake_retrieve(not_a_zip)):
        with pytest.raises(zipfile.BadZipFile):
            samples.get_audio_sample("leec")


@pytest.mark.network
def test_get_audio_sample_valid_dataset_leec(tmp_path):
    """
    Test `get_audio_sample` with a valid dataset (LEEC).

    This test ensures that calling the `get_audio_sample` function with a
    valid dataset name ("leec") correctly retrieves audio samples and
    stores them in the specified directory.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory path provided by pytest.

    Assertions
    ----------
    AssertionError
        If the returned DataFrame is not an instance of pd.DataFrame.
    AssertionError
        If the returned DataFrame is empty.
    AssertionError
        If the number of files in the directory is not equal to 120.
    """
    tmp_dir = tmp_path / "maui_samples_leec"
    tmp_dir.mkdir()

    # Downloads into the maui cache (MAUI_CACHE_DIR or the user cache) once;
    # later runs reuse it after checking the hash.
    df = samples.get_audio_sample("leec", tmp_dir)

    # Assertions
    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    assert len(os.listdir(tmp_dir)) == 120
    assert not PACKAGE_DATA.exists()


# Test for get_xc_data
@patch("requests.get")
@patch("urllib.request.urlretrieve")
@patch("os.path.exists", return_value=False)
@patch("os.makedirs")
def test_get_xc_data_success(
    mock_makedirs, mock_exists, mock_urlretrieve, mock_requests_get
):
    """
    Test the `get_xc_data` function for a successful API request and file download.

    This test checks the case where the API request is successful, and the files
    are downloaded and saved to the specified directory. The test mocks the API
    response and the file download function to simulate a successful response
    from the Xeno-canto API.

    Parameters
    ----------
    mock_makedirs : MagicMock
        Mock for the `os.makedirs` function to simulate directory creation.
    mock_exists : MagicMock
        Mock for the `os.path.exists` function to simulate the file existence check.
    mock_urlretrieve : MagicMock
        Mock for the `urllib.request.urlretrieve` function to simulate file download.
    mock_requests_get : MagicMock
        Mock for the `requests.get` function to simulate the API request.

    Raises
    ------
    AssertionError
        If the DataFrame does not contain the expected columns or values.

    Notes
    -----
    - The test mocks the response from the Xeno-canto API and simulates the download
    of audio files.
    - After calling `get_xc_data`, it checks that the DataFrame contains the expected
    columns and values.
    """
    # Mock the API response for _get_xc_dataset
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "recordings": [
            {
                "id": "1",
                "file-name": "sample.mp3",
                "file": "http://example.com/sample.mp3",
            }
        ]
    }
    mock_requests_get.return_value = mock_response

    # Mock the file download in _download_xc_files
    mock_urlretrieve.return_value = ("/path/to/sample.mp3", None)

    q = {"gen": "Pica", "cnt": "brazil"}
    extract_path = Path("./test_files")

    # Call the actual method without mocking the private methods
    df = samples.get_xc_data(q, extract_path)

    assert isinstance(df, pd.DataFrame)
    assert "local_file_path" in df.columns
    assert "file_downloaded" in df.columns
    assert df["file_downloaded"].iloc[0] == 1
    assert df["local_file_path"].iloc[0] == os.path.join(extract_path, "sample.mp3")


@patch("requests.get")
@patch("os.path.exists", return_value=True)
@patch("os.makedirs")
def test_get_xc_data_file_exists(mock_makedirs, mock_exists, mock_requests_get):
    """
    Test the `get_xc_data` function when the files already exist in the target directory.

    This test simulates the case where the file to be downloaded already exists in the
    target directory.
    The test mocks the API response and checks that the file download is skipped if
    the file is already present.

    Parameters
    ----------
    mock_makedirs : MagicMock
        Mock for the `os.makedirs` function to simulate directory creation.
    mock_exists : MagicMock
        Mock for the `os.path.exists` function to simulate the file existence check.
    mock_requests_get : MagicMock
        Mock for the `requests.get` function to simulate the API request.

    Raises
    ------
    AssertionError
        If the DataFrame does not contain the expected columns or values.

    Notes
    -----
    - The test mocks the Xeno-canto API response to provide sample recording data.
    - The test checks that the file is not downloaded again if it already exists in
    the specified directory.
    """
    # Mock the API response for _get_xc_dataset
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "recordings": [
            {
                "id": "1",
                "file-name": "sample.mp3",
                "file": "http://example.com/sample.mp3",
            }
        ]
    }
    mock_requests_get.return_value = mock_response

    q = {"gen": "Pica", "cnt": "brazil"}
    extract_path = Path("./test_files")

    # Call the actual method without mocking the private methods
    df = samples.get_xc_data(q, extract_path)
    print(df)

    assert isinstance(df, pd.DataFrame)
    assert "local_file_path" in df.columns
    assert "file_downloaded" in df.columns
    assert df["file_downloaded"].iloc[0] == 1
    assert df["local_file_path"].iloc[0] == os.path.join(extract_path, "sample.mp3")


@patch("requests.get")
def test_get_xc_data_no_recordings(mock_requests_get):
    """
    Test the `get_xc_data` function when no recordings are found by the API.

    This test simulates the scenario where the API returns a valid response but
    contains no recordings.
    It ensures that the function returns an empty DataFrame when there are no
    recordings.

    Parameters
    ----------
    mock_requests_get : MagicMock
        Mock for the `requests.get` function to simulate the API request.

    Raises
    ------
    AssertionError
        If the returned DataFrame is not empty as expected.

    Notes
    -----
    - The test simulates an API response with an empty list of recordings.
    - It verifies that the `get_xc_data` function returns an empty DataFrame when
    no recordings are found.
    """
    # Mock the API response for _get_xc_dataset with no recordings
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"recordings": []}
    mock_requests_get.return_value = mock_response

    q = {"gen": "Pica", "cnt": "brazil"}
    extract_path = "./test_files"

    # Call the actual method
    df = samples.get_xc_data(q, extract_path)

    assert isinstance(df, pd.DataFrame)
    assert df.empty


def test_get_xc_data_invalid_query():
    """
    Test the `get_xc_data` function with invalid query parameters.

    This test ensures that the function raises a `ValueError` when the query
    dictionary contains invalid keys.
    It verifies the function's ability to validate query parameters against
    an allowed set.

    Raises
    ------
    ValueError
        If the query contains unexpected keys.

    Notes
    -----
    - The test provides an invalid query dictionary and checks if the
    function raises a `ValueError`.
    - It ensures that the `get_xc_data` function only accepts valid query
    parameters.
    """
    q = {"invalid_key": "Pica"}
    extract_path = "./test_files"

    with pytest.raises(ValueError, match="Unexpected keys found"):
        samples.get_xc_data(q, extract_path)
