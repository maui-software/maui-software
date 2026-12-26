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

import json
import logging
import os
import zipfile
from unittest.mock import patch, MagicMock
from pathlib import Path

import pandas as pd
import pytest
import requests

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


# --- Xeno-canto API v3 (F0.6) -------------------------------------------------

XC_DATA = Path(__file__).parent / "data"
FAKE_KEY = "test-key-0123456789"


def _xc_json(name):
    with open(XC_DATA / f"xc_v3_{name}.json", encoding="utf-8") as handle:
        return json.load(handle)


class FakeResponse:
    """A minimal stand-in for requests.Response."""

    def __init__(self, status_code=200, data=None, content=b"audio"):
        """Store the status code, the JSON body (None for none) and the content."""
        self.status_code = status_code
        self.data = data
        self.content = content

    def json(self):
        """Return the JSON body, or raise ValueError if there is none."""
        if self.data is None:
            raise ValueError("no JSON")
        return self.data

    def raise_for_status(self):
        """Raise requests.HTTPError for a 4xx or 5xx status."""
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=1):  # pylint: disable=unused-argument
        """Yield the body in one block."""
        yield self.content

    def __enter__(self):
        """Return the response, as requests does in a with block."""
        return self

    def __exit__(self, *exc_info):
        """Do not suppress exceptions."""
        return False


def _fake_xc(api_responses, file_response=None):
    """Return a requests.get stand-in: API pages from `api_responses`, then files."""
    api_responses = list(api_responses)

    def get(url, timeout=None, stream=False, **_):
        assert timeout is not None
        if url == XC_API_URL:
            response = api_responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response
        assert stream
        return file_response or FakeResponse()

    return get


XC_API_URL = "https://xeno-canto.org/api/3/recordings"


@pytest.fixture(name="xc_env")
def xc_env_fixture(monkeypatch):
    """No key in the environment, and no waiting between retries."""
    monkeypatch.delenv("XENO_CANTO_API_KEY", raising=False)
    monkeypatch.setattr("time.sleep", lambda seconds: None)


def test_xc_all_pages_downloaded(xc_env, tmp_path):  # pylint: disable=unused-argument
    """Every page of results is fetched from API v3 and every file downloaded."""
    pages = [
        FakeResponse(data=_xc_json("page_1")),
        FakeResponse(data=_xc_json("page_2")),
    ]
    get = MagicMock(side_effect=_fake_xc(pages))

    with patch("requests.get", get):
        df = samples.get_xc_data(
            {"gen": "Pitangus", "cnt": "brazil"}, tmp_path, key=FAKE_KEY
        )

    expected = _xc_json("page_1")["recordings"] + _xc_json("page_2")["recordings"]
    assert df["id"].tolist() == [rec["id"] for rec in expected]
    assert df["file_downloaded"].all()
    assert sorted(os.listdir(tmp_path)) == sorted(rec["file-name"] for rec in expected)

    api_calls = [c for c in get.call_args_list if c.args[0] == XC_API_URL]
    assert [c.kwargs["params"]["page"] for c in api_calls] == [1, 2]
    assert api_calls[0].kwargs["params"]["query"] == "gen:Pitangus cnt:brazil"
    assert api_calls[0].kwargs["params"]["key"] == FAKE_KEY
    assert not any("/api/2/" in c.args[0] for c in get.call_args_list)


def test_xc_values_with_spaces_are_quoted(
    xc_env, tmp_path
):  # pylint: disable=unused-argument
    """A value with spaces is quoted in the query, as Xeno-canto requires."""
    page = _xc_json("page_2")
    page["numPages"] = 1
    get = MagicMock(side_effect=_fake_xc([FakeResponse(data=page)]))

    with patch("requests.get", get):
        samples.get_xc_data({"cnt": "united kingdom", "q": "A"}, tmp_path, key=FAKE_KEY)

    assert get.call_args_list[0].kwargs["params"]["query"] == 'cnt:"united kingdom" q:A'


def test_xc_missing_key(xc_env, tmp_path):  # pylint: disable=unused-argument
    """Without a key, a ValueError explains where to get one; nothing is requested."""
    with patch("requests.get") as get:
        with pytest.raises(samples.XenoCantoKeyError, match="XENO_CANTO_API_KEY"):
            samples.get_xc_data({"cnt": "brazil"}, tmp_path)

    assert issubclass(samples.XenoCantoKeyError, ValueError)
    get.assert_not_called()


def test_xc_key_from_environment(
    xc_env, tmp_path, monkeypatch
):  # pylint: disable=unused-argument
    """The key is read from XENO_CANTO_API_KEY when it is not passed."""
    monkeypatch.setenv("XENO_CANTO_API_KEY", FAKE_KEY)
    page = _xc_json("page_2")
    page["numPages"] = 1
    get = MagicMock(side_effect=_fake_xc([FakeResponse(data=page)]))

    with patch("requests.get", get):
        samples.get_xc_data({"cnt": "brazil"}, tmp_path)

    assert get.call_args_list[0].kwargs["params"]["key"] == FAKE_KEY


def test_xc_api_error(xc_env, tmp_path):  # pylint: disable=unused-argument
    """An API error is raised with Xeno-canto's message, without retrying."""
    get = MagicMock(side_effect=_fake_xc([FakeResponse(400, _xc_json("error"))]))

    with patch("requests.get", get):
        with pytest.raises(samples.XenoCantoError) as error:
            samples.get_xc_data({"cnt": "brazil"}, tmp_path, key=FAKE_KEY)

    assert _xc_json("error")["message"] in str(error.value)
    assert FAKE_KEY not in str(error.value)
    assert get.call_count == 1


def test_xc_key_never_leaks(
    xc_env, tmp_path, caplog
):  # pylint: disable=unused-argument
    """The key is not in the error, its traceback context, or the logs."""
    url = f"{XC_API_URL}?query=cnt%3Abrazil&page=1&key={FAKE_KEY}"

    def failing_get(*args, **kwargs):
        # urllib3 logs the full request URL at DEBUG level.
        logging.getLogger("urllib3.connectionpool").debug('"GET %s HTTP/1.1" 503', url)
        raise requests.ConnectionError(f"Max retries exceeded with url: {url}")

    caplog.set_level(logging.DEBUG)
    with patch("requests.get", side_effect=failing_get) as get:
        with pytest.raises(samples.XenoCantoError) as error:
            samples.get_xc_data({"cnt": "brazil"}, tmp_path, key=FAKE_KEY)

    assert get.call_count == 3
    assert FAKE_KEY not in str(error.value)
    assert error.value.__suppress_context__
    assert "key=***" in caplog.text
    assert FAKE_KEY not in caplog.text


def test_xc_transient_failure_is_retried(
    xc_env, tmp_path
):  # pylint: disable=unused-argument
    """A 503 without an API error and a timeout are retried."""
    page = _xc_json("page_2")
    page["numPages"] = 1
    responses = [FakeResponse(503), requests.Timeout("slow"), FakeResponse(data=page)]
    get = MagicMock(side_effect=_fake_xc(responses))

    with patch("requests.get", get):
        df = samples.get_xc_data({"cnt": "brazil"}, tmp_path, key=FAKE_KEY)

    assert len(df) == len(page["recordings"])


def test_xc_no_recordings(xc_env, tmp_path):  # pylint: disable=unused-argument
    """No match gives an empty DataFrame and a warning."""
    empty = {
        "numRecordings": "0",
        "numSpecies": "0",
        "page": 1,
        "numPages": 1,
        "recordings": [],
    }
    get = MagicMock(side_effect=_fake_xc([FakeResponse(data=empty)]))

    with patch("requests.get", get):
        with pytest.warns(UserWarning, match="No Xeno-canto recordings"):
            df = samples.get_xc_data({"gen": "Nonexistent"}, tmp_path, key=FAKE_KEY)

    assert df.empty


def test_xc_existing_file_and_failed_download(
    xc_env, tmp_path
):  # pylint: disable=unused-argument
    """An existing file is not downloaded again; a failed download gets None."""
    page = _xc_json("page_1")
    page["numPages"] = 1
    first, second = page["recordings"]
    (tmp_path / first["file-name"]).write_bytes(b"already here")
    get = MagicMock(
        side_effect=_fake_xc([FakeResponse(data=page)], file_response=FakeResponse(404))
    )

    with patch("requests.get", get):
        df = samples.get_xc_data({"cnt": "brazil"}, tmp_path, key=FAKE_KEY)

    assert df["file_downloaded"].tolist() == [True, False]
    assert df["local_file_path"].iloc[0] == os.path.join(tmp_path, first["file-name"])
    assert df["local_file_path"].iloc[1] is None
    assert (tmp_path / first["file-name"]).read_bytes() == b"already here"
    assert not (tmp_path / second["file-name"]).exists()
