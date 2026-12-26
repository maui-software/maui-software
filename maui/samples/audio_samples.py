"""
    This module offers a streamlined approach to retrieving information on
    audio samples within the Maui project framework. It serves to abstract the
    complexities of accessing and parsing audio file metadata, providing a simple
    method for users to obtain a structured and comprehensive overview of available
    audio samples. The methods returns a pandas DataFrame detailing
    the samples, including aspects such as file paths, durations, and other
    pertinent metadata.

    The functionality leverages the `maui.io` module for the extraction of audio
    information, ensuring consistency and reliability in the data presented.

    Functionality:
    - Simplifies the retrieval of audio sample metadata within the Maui
      framework.

    Usage:
    - Intended for use in data analysis workflows requiring access to structured
      information about specific sets of audio samples.

    Dependencies:
    - os: For handling file and directory paths.
    - pooch and platformdirs: For downloading the sample data once into a cache.
    - maui.io: For underlying audio information extraction processes.

    Examples and additional details are provided in the function docstring,
    guiding users in applying the module to their specific needs.
"""

import logging
import os
import re
import time
import warnings
import zipfile
from contextlib import contextmanager
from pathlib import Path
import requests

import pandas as pd
import platformdirs
import pooch
from tqdm import tqdm

import maui.io


logger = logging.getLogger(__name__)

# Sample datasets hosted as assets of the samples-v1 GitHub release.
_SAMPLES_URL = (
    "https://github.com/maui-software/maui-software/releases/download/samples-v1"
)
_DATASETS = {
    "leec": {
        "file_name": "leec.zip",
        "sha256": "157be01d9c5d23c114d15d0cfbe18a7cc4dd623fe89b8f62d40a4fc7d4e46f66",
        "format_name": "LEEC_FILE_FORMAT",
    },
}


def _cache_dir() -> str:
    """Return the maui cache directory: MAUI_CACHE_DIR, or the user cache directory."""
    return os.environ.get("MAUI_CACHE_DIR") or platformdirs.user_cache_dir("maui")


def get_audio_sample(dataset: str, extract_path: str = None) -> pd.DataFrame:
    """
    Get an audio sample dataset available in maui.

    The first call downloads the dataset into the maui cache and checks its
    SHA-256 hash. Later calls reuse the cached file.

    Parameters
    ----------
    dataset : str
        Dataset to be loaded. The available datasets are: leec
    extract_path : str or pathlib.Path, optional
        Directory to extract the sample files into. By default, a directory named
        after the dataset inside the maui cache.

    Returns
    -------
    df : pandas.DataFrame
        A DataFrame containing information about the audio samples.

    Raises
    ------
    ValueError
        If the dataset is not available, or if the downloaded file does not have
        the expected hash.
    zipfile.BadZipFile
        If the downloaded file is not a valid zip file.

    Notes
    -----
    - The cache directory is the ``MAUI_CACHE_DIR`` environment variable when it
      is set, otherwise the user cache directory of the operating system (for
      example ``~/.cache/maui`` on Linux).
    - The "leec" dataset has 120 one-minute recordings (375 MB zipped, 635 MB
      extracted) from the Spatial Ecology and Conservation Laboratory (LEEC) at
      São Paulo State University (UNESP), collected in the Long-Term Ecological
      Research project in the Ecological Corridor of Cantareira-Mantiqueira
      (LTER-CCM). They are redistributed with LEEC's permission. If you use them,
      cite Hilasaca, L. H., Gaspar, L. P., Ribeiro, M. C. & Minghim, R. (2021).
      Soundscape_CCM1_exp01 - A acoustic dataset and root labels to
      visualization and categorization of ecological acoustic events,
      https://github.com/LEEClab/soundscape_CCM1_exp01, and the associated paper,
      https://doi.org/10.1016/j.ecolind.2020.107316.

    Examples
    --------
    To retrieve Leec audio samples and store the information in a DataFrame,
    you can call this function as follows:

    >>> from maui import samples
    >>> df = samples.get_audio_sample(dataset="leec")
    """
    if dataset not in _DATASETS:
        raise ValueError(
            f"Dataset not available: {dataset!r}. "
            f"The available datasets are: {', '.join(_DATASETS)}"
        )
    info = _DATASETS[dataset]

    cache_dir = _cache_dir()
    if extract_path is None:
        extract_path = os.path.join(cache_dir, dataset)

    zip_file_path = pooch.retrieve(
        url=f"{_SAMPLES_URL}/{info['file_name']}",
        known_hash=f"sha256:{info['sha256']}",
        fname=info["file_name"],
        path=cache_dir,
        progressbar=True,
    )

    logger.info("Extracting %s into %s", zip_file_path, extract_path)
    with zipfile.ZipFile(zip_file_path, "r") as zip_ref:
        zip_ref.extractall(extract_path)

    df = maui.io.get_audio_info(
        str(extract_path),
        format_name=info["format_name"],
        store_duration=1,
        perc_sample=1,
    )

    return df


XC_API_URL = "https://xeno-canto.org/api/3/recordings"
XC_KEY_ENV = "XENO_CANTO_API_KEY"
_TIMEOUT = 30  # seconds, for each HTTP request
_ATTEMPTS = 3  # for connection errors, timeouts, HTTP 429 and 5xx


class XenoCantoKeyError(ValueError):
    """Raised when no Xeno-canto API key was given."""


class XenoCantoError(RuntimeError):
    """Raised when the Xeno-canto API cannot be reached or returns an error."""


def _xc_key(key):
    """Return the API key from `key` or XENO_CANTO_API_KEY, or raise XenoCantoKeyError."""
    key = key or os.environ.get(XC_KEY_ENV)
    if not key:
        raise XenoCantoKeyError(
            "The Xeno-canto API (v3) needs a personal API key. Registered "
            "xeno-canto.org users find theirs on their account page, "
            "https://xeno-canto.org/account. Pass it as "
            f"get_xc_data(..., key=...) or set the {XC_KEY_ENV} environment "
            "variable. The key is personal: do not share it or commit it. maui "
            "does not write it to logs, messages or files."
        )
    return key


def _redact(text, key):
    """Remove the API key from a text that may contain a request URL."""
    text = str(text).replace(key, "***")
    return re.sub(r"(key=)[^&\s]+", r"\1***", text)


class _RedactKeyFilter(logging.Filter):  # pylint: disable=too-few-public-methods
    """Logging filter that removes the API key from log records."""

    def __init__(self, key):
        super().__init__()
        self.key = key

    def filter(self, record):
        message = record.getMessage()
        if self.key in message or "key=" in message:
            record.msg, record.args = _redact(message, self.key), None
        return True


@contextmanager
def _key_redacted_in_logs(key):
    """Redact the key in urllib3 logs, which include request URLs at DEBUG level."""
    log_filter = _RedactKeyFilter(key)
    loggers = [logging.getLogger("urllib3.connectionpool"), logger]
    for log in loggers:
        log.addFilter(log_filter)
    try:
        yield
    finally:
        for log in loggers:
            log.removeFilter(log_filter)


def _xc_query(q):
    """Build a Xeno-canto search query ("tag:value tag:value") from a dict."""
    terms = []
    for tag, value in q.items():
        value = str(value)
        # Values with spaces must be quoted, for example cnt:"united kingdom".
        if " " in value and not (value.startswith('"') and value.endswith('"')):
            value = f'"{value}"'
        terms.append(f"{tag}:{value}")
    return " ".join(terms)


def _is_transient(response):
    """Tell whether an HTTP response is worth retrying (429 or 5xx without an API error)."""
    if response.status_code != 429 and response.status_code < 500:
        return False
    try:
        data = response.json()
    except ValueError:
        return True
    # Xeno-canto answers some invalid queries with a 5xx and a JSON error.
    return not (isinstance(data, dict) and "error" in data)


def _xc_get_page(query, page, key):
    """Return one page of Xeno-canto search results, retrying transient failures."""
    params = {"query": query, "page": page, "key": key}
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            response = requests.get(XC_API_URL, params=params, timeout=_TIMEOUT)
        except requests.RequestException as error:
            # The exception text includes the request URL, and so the key.
            if attempt == _ATTEMPTS:
                raise XenoCantoError(
                    f"Could not reach the Xeno-canto API: {_redact(error, key)}"
                ) from None
        else:
            if not _is_transient(response) or attempt == _ATTEMPTS:
                break
        time.sleep(2 ** (attempt - 1))

    try:
        data = response.json()
    except ValueError:
        data = {}
    if isinstance(data, dict) and "error" in data:
        error = data["error"]
        if isinstance(error, dict):
            code, message = error.get("code"), error.get("message")
        else:
            code, message = error, data.get("message")
        raise XenoCantoError(
            _redact(
                f"Xeno-canto API error {code} (HTTP {response.status_code}): "
                f"{message} (query: {query})",
                key,
            )
        )
    if response.status_code != 200 or not isinstance(data, dict):
        raise XenoCantoError(
            f"Xeno-canto API request failed with HTTP {response.status_code} "
            f"(query: {query})"
        )
    return data


def _get_xc_dataset(q: dict, key: str) -> pd.DataFrame:
    """
    Retrieves a dataset from the Xeno-canto API based on the provided query parameters.

    Parameters
    ----------
    q : dict
        A dictionary containing the query parameters to filter recordings from the Xeno-canto API.
        Example of keys: 'gen', 'sp', 'cnt', etc.
    key : str
        The Xeno-canto API key.

    Returns
    -------
    pd.DataFrame
        A DataFrame containing the recordings data retrieved from the Xeno-canto API,
        from every page of results. Empty if no recording matches the query.

    Raises
    ------
    XenoCantoError
        If the API cannot be reached or returns an error.
    """
    query = _xc_query(q)
    recordings = []
    page, num_pages = 1, 1
    with _key_redacted_in_logs(key):
        while page <= num_pages:
            data = _xc_get_page(query, page, key)
            recordings.extend(data.get("recordings") or [])
            num_pages = int(data.get("numPages") or 1)
            logger.info("Xeno-canto: page %d of %d", page, num_pages)
            page += 1

    if not recordings:
        warnings.warn(
            f"No Xeno-canto recordings match the query: {query}", stacklevel=3
        )
    return pd.DataFrame(recordings)


def _download_xc_files(df: pd.DataFrame, extract_path: str) -> pd.DataFrame:
    """
    Downloads audio files from Xeno-canto based on a DataFrame of recordings and saves them locally.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the recordings information, including the file URLs and file names.
    extract_path : str
        The directory where the audio files will be saved. If the directory does not exist, it
        is created.

    Returns
    -------
    pd.DataFrame
        The input DataFrame with two additional columns:
        - 'local_file_path': The local path where the file was saved (or None if download failed).
        - 'file_downloaded': A boolean indicating whether the file was successfully downloaded.

    Notes
    -----
    - Files that already exist in the destination folder are skipped.
    - A file that cannot be downloaded is logged as a warning and gets None as its path.
      A partial download is removed.
    """

    extract_path = Path(extract_path)
    os.makedirs(extract_path, exist_ok=True)

    path_list = []
    downloaded_list = []

    # Adding tqdm progress bar to the loop
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Downloading files"):
        file_name_xc = row["file-name"]
        full_path = os.path.join(extract_path, file_name_xc)
        if os.path.exists(full_path):
            logger.info("File %s already exists.", file_name_xc)
            path_list.append(full_path)
            downloaded_list.append(True)
            continue
        try:
            with requests.get(row["file"], stream=True, timeout=_TIMEOUT) as response:
                response.raise_for_status()
                with open(full_path, "wb") as handle:
                    for block in response.iter_content(chunk_size=1 << 20):
                        handle.write(block)
            path_list.append(full_path)
            downloaded_list.append(True)
        except (requests.RequestException, OSError) as error:
            logger.warning("File %s could not be downloaded: %s", file_name_xc, error)
            if os.path.exists(full_path):
                os.remove(full_path)
            path_list.append(None)
            downloaded_list.append(False)

    # object dtype keeps None for a failed download; pandas 3 would infer a string
    # column and turn it into NaN.
    df["local_file_path"] = pd.Series(path_list, index=df.index, dtype=object)
    df["file_downloaded"] = downloaded_list

    return df


def get_xc_data(q: dict, extract_path: str, key: str = None) -> pd.DataFrame:
    """
    Retrieves and downloads Xeno-canto data based on a set of query parameters.

    The Xeno-canto API (version 3) needs a personal API key, which registered
    xeno-canto.org users find on their account page, https://xeno-canto.org/account.

    Parameters
    ----------
    q : dict
        Search tags and their values, such as ``{"gen": "Pitangus", "cnt": "brazil"}``.
        They become the query ``gen:Pitangus cnt:brazil``; values with spaces are
        quoted. Xeno-canto validates the tags: see its API documentation
        (https://xeno-canto.org/explore/api) for the available ones.
    extract_path : str
        The directory where the audio files will be saved.
    key : str, optional
        Your Xeno-canto API key. If not given, the ``XENO_CANTO_API_KEY``
        environment variable is used. The key is personal: do not share it or
        commit it. maui does not write it to logs, warnings, error messages or
        files.

    Returns
    -------
    pd.DataFrame
        A DataFrame containing the recordings data from Xeno-canto, from every page
        of results, with additional columns for the local file paths and file
        download status. Empty if no recording matches the query.

    Raises
    ------
    XenoCantoKeyError
        If no API key is given and ``XENO_CANTO_API_KEY`` is not set. It is a
        ``ValueError``.
    XenoCantoError
        If the API cannot be reached or returns an error, for example for an
        invalid key or an unknown tag. It is a ``RuntimeError``.

    Warns
    -----
    UserWarning
        If no recording matches the query.

    Notes
    -----
    - Requests time out after 30 s. Connection errors, timeouts and HTTP 429 or 5xx
      responses are retried twice.
    - Files already in `extract_path` are not downloaded again.

    Example
    --------
    >>> from maui import samples
    >>> params = {
    >>>     'cnt':'brazil'
    >>> }
    >>> df = samples.get_xc_data(q = params, extract_path="./xc_data", key="YOUR-KEY")
    """
    key = _xc_key(key)

    df_xc = _get_xc_dataset(q, key)
    df_xc = _download_xc_files(df_xc, extract_path)

    return df_xc
