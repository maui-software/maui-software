"""
Module for testing the `acoustic_indices` module from the `maui` 
library.

This module contains tests for the `calculate_acoustic_indices` function, 
which computes various acoustic indices from audio samples. The tests verify 
the correctness of the function's output when executed in both serial and 
parallel modes.

Functions
---------
test_calculate_acoustic_indices(tmp_path)
    Test `calculate_acoustic_indices` with serial execution.

test_calculate_acoustic_indices_parallel(tmp_path)
    Test `calculate_acoustic_indices` with parallel execution.
"""

import multiprocessing as mp
import os
import signal
import threading
import time
from concurrent.futures import as_completed
from unittest import mock
import pytest
import pandas as pd
import numpy as np

from maui import acoustic_indices


def pre_calc_method(s, fs):
    """
    Prepare the sound data for acoustic index calculation.

    Parameters
    ----------
    s : np.ndarray
        The sound data array.
    fs : int
        The sampling frequency of the sound data.

    Returns
    -------
    dict
        A dictionary containing the sound array as value for key 's'.
    """
    return {"s": s, "fs": fs}  # Pass the sound array as the pre-calculation variable


def acoustic_method(pre_calc):
    """
    Compute an example acoustic index from the pre-calculated data.

    Parameters
    ----------
    pre_calc : dict
        A dictionary containing the pre-calculated data. Expected to have
        the key 's' with the sound array.

    Returns
    -------
    dict
        A dictionary containing the computed acoustic index under key 'index1'.
    """
    return {"index1": np.mean(pre_calc["s"])}  # Example index: mean of the sound array


@pytest.fixture(name="sample_dataframe_fixt")
def sample_dataframe():
    """
    Fixture to create a sample DataFrame for testing.

    Returns
    -------
    pd.DataFrame
        A DataFrame with columns 'file_path' and 'metadata' containing sample audio file paths
        and metadata strings.
    """
    data = {
        "file_path": ["audio1.wav"],
        "metadata": ["[1, 2, 3]"],  # Strings to be converted to lists
    }
    return pd.DataFrame(data)


@mock.patch("os.makedirs")
@mock.patch("pandas.DataFrame.to_csv")
@mock.patch("pandas.read_csv")  # Mock read_csv
@mock.patch("maad.sound.load")
@mock.patch("os.remove")  # Mock os.remove to avoid FileNotFoundError
def test_calculate_acoustic_indices(
    mock_remove,
    mock_load,
    mock_read_csv,
    mock_to_csv,
    mock_makedirs,
    sample_dataframe_fixt,
    tmp_path,
):
    """
    Test the `calculate_acoustic_indices` function to ensure it correctly calculates
    acoustic indices for all files in the DataFrame when executed in serial mode.

    Parameters
    ----------
    mock_remove : MagicMock
        Mock object for `os.remove` to avoid file deletion errors.
    mock_load : MagicMock
        Mock object for `maad.sound.load` to simulate audio data loading.
    mock_read_csv : MagicMock
        Mock object for `pandas.read_csv` to simulate reading CSV files.
    mock_to_csv : MagicMock
        Mock object for `pandas.DataFrame.to_csv` to avoid actual file writing.
    mock_makedirs : MagicMock
        Mock object for `os.makedirs` to simulate directory creation.
    sample_dataframe_fixt : pd.DataFrame
        A sample DataFrame with file paths and metadata for testing.

    Returns
    -------
    None
    """
    # Mock sound.load to return dummy audio data
    mock_load.return_value = (np.array([1, 2, 3]), 44100)
    data = {
        "file_path": ["audio1.wav"],
        "metadata": ["[1, 2, 3]"],
        "index1": [np.mean([1, 2, 3])],  # Strings to be converted to lists
    }

    # Mock read_csv to return a dummy DataFrame when it is called
    mock_read_csv.return_value = pd.DataFrame(data)

    # Call the calculate_acoustic_indices function
    result_df = acoustic_indices.calculate_acoustic_indices(
        sample_dataframe_fixt,
        file_path_col="file_path",
        acoustic_indices_methods=[acoustic_method],
        pre_calculation_method=pre_calc_method,
        parallel=False,
        chunk_size=1,
        temp_dir=str(tmp_path),
    )

    print("result_df: ", result_df)
    print("sample_dataframe: ", sample_dataframe_fixt)

    # Ensure the directory is created
    mock_makedirs.assert_called_with(str(tmp_path), exist_ok=True)

    # Verify if 'index1' is in the resulting DataFrame
    assert "index1" in result_df.columns
    assert len(result_df) == len(sample_dataframe_fixt)

    # Ensure the result contains valid calculated indices
    assert result_df["index1"].iloc[0] == np.mean([1, 2, 3])

    # Verify that the 'file_path' column is preserved and has correct values
    assert all(result_df["file_path"] == sample_dataframe_fixt["file_path"])

    # The temporary file is in this run's own directory inside temp_dir
    removed = mock_remove.call_args[0][0]
    assert os.path.basename(removed) == "temp_0.csv"
    assert os.path.dirname(os.path.dirname(removed)) == str(tmp_path)


@mock.patch("os.makedirs")
@mock.patch("pandas.DataFrame.to_csv")
@mock.patch("pandas.read_csv")  # Mock read_csv
@mock.patch("maad.sound.load")
@mock.patch("os.remove")  # Mock os.remove to avoid FileNotFoundError
def test_calculate_acoustic_indices_parallel(
    mock_remove,
    mock_load,
    mock_read_csv,
    mock_to_csv,
    mock_makedirs,
    sample_dataframe_fixt,
    tmp_path,
):
    """
    Test the `calculate_acoustic_indices` function in parallel mode to ensure that it
    works correctly.

    Parameters
    ----------
    mock_remove : MagicMock
        Mock object for `os.remove` to avoid file deletion errors.
    mock_load : MagicMock
        Mock object for `maad.sound.load` to simulate audio data loading.
    mock_read_csv : MagicMock
        Mock object for `pandas.read_csv` to simulate reading CSV files.
    mock_to_csv : MagicMock
        Mock object for `pandas.DataFrame.to_csv` to avoid actual file writing.
    mock_makedirs : MagicMock
        Mock object for `os.makedirs` to simulate directory creation.
    sample_dataframe_fixt : pd.DataFrame
        A sample DataFrame with file paths and metadata for testing.

    Returns
    -------
    None
    """
    mock_load.return_value = (np.array([1, 2, 3]), 44100)
    data = {
        "file_path": ["audio1.wav"],
        "metadata": ["[1, 2, 3]"],
        "index1": [np.mean([1, 2, 3])],  # Strings to be converted to lists
    }

    # Mock read_csv to return a dummy DataFrame when it is called
    mock_read_csv.return_value = pd.DataFrame(data)

    result_df = acoustic_indices.calculate_acoustic_indices(
        sample_dataframe_fixt,
        file_path_col="file_path",
        acoustic_indices_methods=[acoustic_method],
        pre_calculation_method=pre_calc_method,
        parallel=True,  # Test in parallel mode
        chunk_size=1,
        temp_dir=str(tmp_path),
    )

    # Ensure the directory is created
    mock_makedirs.assert_called_with(str(tmp_path), exist_ok=True)

    # Verify if 'index1' is in the resulting DataFrame
    assert "index1" in result_df.columns
    assert len(result_df) == len(sample_dataframe_fixt)

    # Ensure the result contains valid calculated indices
    assert result_df["index1"].iloc[0] == np.mean([1, 2, 3])


# --- Per-file failures and index dtypes (F0.3), on real synthetic WAVs --------


def mean_and_peak(s, fs):
    """Pre-calculation for the tests below: the signal and its sampling rate."""
    return {"s": s, "fs": fs}


def float_index(pre_calc):
    """A float index: the RMS of the signal."""
    return {"rms": float(np.sqrt(np.mean(pre_calc["s"] ** 2)))}


def typed_indices(pre_calc):
    """An integer, a bool and a string index (LOG-A02, LOG-A03)."""
    return {
        "n_samples": int(len(pre_calc["s"])),
        "is_loud": bool(np.max(np.abs(pre_calc["s"])) > 0.9),
        "label": "sine wave",
    }


def _df(files, *names, column="file_path"):
    return pd.DataFrame({column: [str(files[name]) for name in names]})


@pytest.mark.parametrize("parallel", [False, True], ids=["serial", "parallel"])
def test_LOG_A01_bad_files_do_not_abort(synthetic_wavs, tmp_path, parallel):
    """A broken, empty or missing file gets NaN indices; the rest is computed."""
    df = _df(
        synthetic_wavs, "good_1s", "cut_in_header", "header_only", "missing", "good_2s"
    )

    with pytest.warns(UserWarning, match="3 of 5 files could not be processed"):
        result = acoustic_indices.calculate_acoustic_indices(
            df,
            "file_path",
            [float_index],
            mean_and_peak,
            parallel=parallel,
            chunk_size=2,
            temp_dir=str(tmp_path / "tmp"),
        )

    assert len(result) == 5
    assert list(result["file_path"]) == list(df["file_path"])
    assert result["rms"].notna().tolist() == [True, False, False, False, True]
    assert result["rms"].iloc[0] == pytest.approx(0.3 / np.sqrt(2), rel=1e-2)


def test_LOG_A01_warning_names_files_and_errors(synthetic_wavs, tmp_path):
    """The warning lists the failed files with their errors."""
    df = _df(synthetic_wavs, "good_1s", "missing", "header_only")

    with pytest.warns(UserWarning) as record:
        acoustic_indices.calculate_acoustic_indices(
            df,
            "file_path",
            [float_index],
            mean_and_peak,
            parallel=False,
            temp_dir=str(tmp_path / "tmp"),
        )

    messages = [str(w.message) for w in record if w.category is UserWarning]
    assert len(messages) == 1
    message = messages[0]
    assert "missing.wav (FileNotFoundError" in message
    assert "header_only.wav (ValueError: the file has no audio samples)" in message


def test_LOG_A04_custom_file_path_column(synthetic_wavs, tmp_path):
    """A file path column with another name works, also when a file fails."""
    df = _df(synthetic_wavs, "good_1s", "missing", column="segment_file_path")

    with pytest.warns(UserWarning, match="missing.wav"):
        result = acoustic_indices.calculate_acoustic_indices(
            df,
            "segment_file_path",
            [float_index],
            mean_and_peak,
            parallel=False,
            temp_dir=str(tmp_path / "tmp"),
        )

    assert result["rms"].notna().tolist() == [True, False]


def test_LOG_A02_integer_index(synthetic_wavs, tmp_path):
    """Integer indices work, with and without a failed file in the chunk."""
    all_good = acoustic_indices.calculate_acoustic_indices(
        _df(synthetic_wavs, "good_1s", "good_2s"),
        "file_path",
        [typed_indices],
        mean_and_peak,
        parallel=False,
        temp_dir=str(tmp_path / "tmp"),
    )
    assert pd.api.types.is_integer_dtype(all_good["n_samples"])
    assert all_good["n_samples"].tolist() == [8000, 16000]

    with pytest.warns(UserWarning):
        with_failure = acoustic_indices.calculate_acoustic_indices(
            _df(synthetic_wavs, "good_1s", "missing"),
            "file_path",
            [typed_indices],
            mean_and_peak,
            parallel=False,
            temp_dir=str(tmp_path / "tmp"),
        )
    assert with_failure["n_samples"].iloc[0] == 8000
    assert pd.isna(with_failure["n_samples"].iloc[1])


def test_LOG_A03_bool_and_str_index(synthetic_wavs, tmp_path):
    """Strings are not truncated and a missing bool is NaN, not True."""
    with pytest.warns(UserWarning):
        result = acoustic_indices.calculate_acoustic_indices(
            _df(synthetic_wavs, "good_1s", "missing"),
            "file_path",
            [typed_indices],
            mean_and_peak,
            parallel=False,
            temp_dir=str(tmp_path / "tmp"),
        )

    assert result["label"].iloc[0] == "sine wave"
    assert not isinstance(result["is_loud"].iloc[0], str)
    assert not result["is_loud"].iloc[0]
    assert pd.isna(result["is_loud"].iloc[1])
    assert pd.isna(result["label"].iloc[1])


def test_LOG_A01_failure_only_chunk_clears_old_values(synthetic_wavs, tmp_path):
    """A failed file gets NaN even if its chunk has no good file and the column existed."""
    df = _df(synthetic_wavs, "good_1s", "missing")
    df["rms"] = [9.0, 9.0]

    with pytest.warns(UserWarning, match="1 of 2"):
        result = acoustic_indices.calculate_acoustic_indices(
            df,
            "file_path",
            [float_index],
            mean_and_peak,
            parallel=False,
            chunk_size=1,
            temp_dir=str(tmp_path / "tmp"),
        )

    assert result["rms"].iloc[0] == pytest.approx(0.3 / np.sqrt(2), rel=1e-2)
    assert pd.isna(result["rms"].iloc[1])


def test_LOG_A01_all_files_fail(synthetic_wavs, tmp_path):
    """When every file fails, the rows are kept and no index column is added."""
    df = _df(synthetic_wavs, "missing", "cut_in_header")

    with pytest.warns(UserWarning, match="2 of 2 .* no acoustic index was calculated"):
        result = acoustic_indices.calculate_acoustic_indices(
            df,
            "file_path",
            [float_index],
            mean_and_peak,
            parallel=False,
            temp_dir=str(tmp_path / "tmp"),
        )

    assert list(result.columns) == ["file_path"]
    assert len(result) == 2


# --- Parallel execution without hangs or leftover processes (F0.4) ------------

ONE_SECOND = 8000  # samples in the 1 s synthetic WAVs


def killing_index(pre_calc):
    """Kill the worker process on files longer than 1 s (a simulated OOM kill)."""
    n_samples = len(pre_calc["s"])
    if n_samples > ONE_SECOND:
        if mp.current_process().name == "MainProcess":
            raise RuntimeError("killing_index must only run in a worker process")
        os.kill(os.getpid(), signal.SIGKILL)
    return {"n_samples": n_samples}


def slow_index(pre_calc):
    """Take 60 s on files longer than 1 s."""
    n_samples = len(pre_calc["s"])
    if n_samples > ONE_SECOND:
        time.sleep(60)
    return {"n_samples": n_samples}


BARRIER = threading.Barrier(2, timeout=30)


def barrier_index(pre_calc):
    """Wait until two runs are both inside their calculation."""
    BARRIER.wait()
    return {"n_samples": len(pre_calc["s"])}


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="needs POSIX signals")
def test_PAR01_killed_worker_does_not_hang(synthetic_wavs, tmp_path):
    """A worker killed by the OS loses only its own file, and the call returns."""
    df = _df(synthetic_wavs, "good_1s", "good_2s", "good_1s", "good_1s")

    start = time.monotonic()
    with pytest.warns(UserWarning, match="1 of 4 .*worker process died"):
        result = acoustic_indices.calculate_acoustic_indices(
            df,
            "file_path",
            [killing_index],
            mean_and_peak,
            parallel=True,
            chunk_size=2,
            temp_dir=str(tmp_path / "tmp"),
        )

    assert time.monotonic() - start < 60
    assert result["n_samples"].iloc[[0, 2, 3]].tolist() == [ONE_SECOND] * 3
    assert pd.isna(result["n_samples"].iloc[1])
    assert not mp.active_children()
    assert not os.listdir(tmp_path / "tmp")


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_PAR02_no_leftover_children(synthetic_wavs, tmp_path, error):
    """An error or Ctrl-C stops the running tasks at once and leaves no process."""

    def interrupted(futures):
        iterator = as_completed(futures)
        yield next(iterator)  # the 1 s file; the 2 s file is still sleeping
        raise error("simulated")

    df = _df(synthetic_wavs, "good_1s", "good_2s")

    start = time.monotonic()
    with mock.patch(
        "maui.acoustic_indices.acoustic_indices.as_completed", interrupted
    ), pytest.raises(error):
        acoustic_indices.calculate_acoustic_indices(
            df,
            "file_path",
            [slow_index],
            mean_and_peak,
            parallel=True,
            chunk_size=1,
            temp_dir=str(tmp_path / "tmp"),
        )

    assert time.monotonic() - start < 5
    assert not mp.active_children()
    assert not os.listdir(tmp_path / "tmp")


def test_LOG_A06_concurrent_runs_isolated(synthetic_wavs, tmp_path):
    """Two runs at the same time in the same temp_dir keep their own results."""
    temp_dir = str(tmp_path / "tmp")
    results = {}

    def run(name):
        results[name] = acoustic_indices.calculate_acoustic_indices(
            _df(synthetic_wavs, name),
            "file_path",
            [barrier_index],
            mean_and_peak,
            parallel=False,
            temp_dir=temp_dir,
        )

    threads = [threading.Thread(target=run, args=(n,)) for n in ("good_1s", "good_2s")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert results["good_1s"]["n_samples"].tolist() == [ONE_SECOND]
    assert results["good_2s"]["n_samples"].tolist() == [2 * ONE_SECOND]
    assert results["good_2s"]["file_path"].tolist() == [str(synthetic_wavs["good_2s"])]
    assert not os.listdir(temp_dir)
