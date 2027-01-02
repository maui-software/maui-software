"""Tests of maui.catalog: the scan, the saved catalog and its coverage."""

import datetime
import os
import shutil
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import soundfile

from maui import catalog, errors, formats
from maui.testing import make_synthetic_dataset

LEEC = "LEEC_FILE_FORMAT"


def _write(path, seconds=1, sr=8000, channels=1):
    """Write a silent recording in the format of the extension."""
    path.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(path, np.zeros((seconds * sr, channels)), sr)
    return path


def _make_catalog(starts, durations, **columns):
    """Return a catalog with these recordings, without files."""
    start = pd.Series(pd.to_datetime(starts, format="ISO8601"))
    end = start + pd.to_timedelta(pd.Series(durations), unit="s")
    return catalog.Catalog(pd.DataFrame({"start": start, "end": end, **columns}))


def _periods(cat, by="site", **kwargs):
    """Return the coverage as (kind, seconds)."""
    table = cat.coverage(by, **kwargs)
    return list(zip(table["kind"], table["duration"], strict=True))


def test_LOG_I05_schema_of_the_catalog(tmp_path):
    """The columns have the metadata of the name and of the header, with types."""
    make_synthetic_dataset(tmp_path / "audio", n_files=2, duration=3, interval=60)

    cat = catalog.scan(tmp_path / "audio", LEEC, project="p", tz="-03:00")

    assert repr(cat) == "Catalog(2 files, 0 errors)"
    row = cat.df.iloc[1]
    assert (row["project"], row["root"], row["site"]) == ("p", "audio", "SITE1")
    assert row["rel_path"] == "SITE1__0__20240101_000100_forest.wav"
    assert row["file_path"] == str(tmp_path / "audio" / row["rel_path"])
    assert row["start"] == pd.Timestamp("2024-01-01 00:01:00-03:00")
    assert row["end"] == pd.Timestamp("2024-01-01 00:01:03-03:00")
    assert row["date"] == datetime.date(2024, 1, 1)
    assert (row["duration"], row["sample_rate"], row["channels"]) == (3.0, 8000, 1)
    assert (row["frames"], row["subtype"]) == (24000, "PCM_16")
    assert row["size"] == os.path.getsize(row["file_path"])
    assert row["mtime"].value == os.stat(row["file_path"]).st_mtime_ns
    assert cat.df["sample_rate"].dtype == "int64"
    assert cat.df["file_id"].is_unique


def test_LOG_I02_finds_files_in_folders_and_in_any_case(tmp_path):
    """The extension may be in upper case, and the files in folders."""
    _write(tmp_path / "20240101_000000.WAV")
    _write(tmp_path / "day 2" / "card" / "20240102_000000.wav")
    _write(tmp_path / ".Trash" / "20240103_000000.wav")
    (tmp_path / "._20240101_000000.WAV").write_bytes(b"macOS")
    (tmp_path / "20240101_000000.txt").write_text("notes")

    cat = catalog.scan(tmp_path, "AUDIOMOTH")
    flat = catalog.scan(tmp_path, "AUDIOMOTH", recursive=False)

    assert list(cat.df["rel_path"]) == [
        "20240101_000000.WAV",
        "day 2/card/20240102_000000.wav",
    ]
    assert cat.errors.empty
    assert list(flat.df["rel_path"]) == ["20240101_000000.WAV"]


@pytest.mark.parametrize("extension", ["wav", "flac", "ogg", "mp3"])
def test_UX_18_reads_other_formats(tmp_path, extension):
    """The scan reads WAV, FLAC, OGG and MP3, and can choose between them."""
    _write(tmp_path / f"20240101_000000.{extension}", seconds=2, channels=2)
    _write(tmp_path / "20240101_000000.aiff")

    cat = catalog.scan(tmp_path, extensions=[f".{extension.upper()}"])

    assert len(cat.df) == 1
    assert cat.df["duration"].iloc[0] == pytest.approx(2, abs=0.1)
    assert cat.df["channels"].iloc[0] == 2


def test_LOG_I01_LOG_U09_files_with_errors_do_not_stop_the_scan(tmp_path):
    """They are in `errors`, with the reason, and a warning counts them."""
    make_synthetic_dataset(tmp_path, n_files=3, corrupt=[1])
    _write(tmp_path / "test.wav")
    _write(tmp_path / "SITE1__0__20250101_000000_forest.wav", seconds=0)

    with pytest.warns(errors.MauiWarning, match="3 files or folders were left out"):
        cat = catalog.scan(tmp_path, LEEC)

    assert len(cat.df) == 2
    reasons = dict(zip(cat.errors["rel_path"], cat.errors["error"], strict=True))
    assert "does not follow the format" in reasons["test.wav"]
    assert "cannot be read" in reasons["SITE1__0__20240101_000001_forest.wav"]
    assert "has no sound" in reasons["SITE1__0__20250101_000000_forest.wav"]


def test_LOG_I01_on_error_raise(tmp_path):
    """The errors can stop the scan instead."""
    path = _write(tmp_path / "test.wav")
    with pytest.raises(errors.FileNameFormatError, match=r"test\.wav"):
        catalog.scan(tmp_path, LEEC, on_error="raise")

    path.unlink()
    make_synthetic_dataset(tmp_path, n_files=1, corrupt=[0])
    with pytest.raises(errors.AudioReadError, match="cannot be read"):
        catalog.scan(tmp_path, LEEC, on_error="raise")


def test_LOG_I01_folder_that_cannot_be_read(tmp_path):
    """A folder without permission is an error, not an empty folder."""
    _write(tmp_path / "20240101_000000.wav")
    (tmp_path / "private").mkdir()
    scandir = os.scandir

    def deny(path):
        if str(path).endswith("private"):
            raise PermissionError("denied")
        return scandir(path)

    with (
        patch("maui.catalog.catalog.os.scandir", deny),
        pytest.warns(errors.MauiWarning, match="denied"),
    ):
        cat = catalog.scan(tmp_path)

    assert len(cat.df) == 1
    assert list(cat.errors["rel_path"]) == ["private"]


def test_LOG_I01_impossible_year(tmp_path):
    """A recorder with a wrong clock does not stop the scan."""
    _write(tmp_path / "20240101_000000.wav")
    _write(tmp_path / "25000101_000000.wav")

    with pytest.warns(errors.MauiWarning, match="impossible year: 2500"):
        cat = catalog.scan(tmp_path)

    assert list(cat.df["rel_path"]) == ["20240101_000000.wav"]


@pytest.mark.skipif(sys.platform == "win32", reason="links need a permission")
def test_folder_that_is_a_link_into_another_one(tmp_path):
    (tmp_path / "audio" / "a").mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "audio" / "a")
    with pytest.raises(ValueError, match="is inside"):
        catalog.scan([tmp_path / "audio", tmp_path / "link"], "LEEC_FILE_FORMAT")


def test_LOG_I01_flac_without_the_duration(tmp_path):
    """A FLAC file that a program did not finish does not stop the scan."""
    for name in ("20240101_000000.flac", "20240101_000100.flac"):
        soundfile.write(tmp_path / name, np.zeros(1000), 8000)
    data = bytearray((tmp_path / name).read_bytes())
    data[21] &= 0xF0  # the number of frames has 36 bits; 0 is for unknown
    data[22:26] = bytes(4)
    (tmp_path / name).write_bytes(data)

    with pytest.warns(errors.MauiWarning, match="does not have its duration"):
        cat = catalog.scan(tmp_path)

    assert list(cat.df["rel_path"]) == ["20240101_000000.flac"]
    assert list(cat.errors["rel_path"]) == [name]


@pytest.mark.skipif(sys.platform == "win32", reason="links need a permission")
def test_LOG_I01_link_to_itself(tmp_path):
    """A link that leads nowhere does not stop the scan."""
    _write(tmp_path / "20240101_000000.wav")
    (tmp_path / "loop.wav").symlink_to("loop.wav")

    with pytest.warns(errors.MauiWarning, match="1 files or folders"):
        cat = catalog.scan(tmp_path)

    assert len(cat.df) == 1
    assert list(cat.errors["rel_path"]) == ["loop.wav"]


def test_EXE_03_sample_does_not_depend_on_the_accents(tmp_path):
    """The same seed gives the same files when a computer writes accents its way."""
    samples = []
    for accent in ("\u00e9", "e\u0301"):
        root = tmp_path / str(len(samples)) / "audio"
        for folder in (accent, "f", "z"):
            _write(root / folder / "20240101_000000.wav")
        samples.append(
            [
                list(catalog.scan(root, sample_frac=0.3, seed=seed).df["file_id"])
                for seed in range(5)
            ]
        )
    assert samples[0] == samples[1]


@pytest.mark.skipif(sys.platform != "linux", reason="other systems refuse the names")
def test_EXE_03_names_that_differ_only_in_the_accents(tmp_path):
    """Two files cannot have the same identifier: the second is an error."""
    for folder in ("caf\u00e9", "cafe\u0301"):
        _write(tmp_path / folder / "20240101_000000.wav")

    with pytest.warns(errors.MauiWarning, match="accents"):
        cat = catalog.scan(tmp_path)

    assert (len(cat.df), len(cat.errors)) == (1, 1)
    with pytest.raises(ValueError, match="accents"):
        catalog.scan(tmp_path, on_error="raise")


@pytest.mark.skipif(sys.platform != "linux", reason="other systems refuse the name")
def test_LOG_I01_name_that_is_not_utf8(tmp_path):
    """The name of an old disk is an error that can be saved."""
    path = _write(tmp_path / "20240101_000000.wav")
    shutil.copy(path, os.fsencode(tmp_path) + b"/S\xe3o_20240101_000000.wav")

    with pytest.warns(errors.MauiWarning, match="1 files or folders"):
        cat = catalog.scan(tmp_path)
    cat.to_parquet(tmp_path / "catalog.parquet")

    read = catalog.read_catalog(tmp_path / "catalog.parquet")
    assert list(read.errors["rel_path"]) == ["S\\udce3o_20240101_000000.wav"]


@pytest.mark.parametrize(
    ("name", "file_name"),
    [
        (LEEC, "SITE1__0__20240101_000000_forest.wav"),
        ("AUDIOMOTH", "20240101_000000.wav"),
    ],
)
def test_LOG_I04_empty_folder_has_the_columns(tmp_path, name, file_name):
    """A folder without recordings gives the same columns, and a warning."""
    (tmp_path / "empty").mkdir()
    _write(tmp_path / "full" / file_name)

    with pytest.warns(errors.MauiWarning, match=r"no \.wav, \.flac"):
        cat = catalog.scan(tmp_path / "empty", name)
    full = catalog.scan(tmp_path / "full", name).df

    assert cat.df.empty
    assert list(cat.df) == list(full)
    assert cat.df.dtypes.to_dict() == full.dtypes.to_dict()
    assert cat.coverage("date").empty


def test_LOG_I03_sample_is_reproducible(tmp_path):
    """The same seed gives the same files, and the number of files is exact."""
    make_synthetic_dataset(tmp_path, n_files=20)

    first = catalog.scan(tmp_path, LEEC, sample_frac=0.25, seed=1).df
    again = catalog.scan(tmp_path, LEEC, sample_frac=0.25, seed=1).df
    other = catalog.scan(tmp_path, LEEC, sample_frac=0.25, seed=2).df

    assert len(first) == 5
    pd.testing.assert_frame_equal(first, again)
    assert list(first["file_id"]) != list(other["file_id"])
    assert len(catalog.scan(tmp_path, LEEC, sample_frac=0.01).df) == 1


def test_PERF_I01_only_new_or_changed_files_are_opened(tmp_path):
    """An incremental scan gives the same result as a complete one."""
    audio = tmp_path / "audio"
    paths = make_synthetic_dataset(audio, n_files=4)["file_path"]
    saved = tmp_path / "catalog.parquet"
    first = catalog.scan(audio, LEEC, existing=saved)  # there is no file yet
    first.to_parquet(saved)
    os.remove(paths[0])
    _write(audio / os.path.basename(paths[1]), seconds=5)
    new = _write(audio / "SITE2__0__20240101_000000_forest.wav")

    with patch(
        "maui.catalog.catalog.soundfile.info", side_effect=soundfile.info
    ) as info:
        updated = catalog.scan(audio, LEEC, existing=saved)

    opened = {call.args[0] for call in info.call_args_list}
    assert opened == {paths[1], str(new)}
    pd.testing.assert_frame_equal(updated.df, catalog.scan(audio, LEEC).df)
    # The names are read again, so another time zone is not ignored.
    zoned = catalog.scan(audio, LEEC, existing=updated, tz="UTC").df
    assert str(zoned["start"].dt.tz) == "UTC"


def test_PERF_I01_catalog_without_headers_is_completed(tmp_path):
    """A scan without the headers does not count as known."""
    make_synthetic_dataset(tmp_path, n_files=2)

    fast = catalog.scan(tmp_path, LEEC, read_header=False)
    full = catalog.scan(tmp_path, LEEC, existing=fast)

    assert fast.df[["duration", "sample_rate", "subtype", "end"]].isna().all(axis=None)
    assert fast.df["start"].notna().all()
    assert list(full.df["duration"]) == [1.0, 1.0]


def test_EXE_03_file_id_does_not_depend_on_the_computer(tmp_path):
    """The identifier has the project, the name of the root and the path in it."""
    make_synthetic_dataset(tmp_path / "disk" / "day", n_files=2)
    shutil.copytree(tmp_path / "disk", tmp_path / "server")
    here, there = tmp_path / "disk", tmp_path / "server"

    first = catalog.scan({"c1": here}, LEEC).df["file_id"]
    same = catalog.scan({"c1": there}, LEEC).df["file_id"]
    both = catalog.scan([here, there], LEEC).df
    project = catalog.scan({"c1": here}, LEEC, project="p").df["file_id"]

    assert list(first) == list(same)
    assert both["file_id"].nunique() == 4
    assert list(both["root"].unique()) == ["disk", "server"]
    assert not set(first) & set(project)
    # It must never change: the stores will have it.
    assert first[0] == "ecd3aed64d3cff8e79c0b7be43663bbe"


def test_EXE_03_read_catalog_moves_the_roots(tmp_path):
    """The saved catalog is the same, with the files in another folder."""
    make_synthetic_dataset(tmp_path / "audio" / "day", n_files=2, corrupt=[1])
    with pytest.warns(errors.MauiWarning):
        cat = catalog.scan(tmp_path / "audio", LEEC, tz="UTC")
    path = tmp_path / "site=A" / "catalog.parquet"  # not a column "site"
    path.parent.mkdir()
    cat.to_parquet(path)

    same = catalog.read_catalog(path)
    moved = catalog.read_catalog(path, roots={"audio": tmp_path / "other"})

    pd.testing.assert_frame_equal(same.df, cat.df)
    pd.testing.assert_frame_equal(same.errors, cat.errors)
    for table, original in ((moved.df, cat.df), (moved.errors, cat.errors)):
        expected = tmp_path / "other" / "day" / original["rel_path"][0].split("/")[1]
        assert table["file_path"][0] == str(expected)
        assert table["rel_path"].equals(original["rel_path"])
    # Such as a folder that was empty in the scan: the others are still moved
    with pytest.warns(errors.MauiWarning, match="in the root 'x'"):
        both = catalog.read_catalog(
            path, roots={"x": tmp_path, "audio": tmp_path / "other"}
        )
    pd.testing.assert_frame_equal(both.df, moved.df)


def test_read_catalog_refuses_other_files(tmp_path):
    """A table of another program, or of a newer maui, is not a catalog."""
    path = tmp_path / "table.parquet"
    pd.DataFrame({"a": [1]}).to_parquet(path)
    with pytest.raises(errors.SchemaError, match="not a catalog"):
        catalog.read_catalog(path)

    _write(tmp_path / "20240101_000000.wav")
    with patch("maui.catalog.catalog._VERSION", 99):
        catalog.scan(tmp_path).to_parquet(path)
    with pytest.raises(errors.SchemaError, match="newer version"):
        catalog.read_catalog(path)


def test_to_parquet_does_not_touch_other_temporary_files(tmp_path):
    # Another save to the same path, still in progress, could be writing to it
    other = tmp_path / "catalog.parquet.tmp"
    other.write_text("not ours")
    catalog.Catalog(pd.DataFrame({"a": [1]})).to_parquet(tmp_path / "catalog.parquet")
    assert other.read_text() == "not ours"
    assert len(list(tmp_path.iterdir())) == 2


@pytest.mark.skipif(sys.platform == "win32", reason="the whole path has a limit")
def test_to_parquet_with_the_longest_name(tmp_path):
    path = tmp_path / f"{'c' * 247}.parquet"
    catalog.Catalog(pd.DataFrame({"a": [1]})).to_parquet(path)
    assert list(tmp_path.iterdir()) == [path]


def test_to_parquet_keeps_the_old_file_after_an_error(tmp_path):
    """A failed write does not destroy the catalog, and leaves nothing behind."""
    _write(tmp_path / "20240101_000000.wav")
    cat = catalog.scan(tmp_path)
    path = tmp_path / "catalog.parquet"
    cat.to_parquet(path)

    with (
        patch("maui.catalog.catalog.pq.write_table", side_effect=OSError("full")),
        pytest.raises(OSError, match="full"),
    ):
        cat.to_parquet(path)

    pd.testing.assert_frame_equal(catalog.read_catalog(path).df, cat.df)
    assert not list(tmp_path.glob("*.tmp"))


def test_ARQ_11_daylight_saving_time(tmp_path):
    """A time that the place did not have is an error, not a guess."""
    # In São Paulo, on 2018-11-04, the clocks went from 00:00 to 01:00.
    _write(tmp_path / "20181104_003000.wav")
    _write(tmp_path / "20181104_023000.wav")

    with pytest.warns(errors.MauiWarning, match="daylight saving"):
        place = catalog.scan(tmp_path, tz="America/Sao_Paulo")
    fixed = catalog.scan(tmp_path, tz="-03:00")

    assert list(place.df["start"]) == [pd.Timestamp("2018-11-04 02:30-02:00")]
    assert len(fixed.df) == 2


def test_ARQ_11_time_zone_in_the_file_name(tmp_path):
    """The names can have the time zone, and `tz` converts it."""
    yaml = tmp_path / "formats.yaml"
    yaml.write_text(
        r"""
formats:
  - format_name: ZONE
    file_name_format: "{date}T{time}_{site}"
    file_extension: wav
    metadata_tag_info:
      date: {type: Date, format: '\d{8}', date_format: YYYYMMDD}
      time: {type: Time, format: '\d{6}[+-]\d{4}', time_format: '%H%M%S%z'}
      site: {type: String, format: '[a-z]+'}
  - format_name: PLAIN
    file_name_format: "{date}_{time}"
    file_extension: wav
    metadata_tag_info:
      date: {type: Date, format: '\d{8}', date_format: YYYYMMDD}
      time: {type: Time, format: '\d{6}', time_format: hhmmss}
"""
    )
    audio = tmp_path / "audio"
    _write(audio / "20150622T000000+1000_gympie.wav")
    options = {"format_file": yaml}

    one = catalog.scan(audio, **options)
    one.to_parquet(tmp_path / "catalog.parquet")  # the column "time" is valid
    utc = catalog.scan(audio, tz="UTC", **options).df
    _write(audio / "20150622T000000-0300_gympie.wav")
    two = catalog.scan(audio, **options).df
    _write(audio / "20150622_000000.wav")

    assert one.df["start"][0].isoformat() == "2015-06-22T00:00:00+10:00"
    assert utc["start"][0].isoformat() == "2015-06-21T14:00:00+00:00"
    assert str(two["start"].dt.tz) == "UTC"
    with pytest.raises(ValueError, match="Only some of the file names"):
        catalog.scan(audio, **options)
    assert catalog.scan(audio, tz="-03:00", **options).df["start"].notna().all()


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"paths": "audio/none"}, NotADirectoryError, "is not a folder"),
        ({"paths": []}, ValueError, "different names"),
        ({"paths": ["audio/a", "other/a"]}, ValueError, "different names"),
        ({"paths": ["audio", "audio/a"]}, ValueError, "is inside"),
        ({"on_error": "skip"}, ValueError, "on_error"),
        ({"sample_frac": 0}, ValueError, "sample_frac"),
        ({"format_name": "NONE"}, errors.FileNameFormatError, "no format"),
    ],
)
def test_scan_checks_its_arguments(tmp_path, monkeypatch, kwargs, error, message):
    """A wrong argument fails before the scan, with an explanation."""
    (tmp_path / "audio" / "a").mkdir(parents=True)
    (tmp_path / "other" / "a").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(error, match=message):
        catalog.scan(**{"paths": "audio", **kwargs})


def test_integer_tag_that_some_files_do_not_have(tmp_path):
    """With two formats in a folder, the channel is still an integer."""
    _write(tmp_path / "20240101_000000.wav")
    _write(tmp_path / "SITE1__3__20240101_000000_forest.wav")

    df = catalog.scan(tmp_path).df

    assert df["channel"].dtype == "Int64"
    assert df["channel"].isna().tolist() == [True, False]
    assert df["channel"].iloc[1] == 3


def test_tags_of_different_types_can_be_saved(tmp_path):
    """A tag that is a number in one format and text in another is text."""
    yaml = tmp_path / "formats.yaml"
    yaml.write_text(
        r"""
formats:
  - format_name: NUMBER
    file_name_format: "{channel}_{gain}"
    file_extension: wav
    metadata_tag_info:
      channel: {type: Integer, format: '\d+'}
      gain: {type: Integer, format: '\d+'}
  - format_name: TEXT
    file_name_format: "{channel}_{gain}"
    file_extension: wav
    metadata_tag_info:
      channel: {type: String, format: '[a-z]+'}
      gain: {type: Float, format: '\d+\.\d'}
"""
    )
    _write(tmp_path / "audio" / "1_2.wav")
    _write(tmp_path / "audio" / "left_2.5.wav")

    cat = catalog.scan(tmp_path / "audio", format_file=yaml)
    cat.to_parquet(tmp_path / "catalog.parquet")

    df = catalog.read_catalog(tmp_path / "catalog.parquet").df
    assert list(df["channel"]) == ["1", "left"]
    assert list(df["gain"]) == [2.0, 2.5]


def test_tags_cannot_have_the_names_of_the_catalog(tmp_path):
    """A tag with the name of a column would hide it."""
    yaml = tmp_path / "formats.yaml"
    yaml.write_text(
        "formats: [{format_name: A, file_name_format: '{size}', file_extension: wav, "
        "metadata_tag_info: {size: {type: String, format: '.+'}}}]"
    )
    with pytest.raises(errors.FileNameFormatError, match="maui uses this name"):
        formats.FileNameParser("A", yaml)


def test_LOG_U04_coverage_of_two_sites_with_a_duty_cycle(duty_cycle_dataset):
    """Sites that record at the same time do not overlap."""
    folder = os.path.dirname(duty_cycle_dataset["file_path"][0])
    cat = catalog.scan(folder, LEEC)
    before = cat.df.copy()

    table = cat.coverage("site")

    counts = table.groupby(["site", "kind"]).size().to_dict()
    assert counts == {
        (site, kind): n
        for site in ("SITE1", "SITE2")
        for kind, n in (("gap", 7), ("recording", 8))
    }
    assert set(table.loc[table["kind"] == "gap", "duration"]) == {6 * 3600 - 1}
    assert "overlap" in set(cat.coverage([], tolerance=0)["kind"])
    pd.testing.assert_frame_equal(cat.df, before)


def test_LOG_U03_coverage_has_a_tolerance():
    """Small gaps and overlaps, of durations in parts of a second, do not count."""
    starts = ["2024-01-01 00:00:00", "2024-01-01 00:01:00", "2024-01-01 00:02:00"]
    cat = _make_catalog(starts, [59.9996, 60.0004, 60], site="A")

    assert _periods(cat) == [("recording", 180.0)]
    assert _periods(cat, tolerance=np.int64(1)) == [("recording", 180.0)]  # seconds
    assert [kind for kind, _ in _periods(cat, tolerance=0)] == [
        "recording",
        "gap",
        "recording",
        "overlap",
    ]


def test_PERF_U03_coverage_of_overlaps():
    """A short file inside a long one does not hide the end of the long one."""
    starts = ["2024-01-01 00:01:40", "2024-01-01 00:00:00", "2024-01-01 00:00:10"]
    cat = _make_catalog(starts, [10, 60, 5], site=[None, None, None])

    assert _periods(cat) == [
        ("recording", 60.0),
        ("overlap", 5.0),
        ("gap", 40.0),
        ("recording", 10.0),
    ]


def test_coverage_keeps_the_names_of_the_recorders():
    """A column called `recorder` is not lost, and one called `kind` is refused."""
    starts = ["2024-01-01 00:00:00", "2024-01-01 00:00:00"]
    cat = _make_catalog(starts, [60, 60], recorder=["b", "a"], kind="bird")

    assert list(cat.coverage("recorder")["recorder"]) == ["a", "b"]
    with pytest.raises(ValueError, match="kind"):
        cat.coverage(["recorder", "kind"])


def test_coverage_ignores_files_without_times():
    """They are counted in a warning. Other problems are errors."""
    cat = _make_catalog(["2024-01-01", None], [60, 60], site="A")

    with pytest.warns(errors.MauiWarning, match="1 of 2 files"):
        assert _periods(cat) == [("recording", 60.0)]
    with pytest.raises(errors.SchemaError, match="recorder"):
        cat.coverage("recorder")
    with pytest.raises(ValueError, match="negative"):
        cat.coverage("site", tolerance="-1s")
