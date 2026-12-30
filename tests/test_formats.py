"""Tests of the file name formats: LOG-M01 to LOG-M07, PERF-M01 and UX-16."""

import datetime
import re
import textwrap
import time
import warnings
from pathlib import Path

import pytest
import yaml

from maui import formats, io
from maui.errors import FileNameFormatError, MauiWarning
from maui.testing import make_synthetic_dataset

START = datetime.datetime(2024, 1, 31, 5, 30)
DATE = {"type": "Date", "format": r"\d{8}", "date_format": "YYYYMMDD"}
TIME = {"type": "Time", "format": r"\d{6}", "time_format": "hhmmss"}


@pytest.fixture(name="make_parser")
def make_parser_fixture(tmp_path):
    """Return a function that writes a format to a file and reads it."""

    def make_parser(template, tags, **options):
        definition = {
            "format_name": "TEST",
            "file_name_format": template,
            "file_extension": "wav",
            "metadata_tag_info": tags,
        } | options
        path = tmp_path / "formats.yaml"
        path.write_text(yaml.safe_dump({"formats": [definition]}), encoding="utf-8")
        return formats.FileNameParser("TEST", path)

    return make_parser


@pytest.mark.parametrize(
    ("format_name", "name", "expected"),
    [
        (
            "LEEC_FILE_FORMAT",
            "LEEC40__1__20240131_053000_br.wav",
            {
                "landscape": "LEEC40",
                "site": "LEEC40",
                "channel": 1,
                "environment": "br",
            },
        ),
        ("AUDIOMOTH", "20240131_053000.WAV", {}),
        ("SONG_METER", "SMA01234_20240131_053000.wav", {"site": "SMA01234"}),
        ("SONG_METER", "my_site-2_20240131_053000.wav", {"site": "my_site-2"}),
    ],
)
def test_UX_16_formats_of_maui(format_name, name, expected):
    """Each format reads its names, and "auto" gives the same result."""
    expected = expected | {"date": START.date(), "time": START.time(), "start": START}
    assert formats.FileNameParser(format_name).parse(name) == expected
    assert formats.FileNameParser().parse(name) == expected


def test_UX_16_list_formats(tmp_path):
    """The formats of maui, or the ones of a file, are listed."""
    assert formats.list_formats() == ["LEEC_FILE_FORMAT", "AUDIOMOTH", "SONG_METER"]
    path = tmp_path / "mine.yaml"
    path.write_text(
        "formats: [{format_name: MINE, file_name_format: '{a}', "
        "file_extension: wav, metadata_tag_info: {a: {format: x}}}]"
    )
    assert formats.list_formats(path) == ["MINE"]
    with pytest.raises(FileNameFormatError, match=r"'OTHER'.*\['MINE'\]"):
        formats.FileNameParser("OTHER", path)


def test_LOG_M01_tag_order(make_parser):
    """The order of the tags in the YAML does not matter."""
    tags = {"d": {"format": r"\d{8}"}, "rec": {"format": ".+"}, "s": {"format": ".+"}}
    parser = make_parser("{s}_{d}_{rec}", tags)
    assert parser.parse("abc_20200101_xyz") == {
        "s": "abc",
        "d": "20200101",
        "rec": "xyz",
    }


def test_LOG_M02_tag_inside_another_tag(make_parser):
    """A tag name can be part of another one, or of a regular expression."""
    tags = {
        "d": {"format": r"\d+"},
        "date": {"format": r"\d+"},
        "date_end": {"format": r"\d+"},
    }
    parser = make_parser("{date_end}-{date}-{d}", tags)
    assert parser.parse("1-2-3") == {"date_end": "1", "date": "2", "d": "3"}


def test_LOG_M02_literals_are_literal(make_parser):
    """A dot in the template matches only a dot."""
    parser = make_parser("{a}.v1", {"a": {"format": "[a-z]+"}})
    assert parser.parse("abc.v1.wav") == {"a": "abc"}
    with pytest.raises(FileNameFormatError):
        parser.parse("abcXv1.wav")


def test_LOG_M02_old_template_still_works(make_parser):
    """A template without braces gives a warning with the new one."""
    tags = {
        "site": {"format": "[a-z]+"},
        "date": DATE,
        "time": TIME,
        "date_end": {"format": r"\d+"},
    }
    with pytest.warns(
        MauiWarning, match=re.escape("'{site}_{date}_{time}_{date_end}'")
    ):
        parser = make_parser("site_date_time_date_end", tags)
    values = parser.parse("abc_20240131_053000_7.wav")
    assert (values["site"], values["start"], values["date_end"]) == ("abc", START, "7")


@pytest.mark.parametrize(
    "name",
    [
        "LEEC01__0__20200101_000000_br_EXTRA_JUNK.wav",
        "x LEEC01__0__20200101_000000_br.wav",
        "LEEC01__0__20200101_000000_br.txt",
        "random_name.wav",
    ],
)
def test_LOG_M03_M04_other_names_are_errors(name):
    """A name that does not follow the format raises an error that has it."""
    with pytest.raises(FileNameFormatError, match=re.escape(repr(name))):
        formats.FileNameParser("LEEC_FILE_FORMAT").parse(name)


def test_LOG_M04_impossible_date():
    """Digits that are not a date raise the same typed error."""
    with pytest.raises(FileNameFormatError, match="20241399_000000"):
        formats.FileNameParser("AUDIOMOTH").parse("20241399_000000.wav")


def test_LOG_M04_get_audio_info_names_the_file(tmp_path):
    """A file with another name gives a clear error, not a TypeError."""
    make_synthetic_dataset(tmp_path, n_files=1)
    (tmp_path / "random_name.wav").touch()
    with pytest.raises(FileNameFormatError, match="random_name.wav"):
        io.get_audio_info(str(tmp_path), "LEEC_FILE_FORMAT", store_duration=True)


def test_LOG_M05_types_are_applied(make_parser):
    """Each value has the type in the definition; any format can have a start."""
    tags = {
        "n": {"type": "Integer", "format": r"\d+"},
        "gain": {"type": "Float", "format": r"[\d.]+"},
        "day": {"type": "Date", "format": r"\d\d-\d\d-\d\d", "date_format": "DD-MM-YY"},
        "hour": {"type": "Time", "format": r"\d{4}", "time_format": "%H%M"},
    }
    parser = make_parser("{n}_{gain}_{day}_{hour}", tags)
    assert parser.parse("007_1.5_31-01-24_0530.wav") == {
        "n": 7,
        "gain": 1.5,
        "day": START.date(),
        "hour": START.time(),
        "date": START.date(),
        "start": START,
    }


def test_LOG_M05_date_without_time(make_parser):
    """Without a time, maui does not invent the start of the recording."""
    parser = make_parser("{date}", {"date": DATE})
    assert parser.parse("20240131.wav") == {"date": START.date()}
    parser = make_parser("{time}", {"time": TIME})
    assert parser.parse("053000.wav") == {"time": START.time()}


def test_LOG_M05_every_date_is_applied(make_parser):
    """A second date is checked too, and the start uses the first one."""
    parser = make_parser("{a}_{time}_{b}", {"a": DATE, "time": TIME, "b": DATE})
    values = parser.parse("20240131_053000_20240201.wav")
    assert values["b"] == datetime.date(2024, 2, 1)
    assert values["start"] == START
    with pytest.raises(FileNameFormatError):
        parser.parse("20240131_053000_20241399.wav")


def test_LOG_M05_alias_has_the_type_of_the_tag(make_parser):
    """An alias of a date is a date, not its text."""
    parser = make_parser("{day}", {"day": DATE | {"alias": "date"}})
    assert parser.parse("20240131.wav") == {"day": START.date(), "date": START.date()}


def test_LOG_M06_invalid_extension(make_parser):
    """The extension is a text or a list of texts."""
    with pytest.raises(FileNameFormatError, match="'file_extension' must be text"):
        make_parser("{a}", {"a": {"format": "x"}}, file_extension=123)


def test_UX_16_auto_tries_the_next_format_after_an_impossible_date(tmp_path):
    """Two formats with the same digits: the date decides."""
    definitions = [
        {
            "format_name": order,
            "file_name_format": "{date}",
            "file_extension": "wav",
            "metadata_tag_info": {"date": DATE | {"date_format": order}},
        }
        for order in ("YYYYDDMM", "YYYYMMDD")
    ]
    path = tmp_path / "two.yaml"
    path.write_text(yaml.safe_dump({"formats": definitions}), encoding="utf-8")
    parser = formats.FileNameParser("auto", path)
    assert parser.parse("20240131.wav") == {"date": START.date()}
    with pytest.raises(FileNameFormatError, match="20249999"):
        parser.parse("20249999.wav")


def test_LOG_M05_file_extension(make_parser):
    """The extensions of the format are the ones removed, in any case."""
    parser = make_parser(
        "{a}", {"a": {"format": "[a-z]+"}}, file_extension=["wav", ".MP3"]
    )
    for name in ("abc.WAV", "abc.mp3", "abc", Path("some") / "dir" / "abc.wav"):
        assert parser.parse(name) == {"a": "abc"}
    with pytest.raises(FileNameFormatError):
        parser.parse("abc.flac")


def test_LOG_M05_date_time_func_is_called(tmp_path):
    """The function of the user is not ignored with the format of LEEC."""
    make_synthetic_dataset(tmp_path, n_files=1)
    df = io.get_audio_info(
        str(tmp_path), "LEEC_FILE_FORMAT", lambda values: {"day": values["date"]}
    )
    assert df["day"].tolist() == [datetime.date(2024, 1, 1)]
    assert "landscape" not in df


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "must have a list called 'formats'"),
        ("[1, 2]", "must have a list called 'formats'"),
        ("formats: []", "must have a list called 'formats'"),
        ("formats: [", "not a valid YAML"),
        ("formats: [1]", "must be a mapping"),
        ("formats: [{format_name: X}]", "'file_name_format' is missing"),
    ],
)
def test_LOG_M06_invalid_file(tmp_path, text, message):
    """An invalid file raises an error that says what is wrong, and where."""
    path = tmp_path / "bad.yaml"
    path.write_text(text)
    with pytest.raises(FileNameFormatError, match=message) as error:
        formats.list_formats(path)
    assert "bad.yaml" in str(error.value)


@pytest.mark.parametrize(
    ("template", "tags", "message"),
    [
        ("{a}", ["a"], "'metadata_tag_info' must be a mapping"),
        ("{a}", {"a": "x"}, "tag 'a': it must be a mapping"),
        ("{a}", {"a": {"type": "String"}}, "tag 'a': it does not have a 'format'"),
        ("{a}", {"a": {"format": "("}}, "tag 'a': the 'format' is not a valid regular"),
        ("{a}", {"a": {"format": "x", "type": "Number"}}, "'Number'"),
        ("{a}_{b}", {"a": {"format": "x"}}, "unknown tag: 'b'"),
        ("{a", {"a": {"format": "x"}}, "expected '}'"),
        ("{a}", {"a": {"format": "(?i)x"}}, "tag 'a': the 'format' is not a valid"),
        ("{a}", {"a": {"format": 1}}, "tag 'a': the 'format' must be text"),
        ("{1}", {1: {"format": "x"}}, "tag 1 must be text"),
        (
            "{a}{b}",
            {"a": {"format": "(?P<n>x)"}, "b": {"format": "(?P<n>y)"}},
            "the tags do not make a valid",
        ),
        ("{a}", {"a": DATE | {"date_format": "%Q"}}, "tag 'a': the 'date_format'"),
        ("{a}", {"a": {"format": "x", "alias": 1}}, "'alias' must be text"),
        (
            "{a}{b}",
            {"a": {"format": "x", "alias": "b"}, "b": {"format": "y"}},
            "alias 'b' is already",
        ),
        (
            "{a}{b}",
            {"a": {"format": "x", "alias": "c"}, "b": {"format": "y", "alias": "c"}},
            "alias 'c' is already",
        ),
        ("{a}", {"a": {"format": "x", "alias": "start"}}, "alias 'start' is already"),
        (
            "{timestamp_init}",
            {"timestamp_init": {"format": "x"}},
            "maui uses this name",
        ),
        (
            "{duration}",
            {"duration": {"format": "x"}},
            "tag 'duration': maui uses this name",
        ),
    ],
)
def test_LOG_M06_invalid_format(make_parser, template, tags, message):
    """Each mistake in a format has its own message."""
    with pytest.raises(FileNameFormatError, match=re.escape(message)):
        make_parser(template, tags)


def test_LOG_M06_repeated_format(tmp_path):
    """Two formats cannot have the same name."""
    item = (
        "{format_name: X, file_name_format: '{a}', file_extension: wav, "
        "metadata_tag_info: {a: {format: x}}}"
    )
    path = tmp_path / "twice.yaml"
    path.write_text(f"formats: [{item}, {item}]")
    with pytest.raises(FileNameFormatError, match="two formats 'X'"):
        formats.list_formats(path)


def test_LOG_M07_site_names():
    """Hyphens and accents are letters of a site; the signs × and ÷ are not."""
    parser = formats.FileNameParser("LEEC_FILE_FORMAT")
    assert parser.parse("São-João__0__20240131_053000_br")["site"] == "São-João"
    for site in ("A×B", "A÷B"):
        with pytest.raises(FileNameFormatError):
            parser.parse(f"{site}__0__20240131_053000_br")


def test_PERF_M01_format_is_compiled_once(monkeypatch):
    """Reading names does not read the YAML again, and takes microseconds."""
    parser = formats.FileNameParser()
    monkeypatch.setattr(yaml, "safe_load", None)
    formats.FileNameParser()
    names = [f"S{i}__0__20240131_053000_br.wav" for i in range(10_000)]
    begin = time.perf_counter()
    for name in names:
        parser.parse(name)
    # About 0.05 s; it was 9 s when each file read the YAML.
    assert time.perf_counter() - begin < 2


def test_DOC_06_example_of_the_guide_works(tmp_path):
    """The format in the documentation is valid and reads the name shown there."""
    guide = Path("docs/source/maui.formats.rst").read_text(encoding="utf-8")
    block = re.search(r"code-block:: yaml\n\n((?:    .*\n|\n)+)", guide)[1]
    path = tmp_path / "my_formats.yaml"
    path.write_text(textwrap.dedent(block), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        parser = formats.FileNameParser("MY_FORMAT", path)
    name = re.search(r"``(\S+\.wav)``", guide)[1]
    assert parser.parse(name) == {
        "plot": "P-07",
        "site": "P-07",
        "recorder": 3,
        "date": datetime.date(2024, 1, 31),
        "time": datetime.time(5, 30),
        "start": START,
    }
