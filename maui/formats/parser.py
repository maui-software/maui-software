"""Definitions of file name formats, compiled once and used for every file."""

import datetime
import functools
import os
import re
import string
import warnings
from dataclasses import dataclass
from importlib import resources
from typing import Any

import yaml

from maui import schema
from maui.errors import FileNameFormatError, MauiWarning

_TYPES: dict[str, type] = {
    "string": str,
    "integer": int,
    "float": float,
    "date": str,  # dates and times are cast by _Format.read, if they have a format
    "time": str,
}
# What each part of a date_format or a time_format is for strptime.
_DATE_CODES = {"yyyy": "%Y", "yy": "%y", "mm": "%m", "dd": "%d"}
_TIME_CODES = {"hh": "%H", "mm": "%M", "ss": "%S"}
_CODES = {"date": _DATE_CODES, "time": _TIME_CODES}
_Moment = tuple[str, str, str]  # tag, "date" or "time", strptime format
# Columns that maui fills, so a tag cannot have these names.
_RESERVED = {
    schema.FILE_ID,
    schema.PROJECT,
    schema.ROOT,
    schema.REL_PATH,
    schema.FILE_PATH,
    schema.START,
    schema.END,
    schema.DURATION,
    schema.SAMPLE_RATE,
    schema.CHANNELS,
    schema.FRAMES,
    schema.SUBTYPE,
    schema.SIZE,
    schema.MTIME,
    "timestamp_init",  # the start, in maui.io
}


@dataclass(frozen=True)
class _Format:
    """A file name format, ready to use."""

    name: str
    template: str
    extensions: frozenset[str]
    pattern: re.Pattern[str]
    casts: tuple[tuple[str, str, type], ...]  # group, tag, cast
    aliases: tuple[tuple[str, str], ...]  # tag, column
    moments: tuple[_Moment, ...]
    start: tuple[str, str] | None  # the date tag and the time tag of the start

    def read(self, file_name: str) -> dict[str, Any] | None:
        """Return the values in a file name, or None if it does not match."""
        stem, extension = os.path.splitext(file_name)
        if extension[1:].lower() not in self.extensions:
            stem = file_name
        # pylint does not know the methods of re.Pattern in a dataclass field.
        match = self.pattern.fullmatch(stem)  # pylint: disable=no-member
        if match is None:
            return None
        values = {tag: cast(match[group]) for group, tag, cast in self.casts}
        zones = {}
        for tag, kind, strptime_format in self.moments:
            moment = datetime.datetime.strptime(values[tag], strptime_format)
            values[tag] = moment.date() if kind == "date" else moment.time()
            zones[tag] = moment.tzinfo  # from a %z in the format
        for tag, column in self.aliases:
            values[column] = values[tag]
        if self.start:
            day, time = values[self.start[0]], values[self.start[1]]
            values.setdefault(schema.DATE, day)
            zone = zones[self.start[1]]
            values[schema.START] = datetime.datetime.combine(day, time, zone)
        return values

    def get_types(self) -> dict[str, type]:
        """Return the type of each value of `read`, except the start."""
        types: dict[str, type] = {tag: cast for _, tag, cast in self.casts}
        for tag, kind, _ in self.moments:
            types[tag] = datetime.date if kind == "date" else datetime.time
        types.update({column: types[tag] for tag, column in self.aliases})
        if self.start:
            types.setdefault(schema.DATE, datetime.date)
        return types


def _strptime_format(text: str, codes: dict[str, str]) -> str:
    """Translate a format such as ``YYYYMMDD``; one with ``%`` is for strptime."""
    if "%" in text:
        return text
    return re.sub("|".join(codes), lambda m: codes[m[0].lower()], text, flags=re.I)


def _new_template(template: str, tags: dict) -> str:
    """Put braces around the tags of a template from before 0.3.0."""
    # Longer names first, so that a tag is not found inside another one.
    names = "|".join(re.escape(tag) for tag in sorted(tags, key=len, reverse=True))
    return re.sub(names, lambda match: f"{{{match[0]}}}", template)


def _check(condition: Any, message: str) -> None:
    """Raise FileNameFormatError with the message, unless the condition is true."""
    if not condition:
        raise FileNameFormatError(message)


def _kind(info: dict) -> str:
    """Return the type of a tag, in lower case."""
    return str(info.get("type", "String")).lower()


def _check_tag(tag: str, info: Any, where: str) -> None:
    """Check the definition of a tag."""
    where = f"{where}, tag {tag!r}"
    _check(isinstance(info, dict), f"{where}: it must be a mapping")
    _check(tag not in _RESERVED, f"{where}: maui uses this name, choose another one")
    _check(info.get("format"), f"{where}: it does not have a 'format'")
    _check(isinstance(info["format"], str), f"{where}: the 'format' must be text")
    _check(
        _kind(info) in _TYPES,
        f"{where}: the type {info.get('type')!r} is not String, Integer, Float, "
        "Date or Time",
    )
    try:
        # Not at the start, as in the whole name: flags such as (?i) fail there.
        re.compile(f"_(?:{info['format']})")
    except re.error as error:
        raise FileNameFormatError(
            f"{where}: the 'format' is not a valid regular expression: {error}"
        ) from error


def _compile_template(template: str, tags: dict, where: str) -> tuple[str, list[str]]:
    """Return the regular expression of a template, and its tags in order."""
    try:
        parts = list(string.Formatter().parse(template))
    except ValueError as error:
        raise FileNameFormatError(f"{where}: {template!r}: {error}") from error
    pattern = ""
    used: list[str] = []
    for literal, tag, _, _ in parts:
        pattern += re.escape(literal)
        if tag is None:
            continue
        _check(tag in tags, f"{where}: {template!r} has an unknown tag: {tag!r}")
        if tag in used:
            pattern += f"(?:{tags[tag]['format']})"
        else:
            # Generated names, because a tag may not be a valid group name.
            pattern += f"(?P<t{len(used)}>{tags[tag]['format']})"
            used.append(tag)
    return pattern, used


def _moments(tags: dict, used: list[str], where: str) -> tuple[_Moment, ...]:
    """Return the date and time tags that have a format, with the one of strptime."""
    moments = []
    for tag in used:
        kind = _kind(tags[tag])
        text = tags[tag].get(f"{kind}_format")
        if kind not in _CODES or not text:
            continue
        strptime_format = _strptime_format(str(text), _CODES[kind])
        try:
            # With a time zone, for the formats that have %z.
            moment = datetime.datetime(2024, 1, 31, tzinfo=datetime.UTC)
            example = moment.strftime(strptime_format)
            datetime.datetime.strptime(example, strptime_format)
        except ValueError as error:
            raise FileNameFormatError(
                f"{where}, tag {tag!r}: the '{kind}_format' is not valid: {error}"
            ) from error
        moments.append((tag, kind, strptime_format))
    return tuple(moments)


def _aliases(tags: dict, used: list[str], where: str) -> tuple[tuple[str, str], ...]:
    """Return the tags that have an alias, after checking that it is free."""
    aliases = {tag: tags[tag]["alias"] for tag in used if "alias" in tags[tag]}
    taken = {*tags, *_RESERVED}
    for tag, alias in aliases.items():
        _check(isinstance(alias, str), f"{where}, tag {tag!r}: 'alias' must be text")
        _check(
            alias not in taken,
            f"{where}, tag {tag!r}: the alias {alias!r} is already a column",
        )
        taken.add(alias)
    return tuple(aliases.items())


def _compile_format(definition: Any, where: str) -> _Format:
    """Check the definition of a format and compile it."""
    _check(isinstance(definition, dict), f"{where}: a format must be a mapping")
    for key in (
        "format_name",
        "file_name_format",
        "file_extension",
        "metadata_tag_info",
    ):
        _check(definition.get(key), f"{where}: {key!r} is missing or empty")
    name = str(definition["format_name"])
    where = f"{where}, format {name!r}"
    _check(name != "auto", f"{where}: a format cannot be called 'auto'")
    tags = definition["metadata_tag_info"]
    _check(isinstance(tags, dict), f"{where}: 'metadata_tag_info' must be a mapping")
    for tag, info in tags.items():
        _check(isinstance(tag, str), f"{where}: the name of tag {tag!r} must be text")
        _check_tag(tag, info, where)

    template = str(definition["file_name_format"])
    if "{" not in template:
        template = _new_template(template, tags)
        warnings.warn(
            f"{where}: the tags of 'file_name_format' now go between braces. "
            f"Change it to: {template!r}",
            MauiWarning,
            stacklevel=2,
        )
    pattern, used = _compile_template(template, tags, where)

    extensions = definition["file_extension"]
    if isinstance(extensions, str):
        extensions = [extensions]
    _check(
        isinstance(extensions, list) and all(isinstance(e, str) for e in extensions),
        f"{where}: 'file_extension' must be text or a list of texts",
    )
    try:
        compiled = re.compile(pattern)
    except re.error as error:
        raise FileNameFormatError(
            f"{where}: the tags do not make a valid regular expression: {error}"
        ) from error
    moments = _moments(tags, used, where)
    day = next((tag for tag, kind, _ in moments if kind == "date"), None)
    time = next((tag for tag, kind, _ in moments if kind == "time"), None)
    return _Format(
        name=name,
        template=template,
        extensions=frozenset(item.lower().lstrip(".") for item in extensions),
        pattern=compiled,
        casts=tuple(
            (f"t{i}", tag, _TYPES[_kind(tags[tag])]) for i, tag in enumerate(used)
        ),
        aliases=_aliases(tags, used, where),
        moments=moments,
        start=(day, time) if day and time else None,
    )


def _compile_formats(text: str, where: str) -> dict[str, _Format]:
    """Compile every format in the text of a YAML file."""
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise FileNameFormatError(f"{where} is not a valid YAML: {error}") from error
    definitions = data.get("formats") if isinstance(data, dict) else None
    if not isinstance(definitions, list) or not definitions:
        raise FileNameFormatError(f"{where} must have a list called 'formats'")
    formats: dict[str, _Format] = {}
    for definition in definitions:
        compiled = _compile_format(definition, where)
        if compiled.name in formats:
            raise FileNameFormatError(f"{where} has two formats {compiled.name!r}")
        formats[compiled.name] = compiled
    return formats


@functools.cache
def _builtin_formats() -> dict[str, _Format]:
    """Return the formats that come with maui."""
    path = resources.files("maui.formats") / "formats.yaml"
    return _compile_formats(path.read_text(encoding="utf-8"), "formats.yaml of maui")


def _load_formats(format_file: str | os.PathLike[str] | None) -> dict[str, _Format]:
    """Return the formats of a file, or the ones of maui."""
    if format_file is None:
        return _builtin_formats()
    with open(format_file, encoding="utf-8") as file:
        return _compile_formats(file.read(), os.fspath(format_file))


def list_formats(format_file: str | os.PathLike[str] | None = None) -> list[str]:
    """
    List the names of the available file name formats.

    Parameters
    ----------
    format_file : str or path-like, optional
        A YAML file with your own formats. By default, the formats that come
        with maui are listed.

    Returns
    -------
    list of str
        The names, to use in :class:`FileNameParser`.

    Raises
    ------
    FileNameFormatError
        If the file is not valid. The message says what is wrong, and where.

    Examples
    --------
    >>> from maui import formats
    >>> formats.list_formats()
    ['LEEC_FILE_FORMAT', 'AUDIOMOTH', 'SONG_METER']
    """
    return list(_load_formats(format_file))


class FileNameParser:
    """
    Read metadata from file names that follow a format.

    The format is read and compiled once, so use one parser for all the files.

    Parameters
    ----------
    format_name : str, default "auto"
        Name of the format, one of :func:`list_formats`. With "auto", each file
        name is tried with every format, in the order of :func:`list_formats`.
    format_file : str or path-like, optional
        A YAML file with your own formats, used instead of the ones of maui.

    Raises
    ------
    FileNameFormatError
        If the file is not valid, or does not have the format.

    See Also
    --------
    list_formats : The names of the available formats.

    Examples
    --------
    >>> from maui import formats
    >>> parser = formats.FileNameParser("SONG_METER")
    >>> parser.parse("SMA01234_20240131_053000.wav")["start"]
    datetime.datetime(2024, 1, 31, 5, 30)
    """

    def __init__(
        self,
        format_name: str = "auto",
        format_file: str | os.PathLike[str] | None = None,
    ) -> None:
        formats = _load_formats(format_file)
        if format_name == "auto":
            self._formats = tuple(formats.values())
        elif format_name in formats:
            self._formats = (formats[format_name],)
        else:
            raise FileNameFormatError(
                f"There is no format {format_name!r}. The formats are: {list(formats)}"
            )

    def _get_types(self) -> dict[str, type]:
        """Return one type for each tag that the names may have."""
        types: dict[str, type] = {}
        for file_format in self._formats:
            for tag, kind in file_format.get_types().items():
                other = types.setdefault(tag, kind)
                if other is not kind:  # two formats do not agree
                    types[tag] = float if {other, kind} == {int, float} else str
        return types

    def parse(self, name: str | os.PathLike[str]) -> dict[str, Any]:
        """
        Read the metadata in a file name.

        Parameters
        ----------
        name : str or path-like
            Name or path of the file, with or without its extension.

        Returns
        -------
        dict
            The value of each tag, cast to its type. If the format has a date
            and a time, there is also ``start``, a `datetime.datetime`, and
            ``date``.

        Raises
        ------
        FileNameFormatError
            If the name does not follow the format, or has an impossible date.
        """
        file_name = os.path.basename(name)
        invalid = None
        for file_format in self._formats:
            try:
                values = file_format.read(file_name)
            except ValueError as error:  # try the other formats before failing
                invalid = invalid or error
                continue
            if values is not None:
                return values
        if invalid:
            raise FileNameFormatError(
                f"The file name {file_name!r} is not valid: {invalid}"
            ) from invalid
        expected = " or ".join(f"{item.template!r}" for item in self._formats)
        raise FileNameFormatError(
            f"The file name {file_name!r} does not follow the format {expected}"
        )
