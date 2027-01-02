"""The catalog of recordings: scan folders, save the result, check its coverage."""

import datetime
import hashlib
import json
import numbers
import os
import unicodedata
import uuid
import warnings
from collections.abc import Collection, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile

from maui import schema
from maui.errors import AudioReadError, MauiWarning, SchemaError
from maui.formats import FileNameParser

_StrPath = str | os.PathLike[str]

# What the header of an audio file has, in the order of _read_file.
_HEADER = [
    schema.DURATION,
    schema.SAMPLE_RATE,
    schema.CHANNELS,
    schema.FRAMES,
    schema.SUBTYPE,
]
_ERROR_COLUMNS = [schema.ROOT, schema.REL_PATH, schema.FILE_PATH, "error"]
# In the metadata of the Parquet file: the version of the columns, and the errors.
_METADATA_KEY = b"maui_catalog"
_VERSION = 1
# Files per task of a thread: one task per file would need 1 GB for a million files.
_BATCH = 500


class _File(NamedTuple):
    """An audio file, or a folder that cannot be read."""

    root: str
    rel_path: str
    path: str


class _Errors:
    """The files that are left out, with the reasons."""

    def __init__(self, on_error: str) -> None:
        self.raises = on_error == "raise"
        self.rows: list[tuple[str, str, str, str]] = []

    def add(self, file: _File, error: Exception) -> None:
        """Keep the error, or raise it."""
        if self.raises:
            raise error
        # A name that is not valid UTF-8 cannot be printed or saved as it is.
        row = (*file, str(error))
        self.rows.append(
            tuple(text.encode("utf-8", "backslashreplace").decode() for text in row)  # type: ignore[arg-type]
        )


def _name_roots(
    paths: _StrPath | Sequence[_StrPath] | Mapping[str, _StrPath],
) -> dict[str, str]:
    """Return the absolute path of each root, by name, after checking them."""
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    if isinstance(paths, Mapping):
        named = [(name, os.path.abspath(path)) for name, path in paths.items()]
    else:
        folders = [os.path.abspath(path) for path in paths]
        named = [(os.path.basename(folder), folder) for folder in folders]
    names = [name for name, _ in named]
    if not named or not all(names) or len(set(names)) < len(names):
        raise ValueError(
            f"The folders need different names, not {names}. Give them as a dict: "
            '{"campaign_1": "/path/of/the/folder"}'
        )
    for name, folder in named:
        if not os.path.isdir(folder):
            raise NotADirectoryError(f"{folder!r} is not a folder")
        for other, parent in named:
            # resolve() follows links: one can lead into another of the folders
            if other != name and Path(folder).resolve().is_relative_to(
                Path(parent).resolve()
            ):
                raise ValueError(
                    f"{folder!r} is inside {parent!r}: its files would be there twice"
                )
    return dict(named)


def _list_files(
    root: str, folder: str, suffixes: tuple[str, ...], recursive: bool, errors: _Errors
) -> Iterable[_File]:
    """Find the audio files of a root. Links to folders are not followed."""
    pending = [""]
    while pending:
        inside = pending.pop()
        try:
            with os.scandir(os.path.join(folder, inside)) as scanned:
                entries = list(scanned)
        except OSError as error:
            path = os.path.join(folder, inside)
            errors.add(_File(root, inside, path), error)
            continue
        for entry in entries:
            # macOS writes a hidden "._name.wav" for each file in an external disk.
            if entry.name.startswith("."):
                continue
            rel_path = f"{inside}/{entry.name}" if inside else entry.name
            try:
                is_folder = entry.is_dir()
            except OSError as error:  # such as a link to itself
                errors.add(_File(root, rel_path, entry.path), error)
                continue
            if is_folder:
                if recursive and not entry.is_symlink():
                    pending.append(rel_path)
            elif entry.name.lower().endswith(suffixes):
                file = _File(root, rel_path, entry.path)
                try:
                    rel_path.encode()
                except UnicodeEncodeError as error:
                    errors.add(file, error)
                else:
                    yield file


def _normalize(*names: str) -> str:
    """Join names in a text that is the same in every computer."""
    # macOS may write the accents of a name in another way than the other systems.
    return unicodedata.normalize("NFC", "\0".join(names))


def _make_id(project: str, file: _File) -> str:
    """Return the same identifier for a file in every computer."""
    data = _normalize(project, file.root, file.rel_path).encode()
    return hashlib.blake2b(data, digest_size=16).hexdigest()


def _read_names(
    files: list[_File], project: str, parser: FileNameParser, errors: _Errors
) -> tuple[list[str], list[tuple[_File, dict[str, Any]]]]:
    """Return the identifiers of the files with a valid name, and their tags."""
    named: list[tuple[_File, dict[str, Any]]] = []
    by_id: dict[str, _File] = {}
    for file in files:
        try:
            values = parser.parse(file.path)
            start = values.get(schema.START)
            if start is not None and not 1678 <= start.year <= 2261:
                # pandas cannot have them in nanoseconds, its most common unit.
                raise ValueError(f"{file.path!r} has an impossible year: {start.year}")
            first = by_id.setdefault(_make_id(project, file), file)
            if first is not file:
                raise ValueError(
                    f"{file.path!r} has the same name as {first.path!r}, with the "
                    "accents written in another way. Rename one of them."
                )
        except ValueError as error:
            errors.add(file, error)
        else:
            named.append((file, values))
    return list(by_id), named


def _read_file(path: str, known: tuple | None, read_header: bool) -> tuple:
    """Return the size and the time of a file, and its header if it is not known."""
    status = os.stat(path)
    state = (status.st_size, status.st_mtime_ns)
    if known is not None and known[:2] == state:
        return known
    if not read_header:
        return (*state, None, None, None, None, None)
    try:
        info = soundfile.info(path)
    except soundfile.SoundFileError as error:
        reason = getattr(error, "error_string", error)  # without the path
        raise AudioReadError(f"{path!r} cannot be read: {reason}") from error
    if not info.frames:
        raise AudioReadError(f"{path!r} has no sound")
    # A FLAC header may leave it out: libsndfile then says 2**63 - 1 frames. Three
    # years also refuses damaged headers, before the dates overflow.
    if info.duration > 1e8:
        raise AudioReadError(
            f"{path!r} does not have its duration in the header. Encode it again, or "
            "convert it to WAV, with another program"
        )
    header = (info.duration, info.samplerate, info.channels, info.frames, info.subtype)
    return (*state, *header)


def _read_files(
    files: Sequence[_File], known: Sequence[tuple | None], read_header: bool, n: int
) -> Iterable[tuple | Exception]:
    """Read the files in `n` threads, and return the results in the same order."""

    def read_batch(first: int) -> list[tuple | Exception]:
        results: list[tuple | Exception] = []
        for i in range(first, min(first + _BATCH, len(files))):
            try:
                results.append(_read_file(files[i].path, known[i], read_header))
            except OSError as error:
                results.append(error)
        return results

    executor = ThreadPoolExecutor(n)
    try:
        for results in executor.map(read_batch, range(0, len(files), _BATCH)):
            yield from results
    finally:  # do not read the other files after an error or a Ctrl+C
        executor.shutdown(cancel_futures=True)


def _get_known(catalog: "Catalog") -> dict[str, tuple]:
    """Return what `_read_file` returned for the files of a catalog, by file_id."""
    df = catalog.df[catalog.df[schema.DURATION].notna()]
    times = df[schema.MTIME].dt.as_unit("ns").astype("int64")
    columns = [df[schema.SIZE], times, *(df[name] for name in _HEADER)]
    rows = zip(*(column.tolist() for column in columns), strict=True)
    return dict(zip(df[schema.FILE_ID], rows, strict=True))


def _make_starts(
    values: Sequence[datetime.datetime | None], tz: str | datetime.tzinfo | None
) -> pd.Series:
    """Return the starts in one time zone; NaT where the clock had no such time."""
    aware = np.array([v is not None and v.tzinfo is not None for v in values], bool)
    zoned = pd.Series([v if a else None for v, a in zip(values, aware, strict=True)])
    plain = pd.Series([None if a else v for v, a in zip(values, aware, strict=True)])
    plain = pd.to_datetime(plain).astype("datetime64[us]")
    if tz is None and not aware.any():
        return plain
    if tz is None:
        if plain.notna().any():
            raise ValueError(
                "Only some of the file names have a time zone. Give the one of the "
                "others in `tz`."
            )
        offsets = {value.tzinfo for value in values if value is not None}
        tz = offsets.pop() if len(offsets) == 1 else datetime.UTC
    utc = pd.to_datetime(zoned, utc=True).astype("datetime64[us, UTC]")
    local = plain.dt.tz_localize(tz, ambiguous="NaT", nonexistent="NaT")
    return local.fillna(utc.dt.tz_convert(tz))


def _make_tags(tags: list[dict[str, Any]], types: dict[str, type]) -> pd.DataFrame:
    """Return the tags of the file names, with the same type in the whole column."""
    if not tags:  # pandas finds the types in an example
        row = {tag: t() if t in (int, float, str) else None for tag, t in types.items()}
        return pd.DataFrame([row]).iloc[:0]
    casts = [(tag, t) for tag, t in types.items() if t in (int, float, str)]
    for values in tags:
        for tag, cast in casts:
            if tag in values:
                values[tag] = cast(values[tag])
    df = pd.DataFrame(tags)
    for tag in df:
        if types[tag] is int and df[tag].isna().any():  # in files of another format
            df[tag] = pd.Series([values.get(tag) for values in tags], dtype="Int64")
    return df


def _make_table(
    ids: list[str],
    project: str,
    files: list[_File],
    tags: pd.DataFrame,
    starts: pd.Series,
    rows: list[tuple],
    read_header: bool,
) -> pd.DataFrame:
    """Put together what `scan` read, with the same types for any number of files."""
    df = pd.DataFrame(files, columns=list(_File._fields), dtype=str)
    df.columns = pd.Index([schema.ROOT, schema.REL_PATH, schema.FILE_PATH])
    df.insert(0, schema.FILE_ID, pd.Series(ids, dtype=str))
    df.insert(1, schema.PROJECT, pd.Series([project] * len(df), dtype=str))
    df = pd.concat([df, tags], axis=1)
    read = pd.DataFrame(rows, columns=[schema.SIZE, schema.MTIME, *_HEADER])
    duration = read[schema.DURATION].astype("float64")
    length = pd.to_timedelta((duration * 1e6).round(), unit="us")
    df[schema.START] = starts
    df[schema.END] = starts + length.astype("timedelta64[us]")
    df[schema.DURATION] = duration
    # Without the headers, only the type with a capital letter has missing values.
    integer = "int64" if read_header else "Int64"
    for name in (schema.SAMPLE_RATE, schema.CHANNELS, schema.FRAMES):
        df[name] = read[name].astype(integer)
    df[schema.SUBTYPE] = read[schema.SUBTYPE].astype("str" if read_header else object)
    df[schema.SIZE] = read[schema.SIZE].astype("int64")
    times = read[schema.MTIME].astype("int64")
    df[schema.MTIME] = pd.to_datetime(times, unit="ns", utc=True)
    return df


@dataclass(repr=False)
class Catalog:
    """
    The recordings of a project, with one row per file.

    :func:`scan` and :func:`read_catalog` return it.

    Attributes
    ----------
    df : pandas.DataFrame
        The recordings. See :func:`scan` for the columns.
    errors : pandas.DataFrame
        The files that are not in `df`, with the columns ``root``, ``rel_path``,
        ``file_path`` and ``error``, the reason.

    See Also
    --------
    scan : Make a catalog from folders of recordings.

    Examples
    --------
    >>> from maui import catalog, testing
    >>> df = testing.make_synthetic_dataset("synthetic", n_files=3, gaps=[2])
    >>> catalog.scan("synthetic", "LEEC_FILE_FORMAT")
    Catalog(3 files, 0 errors)
    """

    df: pd.DataFrame
    errors: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=_ERROR_COLUMNS, dtype=str)
    )

    def __repr__(self) -> str:
        """Return the number of files, not the whole tables."""
        return f"Catalog({len(self.df)} files, {len(self.errors)} errors)"

    def to_parquet(self, path: _StrPath) -> None:
        """
        Save the catalog, with its errors, in a Parquet file.

        Any program that reads Parquet can open the file. An existing file is
        replaced only when the new one is complete.

        Parameters
        ----------
        path : str or path-like
            The file to write.

        See Also
        --------
        read_catalog : Read the file.
        """
        table = pa.Table.from_pandas(self.df, preserve_index=False)
        content = {"version": _VERSION, "errors": self.errors.to_dict("records")}
        metadata = {**(table.schema.metadata or {}), _METADATA_KEY: json.dumps(content)}
        # A different name for each call, so that two of them do not mix. It is
        # short, because the longest name that `path` can have is a valid one.
        temporary = Path(path).with_name(f".maui-{uuid.uuid4().hex}.tmp")
        try:
            pq.write_table(table.replace_schema_metadata(metadata), temporary)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def coverage(
        self, by: str | Sequence[str], tolerance: str | float | pd.Timedelta = "1s"
    ) -> pd.DataFrame:
        """
        Find when each recorder was recording, its gaps and its overlaps.

        Parameters
        ----------
        by : str or sequence of str
            The columns that tell one recorder from another, such as ``"site"``
            or ``["site", "channel"]``. An empty list is for one recorder only.
        tolerance : str, float or pandas.Timedelta, default "1s"
            Gaps and overlaps up to this duration are ignored. A number is in
            seconds. File names have whole seconds, so most recordings that
            follow each other have a small gap or overlap.

        Returns
        -------
        pandas.DataFrame
            One row per period, by recorder and then by time, with the columns of
            `by` and:

            - ``kind``: ``"recording"``, a period without gaps; ``"gap"``, the
              time between two of them; or ``"overlap"``, the time in which a
              file repeats the ones before it;
            - ``start`` and ``end``;
            - ``duration``, in seconds.

        Raises
        ------
        SchemaError
            If the catalog does not have one of the columns.
        ValueError
            If `tolerance` is negative, or `by` has the name of a column of the
            result, such as ``"kind"``.

        Warns
        -----
        MauiWarning
            If some files have no start or no duration. They are ignored.

        Examples
        --------
        >>> from maui import catalog, testing
        >>> df = testing.make_synthetic_dataset(
        ...     "synthetic_gap", n_files=3, duration=5, gaps=[2]
        ... )
        >>> cat = catalog.scan("synthetic_gap", "LEEC_FILE_FORMAT")
        >>> cat.coverage("site")[["site", "kind", "duration"]]
            site       kind  duration
        0  SITE1  recording      10.0
        1  SITE1        gap       5.0
        2  SITE1  recording       5.0
        """
        keys = [by] if isinstance(by, str) else list(by)
        results = ["kind", schema.START, schema.END, schema.DURATION]
        if taken := set(keys) & set(results):
            raise ValueError(
                f"`by` cannot have {sorted(taken)}: the result has columns with these "
                "names. Rename them in the `df` of the catalog."
            )
        schema._require_columns(self.df, [*keys, schema.START, schema.END])
        unit = "s" if isinstance(tolerance, numbers.Real) else None
        allowed = pd.Timedelta(tolerance, unit=unit)
        if not allowed >= pd.Timedelta(0):
            raise ValueError(f"tolerance cannot be negative: {tolerance!r}")

        table = self.df[[*keys, schema.START, schema.END]].copy()
        valid = table[[schema.START, schema.END]].notna().all(axis=1)
        if not valid.all():
            warnings.warn(
                f"{(~valid).sum()} of {len(table)} files have no start or no duration. "
                "They are not in the coverage.",
                MauiWarning,
                stacklevel=2,
            )
        table = table[valid].reset_index(drop=True)
        recorder = (
            table.groupby(keys, dropna=False).ngroup()
            if keys
            else pd.Series(0, table.index)
        )
        order = pd.DataFrame({"recorder": recorder, "start": table[schema.START]})
        order = order.sort_values(["recorder", "start"], kind="stable").index
        table, recorder = table.loc[order], recorder.loc[order]
        start, end = table[schema.START], table[schema.END]

        # Until when the files before this one record.
        until = end.groupby(recorder).cummax().groupby(recorder).shift()
        is_gap = start - until > allowed
        both = end.where(end < until, until)  # the end of the overlap
        is_overlap = both - start > allowed
        is_first = until.isna() | is_gap
        last = end.groupby(is_first.cumsum()).transform("max")

        periods = pd.concat(
            [
                table.assign(**{"kind": kind, schema.START: since, schema.END: to})[
                    rows
                ]
                for kind, since, to, rows in (
                    ("gap", until, start, is_gap),
                    ("recording", start, last, is_first),
                    ("overlap", start, both, is_overlap),
                )
            ]
        )
        seconds = (periods[schema.END] - periods[schema.START]).dt.total_seconds()
        periods[schema.DURATION] = seconds
        # Not in `periods`, where a key may have the same name.
        order = pd.DataFrame(
            {"recorder": recorder.loc[periods.index], "start": periods[schema.START]}
        ).reset_index(drop=True)
        order = order.sort_values(["recorder", "start"], kind="stable").index
        return periods[[*keys, *results]].iloc[order].reset_index(drop=True)


def read_catalog(
    path: _StrPath, roots: Mapping[str, _StrPath] | None = None
) -> Catalog:
    """
    Read a catalog that :meth:`Catalog.to_parquet` saved.

    Parameters
    ----------
    path : str or path-like
        The Parquet file.
    roots : mapping of str to path-like, optional
        Where the folders are in this computer, by the name in the column
        ``root``. By default, they are where they were in the scan.

    Returns
    -------
    Catalog
        The catalog, with its errors.

    Raises
    ------
    SchemaError
        If the file is not a catalog, or is from a newer version of maui.

    Warns
    -----
    MauiWarning
        If `roots` has a name without files in the catalog: a wrong name, or a
        folder that was empty.

    See Also
    --------
    scan : Make a catalog from folders of recordings.

    Examples
    --------
    >>> from maui import catalog
    >>> cat = catalog.read_catalog(
    ...     "catalog.parquet", roots={"campaign_1": "/mnt/server/campaign_1"}
    ... )  # doctest: +SKIP
    """
    # Not read_table, which adds columns when a folder is called "name=value".
    with pq.ParquetFile(path) as file:
        table = file.read()
    metadata = (table.schema.metadata or {}).get(_METADATA_KEY)
    if metadata is None:
        raise SchemaError(f"{os.fspath(path)!r} is not a catalog of maui")
    content = json.loads(metadata)
    if content["version"] > _VERSION:
        raise SchemaError(
            f"{os.fspath(path)!r} is from a newer version of maui. Update maui to "
            "read it."
        )
    df = table.to_pandas()
    errors = pd.DataFrame(content["errors"], columns=_ERROR_COLUMNS, dtype=str)
    for name, folder in (roots or {}).items():
        found = False
        for rows in (df, errors):
            here = rows[schema.ROOT] == name
            found = found or here.any()
            rows.loc[here, schema.FILE_PATH] = [
                _join(os.path.abspath(folder), rel_path)
                for rel_path in rows.loc[here, schema.REL_PATH]
            ]
        if not found:
            warnings.warn(
                f"No file of the catalog is in the root {name!r}. They are in: "
                f"{sorted(df[schema.ROOT].unique())}",
                MauiWarning,
                stacklevel=2,
            )
    return Catalog(df, errors)


def _join(folder: str, rel_path: str) -> str:
    """Return the path of a file of a root in this computer."""
    return os.path.join(folder, *rel_path.split("/"))


def scan(
    paths: _StrPath | Sequence[_StrPath] | Mapping[str, _StrPath],
    format_name: str = "auto",
    *,
    format_file: _StrPath | None = None,
    project: str = "",
    tz: str | datetime.tzinfo | None = None,
    existing: Catalog | _StrPath | None = None,
    extensions: Collection[str] = ("wav", "flac", "ogg", "mp3"),
    recursive: bool = True,
    read_header: bool = True,
    sample_frac: float | None = None,
    seed: int | None = None,
    on_error: Literal["collect", "raise"] = "collect",
    n_threads: int = 16,
) -> Catalog:
    """
    List the recordings in folders, with the metadata of their names and headers.

    The sound is not read, so the scan is fast. Hidden files and folders are
    ignored, and links to folders are not followed.

    Parameters
    ----------
    paths : path-like, sequence of path-like, or mapping of str to path-like
        The folders. The name of each one identifies its files together with the
        path inside it, so it must not change when the files go to another disk
        or computer. By default, it is the last part of the path. Use a mapping to
        choose it: ``{"campaign_1": "/media/disk/audio"}``.
    format_name : str, default "auto"
        Format of the file names, one of :func:`maui.formats.list_formats`. With
        "auto", each name is tried with every format.
    format_file : str or path-like, optional
        A YAML file with your own formats.
    project : str, default ""
        Name of the project, to put the catalogs of several projects together.
    tz : str or datetime.tzinfo, optional
        Time zone of the clock of the recorders, such as ``"UTC"``, which
        AudioMoth uses by default, or ``"-03:00"``. Without it, the times have no
        time zone, unless the file names have one. Most recorders do not follow
        the daylight saving time, so prefer a fixed difference to UTC to the name
        of a place.
    existing : Catalog or path-like, optional
        An earlier catalog of the same folders. Only the new files, and the ones
        whose size or time changed, are opened. If the file does not exist, all
        the recordings are read.
    extensions : collection of str, default ("wav", "flac", "ogg", "mp3")
        Extensions of the audio files. Upper and lower case are the same.
    recursive : bool, default True
        Whether to look in the folders inside each folder.
    read_header : bool, default True
        Whether to open each file, for its duration and format.
    sample_frac : float, optional
        Fraction of the files to use, between 0 and 1, chosen at random.
    seed : int, optional
        Seed of the random choice. The same seed gives the same files.
    on_error : {"collect", "raise"}, default "collect"
        What to do with a file that cannot be read, or whose name does not follow
        the format: put it in ``errors`` and continue, or raise the error.
    n_threads : int, default 16
        Number of files to open at the same time.

    Returns
    -------
    Catalog
        The recordings, in ``df``, and the files that were left out, in
        ``errors``. The columns of ``df`` are:

        - ``file_id``, ``project``, ``root`` and ``rel_path``, which identify the
          file, and ``file_path``, where it is in this computer;
        - one for each tag of the file name format, such as ``site``. With "auto",
          they are the tags of the formats of the files, and a tag that is a number
          in one format and text in another is text;
        - ``start`` and ``end`` of the recording, and ``duration``, in seconds;
        - ``sample_rate``, in Hz, ``channels``, ``frames`` and ``subtype``;
        - ``size``, in bytes, and ``mtime``, of the file.

    Raises
    ------
    NotADirectoryError
        If a folder does not exist.
    ValueError
        If an argument is not valid, two folders have the same name, or one is
        inside another.
    FileNameFormatError
        If there is no format with this name. With ``on_error="raise"``, also if a
        file name does not follow the format.
    AudioReadError
        With ``on_error="raise"``, if a file is not valid or has no sound.

    Warns
    -----
    MauiWarning
        If there are no audio files, or some of them were left out.

    See Also
    --------
    read_catalog : Read a catalog that was saved.
    maui.formats.list_formats : The names of the formats.

    Notes
    -----
    The header of a FLAC or MP3 file that was cut still has the original
    duration. In a WAV file, the duration is the one of the sound in the file.

    Examples
    --------
    Scan a folder, and save the catalog. The next time, this only opens the new
    files:

    >>> from maui import catalog, testing
    >>> df = testing.make_synthetic_dataset("synthetic_scan", n_files=3)
    >>> cat = catalog.scan(
    ...     "synthetic_scan", "LEEC_FILE_FORMAT", existing="catalog.parquet"
    ... )
    >>> cat.to_parquet("catalog.parquet")
    >>> cat.df[["site", "start", "duration"]]
        site               start  duration
    0  SITE1 2024-01-01 00:00:00       1.0
    1  SITE1 2024-01-01 00:00:01       1.0
    2  SITE1 2024-01-01 00:00:02       1.0
    """
    if on_error not in ("collect", "raise"):
        raise ValueError(f'on_error must be "collect" or "raise", not {on_error!r}')
    if sample_frac is not None and not 0 < sample_frac <= 1:
        raise ValueError(f"sample_frac must be between 0 and 1, not {sample_frac!r}")
    pd.Timestamp(0, tz=tz)  # an unknown time zone fails here, not after the scan
    roots = _name_roots(paths)
    parser = FileNameParser(format_name, format_file)
    if existing is not None and not isinstance(existing, Catalog):
        existing = read_catalog(existing) if os.path.exists(existing) else None

    if isinstance(extensions, str):
        extensions = [extensions]
    suffixes = tuple(f".{item.lower().lstrip('.')}" for item in extensions)
    errors = _Errors(on_error)
    files = [
        file
        for root, folder in roots.items()
        for file in _list_files(root, folder, suffixes, recursive, errors)
    ]
    # The same order in every computer, so that `seed` chooses the same files
    files.sort(key=lambda file: (_normalize(file.root, file.rel_path), file))
    if sample_frac is not None and files:
        size = max(1, round(sample_frac * len(files)))
        chosen = np.random.default_rng(seed).choice(len(files), size, replace=False)
        files = [files[i] for i in sorted(chosen)]
    total = len(files)

    ids, named = _read_names(files, project, parser, errors)
    clocks = [values.pop(schema.START, None) for _, values in named]
    starts = _make_starts(clocks, tz)
    known = _get_known(existing) if existing is not None else {}
    results = _read_files(
        [file for file, _ in named], [known.get(i) for i in ids], read_header, n_threads
    )
    rows, used = [], []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            errors.add(named[i][0], result)
        elif clocks[i] is not None and pd.isna(starts[i]):
            message = (
                f"{clocks[i]} does not exist, or exists twice, in the time zone {tz}, "
                "because of the daylight saving time. If the recorder does not follow "
                "it, give the difference to UTC in `tz`, such as '-03:00'."
            )
            errors.add(named[i][0], ValueError(message))
        else:
            rows.append(result)
            used.append(i)

    df = _make_table(
        [ids[i] for i in used],
        project,
        [named[i][0] for i in used],
        _make_tags([named[i][1] for i in used], parser._get_types()),
        starts.iloc[used].reset_index(drop=True),
        rows,
        read_header,
    )
    if not total and not errors.rows:
        warnings.warn(
            f"There are no {', '.join(suffixes)} files in {list(roots.values())}",
            MauiWarning,
            stacklevel=2,
        )
    if errors.rows:
        warnings.warn(
            f"{len(errors.rows)} files or folders were left out. They are in the "
            f"`errors` of the catalog. The first one: {errors.rows[0][-1]}",
            MauiWarning,
            stacklevel=2,
        )
    return Catalog(df, pd.DataFrame(errors.rows, columns=_ERROR_COLUMNS, dtype=str))
