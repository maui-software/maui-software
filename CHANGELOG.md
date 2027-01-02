# Changelog

All notable changes to maui-software are documented in this file. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the
project uses [Semantic Versioning](https://semver.org/). While the version is
0.x, a release with incompatible changes raises the minor version.

Releases before 0.2.8 have no notes; see the
[GitHub releases](https://github.com/maui-software/maui-software/releases).

## [Unreleased]

### Breaking

- maui needs Python 3.11 or later. The last version for Python 3.9 and 3.10 is
  0.2.8.
- `utils.get_blu_grn_palette` is removed. maui did not use it. To keep the same
  colormap, call matplotlib directly:
  `LinearSegmentedColormap.from_list("BluGrn", ["#0000FF", "#00FF00"])`.

- `io.get_audio_info` applies the type of each tag: with `LEEC_FILE_FORMAT`,
  `channel` is an integer, and `date` and `time` are dates and times instead of
  text. There is also a `site` column, equal to `landscape`.
- A file whose name does not follow the format makes `io.get_audio_info` raise a
  `FileNameFormatError` with the name of the file. Before, it failed with a
  `TypeError`, or accepted the name when it only had extra text at the end.
- In your own format files, everything in `file_name_format` that is not a tag
  is literal text, no longer part of a regular expression.
- The radar, histogram, violin, spectrogram, diel and polar bar plots raise
  `ValueError` for invalid arguments: `SchemaError` for a column that the
  DataFrame does not have, and `CategoryLimitError` for more than two grouping
  columns in the radar plot. They were `AssertionError`, `AttributeError`,
  `IndexError` or a plain `Exception`.
- The plots of `maui.eda` raise a `SchemaError`, a `ValueError`, for a column
  that the DataFrame does not have. Some raised `KeyError`.
- The PDF reports of `maui.eda` need the `report` extra
  (`pip install "maui-software[report]"`) and Google Chrome or Chromium. Without
  Chrome, the `plotly_get_chrome` command installs one. kaleido, which exports
  the images, is no longer installed by default and no longer bundles a browser.

- In your own format files, a tag cannot be called `file_id`, `project`, `root`,
  `rel_path`, `frames`, `subtype`, `size` or `mtime`, which are columns of the
  catalog.

### Added

- `maui.catalog` lists the recordings of a project. `catalog.scan` looks in
  folders inside folders, for WAV, FLAC, OGG and MP3 files in upper or lower
  case, and reads the name and the header of each one. A file with a problem
  does not stop it: it goes to the `errors` of the catalog, with the reason. The
  catalog can be saved as Parquet, updated by opening only the new files, and
  moved to another computer.
- `Catalog.coverage` finds the gaps and the overlaps of each recorder, with a
  tolerance.
- `maui.audio` reads recordings of any duration in windows of time, with only
  one window in the memory. `audio.iter_windows` reads WAV, FLAC, OGG and MP3,
  from any channel or the mean of them, at the sample rate that you choose. The
  windows can follow the clock, so that the ones of different recorders are at
  the same times. A file that was cut gives a warning.
- `audio.export_segments` saves the windows as WAV files, for other programs.
- The formats of file names can have a time zone, with `%z` in the
  `time_format`.
- `maui.formats` reads metadata from file names. It knows the names of AudioMoth
  and Song Meter recorders, besides LEEC, and `format_name="auto"` recognizes
  which one a file has. `formats.list_formats()` lists the formats, and the
  documentation has a guide to write your own.
- `eda.summary_report` writes a report on any set of recordings, whatever the
  format of the file names: an HTML page with interactive plots, or a PDF. You
  choose the categories, the title and the logo.
- `eda.stacked_bar_analysis` and `eda.daily_distribution_analysis` accept `None`
  as the category, for bars without divisions.
- `eda.card_summary` has the arguments `date_column` and `duration_column`, and
  `eda.duration_distribution` has `duration_column`, for tables with other
  column names.
- Support for Python 3.13 and 3.14.
- `CITATION.cff`: GitHub shows how to cite maui.
- The `docs` and `report` extras.
- `maui.testing.make_synthetic_dataset` writes a small dataset of synthetic
  recordings, with gaps, unreadable files and several sites if you ask for them.
  Use it to try maui without a download, in tests and in bug reports.
- `maui.errors`: every exception that maui defines is now a `MauiError`, and a
  standard one too, such as `ValueError`. The warnings are `MauiWarning`, a
  `UserWarning`. `samples.XenoCantoKeyError` and `samples.XenoCantoError` are
  the same classes and still work.
- `maui.schema`: names for the columns that maui uses, and `UNITS`, the time
  units of the false-color spectrograms with their durations in seconds.
- `dask` and `distributed` as dependencies, for the computation engine planned
  for 0.3.0.

### Deprecated

- `eda.export_file_names_summary_pdf_leec`: use `eda.summary_report` with
  `categories=["landscape", "environment"]` and `format="pdf"`. The old function
  still works and emits a `DeprecationWarning`.

### Changed

- The PDF reports use fpdf2, in the `report` extra, instead of the abandoned
  fpdf, which is no longer a dependency. Both install the same `fpdf` module, so
  if you have fpdf from an earlier version of maui, remove it first:
  `pip uninstall fpdf`.
- In your own format files, the tags of `file_name_format` go between braces:
  `{site}_{date}`. Files without braces still work, with a warning that shows
  the new text.
- `io.get_audio_info` builds `timestamp_init` for any format with a date and a
  time, and always calls `date_time_func` when you give one. The function
  receives values with their types applied.
- `io.get_audio_info` reads the format once, not once per file: the names of a
  million files take seconds instead of minutes.
- maui reads the duration of the recordings with soundfile instead of audioread,
  which is no longer a dependency. M4A and AAC files, which audioread read when
  FFmpeg was installed, must be converted to WAV or FLAC.
- The dependencies have lower bounds only, so maui installs next to newer
  versions of them. The minimum versions are now numpy 2.0, pandas 2.2, plotly
  6.1.1 and scikit-maad 1.5.
- maui supports plotly 7.
- `eda.daily_distribution_analysis` returns a figure with bars that are already
  counted, not a histogram with one value per file.
- `eda.duration_distribution` no longer draws a mark for each file under the
  plot, and lets plotly choose the width of the bins. The y axis is labelled
  "Probability density", which is what it always showed.

- The false-color functions raise `ValueError` for an unknown unit, and
  `utils.false_color_spectrogram_prepare_dataset` raises `ContiguityError` for
  overlaps and gaps. Both were a plain `Exception`.
- The radar plot shows the indices in the order you give them, not in
  alphabetical order.
- The warnings of `eda.daily_distribution_analysis` and of the radar, violin,
  diel and polar bar plots point to the line that called maui, not to a line
  inside it.

- `visualizations.diel_plot` needs clear times, such as `09:00`, `21:30:00`,
  `9am` or `9:30 PM`. It leaves out the rows with other times, with a warning.
  Before, one invalid time stopped it, and `9` was midnight.
- `visualizations.diel_plot` accepts `None` as `duration_col`, which only served
  for a warning.
- `visualizations.spectrogram_plot` labels the axes and the color bar with their
  units.

### Fixed

- `eda.heatmap_analysis` draws `x_axis` on the horizontal axis and `y_axis` on
  the vertical one. They were swapped. It also works without a `file_path`
  column and with mixed types, and its title is in English.
- `eda.daily_distribution_analysis` has one bar per day. When some days had no
  recordings, a bar could cover several days. It no longer changes your
  DataFrame.
- `eda.card_summary` works when other columns have arrays, such as indices per
  frequency bin. It counts days, not timestamps, when the dates have a time.
- The heatmap, bar and box plots of `maui.eda` show the rows without a category
  as "(missing)". They left them out with no warning.
- `visualizations.polar_bar_plot` puts each date in the same place in every
  year. In leap years, the dates from 29 February on were one day off.
- The axis of `visualizations.polar_bar_plot` reaches the sum of the categories
  of a day. The bars were cut when a day had more than one category.
- `visualizations.polar_bar_plot` accepts dates with a time as text, and shows
  rows without a category as "(missing)". It dropped the former, and failed with
  the latter.
- `visualizations.diel_plot` shows the whole day, in order, and leaves the days
  without recordings blank. The times were in the order in which they appeared.
- `visualizations.diel_plot` makes bins of the same size when `time_bin_size`
  does not divide an hour. With 45 minutes, they had 45 and 15 minutes in turn.
- `visualizations.diel_plot` accepts the `time` column of `io.get_audio_info`,
  and timestamps for the date and the time. It no longer changes your DataFrame,
  and a million rows take about a second.
- `visualizations.spectrogram_plot` explains what is wrong when the recording is
  too short for `nperseg`, or `noverlap` is not smaller than it. They were an
  `IndexError` and a `ZeroDivisionError`.
- `visualizations.parallel_coordinates_plot` shows missing values of `color_col`
  as a gray category, instead of moving the colors of the others. Booleans are
  categories too, and the function no longer adds a column to your DataFrame.
- The radar, histogram and violin plots show the rows without a group as a group
  named "(missing)". The radar plot failed with an `IndexError`, and the others
  left them out.
- `visualizations.indices_radar_plot` shows an index with the same value in all
  the rows as 0, instead of leaving it out, and no longer copies the columns it
  does not use.
- `visualizations.indices_histogram_plot` with `group_by` names each legend
  entry after its group, not after the index.
- `visualizations.indices_violin_plot` gives groups with numbers as names one
  place each on the axis, instead of placing them by their value.
- The PDF report no longer hangs on Windows. The cause was kaleido 0.2.1.
- `eda.duration_distribution` no longer fails when all the files have the same
  duration, or when a duration is missing.

### Removed

- The `fastparquet`, `matplotlib`, `objgraph`, `pydub` and `python-dateutil`
  dependencies. maui does not use them; matplotlib is still installed by
  scikit-maad, and python-dateutil by pandas.

## [0.2.8] - 2026-12-26

A hotfix release: 0.2.7 does not import on a clean Python 3.12 environment, and
several functions fail with their default arguments.

### Breaking

- `samples.get_xc_data` uses the Xeno-canto API version 3, because version 2 no
  longer works. Version 3 needs a personal API key, found on the
  [xeno-canto.org account page](https://xeno-canto.org/account): pass it as
  `key=` or set the `XENO_CANTO_API_KEY` environment variable. Queries use the
  API's tags (for example `{"gen": "Pitangus", "cnt": "brazil"}`); the old list
  of accepted query keys is gone, and the API rejects unknown tags.
- `samples.get_audio_sample("leec")` downloads the sample once into a cache
  (`MAUI_CACHE_DIR`, or the user cache directory such as `~/.cache/maui`) and
  checks its SHA-256 hash, instead of downloading it from Google Drive into the
  installed package. It raises `ValueError` for an unknown dataset.
- `visualizations.spectrogram_plot` rejects `mode="mean"`. scikit-maad has no
  such mode, so it never worked. The modes are `psd` (the new default),
  `amplitude` and `complex`.

### Added

- `eda.stacked_bar_analysis`, the new name of `eda.histogram_analysis`.
- `samples.XenoCantoKeyError`, raised when no Xeno-canto key is given or the API
  rejects it, and `samples.XenoCantoError`, raised for other API errors. The key
  never appears in logs, warnings or error messages.

### Deprecated

- `eda.histogram_analysis`: use `eda.stacked_bar_analysis`. The old name still
  works and emits a `DeprecationWarning`.

### Fixed

- `import maui.eda` no longer needs `setuptools` (`pkg_resources`), so maui
  imports on a clean Python 3.12 environment. The LEEC PDF report
  (`eda.export_file_names_summary_pdf_leec`) works again.
- `acoustic_indices.calculate_acoustic_indices`:
  - a file that cannot be read gets a row of missing values and a warning,
    instead of stopping the whole run;
  - the index columns keep their numeric types;
  - with `parallel=True`, a worker that dies (for example out of memory) no
    longer hangs the run or leaves processes behind, and two runs at the same
    time do not share temporary files.
- File name metadata: tags are matched by name, so a format whose tags are not
  in the template's order, or whose regex contains another tag's name, gets the
  right values.
- `visualizations.spectrogram_plot` runs with its default arguments, accepts the
  documented `amplitude` mode and keeps the `fig_size` it is given.
- `visualizations.diel_plot` with `agg_type="stddev"` or `"var"` works, and
  every aggregation uses only the plotted column.
- `visualizations.polar_bar_plot`: the angle of each day is its fraction of the
  year (the day of the year used to be read as degrees, so days 361 to 366
  overlapped days 1 to 6), the month ticks are on the first day of each month,
  days without data no longer add a category "0", and the categories use
  plotly's qualitative palette.
- `visualizations.parallel_coordinates_plot` colors a text column by category
  with pandas 3, whose strings are no longer of the `object` type.
- `samples.get_xc_data` returns `None` in `local_file_path` for a failed
  download with pandas 3 too.

### Removed

- The `gdown` dependency.
- Test data, logos, notebook checkpoints and bytecode from the wheel, which went
  from 20 MB to under 0.1 MB.

### Security

- `pyarrow` is no longer capped below 18, so pip can install a version with the
  fix for GHSA-rgxp-2hwp-jwgg (23.0.1 or later).
- We recommend Python 3.11 or later. On Python 3.9 and 3.10, the latest Pillow
  releases (installed through matplotlib) do not include the fixes for several
  published security advisories, four of them critical. On Python 3.9, the
  latest pyarrow does not include the fix above.

[0.2.8]: https://github.com/maui-software/maui-software/compare/v0.2.7...v0.2.8
