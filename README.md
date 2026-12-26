    
# maui-software

![maui-softwre logo](maui/data/logo/color_logo_no_background.png "maui-software logo")

**maui-software** is an open-source Python package to visualize eco-acoustic data. This work intends to help ecology specialists to perform data analysis with no need to implement visualizations, enabling faster analysis.

[![Project Status: Active – The project has reached a stable, usable state and is being actively developed.](https://www.repostatus.org/badges/latest/wip.svg)](https://www.repostatus.org/#active)
[![Codacy Badge](https://app.codacy.com/project/badge/Grade/2fda82e1f9cd459eb38a78674c544031)](https://app.codacy.com/gh/maui-software/maui-software/dashboard?utm_source=gh&utm_medium=referral&utm_content=&utm_campaign=Badge_grade)
[![Codacy Badge](https://app.codacy.com/project/badge/Coverage/2fda82e1f9cd459eb38a78674c544031)](https://app.codacy.com/gh/maui-software/maui-software/dashboard?utm_source=gh&utm_medium=referral&utm_content=&utm_campaign=Badge_coverage)

# Operating Systems

`maui-software` was tested on the following operating systems:

  - Windows
  - Ubuntu


# Dependencies

  - python = >=3.9,<3.13
  - scikit-maad = ^1.3.0
  - plotly = ^5.16.1
  - tqdm = ^4.66.1
  - fpdf = ^1.7.2
  - audioread = ^3.0.0
  - pandas = >=1.5
  - numpy = >= 1.21
  - kaleido = 0.2.1
  - pyyaml = ^6.0.1
  - matplotlib = ^3.8.3
  - pooch = >=1.8
  - platformdirs = >=3
  - requests = >=2.31
  - pydub = ^0.25.1
  - objgraph = ^3.6.1
  - pyarrow = >=17
  - fastparquet = ^2024.5.0

# Installation

```bash
$ pip install maui-software
```

We recommend Python 3.11 or later. On Python 3.9 and 3.10, the latest Pillow
releases (installed through matplotlib) do not include the fixes for several
published security advisories, four of them critical, and on Python 3.9 the
latest pyarrow does not include the fix for GHSA-rgxp-2hwp-jwgg. maui still
supports those versions in 0.2.x.

# Quick Start

To use `maui-software`, one must have a single audio file or, preferably, a set of audio files and load them as follows:

```python
from maui import io
audio_dir = 'PATH_TO_DIRECTORY'
df = io.get_audio_info(audio_dir, format_name="LEEC_FILE_FORMAT", store_duration=True)

df
```

`format_name` names the file name format that maui reads the metadata from.
`LEEC_FILE_FORMAT` (for example `LEEC40__0__20170110_213900_br.wav`) comes with
maui; for other names, describe the format in a YAML file and pass it as
`format_file_path`. `perc_sample` (between 0 and 1) loads a random fraction of
the files.

# Sample data

`samples.get_audio_sample("leec")` downloads 120 one-minute recordings from
LEEC (375 MB) the first time and keeps them in a cache: the `MAUI_CACHE_DIR`
environment variable, or the user cache directory (`~/.cache/maui` on Linux).
If you use them, cite the LEEC dataset: see the
[samples-v1 release](https://github.com/maui-software/maui-software/releases/tag/samples-v1).

`samples.get_xc_data(query, extract_path, key=...)` downloads recordings from
[Xeno-canto](https://xeno-canto.org). Its API (version 3) needs a **personal
API key**, which registered xeno-canto.org users find on their
[account page](https://xeno-canto.org/account).
Pass it as `key=` or set the `XENO_CANTO_API_KEY` environment variable:

```python
from maui import samples
df = samples.get_xc_data({"gen": "Pitangus", "cnt": "brazil"}, "./xc_data")
```

The key is personal: do not share it or commit it. maui does not write it to
logs, warnings, error messages or files.

# Acknowledgements

Special thanks to the spatial ecology and conservation laboratory
(LEEC, in portuguese) at São Paulo State University (UNESP, in portuguese)
for the data set provided and expert support.

Also, `maui-software` uses `scikit-maad` to calculate
acoustic indices and spectrograms from audio. 
We finally acknowledge the financial support of FAPESP
(The State of São Paulo Research Foundation) Grant # 2021/08322-3.
