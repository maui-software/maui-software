.. maui-software documentation master file, created by
   sphinx-quickstart on Mon Sep 11 20:30:08 2023.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

.. image:: ../../maui/data/logo/color_logo_no_background.svg
   :width: 600
   :alt: maui-software logo
   :align: center

Acoustic Ecology Visualization
==============================

**maui-software** maui-software is an open-source Python package to visualize eco-acoustic data. This work intends to help ecology specialists to perform data analysis with no need to implement visualizations, enabling faster analysis.


.. toctree::
   :caption: Documentation
   :maxdepth: 1
   
   maui.acoustic_indices
   maui.eda
   maui.io
   maui.formats
   maui.visualizations
   maui.samples
   maui.utils
   maui.schema
   maui.errors
   maui.testing

.. toctree::
   :caption: Example Gallery
   :maxdepth: 1
   
   example_gallery

Operating Systems
=================

``maui-software`` was tested on the following operating systems:

* Windows
* Ubuntu

Dependencies
============

* python = >=3.11
* scikit-maad = >=1.5
* scipy = >=1.13
* plotly = >=6.1.1
* tqdm = >=4.66.1
* fpdf = >=1.7.2
* audioread = >=3.1
* pandas = >=2.2
* numpy = >=2.0
* pyyaml = >=6.0.1
* pooch = >=1.8
* platformdirs = >=3
* requests = >=2.31
* python-dateutil = >=2.8.2
* pyarrow = >=17
* dask = >=2026.1
* distributed = >=2026.1


Installation
============

``maui-software`` is available in PyPi and cand installed as following::

   pip install maui-software

The PDF report (``eda.export_file_names_summary_pdf_leec``) also needs the
``report`` extra and Google Chrome or Chromium. If you do not have Chrome, the
second command installs one::

   pip install "maui-software[report]"
   plotly_get_chrome


Quick Start
===========

To use ``maui-software``, one must have a single audio file or, preferably, a set of audio files and load them as follows::

   from maui import io
   audio_dir = 'PATH_TO_DIRECTORY'
   df = io.get_audio_info(audio_dir, format_name="LEEC_FILE_FORMAT", store_duration=True)
   df

``format_name`` names the file name format that maui reads the metadata from.
``LEEC_FILE_FORMAT`` (for example ``LEEC40__0__20170110_213900_br.wav``) comes
with maui; for other names, describe the format in a YAML file and pass it as
``format_file_path``. ``perc_sample`` (between 0 and 1) loads a random fraction
of the files.

Acknowledgements
================

Special thanks to the spatial ecology and conservation laboratory (LEEC, in portuguese) at São Paulo State University (UNESP, in portuguese) for the data set provided and expert support.

Also, `maui-software` uses `scikit-maad` to calculates acoustic indices and spectrograms from audio. We finally acknowledge the financial support of FAPESP (The State of São Paulo Research Foundation) Grant # 2021/08322-3.


Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
