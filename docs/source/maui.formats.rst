File name formats
=================

Recorders and projects write the site, the date and other metadata in the name
of each audio file. A *format* tells maui how to read them.

maui comes with three formats:

.. list-table::
   :header-rows: 1

   * - Format
     - Names
     - Example
   * - ``LEEC_FILE_FORMAT``
     - ``{landscape}__{channel}__{date}_{time}_{environment}``
     - LEEC40__0__20240131_053000_br.wav
   * - ``AUDIOMOTH``
     - ``{date}_{time}``
     - 20240131_053000.WAV
   * - ``SONG_METER``
     - ``{site}_{date}_{time}``
     - SMA01234_20240131_053000.wav

If you do not know which one your files have, use ``"auto"``. It tries each
format, in this order:

.. code-block:: python

    from maui import formats

    parser = formats.FileNameParser("auto")
    parser.parse("SMA01234_20240131_053000.wav")

    # The same format names work here:
    # catalog.scan("recordings", format_name="auto")


Write your own format
---------------------

If your names are different, describe them in a YAML file. For example, this
file, ``my_formats.yaml``, reads names such as ``P-07.rec3.2024-01-31T0530.wav``:

.. code-block:: yaml

    formats:
      - format_name: MY_FORMAT
        file_name_format: "{plot}.rec{recorder}.{date}T{time}"
        file_extension: [wav, flac]
        metadata_tag_info:
          plot:
            type: String
            format: 'P-\d+'
            alias: site
          recorder:
            type: Integer
            format: '\d+'
          date:
            type: Date
            format: '\d{4}-\d{2}-\d{2}'
            date_format: YYYY-MM-DD
          time:
            type: Time
            format: '\d{4}'
            time_format: hhmm

Then give the file to maui:

.. code-block:: python

    parser = formats.FileNameParser("MY_FORMAT", "my_formats.yaml")
    parser.parse("P-07.rec3.2024-01-31T0530.wav")

    # Or, for a directory:
    # catalog.scan("recordings", "MY_FORMAT", format_file="my_formats.yaml")

In ``file_name_format``, each tag goes between braces, and everything else is
matched as it is. The whole name has to match, without the extension.

Each tag in ``metadata_tag_info`` has:

``format`` (required)
    A regular expression for the text of the tag. Write it between single
    quotes, so that YAML keeps the backslashes.

``type``
    ``String`` (the default), ``Integer``, ``Float``, ``Date`` or ``Time``.
    ``Integer`` drops zeros on the left: use ``String`` for codes such as
    ``007``.

``date_format`` and ``time_format``
    How the text of a ``Date`` or a ``Time`` is written, with ``YYYY`` or
    ``YY``, ``MM`` and ``DD``, and with ``hh``, ``mm`` and ``ss``. For anything
    else, use the codes of Python, such as ``%b`` for ``Jan``, or ``%z`` for
    a time zone such as ``+1000`` after the time. Without them, the value stays
    as text.

``alias``
    Another column that gets the same value. Use ``alias: site`` in the tag that
    names the place of the recorder.

``description``
    A note for the people who read the file.

When a format has a date and a time, maui also gives ``start``, with both. If
there is more than one date or time, ``start`` uses the first one of each.

If something in the file is wrong, the message of ``FileNameFormatError`` says
which tag has the problem.


Reference
---------

.. automodule:: maui.formats
   :members:
   :no-index:
