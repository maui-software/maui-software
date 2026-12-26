"""Record Xeno-canto API v3 responses for the tests, and check the API by hand."""

# Needs a personal key in the environment; the script never prints or saves it.
# Read it without echo, so it stays out of the screen and the shell history:
#
#     read -rs XENO_CANTO_API_KEY && export XENO_CANTO_API_KEY
#     poetry run python tests/data/record_xc_v3.py
#
# It checks the query syntax, pagination, quoting and error format against the
# real API, downloads two files into a temporary directory, and writes trimmed
# responses to tests/data/xc_v3_*.json (two recordings on page 1, one on
# page 2).

# A maintenance script: it calls maui's private Xeno-canto helpers on purpose.
# pylint: disable=protected-access

import json
import os
import sys
import tempfile
from pathlib import Path

import requests

from maui.samples import audio_samples

HERE = Path(__file__).parent
KEY = os.environ.get("XENO_CANTO_API_KEY")
QUERY = {"gen": "Pitangus", "cnt": "brazil"}


def get(query, page=1, key=KEY):
    """Return the status and JSON of one raw API request."""
    params = {"query": query, "page": page, "key": key}
    response = requests.get(audio_samples.XC_API_URL, params=params, timeout=60)
    try:
        return response.status_code, response.json()
    except ValueError:
        return response.status_code, {"non_json_body": response.text[:300]}


def save(name, data):
    """Write a response to tests/data, after checking it does not hold the key."""
    text = json.dumps(data, indent=2, ensure_ascii=False)
    assert KEY not in text, "the API key is in the response; not saving it"
    (HERE / f"xc_v3_{name}.json").write_text(text + "\n", encoding="utf-8")
    print(f"  saved tests/data/xc_v3_{name}.json")


def main():
    """Run the checks and record the responses."""
    if not KEY:
        sys.exit("Set XENO_CANTO_API_KEY first.")

    query = audio_samples._xc_query(QUERY)
    print(f"1. Query {query!r}, page 1")
    status, page_1 = get(query, 1)
    fields = {
        k: page_1.get(k) for k in ("numRecordings", "numSpecies", "page", "numPages")
    }
    print(f"  HTTP {status}, {fields}")
    print(f"  recordings on page 1: {len(page_1.get('recordings', []))}")
    if page_1.get("recordings"):
        print(f"  fields of a recording: {sorted(page_1['recordings'][0])}")
    if int(page_1.get("numPages", 0)) < 2:
        sys.exit("  This query has a single page; choose a larger one in QUERY.")

    print("2. Page 2")
    status, page_2 = get(query, 2)
    print(
        f"  HTTP {status}, page={page_2.get('page')}, "
        f"recordings: {len(page_2.get('recordings', []))}"
    )

    print("3. A value with spaces (quoted)")
    quoted = audio_samples._xc_query({"cnt": "united kingdom", "gen": "Turdus"})
    status, data = get(quoted)
    print(f"  {quoted!r}: HTTP {status}, numRecordings={data.get('numRecordings')}")

    print("4. Error formats")
    status, bad_key = get(query, key="invalid-key-for-the-maui-tests")
    print(f"  invalid key: HTTP {status}, {bad_key}")
    status, bad_tag = get("nonexistent_tag:x")
    print(f"  unknown tag: HTTP {status}, {bad_tag}")

    print("5. maui end to end: every page, then two downloads")
    df = audio_samples._get_xc_dataset(QUERY, KEY)
    print(
        f"  {len(df)} recordings in the DataFrame, numRecordings={page_1['numRecordings']}"
    )
    with tempfile.TemporaryDirectory() as folder:
        files = audio_samples._download_xc_files(df.head(2).copy(), folder)
        for path in files["local_file_path"]:
            size = os.path.getsize(path) if path else None
            print(f"  {os.path.basename(str(path))}: {size} bytes")

    print("6. Recording trimmed responses")
    page_1["recordings"] = page_1["recordings"][:2]
    page_2["recordings"] = page_2["recordings"][:1]
    page_1["numPages"] = page_2["numPages"] = 2
    save("page_1", page_1)
    save("page_2", page_2)
    save("error", bad_key)


if __name__ == "__main__":
    main()
