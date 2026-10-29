#!/usr/bin/env bash
# Re-runs the whole midterm pipeline from the raw data. About 1 minute, ~3 GB of RAM at peak.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
[ -f data/raw/accepted_2007_to_2018q4.csv/accepted_2007_to_2018Q4.csv ] || $PY src/download.py
$PY src/profile_raw.py      > outputs/log_profile_raw.txt
$PY src/prepare.py          > outputs/log_prepare.txt
$PY src/data_dictionary.py  > outputs/log_data_dictionary.txt
$PY src/eda.py              > outputs/log_eda.txt
$PY src/tests.py            > outputs/log_tests.txt
echo "done: results in outputs/, figures in report/"
