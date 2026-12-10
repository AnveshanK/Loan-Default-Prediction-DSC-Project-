#!/usr/bin/env bash
# Re-runs the end-term pipeline from the processed midterm data (run ./run_all.sh first if
# data/processed/ is missing). About 4 minutes and ~4 GB of RAM at peak.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
[ -f data/processed/loans_encoded.parquet ] || ./run_all.sh
mkdir -p outputs/endterm
$PY src/endterm/split.py      > outputs/endterm/log_split.txt
$PY src/endterm/models.py     > outputs/endterm/log_models.txt
$PY src/endterm/summaries.py  > outputs/endterm/log_summaries.txt
$PY src/endterm/plots.py      > outputs/endterm/log_plots.txt
$PY src/endterm/justify.py    > outputs/endterm/log_justify.txt
echo "done: numbers and figures in outputs/endterm/"
