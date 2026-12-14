#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 2 ]; then
    printf 'Usage: %s EARLY_ARCHIVE NEW_OUTPUT_DIRECTORY\n' "$0" >&2
    exit 2
fi

archive="$(cd -- "$1" && pwd)"
output="$2"
mkdir -- "$output"
output="$(cd -- "$output" && pwd)"
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$project"
"${PYTHON_BIN:-python3.13}" -m venv "$output/venv"
"$output/venv/bin/python" -m pip install -r requirements-offline-acceptance.txt
"$output/venv/bin/python" nba_real_offline_acceptance.py --archive "$archive" --out "$output/replay"
