#!/bin/bash
set -e
cd "$(dirname "$0")"
export HF_HOME="${HF_HOME:-$PWD/hf_cache}"
export TMPDIR="${TMPDIR:-$PWD/pip_tmp}"
mkdir -p "$HF_HOME" "$TMPDIR"
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
echo "INSTALL DONE"
