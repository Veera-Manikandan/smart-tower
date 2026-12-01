#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/backend"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
if [ ! -f data/tower_operations.csv ]; then python -m ml.generate_dataset; fi
if [ ! -f artifacts/electricity_kwh.joblib ]; then python -m ml.train; fi
uvicorn app.main:app --reload
