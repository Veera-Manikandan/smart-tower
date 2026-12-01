@echo off
cd /d %~dp0backend
if not exist .venv python -m venv .venv
call .venv\Scripts\activate
pip install -r requirements.txt
if not exist data\tower_operations.csv python -m ml.generate_dataset
if not exist artifacts\electricity_kwh.joblib python -m ml.train
uvicorn app.main:app --reload
