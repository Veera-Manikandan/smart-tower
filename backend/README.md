# Smart Tower backend
## Setup (Python 3.10+ recommended)
```bash
cd backend
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
## Generate data and train models
```bash
python -m ml.generate_dataset
python -m ml.train
```
This creates 4,320 simulated hourly records (180 days), trains two Random Forest regressors,
an Isolation Forest detector and a K-Means usage-profile model, and saves evaluation metrics.
## Run API
```bash
uvicorn app.main:app --reload
```
API docs: http://127.0.0.1:8000/docs
