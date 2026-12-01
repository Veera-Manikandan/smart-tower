# Smart Tower — Complete ML + Web Application

A local prototype of an ML-based commercial tower efficiency assessment and optimisation framework.

## Included
- React + Vite premium dashboard
- FastAPI backend
- 180 days / 4,320 hourly synthetic building records
- Random Forest electricity and water regressors
- Isolation Forest anomaly detector
- K-Means daily usage-profile clustering
- Evaluation metrics (MAE, RMSE, R², precision, recall, F1)
- API endpoints for summary, consumption, equipment, anomalies, recommendations, predictions and metrics
- Pre-generated CSV dataset and trained model artifacts bundled for immediate startup
- CSV export from the dashboard

## Requirements
- Python 3.10+
- Node.js 18+

## Run backend
Open terminal 1:
```bash
cd backend
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows:
# .venv\Scripts\activate
pip install -r requirements.txt
python -m ml.generate_dataset
python -m ml.train
uvicorn app.main:app --reload
```
Backend docs: http://127.0.0.1:8000/docs

## Run frontend
Open terminal 2:
```bash
cd frontend
npm install
npm run dev
```
Open http://localhost:5173

## ML design
- Random Forest models estimate expected hourly electricity and water consumption from weather, occupancy, calendar and equipment-runtime features.
- Isolation Forest detects outlier combinations of operating and resource-consumption features. Synthetic injected anomaly labels are retained for offline evaluation only and are not used as model inputs.
- K-Means clusters daily operational profiles into three groups.
- Recommendations are rule-assisted interpretations of the latest detected patterns. They are not automatic control commands.

## Important limitations
This runnable prototype currently reads its demonstration dataset from a local CSV file; MongoDB persistence and production authentication are not implemented in this delivery. This project ships with synthetic data for demonstration. It is not connected to real meters, building management systems or live sensors. The efficiency indices and recommendation thresholds are illustrative prototype heuristics, not certified building ratings or guaranteed savings. Before real deployment, replace the dataset with validated meter/submeter and occupancy data; calibrate against floor area, operating schedules, tariffs, equipment ratings and local benchmarks; validate models on time-separated real-world data; secure authentication and deployment configuration.
