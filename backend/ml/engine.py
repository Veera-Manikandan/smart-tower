from pathlib import Path
import joblib, pandas as pd, numpy as np
BASE=Path(__file__).resolve().parents[1]
ART=BASE/"artifacts"; DATA=BASE/"data"/"tower_operations.csv"
FEATURES=["hour","day_of_week","is_weekend","outdoor_temp_c","occupancy","hvac_runtime_hours","elevator_trips","lighting_runtime_hours","pump_runtime_hours"]
AF=FEATURES+["electricity_kwh","water_liters"]

def dataset():
    if not DATA.exists(): raise FileNotFoundError("Dataset missing. Run python -m ml.generate_dataset")
    return pd.read_csv(DATA)

def load_models():
    needed=["electricity_kwh.joblib","water_liters.joblib","isolation_forest.joblib","kmeans_profiles.joblib"]
    missing=[x for x in needed if not (ART/x).exists()]
    if missing: raise FileNotFoundError("Models missing. Run python -m ml.train")
    return {
      "electricity":joblib.load(ART/"electricity_kwh.joblib"),
      "water":joblib.load(ART/"water_liters.joblib"),
      "anomaly":joblib.load(ART/"isolation_forest.joblib"),
      "clusters":joblib.load(ART/"kmeans_profiles.joblib")
    }

def scored_data(limit=None):
    df=dataset()
    if limit: df=df.tail(limit).copy()
    m=load_models()
    elec_resid=(df["electricity_kwh"].to_numpy()-m["electricity"].predict(df[FEATURES])) / max(float(dataset()["electricity_kwh"].std()),1)
    water_resid=(df["water_liters"].to_numpy()-m["water"].predict(df[FEATURES])) / max(float(dataset()["water_liters"].std()),1)
    residuals=pd.DataFrame({"electricity_residual":elec_resid,"water_residual":water_resid})
    df["anomaly_score"]=m["anomaly"].decision_function(residuals)
    df["is_anomaly"]=m["anomaly"].predict(residuals)==-1
    return df

def forecast(payload):
    m=load_models()
    row={k:payload[k] for k in FEATURES}
    x=pd.DataFrame([row])
    return {"electricity_kwh":round(float(m["electricity"].predict(x)[0]),2),
            "water_liters":round(float(m["water"].predict(x)[0]),2)}

def build_recommendations(df):
    rec=[]
    recent=df.tail(24)
    if recent.is_anomaly.any():
        rec.append({"priority":"high","category":"Anomaly","title":"Investigate unusual resource consumption","detail":f"{int(recent.is_anomaly.sum())} unusual hourly readings were flagged.","action":"Compare meter readings with occupancy, HVAC schedules and pump operation; inspect affected equipment."})
    low=recent.occupancy.mean()<100
    if low and recent.electricity_kwh.mean()>180:
        rec.append({"priority":"high","category":"Energy","title":"Review after-hours electricity load","detail":"Electricity remains elevated during a low-occupancy period.","action":"Check lighting zones, HVAC schedules and equipment left running outside occupied hours."})
    if recent.water_liters.mean()>1800:
        rec.append({"priority":"medium","category":"Water","title":"Inspect water use and possible leakage","detail":"Recent average hourly water use is above the prototype review threshold.","action":"Inspect tanks, flush valves, irrigation and pump cycles; confirm with submeters."})
    if recent.hvac_runtime_hours.mean()>1.45:
        rec.append({"priority":"medium","category":"HVAC","title":"Optimise HVAC runtime","detail":"HVAC runtime is high in the latest sample.","action":"Review setpoints, schedules, filters and occupancy-based controls."})
    if not rec:
        rec.append({"priority":"low","category":"Operations","title":"Continue routine monitoring","detail":"No priority issue was identified in the latest 24-hour sample.","action":"Keep monitoring and compare consumption against weather and occupancy."})
    return rec

def efficiency(df):
    # Transparent heuristic indices for demo; calibrate with actual building benchmarks.
    e=df.electricity_kwh.sum()/max(df.occupancy.sum(),1)
    w=df.water_liters.sum()/max(df.occupancy.sum(),1)
    energy=max(0,min(100,100-(e-0.45)*35))
    water=max(0,min(100,100-(w-7.5)*5))
    return {"overall":float(round(.6*energy+.4*water,1)),"energy":float(round(energy,1)),"water":float(round(water,1)),
            "method":"Prototype heuristic indices; not a certified building rating."}
