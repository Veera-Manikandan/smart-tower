from pathlib import Path
import json, sys
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from ml.engine import dataset,scored_data,load_models,forecast,build_recommendations,efficiency,FEATURES

app=FastAPI(title="Smart Tower API",version="1.0.0",description="ML-powered commercial tower efficiency prototype")
app.add_middleware(CORSMiddleware,allow_origins=["http://localhost:5173","http://127.0.0.1:5173"],allow_credentials=True,allow_methods=["*"],allow_headers=["*"])

class PredictionInput(BaseModel):
    hour:int=Field(ge=0,le=23); day_of_week:int=Field(ge=0,le=6); is_weekend:int=Field(ge=0,le=1)
    outdoor_temp_c:float; occupancy:int=Field(ge=0,le=10000)
    hvac_runtime_hours:float=Field(ge=0,le=24); elevator_trips:int=Field(ge=0)
    lighting_runtime_hours:float=Field(ge=0,le=24); pump_runtime_hours:float=Field(ge=0,le=24)

@app.get("/api/health")
def health():
    try: load_models(); ready=True
    except Exception: ready=False
    return {"status":"ok","models_ready":ready,"dataset":"synthetic demonstration data"}

@app.get("/api/summary")
def summary():
    df=dataset(); d=df.tail(24); scored=scored_data(24)
    return {"dataset_type":"Synthetic demonstration data","records":len(df),
      "electricity_kwh_24h":round(float(d.electricity_kwh.sum()),1),
      "water_liters_24h":round(float(d.water_liters.sum()),1),
      "occupancy_avg":round(float(d.occupancy.mean()),0),
      "anomalies_24h":int(scored.is_anomaly.sum()),
      "efficiency":efficiency(d),"latest_timestamp":str(d.timestamp.iloc[-1])}

@app.get("/api/consumption")
def consumption(days:int=7):
    if days<1 or days>180: raise HTTPException(400,"days must be between 1 and 180")
    df=dataset().tail(days*24).copy()
    df["timestamp"]=pd.to_datetime(df.timestamp).astype(str)
    return df.to_dict(orient="records")

@app.get("/api/anomalies")
def anomalies(days:int=7):
    if days<1 or days>180: raise HTTPException(400,"days must be between 1 and 180")
    df=scored_data(days*24); out=df[df.is_anomaly].copy()
    out["timestamp"]=pd.to_datetime(out.timestamp).astype(str)
    cols=["timestamp","electricity_kwh","water_liters","occupancy","anomaly_score","anomaly_type"]
    return out[cols].to_dict(orient="records")

@app.get("/api/recommendations")
def recommendations():
    return build_recommendations(scored_data(24))

@app.post("/api/predict")
def predict(payload:PredictionInput):
    try: return forecast(payload.model_dump())
    except FileNotFoundError as e: raise HTTPException(503,str(e))

@app.get("/api/model-metrics")
def metrics():
    p=BASE/"artifacts"/"metrics.json"
    if not p.exists(): raise HTTPException(503,"Train models first")
    return json.loads(p.read_text())

@app.get("/api/equipment")
def equipment():
    df=dataset().tail(24*7)
    configs=[
      ("HVAC","Climate control",float(df.hvac_runtime_hours.mean()),"hours / hour","Review setpoints and occupied schedules"),
      ("Elevators","Vertical transport",float(df.elevator_trips.sum()),"trips / 7 days","Use standby mode during low-demand periods"),
      ("Lighting","Common-area lighting",float(df.lighting_runtime_hours.mean()),"hours / hour","Apply occupancy sensors and daylight controls"),
      ("Water Pumps","Water distribution",float(df.pump_runtime_hours.mean()),"hours / hour","Inspect pump cycling and pressure settings")]
    return [{"name":n,"type":t,"usage":round(v,2),"unit":u,"recommendation":r,"status":"Review" if (n=="HVAC" and v>1.45) else "Operational"} for n,t,v,u,r in configs]
