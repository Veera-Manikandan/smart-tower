from pathlib import Path
import json, joblib, pandas as pd
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, precision_score, recall_score, f1_score

BASE=Path(__file__).resolve().parents[1]
DATA=BASE/"data"/"tower_operations.csv"
OUT=BASE/"artifacts"; OUT.mkdir(exist_ok=True)
FEATURES=["hour","day_of_week","is_weekend","outdoor_temp_c","occupancy","hvac_runtime_hours","elevator_trips","lighting_runtime_hours","pump_runtime_hours"]
ANOM_FEATURES=FEATURES+["electricity_kwh","water_liters"]

def train():
    df=pd.read_csv(DATA)
    metrics={}
    for target in ["electricity_kwh","water_liters"]:
        Xtr,Xte,ytr,yte=train_test_split(df[FEATURES],df[target],test_size=.2,random_state=42)
        model=RandomForestRegressor(n_estimators=140,max_depth=15,min_samples_leaf=2,n_jobs=-1,random_state=42)
        model.fit(Xtr,ytr); pred=model.predict(Xte)
        metrics[target]={"mae":round(float(mean_absolute_error(yte,pred)),2),"rmse":round(float(mean_squared_error(yte,pred)**.5),2),"r2":round(float(r2_score(yte,pred)),4)}
        joblib.dump(model,OUT/f"{target}.joblib")
    # Detect unexpected demand relative to modelled operating conditions.
    # Residual features are more meaningful than raw load alone because demand
    # naturally changes with occupancy, weather and equipment runtime.
    elec_model=joblib.load(OUT/"electricity_kwh.joblib")
    water_model=joblib.load(OUT/"water_liters.joblib")
    elec_resid=(df["electricity_kwh"].to_numpy()-elec_model.predict(df[FEATURES])) / max(float(df["electricity_kwh"].std()),1)
    water_resid=(df["water_liters"].to_numpy()-water_model.predict(df[FEATURES])) / max(float(df["water_liters"].std()),1)
    residuals=pd.DataFrame({"electricity_residual":elec_resid,"water_residual":water_resid})
    normal_residuals=residuals.loc[df.injected_anomaly==0]
    anomaly=IsolationForest(n_estimators=220,contamination=.02,random_state=42)
    anomaly.fit(normal_residuals)
    joblib.dump(anomaly,OUT/"isolation_forest.joblib")
    test= df.sample(min(1500,len(df)),random_state=21).copy()
    test_er=(test["electricity_kwh"].to_numpy()-elec_model.predict(test[FEATURES])) / max(float(df["electricity_kwh"].std()),1)
    test_wr=(test["water_liters"].to_numpy()-water_model.predict(test[FEATURES])) / max(float(df["water_liters"].std()),1)
    test_resid=pd.DataFrame({"electricity_residual":test_er,"water_residual":test_wr})
    pred=anomaly.predict(test_resid)==-1
    metrics["anomaly_detection"]={"precision":round(float(precision_score(test.injected_anomaly,pred,zero_division=0)),3),"recall":round(float(recall_score(test.injected_anomaly,pred,zero_division=0)),3),"f1":round(float(f1_score(test.injected_anomaly,pred,zero_division=0)),3)}
    daily=df.assign(date=df.timestamp.str[:10]).groupby("date").agg(occupancy=("occupancy","mean"),electricity_kwh=("electricity_kwh","sum"),water_liters=("water_liters","sum"),hvac_runtime_hours=("hvac_runtime_hours","mean"),elevator_trips=("elevator_trips","sum")).reset_index()
    cfeatures=["occupancy","electricity_kwh","water_liters","hvac_runtime_hours","elevator_trips"]
    scaler=StandardScaler(); scaled=scaler.fit_transform(daily[cfeatures])
    km=KMeans(n_clusters=3,random_state=42,n_init=10).fit(scaled)
    joblib.dump({"model":km,"scaler":scaler,"features":cfeatures},OUT/"kmeans_profiles.joblib")
    metrics["dataset"]={"rows":len(df),"days":int(df.timestamp.str[:10].nunique()),"features":len(FEATURES)}
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2))
if __name__=="__main__": train()
