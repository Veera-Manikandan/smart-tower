from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"
DATA.mkdir(exist_ok=True)

def generate(days=180, seed=42):
    rng = np.random.default_rng(seed)
    times = pd.date_range("2025-01-01", periods=days*24, freq="h")
    rows = []
    equipment = ["HVAC", "Elevator", "Lighting", "Water Pump"]
    for ts in times:
        hour, dow = ts.hour, ts.dayofweek
        weekend = int(dow >= 5)
        profile = 0.10 + 0.90*np.exp(-((hour-13)/5.0)**2)
        occupancy = int(np.clip((0.16 if weekend else 1.0)*520*profile+rng.normal(0,20),0,650))
        temp = 28 + 4*np.sin((ts.dayofyear-80)*2*np.pi/365)+2.8*np.sin((hour-8)*2*np.pi/24)+rng.normal(0,1)
        hvac = float(np.clip((0.65+max(temp-22,0)/13)*(0.2+occupancy/650)+rng.normal(0,.07),0,2.5))
        lifts = int(max(1, occupancy*(.09 if weekend else .15)+rng.normal(0,7)))
        lighting = float(np.clip((.30+occupancy/650)*(1.2 if hour<7 or hour>18 else .85)+rng.normal(0,.05),0,2))
        pump = float(np.clip(.25+occupancy/650*.8+rng.normal(0,.06),.08,1.8))
        elec = 42 + occupancy*.10 + hvac*92 + lifts*.20 + lighting*40 + pump*18 + rng.normal(0,10)
        water = max(25, 100 + occupancy*7.2 + pump*58 + rng.normal(0,38))
        anomaly_type = "none"
        if rng.random() < .018:
            if rng.random() < .5:
                elec *= rng.uniform(1.65,2.1); anomaly_type="electricity_spike"
            else:
                water *= rng.uniform(2.0,2.8); anomaly_type="water_spike"
        rows.append({
            "timestamp":ts, "hour":hour, "day_of_week":dow, "is_weekend":weekend,
            "outdoor_temp_c":round(temp,2), "occupancy":occupancy,
            "hvac_runtime_hours":round(hvac,2), "elevator_trips":lifts,
            "lighting_runtime_hours":round(lighting,2), "pump_runtime_hours":round(pump,2),
            "electricity_kwh":round(elec,2), "water_liters":round(water,2),
            "injected_anomaly":int(anomaly_type!="none"), "anomaly_type":anomaly_type
        })
    return pd.DataFrame(rows)

if __name__ == "__main__":
    df=generate()
    path=DATA/"tower_operations.csv"
    df.to_csv(path,index=False)
    print(f"Generated {len(df)} hourly records: {path}")
