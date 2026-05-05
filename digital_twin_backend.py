

import pandas as pd
import numpy as np
import json

# 1. Load & Clean K-value Dataset
k_raw = pd.read_excel(r"C:\Users\MRIDULA\Downloads\AI-Data for SPSS (1) (1).xlsx", sheet_name="K-Value", header=None)
data = k_raw.iloc[2:, :5].copy()
data.columns = ["Day", "WTC", "GTC", "WTR", "GTR"]
data["Day"] = data["Day"].ffill().astype(float)
data = data.dropna(subset=["WTC"]).astype(float)
k_means = data.groupby("Day").mean().reset_index()

# 2. Derive Temperature-Dependent Spoilage Rate 
T_ref = np.array([2.0, 25.0])
rate_chilled = (k_means["WTC"].iloc[-1] - k_means["WTC"].iloc[0]) / 9.0  
rate_room    = (k_means["WTR"].iloc[-1] - k_means["WTR"].iloc[0]) / 9.0 
rate_ref = np.array([rate_chilled, rate_room])

# Linear interpolation: rate(T) = a*T + b
a_coeff = (rate_ref[1] - rate_ref[0]) / (T_ref[1] - T_ref[0])
b_coeff = rate_ref[0] - a_coeff * T_ref[0]

print(f"Spoilage rate model: rate(T) = {a_coeff:.5f}·T + {b_coeff:.5f}  [K%/day]")
print(f"  → At 2°C:  {a_coeff*2+b_coeff:.3f} K%/day")
print(f"  → At 10°C: {a_coeff*10+b_coeff:.3f} K%/day")
print(f"  → At 25°C: {a_coeff*25+b_coeff:.3f} K%/day")

#  3. Load Transport Temperature Data 
df_t = pd.read_excel(r"C:\Users\MRIDULA\Downloads\fish_extreme_spoilage_2.xlsx", sheet_name="Transport Log")
df_t["Datetime"] = pd.to_datetime(
    df_t["Date"].astype(str) + " " + df_t["Time"].astype(str)
)
df_t = df_t.sort_values("Datetime").reset_index(drop=True)
df_t["hours_elapsed"] = (
    df_t["Datetime"] - df_t["Datetime"].iloc[0]
).dt.total_seconds() / 3600

#  Simulate K-value Over Transport 
INITIAL_K      = k_means["WTC"].iloc[0]   
DT_HOURS       = 10 / 60                  
THRESHOLD_FRESH      = 25.0              
THRESHOLD_ACCEPTABLE = 50.0               

def get_status(k: float) -> str:
    if k < THRESHOLD_FRESH:
        return "Fresh"
    elif k < THRESHOLD_ACCEPTABLE:
        return "Acceptable"
    return "Spoiled"

K = INITIAL_K
K_sim, statuses = [K], [get_status(K)]

for i in range(1, len(df_t)):
    T = df_t["Storage Temperature (°C)"].iloc[i]
    rate_per_hour = max(0.0, (a_coeff * T + b_coeff)) / 24.0
    K += rate_per_hour * DT_HOURS
    K_sim.append(round(K, 4))
    statuses.append(get_status(K))

df_t["k_value_sim"] = K_sim
df_t["status"]      = statuses

#  Shelf Life Prediction

K_final     = df_t["k_value_sim"].iloc[-1]
total_hours = df_t["hours_elapsed"].iloc[-1]
avg_rate    = (K_final - INITIAL_K) / (total_hours / 24.0)  

if K_final < THRESHOLD_ACCEPTABLE:
    shelf_life_remaining_days = (THRESHOLD_ACCEPTABLE - K_final) / avg_rate
else:
    shelf_life_remaining_days = 0.0

# Export JSON for Frontend Dashboard 
output = {
    "meta": {
        "initial_K": round(INITIAL_K, 2),
        "final_K": round(K_final, 2),
        "total_hours": round(total_hours, 1),
        "shelf_life_remaining_days": round(shelf_life_remaining_days, 2),
        "final_status": get_status(K_final),
        "thresholds": {
            "fresh": THRESHOLD_FRESH,
            "acceptable": THRESHOLD_ACCEPTABLE
        }
    },
    "simulation": df_t[[
        "hours_elapsed",
        "Storage Temperature (°C)",
        "k_value_sim",
        "status"
    ]].rename(columns={
        "hours_elapsed": "hours",
        "Storage Temperature (°C)": "temp"
    }).to_dict(orient="records"),
    "k_reference": {
        "days":  k_means["Day"].tolist(),
        "WTC":   k_means["WTC"].tolist(),
        "GTC":   k_means["GTC"].tolist(),
        "WTR":   k_means["WTR"].tolist(),
        "GTR":   k_means["GTR"].tolist()
    }
}

with open("sim_output.json", "w") as f:
    json.dump(output, f, indent=2)

print(f"\n Simulation complete!")
print(f"   Duration     : {total_hours:.1f} hours")
print(f"   K-value      : {INITIAL_K:.2f}% → {K_final:.2f}%")
print(f"   Final status : {get_status(K_final)}")
print(f"   Shelf life remaining: {shelf_life_remaining_days:.2f} days")
print(f"   Output saved : sim_output.json")
