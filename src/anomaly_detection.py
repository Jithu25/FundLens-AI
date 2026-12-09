
import pandas as pd

from sklearn.ensemble import IsolationForest


# ==========================================
# 1. LOAD FEATURE DATASET
# ==========================================

df = pd.read_csv("data/fund_features.csv")

print("Fund dataset loaded successfully!")
print("Total funds:", len(df))


# ==========================================
# 2. SELECT FEATURES
# ==========================================

features = df[
    [
        "Annualized_Arithmetic_Return",
        "Annualized_Volatility"
    ]
]


# ==========================================
# 3. APPLY ISOLATION FOREST
# ==========================================

model = IsolationForest(
    contamination=0.125,
    random_state=42
)

df["Anomaly"] = model.fit_predict(features)


# ==========================================
# 4. DISPLAY RESULTS
# ==========================================

print("\nAnomaly Detection Results:")

print(
    df[
        [
            "Fund",
            "Annualized_Arithmetic_Return",
            "Annualized_Volatility",
            "Anomaly"
        ]
    ].to_string(index=False)
)


# ==========================================
# 5. INTERPRET RESULTS
# ==========================================

df["Anomaly_Status"] = df["Anomaly"].map({
    1: "Normal",
    -1: "Anomaly Detected"
})

print("\nAnomaly Summary:")

print(
    df[
        ["Fund", "Anomaly_Status"]
    ].to_string(index=False)
)


# ==========================================
# 6. SAVE RESULTS
# ==========================================

df.to_csv(
    "data/fund_anomalies.csv",
    index=False
)

print("\nAnomaly detection completed!")
print("Results saved: data/fund_anomalies.csv")
