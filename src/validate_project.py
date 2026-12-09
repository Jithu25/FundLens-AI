
import pandas as pd
import os

print("\n================================")
print("     FUNDLENS AI VALIDATION")
print("================================")

files = {
    "Features": "data/fund_features.csv",
    "Clusters": "data/fund_clusters.csv",
    "Anomalies": "data/fund_anomalies.csv",
    "Risk Categories": "data/fund_risk_categories.csv"
}

datasets = {}

# Load datasets

for name, path in files.items():

    if not os.path.exists(path):
        print(f"\nFAILED: {name} file missing")
        raise SystemExit(1)

    datasets[name] = pd.read_csv(path)

    print(f"\n{name}: {len(datasets[name])} records")

# Validate feature dataset

features = datasets["Features"]

required_columns = [
    "Fund",
    "Annualized_Arithmetic_Return",
    "Annualized_Volatility",
    "Maximum_Drawdown",
    "Sharpe_Ratio"
]

missing_columns = [
    col for col in required_columns
    if col not in features.columns
]

if missing_columns:
    print("\nFAILED: Required columns missing")
    print(missing_columns)
    raise SystemExit(1)

if features[required_columns].isnull().any().any():
    print("\nFAILED: Missing values detected")
    raise SystemExit(1)

if features["Fund"].duplicated().any():
    print("\nFAILED: Duplicate funds detected")
    raise SystemExit(1)

if len(features) != 8:
    print("\nFAILED: Expected 8 funds")
    raise SystemExit(1)

if (features["Annualized_Volatility"] < 0).any():
    print("\nFAILED: Negative volatility detected")
    raise SystemExit(1)

# Validate other datasets

expected_funds = set(features["Fund"])

for name, df in datasets.items():

    if "Fund" not in df.columns:
        print(f"\nFAILED: Fund column missing in {name}")
        raise SystemExit(1)

    if set(df["Fund"]) != expected_funds:
        print(f"\nFAILED: Fund mismatch in {name}")
        raise SystemExit(1)

print("\n================================")
print("ALL VALIDATION CHECKS PASSED")
print("================================")
