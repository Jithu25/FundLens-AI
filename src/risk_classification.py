
import pandas as pd

# Load feature dataset

df = pd.read_csv(
    "data/fund_features.csv"
)

# Classify funds based on volatility

def classify_risk(volatility):

    if volatility < 12:
        return "Low Risk"

    elif volatility < 17:
        return "Moderate Risk"

    else:
        return "High Risk"


# Apply classification

df["Risk_Category"] = df[
    "Annualized_Volatility"
].apply(classify_risk)

# Display results

print("\nFund Risk Classification")
print("========================")

print(
    df[
        [
            "Fund",
            "Annualized_Volatility",
            "Risk_Category"
        ]
    ].to_string(index=False)
)

# Save results

df.to_csv(
    "data/fund_risk_categories.csv",
    index=False
)

print("\nRisk classification completed!")
print("Saved: data/fund_risk_categories.csv")
