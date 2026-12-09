
import requests
import pandas as pd

# HDFC Balanced Fund - Growth Option
scheme_code = 118955

# API URL
url = f"https://api.mfapi.in/mf/{scheme_code}"

# Send request
response = requests.get(url, timeout=30)

# Check response
response.raise_for_status()

# Convert response into JSON
result = response.json()

# Extract fund information
fund_name = result["meta"]["scheme_name"]

# Extract NAV data
nav_data = result["data"]

# Convert into DataFrame
df = pd.DataFrame(nav_data)

# Convert columns into correct data types
df["date"] = pd.to_datetime(
    df["date"],
    format="%d-%m-%Y"
)

df["nav"] = pd.to_numeric(df["nav"])

# Sort by date
df = df.sort_values("date")

# Save dataset
df.to_csv(
    "data/hdfc_flexi_cap_fund.csv",
    index=False
)

print("Fund:", fund_name)

print("\nFirst 5 records:")
print(df.head())

print("\nTotal records:", len(df))

print("\nDataset downloaded successfully!")

# Check dataset information
print("\nDataset Information:")
print(df.info())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Check available date range
print("\nLatest NAV date:", df["date"].max())

print("Oldest NAV date:", df["date"].min())

