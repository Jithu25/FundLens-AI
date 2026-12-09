
import requests
import pandas as pd
from pathlib import Path

# Mutual fund scheme codes
funds = {
    "HDFC_Flexi_Cap": 118955,
    "Parag_Parikh_Flexi_Cap": 122639,
    "ICICI_Large_Cap": 120586,
    "SBI_Small_Cap": 125497,
    "Nippon_Small_Cap": 118778,
    "Axis Large & Mid Cap": 145110,
    "SBI Focused Fund": 119727,
    "SBI Contra Fund": 119835
}

# Create data folder
Path("data").mkdir(exist_ok=True)

# Download NAV data
for fund_name, scheme_code in funds.items():

    url = f"https://api.mfapi.in/mf/{scheme_code}"

    response = requests.get(url, timeout=30)
    response.raise_for_status()

    result = response.json()

    df = pd.DataFrame(result["data"])

    df["date"] = pd.to_datetime(
        df["date"],
        format="%d-%m-%Y"
    )

    df["nav"] = pd.to_numeric(df["nav"])

    df = df.sort_values("date")

    file_path = f"data/{fund_name}.csv"

    df.to_csv(file_path, index=False)

    print("\nFund:", result["meta"]["scheme_name"])
    print("Records:", len(df))
    print("Oldest Date:", df["date"].min())
    print("Latest Date:", df["date"].max())
    print("Saved:", file_path)

print("\nAll fund datasets downloaded!")
