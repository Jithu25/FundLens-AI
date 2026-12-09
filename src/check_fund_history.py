
import requests
import pandas as pd
import time


# ==========================================
# 1. SELECTED FUND CODES
# ==========================================

selected_funds = {
    "Axis Large & Mid Cap": 145110,
    "IDBI Flexi Cap": 128236,
    "Principal Multi Cap": 119452,
    "BNP Paribas Multi Cap": 119988,
    "Baroda ELSS": 134045,
    "SBI Focused Fund": 119727,
    "SBI Contra Fund": 119835,
    "ICICI Prudential Contra": 154740
}


# ==========================================
# 2. CHECK HISTORICAL NAV
# ==========================================

results = []

for fund_name, scheme_code in selected_funds.items():

    print("\nChecking:", fund_name)

    url = f"https://api.mfapi.in/mf/{scheme_code}"

    try:

        response = requests.get(
            url,
            timeout=30
        )

        response.raise_for_status()

        data = response.json()

        nav_data = data.get("data", [])

        nav_df = pd.DataFrame(nav_data)

        if nav_df.empty:

            print("No NAV history found.")
            continue

        nav_df["date"] = pd.to_datetime(
            nav_df["date"],
            format="%d-%m-%Y",
            errors="coerce"
        )

        nav_df["nav"] = pd.to_numeric(
            nav_df["nav"],
            errors="coerce"
        )

        nav_df = nav_df.dropna(
            subset=["date", "nav"]
        )

        nav_df = nav_df[nav_df["nav"] > 0]

        results.append({

            "Fund": fund_name,

            "Scheme_Code": scheme_code,

            "Records": len(nav_df),

            "Start_Date": nav_df["date"].min(),

            "Latest_Date": nav_df["date"].max()

        })

        print("Records:", len(nav_df))
        print("Start:", nav_df["date"].min().date())
        print("Latest:", nav_df["date"].max().date())

        time.sleep(0.5)

    except Exception as e:

        print("Error:", e)


# ==========================================
# 3. SAVE RESULTS
# ==========================================

history_df = pd.DataFrame(results)

history_df.to_csv(
    "data/fund_history_check.csv",
    index=False
)

print("\n===================================")
print("NAV HISTORY VALIDATION")
print("===================================")

print(history_df.to_string(index=False))

print("\nSaved: data/fund_history_check.csv")
