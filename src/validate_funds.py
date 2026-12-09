
import requests
import pandas as pd
import time


# ==========================================
# 1. LOAD DISCOVERED FUNDS
# ==========================================

df = pd.read_csv(
    "data/discovered_funds.csv"
)

validated_funds = []


# ==========================================
# 2. FETCH SCHEME METADATA
# ==========================================

for _, row in df.iterrows():

    scheme_code = int(row["Scheme_Code"])

    print("\nChecking:", row["Scheme_Name"])

    url = f"https://api.mfapi.in/mf/{scheme_code}"

    try:

        response = requests.get(
            url,
            timeout=30
        )

        response.raise_for_status()

        data = response.json()

        meta = data.get("meta", {})

        scheme_name = meta.get(
            "scheme_name",
            row["Scheme_Name"]
        )

        scheme_type = meta.get(
            "scheme_type",
            "Not available"
        )

        scheme_category = meta.get(
            "scheme_category",
            "Not available"
        )

        validated_funds.append({

            "Scheme_Code": scheme_code,

            "Scheme_Name": scheme_name,

            "Scheme_Type": scheme_type,

            "Scheme_Category": scheme_category

        })

        print("Type:", scheme_type)
        print("Category:", scheme_category)

        time.sleep(0.5)

    except Exception as e:

        print("Validation failed:", e)


# ==========================================
# 3. CREATE VALIDATION DATASET
# ==========================================

validated_df = pd.DataFrame(
    validated_funds
)


# ==========================================
# 4. SAVE VALIDATED DATA
# ==========================================

validated_df.to_csv(
    "data/validated_funds.csv",
    index=False
)


# ==========================================
# 5. DISPLAY RESULTS
# ==========================================

print("\n===================================")
print("FUND VALIDATION RESULTS")
print("===================================")

print(
    validated_df.to_string(index=False)
)

print("\nTotal validated funds:", len(validated_df))

print("\nSaved: data/validated_funds.csv")
