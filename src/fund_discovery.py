
import requests
import pandas as pd
import time


# ==========================================
# 1. FUND SEARCH CATEGORIES
# ==========================================

categories = [
    "Large Cap",
    "Mid Cap",
    "Small Cap",
    "Flexi Cap",
    "Multi Cap",
    "ELSS",
    "Index Fund",
    "Focused Fund",
    "Value Fund",
    "Contra Fund"
]


# ==========================================
# 2. EXISTING FUND CODES
# ==========================================

existing_codes = {
    118955,
    122639,
    120586,
    125497,
    118778
}


# ==========================================
# 3. STORE DISCOVERED FUNDS
# ==========================================

all_funds = []


# ==========================================
# 4. SEARCH MFAPI
# ==========================================

for category in categories:

    print("\nSearching:", category)

    url = "https://api.mfapi.in/mf/search"

    try:

        response = requests.get(
            url,
            params={"q": category},
            timeout=30
        )

        response.raise_for_status()

        results = response.json()

        for fund in results:

            scheme_name = fund.get(
                "schemeName", ""
            )

            scheme_code = fund.get(
                "schemeCode"
            )

            # Keep Direct Plan - Growth schemes
            name = scheme_name.lower()

            if (
                "direct" in name
                and "growth" in name
                and scheme_code is not None
            ):

                if scheme_code not in existing_codes:

                    all_funds.append({

                        "Scheme_Code": scheme_code,

                        "Scheme_Name": scheme_name,

                        "Search_Category": category

                    })

        print("Search completed:", category)

        # Avoid sending requests too quickly
        time.sleep(1)

    except requests.exceptions.RequestException as e:

        print("API error:", e)

    except ValueError:

        print("Invalid API response:", category)


# ==========================================
# 5. REMOVE DUPLICATE FUNDS
# ==========================================

funds_df = pd.DataFrame(all_funds)

if funds_df.empty:

    print("\nNo additional funds were discovered.")

else:

    funds_df = funds_df.drop_duplicates(
        subset="Scheme_Code"
    )

    funds_df = funds_df.reset_index(drop=True)


# ==========================================
# 6. SAVE DISCOVERED FUNDS
# ==========================================

funds_df.to_csv(
    "data/discovered_funds.csv",
    index=False
)


# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

print("\n===================================")
print("FUND DISCOVERY RESULTS")
print("===================================")

print("New funds discovered:", len(funds_df))

print(
    funds_df.head(30).to_string(index=False)
)

print("\nDiscovered funds saved successfully!")
