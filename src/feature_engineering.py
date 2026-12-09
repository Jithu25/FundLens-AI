
import pandas as pd
import numpy as np
import os


# ==========================================
# 1. MUTUAL FUND DATASET FILES
# ==========================================

fund_files = {
    "HDFC Flexi Cap": "data/HDFC_Flexi_Cap.csv",
    "Parag Parikh Flexi Cap": "data/Parag_Parikh_Flexi_Cap.csv",
    "ICICI Large Cap": "data/ICICI_Large_Cap.csv",
    "SBI Small Cap": "data/SBI_Small_Cap.csv",
    "Nippon Small Cap": "data/Nippon_Small_Cap.csv",
    "Axis Large & Mid Cap": "data/Axis Large & Mid Cap.csv",
    "SBI Focused Fund": "data/SBI Focused Fund.csv",
    "SBI Contra Fund": "data/SBI Contra Fund.csv"
}


# ==========================================
# 2. LOAD AND CLEAN ALL FUND DATA
# ==========================================

nav_series = {}

for fund_name, file_path in fund_files.items():

    df = pd.read_csv(file_path)

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df["nav"] = pd.to_numeric(
        df["nav"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["date", "nav"]
    )

    df = df[df["nav"] > 0]

    df = df.sort_values("date")

    df = df.drop_duplicates(
        subset="date",
        keep="last"
    )

    if df.empty:
        raise ValueError(
            f"No valid NAV data found for {fund_name}"
        )

    nav_series[fund_name] = (
        df.set_index("date")["nav"]
    )


# ==========================================
# 3. ALIGN ALL FUNDS ON COMMON DATES
# ==========================================

aligned_nav = pd.concat(
    nav_series,
    axis=1,
    join="inner"
)

aligned_nav = aligned_nav.dropna()

aligned_nav = aligned_nav.sort_index()

if len(aligned_nav) < 2:
    raise ValueError(
        "Insufficient common NAV dates."
    )

print("\n===================================")
print("COMMON DATE VALIDATION")
print("===================================")

print("Common Start:", aligned_nav.index.min().date())
print("Common End:", aligned_nav.index.max().date())
print("Common NAV Records:", len(aligned_nav))

print(
    "Funds Included:",
    len(aligned_nav.columns)
)

# Check gaps between common observation dates
date_gaps = aligned_nav.index.to_series().diff().dt.days.dropna()

print(
    "Largest Calendar Date Gap:",
    date_gaps.max(),
    "days"
)

if date_gaps.max() > 7:
    print(
        "WARNING: Large date gaps exist. "
        "Annualized daily metrics need cautious interpretation."
    )


# ==========================================
# 4. STORE FUND FEATURES
# ==========================================

fund_features = []


# ==========================================
# 5. PROCESS EACH FUND
# ==========================================

for fund_name in aligned_nav.columns:

    print("\n================================")
    print("Processing:", fund_name)
    print("================================")

    df = aligned_nav[[fund_name]].copy()

    df = df.rename(
        columns={fund_name: "nav"}
    )

    df = df.reset_index()

    df = df.rename(
        columns={"index": "date"}
    )

    # Calculate daily returns
    df["daily_return"] = (
        df["nav"].pct_change() * 100
    )

    daily_returns = (
        df["daily_return"].dropna()
    )

    if len(daily_returns) < 2:
        print("Insufficient return data.")
        continue

    # Calculate actual analysis duration
    actual_years = (
        (df["date"].iloc[-1] - df["date"].iloc[0]).days
        / 365.25
    )

    if actual_years <= 0:
        print("Invalid analysis duration.")
        continue

    # Annualization factor based on common observations
    periods_per_year = (
        len(daily_returns) / actual_years
    )

    print("Common NAV Records:", len(df))
    print("Analysis Years:", round(actual_years, 2))


    # ======================================
    # 6. ANNUALIZED ARITHMETIC RETURN
    # ======================================

    annualized_arithmetic_return = (
        daily_returns.mean() * periods_per_year
    )


    # ======================================
    # 7. ANNUALIZED VOLATILITY
    # ======================================

    daily_volatility = daily_returns.std()

    annualized_volatility = (
        daily_volatility * np.sqrt(periods_per_year)
    )


    # ======================================
    # 8. MAXIMUM DRAWDOWN
    # ======================================

    df["peak"] = df["nav"].cummax()

    df["drawdown"] = (
        (df["nav"] - df["peak"])
        / df["peak"]
    ) * 100

    maximum_drawdown = df["drawdown"].min()


    # ======================================
    # 9. SHARPE RATIO
    # ======================================

    risk_free_rate = 0.06

    period_risk_free_rate = (
        (1 + risk_free_rate)
        ** (1 / periods_per_year) - 1
    ) * 100

    excess_returns = (
        daily_returns - period_risk_free_rate
    )

    if daily_volatility > 0:

        sharpe_ratio = (
            excess_returns.mean()
            / daily_volatility
        ) * np.sqrt(periods_per_year)

    else:
        sharpe_ratio = None


    # ======================================
    # 10. CAGR CALCULATION
    # ======================================

    latest_nav = df["nav"].iloc[-1]

    latest_date = df["date"].iloc[-1]

    cagr_results = {}

    for years in [1, 3, 5]:

        target_date = (
            latest_date - pd.DateOffset(years=years)
        )

        date_difference = (
            df["date"] - target_date
        ).abs()

        old_index = date_difference.idxmin()

        old_nav = df.loc[old_index, "nav"]

        old_date = df.loc[old_index, "date"]

        actual_cagr_years = (
            (latest_date - old_date).days / 365.25
        )

        if actual_cagr_years > 0:

            cagr = (
                (latest_nav / old_nav)
                ** (1 / actual_cagr_years) - 1
            ) * 100

            cagr_results[years] = round(cagr, 2)

        else:
            cagr_results[years] = None


    # ======================================
    # 11. DISPLAY RESULTS
    # ======================================

    print(
        "Annualized Arithmetic Return:",
        round(annualized_arithmetic_return, 2), "%"
    )

    print(
        "Annualized Volatility:",
        round(annualized_volatility, 2), "%"
    )

    print(
        "Maximum Drawdown:",
        round(maximum_drawdown, 2), "%"
    )

    print(
        "Sharpe Ratio:",
        round(sharpe_ratio, 2)
        if sharpe_ratio is not None
        else "N/A"
    )

    print("1-Year CAGR:", cagr_results[1], "%")
    print("3-Year CAGR:", cagr_results[3], "%")
    print("5-Year CAGR:", cagr_results[5], "%")


    # ======================================
    # 12. STORE FEATURES
    # ======================================

    fund_features.append({

        "Fund": fund_name,

        "Annualized_Arithmetic_Return":
            annualized_arithmetic_return,

        "Annualized_Volatility":
            annualized_volatility,

        "Maximum_Drawdown":
            maximum_drawdown,

        "Sharpe_Ratio":
            sharpe_ratio,

        "CAGR_1Y":
            cagr_results[1],

        "CAGR_3Y":
            cagr_results[3],

        "CAGR_5Y":
            cagr_results[5]

    })


# ==========================================
# 13. CREATE FINAL DATASET
# ==========================================

features_df = pd.DataFrame(
    fund_features
)

if len(features_df) != len(fund_files):
    raise ValueError(
        "Some funds were not processed successfully."
    )

if features_df.isnull().any().any():
    raise ValueError(
        "Missing values found in the final feature dataset."
    )


# ==========================================
# 14. DISPLAY FINAL DATASET
# ==========================================

print("\n===================================")
print("FINAL MACHINE LEARNING DATASET")
print("===================================")

print(
    features_df.round(2).to_string(index=False)
)


# ==========================================
# 15. SAVE DATASET
# ==========================================

os.makedirs("data", exist_ok=True)

features_df.to_csv(
    "data/fund_features.csv",
    index=False
)

print("\nDataset saved successfully!")
print("File: data/fund_features.csv")
print("Total Funds:", len(features_df))
