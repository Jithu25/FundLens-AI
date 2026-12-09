
import pandas as pd
import matplotlib.pyplot as plt

# Load mutual fund dataset
df = pd.read_csv(
    "data/hdfc_flexi_cap_fund.csv"
)

# Convert date column into datetime
df["date"] = pd.to_datetime(df["date"])

# Sort data by date
df = df.sort_values("date")


# Calculate daily percentage returns
df["daily_return"] = df["nav"].pct_change() * 100


# Calculate daily volatility
daily_volatility = df["daily_return"].std()

# Calculate annualized volatility
annual_volatility = daily_volatility * (252 ** 0.5)

# Display volatility
print("\nRisk Analysis:")

print(
    "Daily Volatility:",
    round(daily_volatility, 4),
    "%"
)

print(
    "Annualized Volatility:",
    round(annual_volatility, 2),
    "%"
)


# Display first 10 records
print("\nDaily Returns:")
print(df[["date", "nav", "daily_return"]].head(10))

# Display return statistics
print("\nReturn Statistics:")
print(df["daily_return"].describe())


# Create figure
plt.figure(figsize=(12, 5))

# Plot NAV trend
plt.plot(
    df["date"],
    df["nav"],
    label="HDFC Flexi Cap Fund"
)

# Add chart title
plt.title("Historical Mutual Fund NAV")

# Add axis labels
plt.xlabel("Date")
plt.ylabel("NAV (₹)")

# Display legend and grid
plt.legend()
plt.grid(True)

# Display chart
plt.show()



# Calculate running maximum NAV
df["peak"] = df["nav"].cummax()

# Calculate drawdown percentage
df["drawdown"] = (
    (df["nav"] - df["peak"]) / df["peak"]
) * 100

# Calculate maximum drawdown
max_drawdown = df["drawdown"].min()

# Display result
print("\nMaximum Drawdown Analysis:")

print(
    "Maximum Drawdown:",
    round(max_drawdown, 2),
    "%"
)


# Calculate annualized average return
annual_return = (
    df["daily_return"].mean() * 252
)

# Assumed annual risk-free rate
risk_free_rate = 6

# Calculate Sharpe Ratio
sharpe_ratio = (
    (annual_return - risk_free_rate)
    / annual_volatility
)

# Display Sharpe Ratio
print("\nSharpe Ratio Analysis:")

print(
    "Annualized Return:",
    round(annual_return, 2),
    "%"
)

print(
    "Risk-Free Rate:",
    risk_free_rate,
    "%"
)

print(
    "Sharpe Ratio:",
    round(sharpe_ratio, 2)
)

# Plot Drawdown
plt.figure(figsize=(12, 5))

plt.plot(
    df["date"],
    df["drawdown"],
    label="Drawdown"
)

plt.title("Historical Mutual Fund Drawdown")
plt.xlabel("Date")
plt.ylabel("Drawdown (%)")

plt.legend()
plt.grid(True)
plt.show()


# Calculate historical returns

latest_nav = df["nav"].iloc[-1]

nav_1_year = df["nav"].iloc[-253]
nav_3_year = df["nav"].iloc[-757]
nav_5_year = df["nav"].iloc[-1261]

return_1_year = ((latest_nav - nav_1_year) / nav_1_year) * 100
return_3_year = ((latest_nav - nav_3_year) / nav_3_year) * 100
return_5_year = ((latest_nav - nav_5_year) / nav_5_year) * 100

print("\nHistorical Returns:")
print("1-Year Return:", round(return_1_year, 2), "%")
print("3-Year Return:", round(return_3_year, 2), "%")
print("5-Year Return:", round(return_5_year, 2), "%")

# Calculate CAGR

cagr_1_year = (
    ((latest_nav / nav_1_year) ** (1 / 1)) - 1
) * 100

cagr_3_year = (
    ((latest_nav / nav_3_year) ** (1 / 3)) - 1
) * 100

cagr_5_year = (
    ((latest_nav / nav_5_year) ** (1 / 5)) - 1
) * 100

print("\nCAGR Analysis:")
print("1-Year CAGR:", round(cagr_1_year, 2), "%")
print("3-Year CAGR:", round(cagr_3_year, 2), "%")
print("5-Year CAGR:", round(cagr_5_year, 2), "%")

# Plot Daily Return Distribution

plt.figure(figsize=(10, 5))

plt.hist(
    df["daily_return"].dropna(),
    bins=50
)

plt.title("Distribution of Daily Mutual Fund Returns")
plt.xlabel("Daily Return (%)")
plt.ylabel("Frequency")

plt.grid(True)
plt.show()