# FundLens AI – Indian Mutual Fund Intelligence & Risk Analysis Platform

FundLens AI is a Python-based financial data analytics and machine learning project that analyses Indian mutual funds using historical Net Asset Value (NAV) data.

The platform calculates investment performance and risk metrics, groups funds using K-Means clustering, identifies unusual return-risk combinations using Isolation Forest, and presents the results through an interactive Streamlit dashboard.

> **Disclaimer:** This project is developed for educational and analytical purposes. It does not provide investment recommendations or predict future mutual fund returns.

## Features

- Historical NAV data collection for eight Indian mutual funds.
- Data cleaning and common-date alignment.
- Annualized arithmetic return and CAGR calculations.
- Annualized volatility, maximum drawdown and Sharpe ratio.
- K-Means clustering for fund grouping.
- Isolation Forest for anomaly detection.
- Rule-based volatility classification.
- Interactive Streamlit dashboard.
- Fund comparison and historical NAV visualization.
- SIP future-value calculator.
- CSV report downloads.
- Automated data processing and validation pipeline.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Plotly, Matplotlib |
| Machine Learning | Scikit-learn |
| Dashboard | Streamlit |
| Data Source | MFAPI |
| Development | VS Code, Git, GitHub |

## Machine Learning Methods

### 1. K-Means Clustering

Groups mutual funds based on annualized arithmetic return and annualized volatility.

- Feature scaling using StandardScaler.
- Three clusters.
- Silhouette Score used for evaluation.

### 2. Isolation Forest

Identifies unusual return-risk combinations using annualized return and volatility.

### 3. Risk Classification

Uses project-defined annualized volatility thresholds:

- Below 12%: Low Risk
- 12% to below 17%: Moderate Risk
- 17% and above: High Risk

These categories are illustrative and are not official SEBI risk classifications.

## Risk Metrics

- Annualized Arithmetic Return
- CAGR (1-year, 3-year and 5-year)
- Annualized Volatility
- Maximum Drawdown
- Sharpe Ratio

## Project Structure

```text
FundLens_AI/
│
├── data/
│   ├── HDFC_Flexi_Cap.csv
│   ├── Parag_Parikh_Flexi_Cap.csv
│   ├── ICICI_Large_Cap.csv
│   ├── SBI_Small_Cap.csv
│   ├── Nippon_Small_Cap.csv
│   ├── Axis Large & Mid Cap.csv
│   ├── SBI Focused Fund.csv
│   ├── SBI Contra Fund.csv
│   ├── fund_features.csv
│   ├── fund_clusters.csv
│   ├── fund_anomalies.csv
│   └── fund_risk_categories.csv
│
├── src/
│   ├── multiple_funds.py
│   ├── feature_engineering.py
│   ├── clustering.py
│   ├── anomaly_detection.py
│   ├── risk_classification.py
│   └── validate_project.py
│
├── app.py
├── run_pipeline.py
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd FundLens_AI
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

Run the complete data and machine learning pipeline:

```bash
python run_pipeline.py
```

Launch the dashboard:

```bash
streamlit run app.py
```

## Data Source

Historical mutual fund NAV data is collected using the MFAPI service:

https://api.mfapi.in/

The project uses the available historical NAV observations and aligns funds using their common observation dates for comparative analysis.

## Limitations

- The analysis covers only eight selected mutual funds.
- Clustering results depend on the selected features and dataset.
- The Silhouette Score indicates that cluster separation is limited.
- Annualized metrics use average observation frequency; irregular observation intervals may affect estimates.
- Isolation Forest results are exploratory because of the small dataset.
- Risk categories use custom thresholds rather than official fund classifications.
- Historical performance does not guarantee future performance.

## Future Improvements

- Expand the dataset to more mutual funds.
- Add rolling risk and return analysis.
- Add historical SIP investment simulation.
- Improve cluster evaluation and parameter selection.
- Add automated data-quality monitoring.
- Deploy the dashboard online.

## Author

**Jithu Janardanan A.**

BCA – Data Science, Artificial Intelligence and Machine Learning

Yenepoya Institute of Arts Science Commerce and Management

