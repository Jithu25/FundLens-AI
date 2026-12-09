
import streamlit as st
import pandas as pd
import plotly.express as px


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="FundLens AI",
    page_icon="📊",
    layout="wide"
)


# ==========================================
# 2. DASHBOARD HEADER
# ==========================================

st.title("📊 FundLens AI")

st.subheader(
    "Indian Mutual Fund Intelligence & Risk Analysis"
)

st.write(
    "Explore mutual fund performance, risk metrics "
    "and machine learning insights."
)


# ==========================================
# 3. LOAD ANALYSIS DATA
# ==========================================

df = pd.read_csv("data/fund_features.csv")

RETURN_COL = "Annualized_Arithmetic_Return"


# Check required columns

required_columns = [
    "Fund",
    RETURN_COL,
    "Annualized_Volatility",
    "Maximum_Drawdown",
    "Sharpe_Ratio",
    "CAGR_1Y",
    "CAGR_3Y",
    "CAGR_5Y"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error(
        f"Missing columns in fund_features.csv: {missing_columns}"
    )
    st.stop()


# ==========================================
# 4. MUTUAL FUND ANALYSIS
# ==========================================

st.header("📊 Mutual Fund Analysis")

st.write("Overview of the selected mutual funds.")

st.dataframe(
    df,
    use_container_width=True
)


# ==========================================
# 5. KEY STATISTICS
# ==========================================

st.subheader("Key Statistics")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Mutual Funds",
    len(df)
)

col2.metric(
    "Average Annualized Return",
    f"{df[RETURN_COL].mean():.2f}%"
)

col3.metric(
    "Average Annualized Volatility",
    f"{df['Annualized_Volatility'].mean():.2f}%"
)


# ==========================================
# 6. ANNUALIZED RETURN COMPARISON
# ==========================================

st.subheader("📈 Annualized Return Comparison")

st.bar_chart(
    df.set_index("Fund")[RETURN_COL]
)


# ==========================================
# 7. ADVANCED ANALYSIS DASHBOARD
# ==========================================

st.divider()

st.header("🔍 Advanced Fund Analysis")

tab1, tab2, tab3 = st.tabs([
    "Risk vs Return",
    "ML Insights",
    "NAV Explorer"
])


# ==========================================
# TAB 1: RISK VS RETURN
# ==========================================

with tab1:

    st.subheader("Risk and Return Distribution")

    fig = px.scatter(
        df,
        x="Annualized_Volatility",
        y=RETURN_COL,
        color="Fund",
        size="CAGR_5Y",
        hover_name="Fund",
        title="Mutual Fund Risk vs Return"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )



# ==========================================
# TAB 2: MACHINE LEARNING INSIGHTS
# ==========================================

with tab2:

    # ======================================
    # 1. K-MEANS CLUSTERING
    # ======================================

    st.subheader("K-Means Clustering")

    cluster_df = pd.read_csv(
        "data/fund_clusters.csv"
    )

    fig = px.scatter(
        cluster_df,
        x=RETURN_COL,
        y="Annualized_Volatility",
        color="Cluster",
        hover_name="Fund",
        title="Mutual Fund Clusters"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ======================================
    # 2. CLUSTER PROFILES
    # ======================================

    st.subheader("Cluster Characteristics")

    cluster_summary = cluster_df.groupby(
        "Cluster"
    ).agg(
        Fund_Count=("Fund", "count"),
        Average_Return=(
            RETURN_COL,
            "mean"
        ),
        Average_Volatility=(
            "Annualized_Volatility",
            "mean"
        )
    ).reset_index()

    st.dataframe(
        cluster_summary.round(2),
        use_container_width=True
    )

    # ======================================
    # 3. AUTOMATIC CLUSTER EXPLANATION
    # ======================================

    overall_return = cluster_df[
        RETURN_COL
    ].mean()

    overall_volatility = cluster_df[
        "Annualized_Volatility"
    ].mean()

    st.subheader("Cluster Explanations")

    for _, row in cluster_summary.iterrows():

        cluster_id = row["Cluster"]

        avg_return = row["Average_Return"]

        avg_volatility = row[
            "Average_Volatility"
        ]

        st.markdown(
            f"### Cluster {cluster_id}"
        )

        if (
            avg_return > overall_return
            and avg_volatility > overall_volatility
        ):

            st.write(
                "This cluster has relatively "
                "higher returns and higher volatility."
            )

        elif (
            avg_return > overall_return
            and avg_volatility <= overall_volatility
        ):

            st.write(
                "This cluster has relatively "
                "higher returns and lower volatility."
            )

        elif (
            avg_return <= overall_return
            and avg_volatility > overall_volatility
        ):

            st.write(
                "This cluster has relatively "
                "lower returns and higher volatility."
            )

        else:

            st.write(
                "This cluster has relatively "
                "lower returns and lower volatility."
            )

        st.write(
            f"Number of funds: {int(row['Fund_Count'])}"
        )

    # ======================================
    # 4. ISOLATION FOREST
    # ======================================

    st.subheader(
        "Isolation Forest Anomaly Detection"
    )

    anomaly_df = pd.read_csv(
        "data/fund_anomalies.csv"
    )

    anomaly_df["Status"] = anomaly_df[
        "Anomaly"
    ].map({
        1: "Normal",
        -1: "Anomaly Detected"
    })

    st.dataframe(
        anomaly_df[
            [
                "Fund",
                RETURN_COL,
                "Annualized_Volatility",
                "Status"
            ]
        ],
        use_container_width=True
    )

    # ======================================
    # 5. ANOMALY EXPLANATION
    # ======================================

    st.subheader("Anomaly Explanation")

    detected_anomalies = anomaly_df[
        anomaly_df["Anomaly"] == -1
    ]

    if not detected_anomalies.empty:

        for _, row in detected_anomalies.iterrows():

            return_difference = (
                row[RETURN_COL] - overall_return
            )

            volatility_difference = (
                row["Annualized_Volatility"]
                - overall_volatility
            )

            st.warning(
                f"{row['Fund']} was identified "
                "as an unusual return-risk combination."
            )

            st.write(
                f"Return difference from dataset average: "
                f"{return_difference:.2f} percentage points"
            )

            st.write(
                f"Volatility difference from dataset average: "
                f"{volatility_difference:.2f} percentage points"
            )

            st.caption(
                "An anomaly does not mean a fund is bad. "
                "It indicates unusual characteristics "
                "relative to the funds analysed."
            )

    else:

        st.success(
            "No unusual funds were detected."
        )


    # ======================================
    # 6. FUND RISK CLASSIFICATION
    # ======================================

    st.subheader("Fund Risk Classification")

    risk_df = pd.read_csv(
        "data/fund_risk_categories.csv"
    )

    st.dataframe(
        risk_df[
            [
                "Fund",
                "Annualized_Volatility",
                "Risk_Category"
            ]
        ],
        use_container_width=True
    )

    risk_counts = risk_df[
        "Risk_Category"
    ].value_counts().reset_index()

    risk_counts.columns = [
        "Risk Category",
        "Fund Count"
    ]

    fig = px.bar(
        risk_counts,
        x="Risk Category",
        y="Fund Count",
        color="Risk Category",
        title="Fund Risk Distribution"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Risk categories are based on project-defined "
        "annualized volatility thresholds, not official "
        "SEBI risk classifications."
    )



# ==========================================
# TAB 3: HISTORICAL NAV EXPLORER
# ==========================================

with tab3:

    st.subheader("Historical NAV Analysis")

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

    selected_fund = st.selectbox(
        "Select Mutual Fund",
        list(fund_files.keys())
    )

    nav_df = pd.read_csv(
        fund_files[selected_fund]
    )

    nav_df["date"] = pd.to_datetime(
        nav_df["date"]
    )

    nav_df = nav_df.sort_values("date")

    fig = px.line(
        nav_df,
        x="date",
        y="nav",
        title=f"{selected_fund} - Historical NAV"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )



# ==========================================
# 8. SIP INVESTMENT CALCULATOR
# ==========================================

st.divider()

st.header("💰 SIP Investment Calculator")

st.write(
    "Estimate the future value of a monthly SIP investment."
)

col1, col2, col3 = st.columns(3)

with col1:

    monthly_sip = st.number_input(
        "Monthly Investment (₹)",
        min_value=500,
        max_value=1000000,
        value=5000,
        step=500
    )

with col2:

    years = st.number_input(
        "Investment Duration (Years)",
        min_value=1,
        max_value=40,
        value=10
    )

with col3:

    expected_return = st.number_input(
        "Expected Annual Return (%)",
        min_value=1.0,
        max_value=30.0,
        value=12.0,
        step=0.5
    )


# SIP calculation

months = years * 12

monthly_rate = expected_return / 100 / 12

future_value = monthly_sip * (
    ((1 + monthly_rate) ** months - 1)
    / monthly_rate
) * (1 + monthly_rate)

total_investment = monthly_sip * months

estimated_gain = future_value - total_investment


# Display SIP results

st.subheader("SIP Results")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Investment",
    f"₹{total_investment:,.0f}"
)

col2.metric(
    "Estimated Value",
    f"₹{future_value:,.0f}"
)

col3.metric(
    "Estimated Gain",
    f"₹{estimated_gain:,.0f}"
)

st.caption(
    "Illustrative calculation assuming monthly contributions "
    "and a constant monthly compounded return. Actual returns "
    "are not guaranteed."
)


# ==========================================
# 9. MUTUAL FUND COMPARISON
# ==========================================

st.divider()

st.header("⚖️ Mutual Fund Comparison")

fund_names = df["Fund"].tolist()

col1, col2 = st.columns(2)

with col1:

    fund1 = st.selectbox(
        "Select First Fund",
        fund_names,
        index=0,
        key="fund1"
    )

with col2:

    fund2 = st.selectbox(
        "Select Second Fund",
        fund_names,
        index=1 if len(fund_names) > 1 else 0,
        key="fund2"
    )


if fund1 == fund2:

    st.warning("Please select two different funds.")

else:

    first = df[df["Fund"] == fund1].iloc[0]

    second = df[df["Fund"] == fund2].iloc[0]

    comparison = pd.DataFrame({

        fund1: [
            first[RETURN_COL],
            first["Annualized_Volatility"],
            first["Maximum_Drawdown"],
            first["Sharpe_Ratio"],
            first["CAGR_1Y"],
            first["CAGR_3Y"],
            first["CAGR_5Y"]
        ],

        fund2: [
            second[RETURN_COL],
            second["Annualized_Volatility"],
            second["Maximum_Drawdown"],
            second["Sharpe_Ratio"],
            second["CAGR_1Y"],
            second["CAGR_3Y"],
            second["CAGR_5Y"]
        ]

    }, index=[
        "Annualized Arithmetic Return (%)",
        "Annualized Volatility (%)",
        "Maximum Drawdown (%)",
        "Sharpe Ratio",
        "1-Year CAGR (%)",
        "3-Year CAGR (%)",
        "5-Year CAGR (%)"
    ])

    st.subheader("Comparison Results")

    st.dataframe(
        comparison.round(2),
        use_container_width=True
    )

    st.subheader("Visual Comparison")

    st.bar_chart(
        comparison.T
    )


# ==========================================
# 10. DOWNLOAD ANALYSIS REPORTS
# ==========================================

st.divider()

st.header("📥 Download Analysis Reports")

st.write(
    "Download the mutual fund analysis results."
)

col1, col2, col3 = st.columns(3)


with col1:

    st.download_button(
        label="Download Fund Analysis",
        data=df.to_csv(index=False),
        file_name="fund_analysis.csv",
        mime="text/csv"
    )


with col2:

    cluster_df = pd.read_csv(
        "data/fund_clusters.csv"
    )

    st.download_button(
        label="Download Clustering Results",
        data=cluster_df.to_csv(index=False),
        file_name="fund_clusters.csv",
        mime="text/csv"
    )


with col3:

    anomaly_df = pd.read_csv(
        "data/fund_anomalies.csv"
    )

    st.download_button(
        label="Download Anomaly Results",
        data=anomaly_df.to_csv(index=False),
        file_name="fund_anomalies.csv",
        mime="text/csv"
    )


# ==========================================
# 11. PROJECT DISCLAIMER
# ==========================================

st.divider()

st.caption(
    "FundLens AI is an educational data analysis project. "
    "Historical performance and machine learning outputs "
    "do not predict future returns or constitute investment advice."
)
