
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# ==========================================
# 1. LOAD FEATURE DATASET
# ==========================================

df = pd.read_csv("data/fund_features.csv")

print("Fund dataset loaded successfully!")
print("Total funds:", len(df))


# ==========================================
# 2. SELECT FEATURES
# ==========================================

features = df[
    [
        "Annualized_Arithmetic_Return",
        "Annualized_Volatility"
    ]
]


# ==========================================
# 3. STANDARDIZE FEATURES
# ==========================================

scaler = StandardScaler()

scaled_features = scaler.fit_transform(features)


# ==========================================
# 4. APPLY K-MEANS CLUSTERING
# ==========================================

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(scaled_features)


# ==========================================
# 5. DISPLAY CLUSTER RESULTS
# ==========================================

print("\nMutual Fund Clustering Results:")

print(
    df[
        [
            "Fund",
            "Annualized_Arithmetic_Return",
            "Annualized_Volatility",
            "Cluster"
        ]
    ].to_string(index=False)
)


# ==========================================
# 6. EVALUATE CLUSTERING
# ==========================================

score = silhouette_score(
    scaled_features,
    df["Cluster"]
)

print("\nClustering Evaluation:")
print("Silhouette Score:", round(score, 3))


# ==========================================
# 7. SAVE RESULTS
# ==========================================

df.to_csv(
    "data/fund_clusters.csv",
    index=False
)

print("\nClustering completed successfully!")
print("Results saved: data/fund_clusters.csv")
