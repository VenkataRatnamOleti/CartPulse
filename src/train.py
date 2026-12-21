import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CAT_COLS, NUM_COLS, build_features

ARTIFACTS = Path("artifacts")
ARTIFACTS.mkdir(exist_ok=True)

raw = pd.read_csv("data/cartpulse_customers.csv")
reference_date = pd.to_datetime(raw["Dt_Customer"], dayfirst=True, errors="coerce").max()

df, feature_df = build_features(raw, reference_date=reference_date)

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), NUM_COLS),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
])

X_proc = preprocessor.fit_transform(feature_df)

# Ward linkage requires Euclidean distances
agg = AgglomerativeClustering(n_clusters=4, metric="euclidean", linkage="ward")
labels = agg.fit_predict(X_proc)

# Inference surrogate so new rows can be assigned deterministically
assigner = NearestCentroid()
assigner.fit(X_proc, labels)

# Save cluster profiles for UI display
df["Cluster"] = labels
profiles = (
    df.groupby("Cluster")[["Income", "Total_Spending", "Age", "Recency"]]
    .mean(numeric_only=True)
    .round(1)
)
profiles["Count"] = df.groupby("Cluster").size()

joblib.dump(preprocessor, ARTIFACTS / "preprocessor.joblib")
joblib.dump(assigner, ARTIFACTS / "cluster_assigner.joblib")
profiles.to_csv(ARTIFACTS / "cluster_profiles.csv")

meta = {
    "reference_date": reference_date.isoformat(),
    "num_cols": NUM_COLS,
    "cat_cols": CAT_COLS,
    "n_clusters": 4,
    "linkage": "ward",
}
(ARTIFACTS / "meta.json").write_text(json.dumps(meta, indent=2))