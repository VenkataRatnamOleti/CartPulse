import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import NearestCentroid
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CAT_COLS, NUM_COLS, build_features

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "cartpulse_customers.csv"
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(parents=True, exist_ok=True)

N_CLUSTERS = 4
LINKAGE = "ward"

PERSONA_MAP = {
    0: (
        "Middle Class Family Shoppers",
        "Balanced household spending with steady store and deal-driven purchases.",
        "Promote bundle deals, family packs, and free-shipping thresholds.",
    ),
    1: (
        "Premium Family Shoppers",
        "Higher-income households with strong multi-category and catalog spending.",
        "Offer VIP family perks, early access to seasonal launches, and loyalty rewards.",
    ),
    2: (
        "Digital Browsers",
        "High web visits and online engagement with lighter overall cart totals.",
        "Run retargeting nudges, abandoned-cart incentives, and flash web promos.",
    ),
    3: (
        "Best / High Valued Singles",
        "Top-tier individual spenders with strong recency and specialty item demand.",
        "Prioritize exclusive drops, concierge recommendations, and high-margin upsells.",
    ),
}


def build_cluster_labels(profiles_df: pd.DataFrame) -> dict[str, dict[str, str]]:
    labels = {}
    for cid in profiles_df.index:
        idx = int(cid)
        name, summary, action = PERSONA_MAP.get(
            idx,
            (
                f"Segment {idx}",
                "Custom cluster profile.",
                "Review cluster_profiles.csv to assign a campaign strategy.",
            ),
        )
        labels[str(idx)] = {
            "label": name,
            "summary": summary,
            "action": action,
        }
    return labels


def main():
    raw = pd.read_csv(DATA_PATH, sep=None, engine="python")
    dt_parsed = pd.to_datetime(raw["Dt_Customer"], dayfirst=True, errors="coerce")
    reference_date = dt_parsed.max()
    if pd.isna(reference_date):
        reference_date = pd.Timestamp.today().normalize()

    df, feature_df = build_features(raw, reference_date=reference_date)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ]
    )
    X_proc = preprocessor.fit_transform(feature_df)

    agg = AgglomerativeClustering(
        n_clusters=N_CLUSTERS,
        metric="euclidean",
        linkage=LINKAGE,
    )
    labels = agg.fit_predict(X_proc)

    # Surrogate assigner for scoring new customers
    assigner = NearestCentroid()
    assigner.fit(X_proc, labels)

    df["Cluster"] = labels
    summary_cols = [
        c
        for c in [
            "Income",
            "Total_Spending",
            "Age",
            "Recency",
            "NumWebVisitsMonth",
            "Total_Children",
        ]
        if c in df.columns
    ]
    profiles = df.groupby("Cluster")[summary_cols].mean(numeric_only=True).round(1)
    profiles["Count"] = df.groupby("Cluster").size()

    label_map = build_cluster_labels(profiles)

    joblib.dump(preprocessor, ARTIFACTS / "preprocessor.joblib")
    joblib.dump(assigner, ARTIFACTS / "cluster_assigner.joblib")
    profiles.to_csv(ARTIFACTS / "cluster_profiles.csv")
    (ARTIFACTS / "cluster_labels.json").write_text(json.dumps(label_map, indent=2))

    meta = {
        "reference_date": reference_date.isoformat(),
        "num_cols": NUM_COLS,
        "cat_cols": CAT_COLS,
        "n_clusters": N_CLUSTERS,
        "linkage": LINKAGE,
    }
    (ARTIFACTS / "meta.json").write_text(json.dumps(meta, indent=2))

    print(f"Saved artifacts to {ARTIFACTS}")
    print(profiles)


if __name__ == "__main__":
    main()