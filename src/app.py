import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

from features import build_features

st.set_page_config(page_title="SmartCart Agglomerative Segmentation", layout="wide")
st.title("SmartCart Customer Segmentation (Agglomerative)")

ARTIFACTS = Path("artifacts")

@st.cache_resource
def load_artifacts():
    preprocessor = joblib.load(ARTIFACTS / "preprocessor.joblib")
    assigner = joblib.load(ARTIFACTS / "cluster_assigner.joblib")
    profiles = pd.read_csv(ARTIFACTS / "cluster_profiles.csv", index_col=0)
    meta = json.loads((ARTIFACTS / "meta.json").read_text())
    return preprocessor, assigner, profiles, meta

preprocessor, assigner, profiles, meta = load_artifacts()
ref_date = pd.to_datetime(meta["reference_date"])

with st.expander("Saved Training Cluster Profiles", expanded=True):
    st.dataframe(profiles, width="stretch")

tab_batch, tab_single = st.tabs(["Batch CSV Scoring", "Single Customer"])

with tab_batch:
    uploaded = st.file_uploader("Upload customer CSV", type="csv")
    if uploaded:
        raw = pd.read_csv(uploaded)
        scored_df, feat_df = build_features(raw, reference_date=ref_date)
        X_proc = preprocessor.transform(feat_df)
        scored_df["Cluster"] = assigner.predict(X_proc)

        st.subheader("Cluster Counts")
        st.bar_chart(scored_df["Cluster"].value_counts().sort_index())

        st.subheader("Segmented Preview")
        st.dataframe(scored_df.head(25), width="stretch")

        st.download_button(
            "Download Segmented CSV",
            scored_df.to_csv(index=False),
            file_name="smartcart_agglomerative_segments.csv",
            mime="text/csv",
        )

with tab_single:
    col1, col2, col3 = st.columns(3)
    income = col1.number_input("Income", min_value=0.0, value=55000.0, step=1000.0)
    recency = col2.number_input("Recency (days)", min_value=0, value=30)
    spending = col3.number_input("Total Spending", min_value=0.0, value=600.0, step=50.0)

    education = col1.selectbox("Education", ["Basic", "2n Cycle", "Graduation", "Master", "PhD"])
    living_with = col2.selectbox("Living_With", ["Alone", "Partner"])
    age = col3.number_input("Age", min_value=18, max_value=100, value=42)

    if st.button("Assign Cluster"):
        single_raw = pd.DataFrame([{
            "Income": income,
            "Recency": recency,
            "Total_Spending": spending,
            "Education": education,
            "Living_With": living_with,
            "Year_Birth": ref_date.year - age,
            "Dt_Customer": ref_date.strftime("%d-%m-%Y"),
        }])
        _, feat_df = build_features(single_raw, reference_date=ref_date)
        X_proc = preprocessor.transform(feat_df)
        cluster_id = int(assigner.predict(X_proc)[0])
        st.success(f"Assigned Cluster: **{cluster_id}**")