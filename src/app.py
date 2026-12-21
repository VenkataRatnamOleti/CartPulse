import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

from features import build_features, format_cluster_label

st.set_page_config(
    page_title="CartPulse Customer Segments",
    page_icon="🛒",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"


@st.cache_resource
def load_artifacts():
    preprocessor = joblib.load(ARTIFACTS / "preprocessor.joblib")
    assigner = joblib.load(ARTIFACTS / "cluster_assigner.joblib")
    profiles = pd.read_csv(ARTIFACTS / "cluster_profiles.csv", index_col=0)
    labels_path = ARTIFACTS / "cluster_labels.json"
    label_map = json.loads(labels_path.read_text()) if labels_path.exists() else {}
    meta = json.loads((ARTIFACTS / "meta.json").read_text())
    return preprocessor, assigner, profiles, label_map, meta


if not (ARTIFACTS / "preprocessor.joblib").exists():
    st.error("Artifacts not found. Run `python src/train.py` first.")
    st.stop()

preprocessor, assigner, profiles, label_map, meta = load_artifacts()
ref_date = pd.to_datetime(meta["reference_date"])

st.title("🛒 CartPulse Customer Segmentation")
st.caption(
    f"Agglomerative Clustering ({meta.get('linkage', 'ward').title()} linkage) • "
    f"{meta.get('n_clusters', len(profiles))} Personas"
)

st.sidebar.header("Display Options")
show_raw_id = st.sidebar.toggle("Show raw cluster ID column", value=False)

# Persona overview cards
st.subheader("Persona Overview")
card_cols = st.columns(min(len(profiles), 4))
avg_spend = profiles["Total_Spending"].mean() if "Total_Spending" in profiles.columns else 0.0

for idx, (cid, row) in enumerate(profiles.iterrows()):
    col = card_cols[idx % len(card_cols)]
    cid_int = int(cid)
    info = label_map.get(str(cid_int), {})
    persona_name = info.get("label", f"Segment {cid_int}")

    with col:
        with st.container(border=True):
            st.markdown(f"**C{cid_int} — {persona_name}**")
            st.caption(f"{int(row.get('Count', 0))} customers in training")
            if "Total_Spending" in row:
                st.metric(
                    "Avg Spending",
                    f"${row['Total_Spending']:,.0f}",
                    delta=f"{row['Total_Spending'] - avg_spend:+,.0f} vs avg",
                )
            if "Income" in row and "Recency" in row:
                st.write(f"Income: **${row['Income']:,.0f}** | Recency: **{row['Recency']:.0f}d**")
            if "action" in info:
                st.caption(f"💡 {info['action']}")

tab_single, tab_batch, tab_profiles = st.tabs(
    ["Single Customer Lookup", "Batch CSV Scoring", "Profiles Table"]
)

with tab_single:
    c1, c2, c3 = st.columns(3)
    income = c1.number_input("Annual Income ($)", min_value=0.0, value=65000.0, step=1000.0)
    spending = c2.number_input("Total Spending ($)", min_value=0.0, value=850.0, step=50.0)
    recency = c3.number_input("Recency (days since last order)", min_value=0, value=20)

    education = c1.selectbox(
        "Education", ["Basic", "2n Cycle", "Graduation", "Master", "PhD"], index=2
    )
    living_with = c2.selectbox("Living With", ["Alone", "Partner"], index=1)
    age = c3.number_input("Age", min_value=18, max_value=100, value=42)

    k1, k2, k3 = st.columns(3)
    kidhome = k1.number_input("Kids at Home", min_value=0, max_value=5, value=0)
    teenhome = k2.number_input("Teens at Home", min_value=0, max_value=5, value=0)
    web_visits = k3.number_input("Web Visits / Month", min_value=0, max_value=50, value=5)

    if st.button("Predict Persona", type="primary"):
        single_raw = pd.DataFrame(
            [
                {
                    "Income": income,
                    "Total_Spending": spending,
                    "Recency": recency,
                    "Education": education,
                    "Living_With": living_with,
                    "Year_Birth": ref_date.year - age,
                    "Dt_Customer": ref_date.strftime("%d-%m-%Y"),
                    "Kidhome": kidhome,
                    "Teenhome": teenhome,
                    "NumWebVisitsMonth": web_visits,
                }
            ]
        )
        _, feat_df = build_features(single_raw, reference_date=ref_date)
        cid = int(assigner.predict(preprocessor.transform(feat_df))[0])
        info = label_map.get(str(cid), {})

        with st.container(border=True):
            st.markdown(f"### {format_cluster_label(cid, label_map)}")
            st.write(info.get("summary", ""))
            if "action" in info:
                st.info(f"**Recommended Action:** {info['action']}")

        if cid in profiles.index:
            comp = pd.DataFrame(
                {
                    "Customer": [income, spending],
                    "Cluster Avg": [
                        profiles.loc[cid, "Income"],
                        profiles.loc[cid, "Total_Spending"],
                    ],
                },
                index=["Income ($)", "Total Spending ($)"],
            )
            st.bar_chart(comp, width="stretch")

with tab_batch:
    uploaded = st.file_uploader("Upload customer CSV", type="csv")
    if uploaded:
        raw = pd.read_csv(uploaded, sep=None, engine="python")
        scored_df, feat_df = build_features(raw, reference_date=ref_date)
        cluster_ids = assigner.predict(preprocessor.transform(feat_df))

        scored_df["Cluster_ID"] = [int(c) for c in cluster_ids]
        scored_df["Persona"] = [
            format_cluster_label(int(c), label_map) for c in cluster_ids
        ]

        personas = ["All"] + sorted(scored_df["Persona"].unique().tolist())
        selected = st.selectbox("Filter by Persona", personas)
        view_df = (
            scored_df
            if selected == "All"
            else scored_df[scored_df["Persona"] == selected]
        )

        m1, m2 = st.columns(2)
        m1.metric("Customers Scored", len(view_df))
        m2.metric("Top Persona", scored_df["Persona"].mode()[0])

        st.bar_chart(scored_df["Persona"].value_counts(), width="stretch")

        cols_to_show = [c for c in view_df.columns if c != "Cluster_ID" or show_raw_id]
        st.dataframe(view_df[cols_to_show].head(50), width="stretch")

        st.download_button(
            "Download Labeled CSV",
            scored_df.to_csv(index=False),
            file_name="cartpulse_labeled_segments.csv",
            mime="text/csv",
        )

with tab_profiles:
    display_profiles = profiles.copy()
    display_profiles.insert(
        0,
        "Persona",
        [
            format_cluster_label(int(c), label_map)
            for c in display_profiles.index
        ],
    )
    st.dataframe(display_profiles, width="stretch")