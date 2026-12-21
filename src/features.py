import pandas as pd

NUM_COLS = [
    "Income", "Recency", "NumDealsPurchases", "NumWebPurchases",
    "NumCatalogPurchases", "NumStorePurchases", "NumWebVisitsMonth",
    "Complain", "Response", "Age", "Customer_Tenure_Days",
    "Total_Spending", "Total_Children",
]
CAT_COLS = ["Education", "Living_With"]

def build_features(raw_df: pd.DataFrame, reference_date: pd.Timestamp):
    df = raw_df.copy()

    dt = pd.to_datetime(df["Dt_Customer"], dayfirst=True, errors="coerce")
    df["Customer_Tenure_Days"] = (reference_date - dt).dt.days.clip(lower=0)
    df["Age"] = reference_date.year - pd.to_numeric(df["Year_Birth"], errors="coerce")

    spend_cols = [
        "MntWines", "MntFruits", "MntMeatProducts",
        "MntFishProducts", "MntSweetProducts", "MntGoldProds",
    ]
    existing_spend = [c for c in spend_cols if c in df.columns]
    df["Total_Spending"] = df[existing_spend].sum(axis=1) if existing_spend else 0.0

    kid_series = df["Kidhome"] if "Kidhome" in df.columns else pd.Series(0, index=df.index)
    teen_series = df["Teenhome"] if "Teenhome" in df.columns else pd.Series(0, index=df.index)

    kid_home = pd.to_numeric(kid_series, errors="coerce").fillna(0)
    teen_home = pd.to_numeric(teen_series, errors="coerce").fillna(0)
    df["Total_Children"] = kid_home + teen_home

    df["Income"] = pd.to_numeric(df["Income"], errors="coerce")
    df["Income"] = df["Income"].fillna(df["Income"].median())

    for col in NUM_COLS:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    for col in CAT_COLS:
        if col not in df.columns:
            df[col] = "Unknown"
        df[col] = df[col].fillna("Unknown").astype(str)

    return df, df[NUM_COLS + CAT_COLS]