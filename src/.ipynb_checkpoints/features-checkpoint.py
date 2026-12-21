import pandas as pd

NUM_COLS = [
    "Income",
    "Recency",
    "NumDealsPurchases",
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases",
    "NumWebVisitsMonth",
    "Complain",
    "Response",
    "Age",
    "Customer_Tenure_Days",
    "Total_Spending",
    "Total_Children",
]
CAT_COLS = ["Education", "Living_With"]

EDUCATION_MAP = {
    "Basic": "Basic",
    "2n Cycle": "2n Cycle",
    "Graduation": "Graduation",
    "Master": "Master",
    "PhD": "PhD",
}

MARITAL_TO_LIVING_WITH = {
    "Married": "Partner",
    "Together": "Partner",
    "Single": "Alone",
    "Divorced": "Alone",
    "Widow": "Alone",
    "Alone": "Alone",
    "Absurd": "Alone",
    "YOLO": "Alone",
    "Partner": "Partner",
}


def build_features(raw_df: pd.DataFrame, reference_date: pd.Timestamp):
    df = raw_df.copy()

    # Tenure & Age relative to locked reference_date
    if "Dt_Customer" in df.columns:
        dt = pd.to_datetime(df["Dt_Customer"], dayfirst=True, errors="coerce")
        dt = dt.fillna(reference_date)
    else:
        dt = pd.Series(reference_date, index=df.index)

    df["Customer_Tenure_Days"] = (reference_date - dt).dt.days.clip(lower=0)

    if "Year_Birth" in df.columns:
        birth_year = pd.to_numeric(df["Year_Birth"], errors="coerce")
        df["Age"] = (reference_date.year - birth_year).fillna(42).clip(18, 100)
    elif "Age" in df.columns:
        df["Age"] = pd.to_numeric(df["Age"], errors="coerce").fillna(42).clip(18, 100)
    else:
        df["Age"] = 42

    # Total spending (use provided Total_Spending if category columns are absent)
    spend_cols = [
        "MntWines",
        "MntFruits",
        "MntMeatProducts",
        "MntFishProducts",
        "MntSweetProducts",
        "MntGoldProds",
    ]
    existing_spend = [c for c in spend_cols if c in df.columns]
    if existing_spend:
        spend_sum = df[existing_spend].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)
        if "Total_Spending" in df.columns:
            existing_total = pd.to_numeric(df["Total_Spending"], errors="coerce")
            df["Total_Spending"] = existing_total.fillna(spend_sum)
        else:
            df["Total_Spending"] = spend_sum
    elif "Total_Spending" in df.columns:
        df["Total_Spending"] = pd.to_numeric(df["Total_Spending"], errors="coerce").fillna(0)
    else:
        df["Total_Spending"] = 0.0

    # Children (safe Series handling so pd.to_numeric never gets a scalar)
    kid_series = df["Kidhome"] if "Kidhome" in df.columns else pd.Series(0, index=df.index)
    teen_series = df["Teenhome"] if "Teenhome" in df.columns else pd.Series(0, index=df.index)
    kid_home = pd.to_numeric(kid_series, errors="coerce").fillna(0)
    teen_home = pd.to_numeric(teen_series, errors="coerce").fillna(0)
    df["Total_Children"] = kid_home + teen_home

    # Income imputation
    if "Income" in df.columns:
        income_num = pd.to_numeric(df["Income"], errors="coerce")
        median_income = income_num.median()
        fallback_income = 55000.0 if pd.isna(median_income) else float(median_income)
        df["Income"] = income_num.fillna(fallback_income)
    else:
        df["Income"] = 55000.0

    # Numeric columns
    for col in NUM_COLS:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Categorical columns
    if "Education" in df.columns:
        edu = df["Education"].fillna("Graduation").astype(str).str.strip()
        df["Education"] = edu.map(EDUCATION_MAP).fillna(edu)
    else:
        df["Education"] = "Graduation"

    if "Living_With" in df.columns:
        lw = df["Living_With"].fillna("Alone").astype(str).str.strip()
        df["Living_With"] = lw.map(MARITAL_TO_LIVING_WITH).fillna(lw)
    elif "Marital_Status" in df.columns:
        ms = df["Marital_Status"].fillna("Alone").astype(str).str.strip()
        df["Living_With"] = ms.map(MARITAL_TO_LIVING_WITH).fillna("Alone")
    else:
        df["Living_With"] = "Alone"

    return df, df[NUM_COLS + CAT_COLS]


def format_cluster_label(cluster_id: int, label_map: dict) -> str:
    info = label_map.get(str(int(cluster_id)), {})
    name = info.get("label", f"Segment {cluster_id}")
    return f"C{cluster_id} — {name}"