# 🛒 CartPulse — Customer Segmentation with Agglomerative Clustering

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://cartpulse.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikit-learn&logoColor=white)

**CartPulse** is an end-to-end customer segmentation web application built with **Agglomerative Hierarchical Clustering** and deployed on **Streamlit Community Cloud**. It transforms raw customer purchase and demographic data into actionable marketing personas—supporting both **single-customer lookups** and **batch CSV scoring**.

🔗 **Live Demo:** [https://cartpulse.streamlit.app/](https://cartpulse.streamlit.app/)  
📦 **Repository:** [https://github.com/VenkataRatnamOleti/CartPulse](https://github.com/VenkataRatnamOleti/CartPulse)

---

## ✨ Features

- **Persona Overview Dashboard:** Interactive cards displaying each segment's average spending (with delta vs. dataset mean), income, recency, customer count, and recommended marketing action.
- **Single Customer Lookup:** Enter customer demographics, spending, household size, and web visits to immediately predict their persona and compare them against the cluster average.
- **Batch CSV Scoring:** Upload a CSV file of customers to classify them in bulk, filter by persona, visualize segment distribution, and download the labeled CSV.
- **Profiles Table:** Inspect the full summary statistics for every cluster from the training dataset.

---

## 👥 Customer Personas

The model segments customers into **4 distinct personas** using **Ward linkage** and **Euclidean distance**:

| Cluster | Persona | Summary | Recommended Action |
| :--- | :--- | :--- | :--- |
| **C0** | **Middle Class Family Shoppers** | Balanced household spending with steady store and deal-driven purchases. | Promote bundle deals, family packs, and free-shipping thresholds. |
| **C1** | **Premium Family Shoppers** | Higher-income households with strong multi-category and catalog spending. | Offer VIP family perks, early access to seasonal launches, and loyalty rewards. |
| **C2** | **Digital Browsers** | High web visits and online engagement with lighter overall cart totals. | Run retargeting nudges, abandoned-cart incentives, and flash web promos. |
| **C3** | **Best / High Valued Singles** | Top-tier individual spenders with strong recency and specialty item demand. | Prioritize exclusive drops, concierge recommendations, and high-margin upsells. |

---

## 🧠 How Deployment Works (Agglomerative Clustering)

Because scikit-learn's `AgglomerativeClustering` does not provide a native `.predict()` method for unseen data, CartPulse separates offline training from live inference:

1. **Preprocessing (`ColumnTransformer`):** Scales numeric features with `StandardScaler` and encodes categorical features (`Education`, `Living_With`) with `OneHotEncoder`.
2. **Clustering (`AgglomerativeClustering`):** Fits 4 hierarchical clusters (`linkage="ward"`, `metric="euclidean"`) on the preprocessed feature space.
3. **Inference Surrogate (`NearestCentroid`):** Trained on the scaled feature matrix and resulting cluster labels so new single customers or uploaded CSV rows can be assigned deterministically in real time.
4. **Locked `reference_date`:** Saved in `artifacts/meta.json` so `Customer_Tenure_Days` and `Age` remain consistent between training and live predictions.

---

## 📁 Project Structure

```text
CartPulse/
├── artifacts/
│   ├── preprocessor.joblib       # Saved ColumnTransformer (scaler + encoder)
│   ├── cluster_assigner.joblib   # NearestCentroid surrogate for live scoring
│   ├── cluster_profiles.csv      # Cluster averages & customer counts
│   ├── cluster_labels.json       # Persona names, summaries & campaign actions
│   └── meta.json                 # Locked reference_date, feature lists, model config
├── data/
│   └── smartcart_customers.csv   # Training dataset
├── src/
│   ├── features.py               # Shared cleaning & feature engineering pipeline
│   ├── train.py                  # Offline training & artifact export script
│   └── app.py                    # Streamlit web application
├── requirements.txt
└── README.md
```

---

## 🚀 Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/VenkataRatnamOleti/CartPulse.git
cd CartPulse
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. (Optional) Retrain the model & regenerate artifacts
```bash
python src/train.py
```

### 4. Launch the Streamlit app
```bash
streamlit run src/app.py
```

Open `http://localhost:8501` in your browser.

---

## ☁️ Deployment

The app is deployed on **Streamlit Community Cloud**:
1. Push the repository (including `artifacts/`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and create a new app.
3. Select `VenkataRatnamOleti/CartPulse` and set the main file path to `src/app.py`.
4. Deploy.

---

## 🛠️ Tech Stack

- **Language:** Python
- **Machine Learning:** scikit-learn (`AgglomerativeClustering`, `NearestCentroid`, `ColumnTransformer`)
- **Data Processing:** pandas, NumPy
- **Model Persistence:** joblib
- **Web UI & Hosting:** Streamlit, Streamlit Community Cloud