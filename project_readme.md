# 🏠 House Price Prediction System

An end-to-end Machine Learning web application that predicts residential property prices in King County, USA (`kc_house_data.csv`), built with **XGBoost**, **Scikit-Learn**, and **Streamlit**.

**Author:** Ruby Maurya

---

## 📋 Project Overview

Accurately estimating real estate prices helps buyers, sellers, and real estate professionals make data-driven decisions without relying solely on manual appraisals. This project implements a complete data science pipeline:

1. **Data Cleaning & Imputation:** Handling missing values (`sqft_above`) using median imputation.
2. **Feature Engineering:**
   * Extracted temporal components (`Year`, `Month`, `Day`) from property sale dates.
   * Created a binary `renovated` indicator from `yr_renovated`.
   * Applied **K-Means Spatial Clustering** (`n_clusters=3`) on geographic coordinates (`lat`, `long`) to group properties into location zones (`lat_long_cluster`).
3. **Model Training & Evaluation:** Evaluated multiple regression algorithms (Linear Regression, Decision Tree, Random Forest, SVR, KNN, Gradient Boosting, and XGBoost) using cross-validation and hyperparameter tuning. **XGBoost Regressor** achieved the strongest performance ($R^2 \approx 0.875$).
4. **Interactive Web Application:** Built a responsive **Streamlit** frontend with real-time price estimation, price-per-square-foot calculation, and an interactive neighborhood map preview.

---

## 📁 Project Structure

```text
house-price-prediction/
├── kc_house_data.csv          # King County housing dataset (21,613 records)
├── house price prediction.py  # Model training, preprocessing & artifact export script
├── app.py                     # Streamlit web application frontend
├── requirements.txt           # Python dependencies for local & cloud deployment
├── run_app.bat                # One-click Windows launcher script
├── house_price_model.joblib   # Trained Scikit-Learn + XGBoost pipeline
├── kmeans_cluster.joblib      # Trained K-Means spatial clustering model
├── feature_columns.joblib     # Exact ordered list of model input features
└── README.md                  # Project documentation
```

---

## 🛠️ Tech Stack

* **Language:** Python 3.11+
* **Data Manipulation:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn, XGBoost
* **Model Serialization:** Joblib
* **Web Framework & Visualization:** Streamlit

---

## 🚀 Getting Started (Local Setup)

### 1. Clone or Download the Repository
```bash
git clone https://github.com/<your-username>/house-price-prediction.git
cd house-price-prediction
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the Model *(Optional — pre-trained `.joblib` files are already included)*
If you want to retrain the model from scratch on `kc_house_data.csv`:
```bash
python "house price prediction.py"
```

### 4. Run the Streamlit App
```bash
python -m streamlit run app.py
```
*(On Windows, you can also double-click `run_app.bat`.)*

The app will open automatically in your browser at `http://localhost:8501`.
# 🏠 House Price Prediction System

[https://house-price-prediction-qytq6wxcuih8kqkguuzhhj.streamlit.app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)

🔗 **Live Demo:**(https://house-price-prediction-qytq6wxcuih8kqkguuzhhj.streamlit.app)
---

## ☁️ Deployment (Streamlit Community Cloud)

1. Push `app.py`, `requirements.txt`, `house_price_model.joblib`, `kmeans_cluster.joblib`, `feature_columns.joblib`, and `README.md` to a public **GitHub** repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with your GitHub account.
3. Click **New app**, select your repository, set **Main file path** to `app.py`, and click **Deploy**.

---

## 📊 Model Performance Summary

| Metric | Score (XGBoost Pipeline) |
| :--- | :--- |
| **$R^2$ Score** | `0.8747` |
| **RMSE** | `$137,631.59` |
| **MAE** | `$74,892.49` |
