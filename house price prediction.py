import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

# 1. Load Dataset
df = pd.read_csv("kc_house_data.csv")

# 2. Data Cleaning & Feature Engineering
df["sqft_above"] = df["sqft_above"].fillna(df["sqft_above"].median())

df["date"] = pd.to_datetime(df["date"])
df["Year"] = df["date"].dt.year
df["Month"] = df["date"].dt.month
df["Day"] = df["date"].dt.day

df["renovated"] = df["yr_renovated"].apply(lambda x: 0 if x == 0 else 1)

# K-Means Location Clustering (3 clusters based on latitude & longitude)
coords = df[["lat", "long"]].values
kmeans = KMeans(n_clusters=3, init="k-means++", random_state=64, n_init=10)
df["lat_long_cluster"] = kmeans.fit_predict(coords)

# Drop unused columns
df = df.drop(columns=["id", "date", "lat", "long", "yr_renovated"])

# 3. Separate Features and Target
X = df.drop(columns=["price"])
y = df["price"]

# Save exact column order for inference
feature_columns = X.columns.tolist()

# 4. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Preprocessing & Model Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            feature_columns,
        )
    ]
)

model_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "regressor",
            XGBRegressor(
                n_estimators=400,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
            ),
        ),
    ]
)

# 6. Train & Evaluate
print("Training model...")
model_pipeline.fit(X_train, y_train)
y_pred = model_pipeline.predict(X_test)

print(f"R² Score: {r2_score(y_test, y_pred):.4f}")
print(f"RMSE:     ${root_mean_squared_error(y_test, y_pred):,.2f}")
print(f"MAE:      ${mean_absolute_error(y_test, y_pred):,.2f}")

# 7. Save Artifacts for Deployment
joblib.dump(model_pipeline, "house_price_model.joblib")
joblib.dump(kmeans, "kmeans_cluster.joblib")
joblib.dump(feature_columns, "feature_columns.joblib")
print("Saved house_price_model.joblib, kmeans_cluster.joblib, and feature_columns.joblib!")