
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

BASE_DIR = Path(__file__).resolve().parent
CURRENT_YEAR = 2026

# 1. Load the original dataset
df = pd.read_csv(BASE_DIR / "dataset.csv")

# Remove rows without a target value.
df = df.dropna(subset=["Price"]).copy()

# 2. Split BEFORE imputation, outlier filtering and encoding.
train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
)

train_df = train_df.copy()
test_df = test_df.copy()

# 3. Remove price outliers from training data only.
q1 = train_df["Price"].quantile(0.25)
q3 = train_df["Price"].quantile(0.75)
iqr = q3 - q1

lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr

train_df = train_df[
    train_df["Price"].between(lower, upper)
].copy()

# 4. Learn imputation values from training data only.
numeric_cols = ["Area_SqFt", "Rooms", "Build_Year"]
categorical_cols = [
    "Location",
    "Street_Type",
    "Furnishing",
    "Property_Type",
    "Has_Pool",
]

numeric_medians = train_df[numeric_cols].median()
categorical_modes = {
    col: train_df[col].mode().iloc[0]
    for col in categorical_cols
}

def clean_data(data):
    data = data.copy()

    data[numeric_cols] = data[numeric_cols].fillna(
        numeric_medians
    )

    for col in categorical_cols:
        data[col] = data[col].fillna(
            categorical_modes[col]
        )

    return data

train_df = clean_data(train_df)
test_df = clean_data(test_df)

# 5. Feature engineering.
def add_features(data):
    data = data.copy()

    data["Property_Age"] = (
        CURRENT_YEAR - data["Build_Year"]
    )

    data["Area_Per_Room"] = (
        data["Area_SqFt"] /
        data["Rooms"].replace(0, np.nan)
    )

    data["Area_Per_Room"] = (
        data["Area_Per_Room"].replace(
            [np.inf, -np.inf], np.nan
        )
    )

    data["Area_Per_Room"] = (
        data["Area_Per_Room"].fillna(0)
    )

    data["Luxury_Score"] = (
        (data["Has_Pool"] == "Yes").astype(int)
        + (data["Furnishing"] == "Furnished").astype(int)
        + data["Property_Type"].isin(
            ["Villa", "Independent House"]
        ).astype(int)
    )

    data["Is_New_Property"] = (
        data["Property_Age"] <= 5
    ).astype(int)

    return data

train_df = add_features(train_df)
test_df = add_features(test_df)

# 6. Separate features and target.
X_train = train_df.drop(columns=["Price"])
y_train = train_df["Price"]

X_test = test_df.drop(columns=["Price"])
y_test = test_df["Price"]

# 7. Encode categories and preserve exact feature order.
X_train = pd.get_dummies(
    X_train,
    columns=categorical_cols,
    drop_first=True,
    dtype=int,
)

X_test = pd.get_dummies(
    X_test,
    columns=categorical_cols,
    drop_first=True,
    dtype=int,
)

model_columns = X_train.columns.tolist()

# Test data must have the same columns as training data.
X_test = X_test.reindex(
    columns=model_columns,
    fill_value=0,
)

# 8. Fit the scaler on training data only.
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 9. Train and evaluate both models.
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        random_state=42,
        n_estimators=100,
        n_jobs=-1,
    ),
}

results = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    predictions = model.predict(X_test_scaled)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )
    r2 = r2_score(y_test, predictions)

    results[name] = {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
    }

    print(f"\n{name}")
    print(f"MAE:  {mae:,.2f}")
    print(f"RMSE: {rmse:,.2f}")
    print(f"R²:   {r2:.4f}")


# 10. Save the better-performing model.
# Based on the current test results, Linear Regression wins.
best_model = models["Linear Regression"]

joblib.dump(
    best_model,
    BASE_DIR / "house_price_model.pkl",
)

joblib.dump(
    scaler,
    BASE_DIR / "scaler.pkl",
)

joblib.dump(
    model_columns,
    BASE_DIR / "model_columns.pkl",
)

print("\nTraining completed.")
print("Selected model: Linear Regression")
print("Saved model, scaler and feature columns.")
print("Test rows:", len(test_df))
print("Training rows after outlier removal:", len(train_df))
print("Saved files in:", BASE_DIR)
