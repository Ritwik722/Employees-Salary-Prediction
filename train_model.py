from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor

FEATURES = ["Age", "Hire_Year"]
TARGET = "Salary"

def train_and_save(data_path, model_path):
    data_path = Path(data_path)
    model_path = Path(model_path)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}. Add your CSV file with columns "
            "'Age', 'Hire_Year', and 'Salary' to the data folder."
        )

    df = pd.read_csv(data_path)
    required = FEATURES + [TARGET]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")

    df = df[required].copy()
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=required)

    if len(df) < 8:
        raise ValueError("At least 8 complete rows are required to train and evaluate the model.")

    X = df[FEATURES]
    y = df[TARGET]
    if y.nunique() < 2:
        raise ValueError("Salary must contain at least two distinct values.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "Linear Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", LinearRegression())
        ]),
        "Ridge Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=1.0))
        ]),
        "KNN Regressor": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", KNeighborsRegressor(n_neighbors=min(5, max(1, len(X_train) - 1))))
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(n_estimators=300, random_state=42))
        ]),
        "Gradient Boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", GradientBoostingRegressor(random_state=42))
        ]),
        "Extra Trees": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", ExtraTreesRegressor(n_estimators=300, random_state=42))
        ])
    }

    results = []
    for name, estimator in candidates.items():
        estimator.fit(X_train, y_train)
        pred = estimator.predict(X_test)
        results.append({
            "name": name,
            "model": estimator,
            "mae": float(mean_absolute_error(y_test, pred)),
            "r2": float(r2_score(y_test, pred)) if len(y_test) > 1 else None
        })

    # Select by lowest test MAE. This is a simple baseline selection process.
    best = min(results, key=lambda item: item["mae"])
    best["model"].fit(X, y)  # Refit selected model on all available labelled data.

    bundle = {
        "model": best["model"],
        "features": FEATURES,
        "target": TARGET,
        "metrics": {
            "selected_model": best["name"],
            "test_mae": round(best["mae"], 4),
            "test_r2": round(best["r2"], 4) if best["r2"] is not None else None,
            "training_rows": int(len(df))
        }
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    return bundle
