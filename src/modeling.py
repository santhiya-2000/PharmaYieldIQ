"""Cross-validated comparison of five regression algorithms.

Test set is never used for hyperparameter selection. Pipelines guarantee
that imputation, scaling, one-hot encoding and PCA are fitted within folds.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import prepare_xy

RANDOM_SEED = 42

@dataclass
class Experiment:
    summary: pd.DataFrame
    predictions: pd.DataFrame
    selected_name: str
    fitted_models: dict
    config: dict
    y_test: pd.Series
    X_test: pd.DataFrame


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num = X.select_dtypes(include=np.number).columns.tolist()
    cat = [c for c in X.columns if c not in num]
    transformers = []
    if num:
        transformers.append(("number", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler())
        ]), num))
    if cat:
        transformers.append(("category", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ]), cat))
    if not transformers:
        raise ValueError("No model features detected.")
    return ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0)


def _candidates(X: pd.DataFrame, cv_folds: int):
    n = len(X)
    # Every PCA candidate must be valid in the smallest CV training fold.
    n_fold_train = n - math.ceil(n / cv_folds)
    n_pc_max = min(len(X.columns), n_fold_train - 1)
    n_pc_grid = [k for k in (1, 2, 3, 5, 8, 12) if k <= n_pc_max]
    n_neighbors_max = max(1, n_fold_train)
    knn_grid = [k for k in (3, 5, 9, 15, 25) if k <= n_neighbors_max]
    pre = build_preprocessor(X)
    return {
        "OLS": (Pipeline([("pre", pre), ("model", LinearRegression())]), {}),
        "Ridge": (Pipeline([("pre", build_preprocessor(X)), ("model", Ridge())]),
                  {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]}),
        "Lasso": (Pipeline([("pre", build_preprocessor(X)),
                            ("model", Lasso(max_iter=20000, random_state=RANDOM_SEED))]),
                  {"model__alpha": [0.001, 0.01, 0.1, 1.0, 10.0]}),
        "PCR": (Pipeline([("pre", build_preprocessor(X)), ("pca", PCA(svd_solver="full")),
                          ("model", LinearRegression())]),
                {"pca__n_components": n_pc_grid}),
        "KNN": (Pipeline([("pre", build_preprocessor(X)), ("model", KNeighborsRegressor())]),
                {"model__n_neighbors": knn_grid, "model__weights": ["uniform", "distance"]}),
    }


def train_compare(df: pd.DataFrame, features: list[str], *,
                  test_size: float = .2, n_splits: int = 5,
                  only_models: tuple[str, ...] | None = None) -> Experiment:
    X, y, meta = prepare_xy(df, features)
    if not .1 <= test_size <= .4:
        raise ValueError("Choose a test proportion between 10% and 40%.")
    if len(X) < max(30, n_splits * 5):
        raise ValueError("Too few complete-target rows for reliable k-fold validation.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_SEED)
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    candidates = _candidates(X_train, n_splits)
    if only_models is not None:
        candidates = {k: v for k, v in candidates.items() if k in only_models}
    if not candidates:
        raise ValueError("No models selected.")
    fitted = {}
    rows = []
    predicts = {"row_index": y_test.index.to_numpy(), "actual_yield": y_test.to_numpy()}
    for name, (pipeline, grid) in candidates.items():
        # A one-point parameter grid supports CV scoring of the OLS baseline.
        search = GridSearchCV(
            pipeline, grid or [{}], scoring="neg_root_mean_squared_error",
            cv=cv, n_jobs=1, refit=True, error_score="raise")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            search.fit(X_train, y_train)
        model = search.best_estimator_
        fitted[name] = model
        pred = model.predict(X_test)
        predicts[f"pred_{name.lower()}"] = pred
        rows.append({
            "model": name,
            "cv_rmse": float(-search.best_score_),
            "test_rmse": float(math.sqrt(mean_squared_error(y_test, pred))),
            "test_mae": float(mean_absolute_error(y_test, pred)),
            "test_r2": float(r2_score(y_test, pred)),
            "best_params": str(search.best_params_) if grid else "{}",
            "train_rows": len(X_train), "test_rows": len(X_test),
        })
    summary = pd.DataFrame(rows).sort_values("cv_rmse").reset_index(drop=True)
    # Critically: choose winner on development CV only, NOT on test scores.
    selected = str(summary.loc[0, "model"])
    config = {**meta, "selected_by": "lowest 5-fold CV RMSE (training data only)",
              "selected_model": selected, "test_size": test_size,
              "n_splits": n_splits, "random_seed": RANDOM_SEED,
              "target": "batch_yield", "test_scored_once_per_candidate": True,
              "note": "Test scores are descriptive only; do not use them to tune/select."}
    return Experiment(summary, pd.DataFrame(predicts).reset_index(drop=True),
                      selected, fitted, config, y_test, X_test)
