import numpy as np
import pandas as pd
import pytest
from src.data import load_data, validate_features, suggested_features
from src.modeling import train_compare


def example(n=90):
    rng = np.random.default_rng(5)
    a = rng.normal(size=n)
    return pd.DataFrame({
        "batch": [f"ID_{i}" for i in range(n)],
        "code": rng.choice(["A", "B", "C"], n),
        "strength": rng.choice([10, 20], n),
        "size": rng.integers(1000, 8000, n),
        "api_water": a,
        "tbl_yield": 80 + 4 * a,
        "batch_yield": 94 + a * 1.8 + rng.normal(scale=.6, size=n),
    })


def test_safe_default_features():
    cols = suggested_features(example())
    assert "code" in cols and "api_water" in cols
    assert "tbl_yield" not in cols and "batch" not in cols


def test_blocks_target_and_known_leakage_columns():
    with pytest.raises(ValueError, match="blocked"):
        validate_features(example(), ["code", "tbl_yield"])


def test_three_models_cross_validation_and_outputs():
    df = example()
    e = train_compare(df, ["code", "strength", "size", "api_water"],
                      only_models=("OLS", "Ridge", "KNN"))
    assert set(e.summary["model"]) == {"OLS", "Ridge", "KNN"}
    assert len(e.predictions) == 18
    assert len(e.fitted_models) == 3
    assert e.selected_name == e.summary.loc[0, "model"]
    assert e.summary["cv_rmse"].notna().all()


def test_all_five_models():
    e = train_compare(example(), ["code", "strength", "size", "api_water"])
    assert len(e.summary) == 5
    assert set(e.summary["model"]) == {"OLS", "Ridge", "Lasso", "PCR", "KNN"}


def test_missing_target_removed():
    df = example()
    df.loc[0, "batch_yield"] = float("nan")
    e = train_compare(df, ["code", "strength", "api_water"], only_models=("OLS",))
    assert e.config["rows_missing_target"] == 1
