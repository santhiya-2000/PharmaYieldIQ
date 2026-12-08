"""Dataset checks and conservative selection of early-available predictors.

This academic example deliberately never attempts to recommend manufacturing
settings or claim operational readiness. Users must decide which variables
would exist at the specific hypothetical prediction time.
"""
from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

TARGET = "batch_yield"
# Excludes obvious outcome and post-process columns. Not a substitute for domain review!
BLOCKED_EXACT = {"batch", "batch_id", "lot", "lot_id", "batch_yield", "tbl_yield"}
BLOCKED_PARTS = (
    "_yield", "yield_", "final_", "_final", "dissolution", "drug_release",
    "release_", "_release", "tablet_test", "finished_", "product_quality",
)
# Conservative defaults: identifiers aren't predictors; upstream raw material
# measurements only if explicitly recognized by field names.
DEFAULT_BASE_NAMES = {"code", "strength", "size"}
DEFAULT_PREFIXES = ("api_", "raw_", "excipient_", "material_")


def load_data(uploaded_csv: str | Path | BytesIO) -> pd.DataFrame:
    """Read and minimally normalize the published Laboratory.csv schema."""
    # Uploaded Laboratory.csv is semicolon-delimited. Pandas can auto-detect
    # the delimiter so both official (;) and ordinary (,) CSV files load.
    # Keep this line INDENTED INSIDE load_data(uploaded_csv), as shown here.
    df = pd.read_csv(uploaded_csv, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~df.columns.str.match(r"^Unnamed: \d+$")].copy()
    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names detected.")
    if TARGET not in df.columns:
        raise ValueError(f"Expected target column '{TARGET}'. Found: {list(df.columns)[:16]}")
    if len(df) < 30:
        raise ValueError("At least 30 rows are needed for this 5-fold demonstration.")
    raw_y = df[TARGET]
    if raw_y.dtype == object:
        raw_y = raw_y.astype(str).str.strip().str.replace("%", "", regex=False).str.replace(",", ".", regex=False)
    df[TARGET] = pd.to_numeric(raw_y, errors="coerce")
    if df[TARGET].notna().sum() < 30:
        raise ValueError("Fewer than 30 usable numerical target values in batch_yield.")
    return df


def blocked(column: str) -> bool:
    c = column.lower().strip()
    return c in BLOCKED_EXACT or any(token in c for token in BLOCKED_PARTS)


def eligible_features(df: pd.DataFrame) -> list[str]:
    """Potential predictors excluding automatically blocked post-outcome fields."""
    return [c for c in df.columns if not blocked(c) and c != TARGET]


def suggested_features(df: pd.DataFrame) -> list[str]:
    """Conservative suggestions: product metadata + possible incoming-material labs.

    The user MUST check each feature's timing before reporting valid results.
    """
    return [c for c in eligible_features(df)
            if c.lower() in DEFAULT_BASE_NAMES or c.lower().startswith(DEFAULT_PREFIXES)]


def validate_features(df: pd.DataFrame, columns: Iterable[str]) -> list[str]:
    columns = list(dict.fromkeys(columns))
    if not columns:
        raise ValueError("Select at least one feature known before the prediction point.")
    unknown = [c for c in columns if c not in df.columns]
    forbidden = [c for c in columns if blocked(c) or c == TARGET]
    if unknown:
        raise ValueError(f"Columns not found: {unknown}")
    if forbidden:
        raise ValueError(f"Potential leakage or identifier columns are blocked: {forbidden}")
    if len(columns) > 65:
        raise ValueError("Unexpected feature count; review the input dataset.")
    return columns


def prepare_xy(df: pd.DataFrame, features: Iterable[str]) -> tuple[pd.DataFrame, pd.Series, dict]:
    features = validate_features(df, features)
    valid = df[TARGET].notna()
    X = df.loc[valid, features].copy()
    y = df.loc[valid, TARGET].astype(float)
    for col in X.columns:
        if col.lower() == "code":
            X[col] = X[col].astype("string").fillna("<missing>").astype(str)
            continue
        if pd.api.types.is_datetime64_any_dtype(X[col]):
            raise ValueError(f"Date-time feature {col} needs time-aware processing; exclude or engineer separately.")
        if X[col].dtype == object:
            # Important: treat numeric-looking object fields as numeric only when
            # virtually all populated values convert; otherwise one-hot encode.
            c = pd.to_numeric(X[col].astype(str).str.replace(",", ".", regex=False), errors="coerce")
            non_null = X[col].notna().sum()
            if non_null and c.notna().sum() / non_null > .98 and col.lower() not in {"code"}:
                X[col] = c
            else:
                X[col] = X[col].fillna("<missing>").astype(str)
    meta = {"raw_rows": len(df), "rows_with_target": len(y),
            "rows_missing_target": int((~valid).sum()), "features": features}
    return X, y, meta
