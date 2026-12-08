"""Matplotlib charts that can be exported for the presentation/report."""
from __future__ import annotations
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def yield_histogram(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.hist(df["batch_yield"].dropna().to_numpy(), bins=24, edgecolor="#FFFFFF")
    ax.set(xlabel="Batch yield (%)", ylabel="Count", title="Production batch yield distribution")
    fig.tight_layout()
    return fig


def model_chart(summary: pd.DataFrame):
    chart = summary.sort_values("cv_rmse", ascending=True)
    fig, ax = plt.subplots(figsize=(7.5, 3.9))
    ax.barh(chart["model"], chart["cv_rmse"])
    ax.invert_yaxis()
    ax.set(xlabel="5-fold cross-validation RMSE (lower is better)", title="Model comparison - CV only")
    fig.tight_layout()
    return fig


def actual_vs_pred(predictions: pd.DataFrame, model: str):
    a = predictions["actual_yield"].to_numpy()
    b = predictions[f"pred_{model.lower()}"].to_numpy()
    fig, ax = plt.subplots(figsize=(6.8, 4.7))
    ax.scatter(a, b, alpha=.8)
    lo, hi = float(min(a.min(), b.min())), float(max(a.max(), b.max()))
    ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1.4)
    ax.set(xlabel="Actual batch yield (%)", ylabel="Predicted batch yield (%)",
           title=f"Actual vs predicted: {model} (held-out test)")
    fig.tight_layout()
    return fig


def residuals(predictions: pd.DataFrame, model: str):
    y = predictions["actual_yield"].to_numpy()
    yp = predictions[f"pred_{model.lower()}"].to_numpy()
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    ax.scatter(yp, y-yp, alpha=.8)
    ax.axhline(0, linestyle="--", linewidth=1.4)
    ax.set(xlabel="Predicted yield (%)", ylabel="Actual minus predicted (%)",
           title=f"Residual diagnostics: {model}")
    fig.tight_layout()
    return fig
