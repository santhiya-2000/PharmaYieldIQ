"""Headless CSV model comparison; use when Streamlit is unavailable."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import joblib
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_data, suggested_features
from src.modeling import train_compare
from src.plots import yield_histogram, model_chart, actual_vs_pred, residuals


def main():
    p = argparse.ArgumentParser(description="PharmaYieldIQ offline training")
    p.add_argument("--data", required=True, help="Path to official Laboratory.csv")
    p.add_argument("--features", nargs="*", help="Explicit prediction-time feature list; omit for conservative suggestions")
    p.add_argument("--out", default="outputs", help="Results destination")
    args = p.parse_args()
    df = load_data(args.data)
    feats = args.features if args.features is not None else suggested_features(df)
    if not feats:
        p.error("No conservative features inferred. Specify --features with early-available variables.")
    print("Selected inputs:", feats)
    result = train_compare(df, feats)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result.summary.to_csv(out / "model_comparison.csv", index=False)
    result.predictions.to_csv(out / "test_predictions.csv", index=False)
    (out / "run_protocol.json").write_text(json.dumps(result.config, indent=2), encoding="utf-8")
    joblib.dump(result.fitted_models[result.selected_name], out / "selected_pipeline.joblib")
    for name, fig in {
        "yield_distribution": yield_histogram(df),
        "cv_model_comparison": model_chart(result.summary),
        "actual_vs_predicted": actual_vs_pred(result.predictions, result.selected_name),
        "test_residuals": residuals(result.predictions, result.selected_name),
    }.items():
        fig.savefig(out / f"{name}.png", dpi=170, bbox_inches="tight")
        plt.close(fig)
    print(result.summary.to_string(index=False))
    print("Selected by CV only:", result.selected_name)
    print("Saved outputs to:", out.resolve())

if __name__ == "__main__":
    main()
