"""PharmaYieldIQ: Streamlit comparison of five regression algorithms.

From the project root, run:
    python -m streamlit run app.py

The same Matplotlib figures displayed in the UI are saved to outputs/plots/.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import src.data as loader_module
from src.data import load_data, suggested_features, eligible_features, blocked
from src.modeling import train_compare
from src.plots import yield_histogram, model_chart, actual_vs_pred, residuals

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
PLOTS_DIR = OUTPUT_DIR / "plots"


def save_png(figure, filename: str) -> None:
    """Save the actual Matplotlib figure to a Git-trackable PNG path."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(PLOTS_DIR / filename, dpi=180, bbox_inches="tight", facecolor="white")


def display_and_save(figure, filename: str) -> None:
    """Use the exact same figure for the dashboard and PNG file."""
    try:
        save_png(figure, filename)
    except OSError as exc:
        st.warning(f"Could not write outputs/plots/{filename}: {exc}")
    st.pyplot(figure)
    plt.close(figure)


def save_all_model_outputs(df: pd.DataFrame, experiment) -> None:
    """Generate publication-ready graphs for all five models after training."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    experiment.summary.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    (OUTPUT_DIR / "run_protocol.json").write_text(
        json.dumps(experiment.config, indent=2), encoding="utf-8"
    )
    charts = [
        ("yield_distribution.png", yield_histogram(df)),
        ("cv_model_comparison.png", model_chart(experiment.summary)),
    ]
    for model in experiment.summary["model"].tolist():
        charts.append((f"actual_vs_predicted_{model.lower()}.png", actual_vs_pred(experiment.predictions, model)))
        charts.append((f"residuals_{model.lower()}.png", residuals(experiment.predictions, model)))
    for filename, fig in charts:
        try:
            save_png(fig, filename)
        finally:
            plt.close(fig)


st.set_page_config(page_title="PharmaYieldIQ", page_icon="📊", layout="wide")
st.markdown(
    """<style>.block-container { padding-top: 1.6rem; max-width: 1320px; }</style>""",
    unsafe_allow_html=True,
)
st.title("PharmaYieldIQ")
st.caption(f"Loaded parser: `{Path(loader_module.__file__).resolve()}`")
st.caption(
    "CS 5821 · Pharma 4.0-inspired academic comparison · "
    "Predicting overall pharmaceutical batch yield"
)

with st.sidebar:
    st.header("1 · Load research dataset")
    upload = st.file_uploader("Upload the official Laboratory.csv", type=["csv"])
    st.markdown("Source: Žagar & Mihelič, *Scientific Data* (2022). See README for DOI.")
    st.caption("The research CSV is not shipped in the ZIP.")

if upload is None:
    st.subheader("Start here")
    st.markdown(
        "1. Obtain **Laboratory.csv** from the cited research collection.\n"
        "2. Upload it in the sidebar.\n"
        "3. Select predictors available before the target.\n"
        "4. Train and compare models.\n"
        "5. View Dataset, EDA, and Results. Graphs are saved in `outputs/plots/`."
    )
    st.stop()

try:
    df = load_data(upload)
except Exception as exc:
    st.error(f"Dataset validation failed: {exc}")
    st.exception(exc)
    st.stop()

all_eligible = eligible_features(df)
defaults = suggested_features(df)
content_fingerprint = hashlib.sha256(upload.getvalue()).hexdigest()

with st.sidebar:
    st.header("2 · Prediction design")
    st.warning(
        "Only include predictors known at the defined prediction time. "
        "Avoid finished-product outcomes and derived yield measurements."
    )
    selected_features = st.multiselect(
        "Inputs available before outcome",
        options=all_eligible,
        default=defaults,
        help="Verify the timing of each variable in the published data dictionary.",
    )
    test_percent = st.slider("Held-out test proportion", 10, 40, 20, step=5)
    run = st.button("Train and compare models", type="primary", use_container_width=True)

if run:
    with st.spinner("Training with 5-fold cross-validation on the training partition..."):
        try:
            new_experiment = train_compare(
                df, selected_features, test_size=test_percent / 100.0
            )
        except Exception as exc:
            st.error(f"Training failed: {exc}")
            st.exception(exc)
            st.stop()
        st.session_state["experiment"] = new_experiment
        st.session_state["feature_signature"] = (
            tuple(selected_features), test_percent, content_fingerprint
        )
        try:
            save_all_model_outputs(df, new_experiment)
            st.success("Graphs saved to outputs/plots/ (ready for Git).")
        except OSError as exc:
            st.warning(f"Training succeeded, but saving outputs failed: {exc}")

exp = st.session_state.get("experiment")
if exp is not None and st.session_state.get("feature_signature") != (
    tuple(selected_features), test_percent, content_fingerprint
):
    st.warning("Feature choices changed. Train again to refresh all results and saved plots.")
    exp = None

# Keep only the requested three tabs; no Screenshots & exports tab.
tab1, tab2, tab3 = st.tabs(["📦 Dataset", "🧪 EDA", "📈 Results"])

with tab1:
    m1, m2, m3 = st.columns(3)
    with m1:
        with st.container(border=True):
            st.metric("Rows", f"{len(df):,}")
    with m2:
        with st.container(border=True):
            st.metric("Columns", str(df.shape[1]))
    with m3:
        with st.container(border=True):
            st.metric("Target available", f"{df['batch_yield'].notna().sum():,}")

    st.dataframe(df.head(20), use_container_width=True)
    st.write("Missingness by column")
    missing = df.isna().sum().rename("missing_count").sort_values(ascending=False).head(20)
    st.dataframe(missing, use_container_width=True)
    # Save only aggregates, not raw batch records.
    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        missing.to_csv(OUTPUT_DIR / "missingness_by_column.csv", header=True)
    except OSError as exc:
        st.caption(f"Could not save missingness summary: {exc}")
    st.write(
        "**Selected input columns:**",
        ", ".join(selected_features) if selected_features else "None yet",
    )
    with st.expander("Columns automatically blocked to reduce leakage"):
        st.write([c for c in df.columns if blocked(c)])

with tab2:
    display_and_save(yield_histogram(df), "yield_distribution.png")
    numeric = (
        df[selected_features].select_dtypes(include="number")
        if selected_features else pd.DataFrame()
    )
    if numeric.shape[1] >= 2:
        st.subheader("Correlation between selected numerical predictors")
        corr = numeric.corr().round(2)
        st.dataframe(corr, use_container_width=True)
        try:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            corr.to_csv(OUTPUT_DIR / "correlation_matrix.csv")
        except OSError as exc:
            st.caption(f"Could not save correlation matrix: {exc}")
    st.caption(
        "Correlation is not causation. Missingness and predictor timing "
        "must be discussed in the report."
    )
    st.caption("Yield histogram saved as `outputs/plots/yield_distribution.png`.")

with tab3:
    if exp is None:
        st.info("Choose inputs in the sidebar and train the models to see real results.")
    else:
        st.success(f"Selected using TRAINING cross-validation: {exp.selected_name}")
        st.dataframe(exp.summary, use_container_width=True, hide_index=True)
        display_and_save(model_chart(exp.summary), "cv_model_comparison.png")
        chosen = st.selectbox("Show test diagnostics for", exp.summary["model"].tolist())
        lc, rc = st.columns(2)
        with lc:
            display_and_save(
                actual_vs_pred(exp.predictions, chosen),
                f"actual_vs_predicted_{chosen.lower()}.png",
            )
        with rc:
            display_and_save(
                residuals(exp.predictions, chosen),
                f"residuals_{chosen.lower()}.png",
            )
        st.caption(
            "Models are ranked by training CV RMSE, not final test metrics. "
            "Test estimates were computed once per candidate for descriptive reporting."
        )
        st.caption("All five models' prediction and residual graphs are stored in `outputs/plots/`.")
