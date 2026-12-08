"""PharmaYieldIQ - a classroom-oriented Streamlit ML comparison application.

Run from the project root: streamlit run app.py
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import src.data as loader_module
import pandas as pd
import streamlit as st

from src.data import load_data, suggested_features, eligible_features, blocked
from src.modeling import train_compare
from src.plots import yield_histogram, model_chart, actual_vs_pred, residuals

st.set_page_config(page_title="PharmaYieldIQ", page_icon="📊", layout="wide")
st.markdown("""<style>
.block-container { padding-top: 1.6rem; max-width: 1320px; }
</style>""", unsafe_allow_html=True)
st.title("PharmaYieldIQ")
st.caption(f"Loaded parser: `{Path(loader_module.__file__).resolve()}`")
st.caption("CS 5821 · Pharma 4.0-inspired academic comparison · Predicting overall pharmaceutical batch yield")
#st.info("Academic research prototype only. It describes historical associations, not causal effects or operational manufacturing recommendations.")

with st.sidebar:
    st.header("1 · Load research dataset")
    upload = st.file_uploader("Upload the official Laboratory.csv", type=["csv"])

if upload is None:
    st.subheader("Start here")
    st.markdown("1. Get **Laboratory.csv** from the cited dataset collection.\n2. Upload it in the sidebar.\n3. Select only variables available at the intended prediction point.\n4. Run the five-model comparison.\n5. Save plots for your slides/report.")
    st.stop()

try:
    df = load_data(upload)
except Exception as exc:
    st.error(f"Dataset validation failed: {exc}")
    st.exception(exc)  # Shows exact filename and line if an error still occurs
    st.stop()

all_eligible = eligible_features(df)
defaults = suggested_features(df)
content_fingerprint = hashlib.sha256(upload.getvalue()).hexdigest()
with st.sidebar:
    st.header("2 · Prediction design")
    st.warning("Only include predictors known at your defined prediction time. Avoid finished-product outcomes and derived yield measurements.")
    selected_features = st.multiselect("Inputs available before outcome", options=all_eligible, default=defaults,
                                       help="The initial suggestions are conservative; verify each variable in the published data dictionary.")
    test_percent = st.slider("Held-out test proportion", min_value=10, max_value=40, value=20, step=5)
    run = st.button("Train and compare models", type="primary", use_container_width=True)

if run:
    with st.spinner("Training with 5-fold cross-validation on the training partition..."):
        try:
            st.session_state["experiment"] = train_compare(
                df, selected_features, test_size=test_percent / 100.0)
            st.session_state["feature_signature"] = (tuple(selected_features), test_percent, content_fingerprint)
        except Exception as exc:
            st.error(f"Training failed: {exc}")
            st.stop()

exp = st.session_state.get("experiment")
if exp is not None and st.session_state.get("feature_signature") != (tuple(selected_features), test_percent, content_fingerprint):
    st.warning("Feature choices changed. Click 'Train and compare models' to refresh all results.")
    exp = None

tab1, tab2, tab3, tab4 = st.tabs(["📦 Dataset", "🧪 EDA", "📈 Results", "📸 Screenshots & exports"])
with tab1:
    # Native Streamlit cards are theme-aware and avoid HTML rendering issues.
    m1, m2, m3 = st.columns(3)
    with m1:
        with st.container(border=True):
            st.metric(label="Rows", value=f"{len(df):,}")
    with m2:
        with st.container(border=True):
            st.metric(label="Columns", value=str(df.shape[1]))
    with m3:
        with st.container(border=True):
            st.metric(
                label="Target available",
                value=f"{df['batch_yield'].notna().sum():,}",
            )
    st.dataframe(df.head(20), use_container_width=True)
    st.write("Missingness by column")
    st.dataframe(df.isna().sum().rename("missing_count").sort_values(ascending=False).head(20), use_container_width=True)
    st.write("**Selected input columns:**", ", ".join(selected_features) if selected_features else "None yet")
    with st.expander("Columns automatically blocked to reduce leakage"):
        st.write([c for c in df.columns if blocked(c)])
with tab2:
    st.pyplot(yield_histogram(df))
    numeric = df[selected_features].select_dtypes(include="number") if selected_features else pd.DataFrame()
    if numeric.shape[1] >= 2:
        st.subheader("Correlation between selected numerical predictors")
        st.dataframe(numeric.corr().round(2), use_container_width=True)
    st.caption("Correlation is not causation. Missingness and feature availability must be discussed in the report.")
with tab3:
    if exp is None:
        st.info("Choose inputs in the sidebar and run the experiment to see real CV and test results.")
    else:
        st.success(f"Selected using TRAINING cross-validation: {exp.selected_name}")
        st.dataframe(exp.summary, use_container_width=True, hide_index=True)
        st.pyplot(model_chart(exp.summary))
        chosen = st.selectbox("Show test diagnostics for", exp.summary["model"].tolist())
        lc, rc = st.columns(2)
        with lc: st.pyplot(actual_vs_pred(exp.predictions, chosen))
        with rc: st.pyplot(residuals(exp.predictions, chosen))
        st.caption("Models are ranked by training CV RMSE, not final test metrics. Test estimates were computed once per candidate for descriptive reporting.")
with tab4:
    st.write("Recommended screenshots for your 20-slide deck and five-page report:")
    st.markdown("- Dataset summary and yield distribution\n- Missing-value profile\n- Model leaderboard (CV RMSE / held-out RMSE, MAE, R²)\n- Actual versus predicted for the CV-selected model\n- Residual diagnostics and interpretation")
    if exp is not None:
        st.download_button("Download model summary (.csv)", exp.summary.to_csv(index=False),
                           file_name="model_comparison.csv", mime="text/csv")
        st.download_button("Download test predictions (.csv)", exp.predictions.to_csv(index=False),
                           file_name="test_predictions.csv", mime="text/csv")
        st.download_button("Download run protocol (.json)", json.dumps(exp.config, indent=2),
                           file_name="run_protocol.json", mime="application/json")
st.write("Complete list of columns:")
st.write(df.columns.tolist())