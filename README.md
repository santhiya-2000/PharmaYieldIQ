# PharmaYieldIQ

**Pharmaceutical Batch Yield Prediction | Machine Learning Comparison | Streamlit**

PharmaYieldIQ is a CS 5821 machine-learning project that predicts **overall pharmaceutical manufacturing batch yield** (`batch_yield`) using historical manufacturing data. It compares five regression methods—**Ordinary Least Squares (OLS), Ridge, Lasso, Principal Component Regression (PCR), and K-Nearest Neighbors (KNN)**—under the same evaluation framework.

The Streamlit dashboard has **three tabs: Dataset, EDA, and Results**. Charts displayed in the app are also saved to the project directory so they can be included in GitHub.

> **Scope:** Academic research prototype for understanding historical associations. It is not a validated system for operational pharmaceutical manufacturing decisions.

## Project workflow

```text
Published Laboratory.csv
        |
        v
Load and validate data (target: batch_yield)
        |
        v
Select prediction-time input features / reduce leakage
        |
        v
80% training (804 batches) | 20% held-out testing (201 batches)
        |
        v
Preprocessing within each model pipeline
  - Numeric: median imputation + standard scaling
  - Categorical: missing-value handling + one-hot encoding
        |
        v
Train and tune 5 independent regression methods
  OLS | Ridge (L2) | Lasso (L1) | PCR (PCA + OLS) | KNN
        |
        v
5-fold cross-validation on training data
        |
        v
Select model using lowest CV RMSE
        |
        v
Evaluate on held-out test set (RMSE, MAE, R²)
        |
        v
Streamlit visualization + auto-saved PNG plots
```

All five models predict the same target from the same selected inputs. The models are **compared independently**, rather than chained together.

## Dataset and citation

The source is the published pharmaceutical manufacturing dataset by **Janja Žagar and Jurij Mihelič (2022)**.

- **Research article:** [*Big data collection in pharmaceutical manufacturing and its use for product quality predictions*](https://doi.org/10.1038/s41597-022-01203-x), *Scientific Data* 9, article 99 (2022).
- **Data collection:** [figshare dataset (version 3)](https://doi.org/10.6084/m9.figshare.c.5645578.v3).
- **File used by this app:** `Laboratory.csv`.
- **Target:** `batch_yield`, overall manufacturing batch yield (percentage).
- **Observed dashboard run:** 1,005 batch records, 55 imported columns, and 12 selected candidate inputs. The published article documents 53 fields in its original `Laboratory.csv` data dictionary; check the headers of the particular downloaded CSV when reproducing these figures.

**The original research CSV is not included in this repository.** Download it from the cited research collection, and upload it in the dashboard. The loader handles both semicolon-separated and comma-separated CSVs.

### Input selection and leakage

Candidate predictors include product information and incoming active-pharmaceutical-ingredient (API) measurements. Only variables available at the **intended time of prediction** should be selected. Post-outcome variables such as `batch_yield`, `tbl_yield`, and finished-product measurements must not be used as predictors. Batch identifiers also warrant careful review: even if technically selectable, identifiers may not generalize to new batches.

## Quick start

Open a terminal inside the folder containing `app.py`.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Windows PowerShell

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the **Local URL** shown in the terminal (normally `http://localhost:8501`). Requires Python 3.10 or later.

### Using the dashboard

1. Upload the downloaded `Laboratory.csv` in the left sidebar.
2. Review the chosen features and confirm they are available before the yield outcome.
3. Use a **20% test split** to reproduce the reported experiment.
4. Click **Train and compare models**.
5. Explore the **Dataset**, **EDA**, and **Results** tabs. The charts are written to `outputs/plots/` as you use the app.

There is **no Screenshots & exports tab**; the file saving happens automatically.

## Dashboard screenshots

The `screenshots/` folder preserves images captured from the team's working Streamlit run.

| Dataset overview | Yield distribution |
|:---:|:---:|
| ![Dataset overview](screenshots/dataset.png) | ![Yield distribution](screenshots/yield_histogram.png) |

| Model comparison | Actual vs. predicted |
|:---:|:---:|
| ![Model comparison](screenshots/cv_barplot.png) | ![Actual versus predicted](screenshots/actual_vs_pred.png) |

| Residual diagnostics | Missing-value analysis |
|:---:|:---:|
| ![Residual plot](screenshots/residuals.png) | ![Missingness](screenshots/missingness.png) |

See [`screenshots/PROVENANCE.md`](screenshots/PROVENANCE.md) for details about the screenshot evidence and transcribed values. Screenshots are **not** a substitute for fresh exported results from a repeatable run.

## Model evaluation and results

Training uses an **80/20 train/test split** (804 and 201 batches for the documented run). The 804 training batches are used for five-fold cross-validation and hyperparameter tuning. Preprocessing is fitted inside each training fold to avoid data leakage. **The lowest cross-validation RMSE determines the selected model.** Held-out test data is used for final evaluation, not for choosing the winner.

| Model | CV RMSE ↓ | Test RMSE ↓ | Test MAE ↓ | Test R² ↑ |
|:--|--:|--:|--:|--:|
| **Ridge** | **1.0350** | **0.9355** | **0.6600** | **0.2497** |
| KNN | 1.0751 | 1.0860 | 0.7616 | -0.0111 |
| PCR | 1.0779 | 0.9718 | 0.7077 | 0.1904 |
| Lasso | 1.0794 | 0.9497 | 0.6806 | 0.2268 |
| OLS | 1.3432 | 1.2760 | 0.8920 | -0.3958 |

*Values transcribed from the team's previous Streamlit screenshots; fresh runs may differ if input choices or software settings differ.*

**Ridge** achieved the lowest cross-validation RMSE. Its test R² of **0.2497** indicates **modest predictive performance**, rather than 24.97% classification accuracy. Some lower-yield batches were harder to predict, as seen in the diagnostic plots.

### What the metrics mean

- **RMSE (root mean squared error):** typical prediction error scale, with extra emphasis on larger errors; lower is better.
- **MAE (mean absolute error):** average absolute difference between actual and predicted batch yield; lower is better.
- **R² (coefficient of determination):** improvement in squared error relative to always predicting the test-set mean; higher is better and values can be negative.

## Automatically saved files

After uploading the data, the app saves the yield histogram. After clicking **Train and compare models**, it saves **12 PNG charts** in `outputs/plots/`:

```text
outputs/
├── model_comparison.csv
├── run_protocol.json
├── missingness_by_column.csv
├── correlation_matrix.csv          # when 2+ numeric inputs are selected
└── plots/
    ├── yield_distribution.png
    ├── cv_model_comparison.png
    ├── actual_vs_predicted_ols.png
    ├── residuals_ols.png
    ├── actual_vs_predicted_ridge.png
    ├── residuals_ridge.png
    ├── actual_vs_predicted_lasso.png
    ├── residuals_lasso.png
    ├── actual_vs_predicted_pcr.png
    ├── residuals_pcr.png
    ├── actual_vs_predicted_knn.png
    └── residuals_knn.png
```

**Note:** `outputs/plots/` initially contains only a README. The PNG files are created when you run an experiment with the actual dataset. `screenshots/` contains already-captured evidence; `outputs/plots/` contains plots generated by the current execution.

The Streamlit UI automatically saves the model summary and run configuration. The **command-line runner**, described below, additionally saves per-test-batch predictions and a fitted pipeline.

## Run without Streamlit (optional)

To run the same experiment from the terminal, place the official CSV at `data/Laboratory.csv` (ignored by Git), then run:

```bash
python scripts/run_experiment.py --data data/Laboratory.csv
```

This creates model scores, test predictions, run settings, a fitted model (`selected_pipeline.joblib`), and PNG graphs in `outputs/`. The `.gitignore` excludes the original CSV, prediction-level output, and model binaries from Git commits by default.

To run automated code checks:

```bash
python -m pytest -q
```

## Upload source code and graphs to GitHub

The repository's `.gitignore` keeps virtual environments, Python caches, the original `Laboratory.csv`, and model binaries out of version control, while allowing chart PNGs, aggregate metrics, and run configuration files.

From inside the project folder, after running the dashboard:

```bash
git status
git add README.md app.py src/ scripts/ tests/ assets/ screenshots/ requirements.txt .gitignore data/README.md outputs/README.md outputs/plots/ outputs/model_comparison.csv outputs/run_protocol.json
git commit -m "Document PharmaYieldIQ and save model plots"
git push
```

If you have not created and connected a GitHub repository yet, follow [GitHub's official instructions for adding locally hosted code](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github). If you have not run the models yet, the `outputs/model_comparison.csv` and `outputs/run_protocol.json` files will not exist; omit those two paths from `git add`.

**Generated files do not push themselves to GitHub.** Run the dashboard, review the saved files, then commit and push from your local Git repository.

## Project structure

```text
PharmaYieldIQ_GitReady_Project/
├── app.py                    # 3-tab Streamlit application; saves graphs
├── requirements.txt          # Python packages
├── src/
│   ├── data.py               # CSV parsing, checks, feature selection
│   ├── modeling.py           # Model training, CV, evaluation
│   └── plots.py              # Plotting functions
├── scripts/
│   └── run_experiment.py     # Optional command-line experiment
├── tests/
│   └── test_pipeline.py      # Automated checks
├── data/
│   └── README.md             # Instructions to obtain Laboratory.csv
├── outputs/
│   ├── README.md
│   └── plots/README.md       # Generated PNG files appear here
├── screenshots/              # Captured dashboard results and provenance
├── assets/                   # Architecture diagram
├── .gitignore
└── README.md
```

## Team contributions

| Team member | Technical workstream |
|:--|:--|
| **Aimen Ahmad** | Dataset understanding, EDA, and OLS baseline |
| **Fariba Rahimi** | Preprocessing and Ridge Regression |
| **Lingamuthu Kalyanasundaram** | Lasso Regression, PCA, and PCR |
| **Santhiya Venkatesh** | KNN, comparative evaluation, and Streamlit integration |

## Reference

Žagar, J., & Mihelič, J. (2022). Big data collection in pharmaceutical manufacturing and its use for product quality predictions. *Scientific Data, 9*, 99. https://doi.org/10.1038/s41597-022-01203-x

Data collection: https://doi.org/10.6084/m9.figshare.c.5645578.v3
