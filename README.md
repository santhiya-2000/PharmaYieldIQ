# PharmaYieldIQ — Predicting Pharmaceutical Batch Yield

**CS 5821 Machine Learning | Four-speaker group-project starter (Fall 2026)**

This repository is an **academic ML comparison**, not a manufacturing control application. It compares five regression algorithms (OLS, Ridge, Lasso, PCR, KNN) to predict the numeric `batch_yield` field from historical pharmaceutical manufacturing records. It includes a Streamlit UI, a headless experiment CLI, project tests, a 20-slide presentation with presenter notes, a course-format report draft and the architecture diagram.

## 1. The dataset and provenance

Use **Laboratory.csv** from the official published dataset:

- Žagar, Janja and Mihelič, Jurij. (2022). *Big data collection in pharmaceutical manufacturing and its use for product quality predictions*. **Scientific Data** 9, article 99. https://doi.org/10.1038/s41597-022-01203-x
- Dataset collection: https://doi.org/10.6084/m9.figshare.c.5645578.v3
- The paper describes **1,005 recorded batches and 53 laboratory columns**. There are **multiple outcomes**; **53 columns ≠ 53 safe inputs**.
- **Response:** `batch_yield`, the overall yield (percentage). Do not use `tbl_yield` or other outcome variables as predictors when aiming for a pre-outcome estimate.

**No research data CSV is bundled with the ZIP.** Download `Laboratory.csv` from the paper's Figshare repository and place it in `data/Laboratory.csv`, or upload it through Streamlit. Avoid substituting the older 176-row `ChemicalManufacturingProcess.csv`: it is a different experiment.

## 2. Install and run in VS Code

Open a VS Code terminal **inside the project folder**, where `app.py` and `requirements.txt` appear.

### Windows (PowerShell)

```powershell
python3 -m pip install -r requirements.txt
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open **http://localhost:8501** on the same computer if it doesn't open automatically. If PowerShell blocks script activation, use Command Prompt with `.venv\Scripts\activate.bat`, or directly invoke `.venv\Scripts\python.exe`.

### In the app

1. Upload the official `Laboratory.csv` file.
2. Examine Dataset and EDA tabs.
3. **Select only inputs known at your defined prediction time**. Proposed default names are suggestions, NOT guaranteed-safe predictors. Confirm them against the paper's Table 4 data dictionary.
4. Click **Train and compare models**. The pipeline runs OLS, Ridge, Lasso, PCR, and KNN through five-fold training cross-validation.
5. Record the winner selected by **training CV RMSE**. Report test scores separately; do not tune on the test partition.
6. Capture dashboard screenshots, and export scores/predictions.

## 3. Headless command (generates image files)

If you want PNGs saved without manually taking screenshots:

```bash
python scripts/run_experiment.py --data data/Laboratory.csv
```

If the default conservative selection does not suit your chosen prediction time, supply reviewed feature names explicitly:

```bash
python scripts/run_experiment.py --data data/Laboratory.csv --features code strength size api_water
```

The second command is an **example of syntax only**; confirm each column exists and is available at your chosen time. Real column names may differ. Result files are written to `outputs/`:

- `model_comparison.csv` (CV and held-out metrics for the five models)
- `test_predictions.csv` (actual and predicted yields for held-out rows)
- `run_protocol.json` (feature list, split, seed, selected model)
- `selected_pipeline.joblib` (the chosen fitted pipeline; load only trusted artifacts)
- `yield_distribution.png`, `cv_model_comparison.png`, `actual_vs_predicted.png`, `test_residuals.png`

**Do not represent test-generated or synthetic results as published-data results.** The ZIP contains no claimed empirical model winner.

## 4. Testing

```bash
python -m pytest -q
```

The test suite runs on generated toy numerical records **only to test the software behavior**. These are not pharmaceutical results. Tests cover safe default feature selection, leakage blocking, CV comparisons, all five algorithms and missing-target handling.

## 5. How the machine learning works

```
Laboratory.csv (target: batch_yield)
       ↓
Schema checks; block IDs/outcomes; choose features available at prediction time
       ↓
Train (80%)                         Untouched test (20%)
       ↓                                   │
Numeric/categorical Pipeline             │
       ↓                                   │
OLS | Ridge | Lasso | PCR | KNN            │
       ↓                                   │
5-fold training GridSearchCV              │
       ↓                                   │
Select winner by lowest CV RMSE ──────────┘
       ↓
Final held-out RMSE, MAE, R²; plots and dashboard
```

We standardize numeric inputs, use a one-hot encoder for categoricals, impute missing predictors inside each training fold, and search tuning grids only on training data. **All experimental conclusions must be updated once the official CSV has been run.** A random split can overestimate real-world future performance if batches are related; a group- or time-aware evaluation is an extension, not a claim this starter has validated.

## 6. Presentation and report

- `slides/PharmaYieldIQ_20_Slides_FOUR_SPEAKERS_DRAFT.pptx`: **20 editable slides**, exactly five per member. **Speaker notes are embedded in all 20 slides**.
- `notes/SPEAKER_NOTES_FOUR_PEOPLE.md`: separate printable narration script.
- `report/PharmaYieldIQ_Course_Report_DRAFT.docx`: 7 rendered pages = **cover+abstract + 5 content pages + references**, matching the course's five-page main body requirement.
- `ABSTRACT.md`: standalone ~200-word abstract (outcome placeholder pending).
- `assets/PharmaYieldIQ_Lecture_Style_Architecture.png`: detailed architecture diagram styled after the lectures.
- `screenshots/README.md`: screenshots to take and where to place them.
- `CONTRIBUTIONS.md`: **proposed** role division and slide assignments.
- `references/project_5821_fall2026.pdf`: professor's project instructions, included for convenient reference.

**Presentation timing:** professor specifies approximately 10 minutes; 20 slides = ~30 seconds each, four speakers ~2½ minutes per person.

### Final-report checklist

1. Capture real dataset images / metrics; replace `[TBD]` and screenshot placeholders.
2. Review the exact feature-selection timing and leakage risks before claiming validity.
3. Update the abstract with the actual selected model and RMSE/MAE/R².
4. Verify speaker contributions describe work the team really completed.
5. Submit report as **`GroupX.pdf`** (X = group number/name), as required in the course handout, and upload the code separately or provide the repository URL.
6. The course brief normally permits **2–3 students**; a **four-member team requires instructor permission**. Confirm approval before final submission.

## 7. Directory structure

```text
PharmaYieldIQ_Graduate_Starter_2026/
├── app.py                        # Streamlit UI
├── src/data.py                   # CSV loading, feature safety
├── src/modeling.py               # pipelines, five models, CV
├── src/plots.py                  # plots for screenshots
├── scripts/run_experiment.py     # headless runner + PNG exports
├── tests/test_pipeline.py        # automated checks
├── requirements.txt
├── data/README.md                # official CSV source
├── outputs/                      # scores/predictions after running
├── assets/                       # architecture diagram
├── slides/                       # 20-slide editable presentation
├── notes/                        # presenter notes
├── report/                       # DOCX/PDF drafts
├── screenshots/README.md         # screenshot checklist
├── ABSTRACT.md
├── CONTRIBUTIONS.md
└── references/                    # professor instructions
```
