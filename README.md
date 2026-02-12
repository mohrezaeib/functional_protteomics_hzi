# Proteomics Project — Final Submission (Streamlit App + Model + Report)

This folder contains the minimal, cleaned set of files required to **run the Streamlit peptide-presence predictor** and to **submit the final report**.

## Contents

- `app_streamlit_v2.py` — Streamlit app (loads the model + computes peptide features).
- `ml_v2_small_xgb.joblib` — Trained XGBoost model (used by the app).
- `ml_v2_small_features.json` — Feature list used to align inference inputs.
- `train_small_model_v2.py` — Optional: re-train the small model from `Theorie/**/unified_peptide_db*.csv`.
- `requirements.txt` / `environment.yml` — Reproducible environment files.
- `smoke_test.py` — Quick non-UI test (imports, model load, one prediction).
- `report/Proteomics_Project_Report.pdf` — Final report (PDF).
- `report/Proteomics_Project_Report.md` — Markdown version of the report.
- `resources/example_protein_sequence.fasta` — Example input for quick testing.

## Setup

### Option A — conda (recommended)

```bash
conda env create -f environment.yml
conda activate proteomics-streamlit
```

### Option B — pip

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick checks (recommended)

Run a small end-to-end non-UI test:

```bash
python smoke_test.py
```

## Run the Streamlit app

From this folder:

```bash
streamlit run app_streamlit_v2.py
```

Then paste a protein sequence (FASTA sequence *without* the header line) or use the sequence in `resources/example_protein_sequence.fasta`.

## Notes

- The app expects the model artifacts (`ml_v2_small_xgb.joblib` and `ml_v2_small_features.json`) to be in the **same directory** as the app script.
- If you want to re-train the model, run `train_small_model_v2.py` from the **repo root**, where the `Theorie/` folder exists and unified CSVs are available.

