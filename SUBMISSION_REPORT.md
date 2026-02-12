# Submission Checklist

**Date:** 2026-02-12

## Included deliverables

- Streamlit app: `app_streamlit_v2.py`
- Final model artifacts:
  - `ml_v2_small_xgb.joblib`
  - `ml_v2_small_features.json`
- Final report:
  - `report/Proteomics_Project_Report.pdf`
  - `report/Proteomics_Project_Report.md`
- Reproducibility:
  - `requirements.txt`
  - `environment.yml`
- Sanity check:
  - `smoke_test.py`
  - `resources/example_protein_sequence.fasta`

## How to verify quickly

From `final_submission/`:

```bash
python smoke_test.py
streamlit run app_streamlit_v2.py
```

## Known notes

- On some setups, loading `ml_v2_small_xgb.joblib` may show an XGBoost warning about pickled models from older versions. The model still loads and predicts; if needed, re-train with `train_small_model_v2.py` under the target environment to regenerate artifacts.
