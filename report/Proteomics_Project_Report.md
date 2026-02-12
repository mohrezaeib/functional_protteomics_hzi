# Proteomics Peptide Presence Analysis and Prediction

## Abstract
This project consolidates multiple proteomics datasets, aligns observed peptides with theoretical tryptic digests, and performs exploratory data analysis (EDA) of peptide presence categories. Unified peptide tables were generated for seven datasets, including separate SILAC and label-free experiments. A machine-learning pipeline was built to predict peptide presence using sequence-derived features and missed-cleavage indicators. We compare models trained with and without missed-cleavage features and interpret the best model with SHAP. The combined dataset contains 2.94 million peptide–protein entries (counting SILAC and label-free as separate experiments) and is highly imbalanced toward non-observed categories. Tree-based models performed best, and missed-cleavage features provided modest improvements.

## Introduction
Proteomics characterizes proteins and peptides in biological samples, often via enzymatic digestion followed by mass spectrometry. Trypsin digestion is widely used because it yields peptides compatible with standard detection workflows. However, incomplete cleavage (missed cleavages) and protein-specific properties influence detectability and coverage. This report summarizes the unified analysis pipeline and the predictive modeling approach built to estimate which peptides are likely to be observed.

## Materials and Methods

### Data sources
Unified peptide tables were generated for the following datasets (observed peptides + theoretical digests):

| Folder | Organism | Key files |
| --- | --- | --- |
| `Theorie/TobiasLudwig` | *S. aureus* Newman | Label-free, SILAC, theoretical digest, FASTA |
| `Theorie/Erik_Lehmann` | *P. aeruginosa* PAO1 | Peptides, proteinGroups, theoretical digest, FASTA |
| `Theorie/Alina` | *P. aeruginosa* PAO1 | Peptides, proteinGroups, FASTA |
| `Theorie/Sylvia_grosse_Prot` | *S. aureus* Newman | Peptides, proteinGroups, FASTA |
| `Theorie/Melina` | *S. aureus* Newman | Peptides, proteinGroups, FASTA |
| `Theorie/AYten_Master_Sol+Shav` | *S. aureus* Newman | Peptides, FASTA |

### Presence categories
- **1** Predicted peptide; neither peptide nor protein observed
- **2** Predicted peptide; protein observed but peptide not observed
- **3** Predicted peptide and observed under same protein
- **4** Peptide observed under a different protein
- **5** Peptide observed but not predicted
- **6** Peptide observed only in the other experiment (TobiasLudwig only)

### Feature set (ML)
Feature creation follows the peptide/protein descriptors shown in the feature-importance plot:
- Peptide: molecular weight, length, Boman index, charge at pH 7, polar fraction, isoelectric point, aliphatic index, aromaticity, helix fraction
- Protein: aliphatic index
- Missed-cleavage features: count and binary flag

### EDA pipeline
For each dataset, scripts:
1. Load theoretical tryptic peptides with `missed_cleavages` and `is_missed_cleavage`.
2. Load observed peptides and map protein IDs to FASTA headers.
3. Assign presence categories and merge observed metrics.
4. Save unified tables and generate plots.

### ML pipeline
1. Load and merge all unified CSVs (SILAC and Label-free split as separate experiments).
2. Binarize labels: categories 1–2 → 0 (not observed), 3–6 → 1 (observed).
3. Build sequence-based features plus missed-cleavage indicators.
4. Train/compare Logistic Regression, Random Forest, and XGBoost.
5. Evaluate with accuracy, F1, ROC-AUC, precision, recall, balanced accuracy.
6. Explain XGBoost with SHAP.

## Results (EDA)
The distribution is highly skewed toward categories 1 and 2, indicating most predicted peptides are not observed. Missed cleavages are common in theoretical peptides; fully cleaved peptides are more likely to be observed.
    1: "Peptide predicted, neither peptide protein not seen",
    2: "Peptide predicted, protein seen but peptide not seen",
    3: "Peptide & protein predicted and Seen",
    4: "Peptide seen under other protein Id",
    5: "Peptide seen, but not predicted",
    6: "Peptide seen only in other experiment",
Figures:

![Figure 1. Overall presence category distribution (counts).](report_assets/presence_overall_bar.png)

![Figure 2. Overall presence category proportions.](report_assets/presence_overall_pie.png)

![Figure 3. Presence categories by dataset (stacked counts).](report_assets/presence_by_dataset_stacked.png)

![Figure 4. Presence categories by missed cleavage (theoretical peptides only).](report_assets/presence_by_missed_bar.png)

![Figure 5. Peptide length distribution across all datasets.](report_assets/peptide_length_hist.png)

## Results (Machine Learning)
Tree-based models outperform Logistic Regression. Missed-cleavage features provide a modest improvement for tree models but not for linear models.

SHAP plots:

![Figure 6. SHAP summary for the small-subset XGBoost model.](ml_v2_shap_assets/ml_v2_shap_summary_xgboost_small_model_sample5000.png)

![Figure 7. SHAP summary (bar) for the small-subset XGBoost model.](ml_v2_shap_assets/ml_v2_shap_summary_bar_xgboost_small_model_sample5000.png)

## Discussion
Missed-cleavage features provide only small gains because the dataset is highly imbalanced and peptide length/composition already encode much of the digestion signal. Observed‑but‑not‑predicted peptides lack missed‑cleavage metadata, which reduces predictive value. Dataset heterogeneity across experiments further dilutes the signal of a single missed‑cleavage indicator.

## Code and Artifacts
- EDA scripts: dataset-specific `Peptide_EDA_Expected_vs_Observed_*.py`
- ML pipelines: `ml_predict_peptide_presence.py`, `ml_predict_peptide_presence_v2.py`
- Small model training: `train_small_model_v2.py` → `ml_v2_small_xgb.joblib`
- Streamlit app: `app_streamlit_v2.py`
- Figures: `report_assets/` and `ml_v2_shap_assets/`

## References
- J. Cox and M. Mann, “MaxQuant enables high peptide identification rates, individualized p.p.b.-range mass accuracies and proteome-wide protein quantification,” *Nature Biotechnology*, 2008, doi: 10.1038/nbt.1511.
- T. Chen and C. Guestrin, “XGBoost: A Scalable Tree Boosting System,” *KDD*, 2016, doi: 10.1145/2939672.2939785.
- P. J. A. Cock *et al*., “Biopython: freely available Python tools for computational molecular biology and bioinformatics,” *Bioinformatics*, 2009, doi: 10.1093/bioinformatics/btp163.
- J. D. Hunter, “Matplotlib: A 2D Graphics Environment,” *Computing in Science & Engineering*, 2007, doi: 10.1109/MCSE.2007.55.
- H. Kolsrud *et al*., “A Critical Review of Trypsin Digestion for LC-MS Based Proteomics,” *Integrative Proteomics*, 2012, doi: 10.5772/29326.
