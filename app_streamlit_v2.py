import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
import joblib
import streamlit as st

from Bio.SeqUtils.ProtParam import ProteinAnalysis
from modlamp.descriptors import GlobalDescriptor
from pyteomics import parser

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "ml_v2_small_xgb.joblib"
FEATURES_PATH = BASE_DIR / "ml_v2_small_features.json"

# -----------------------------
# Feature helpers (must match training)
# -----------------------------

def strip_mods(seq: str) -> str:
    if seq is None:
        return ""
    s = str(seq)
    s = re.sub(r"\(.*?\)", "", s)
    s = re.sub(r"\[.*?\]", "", s)
    s = re.sub(r"[^A-Za-z]", "", s)
    s = s.upper()
    allowed = set("ACDEFGHIKLMNPQRSTVWY")
    s = "".join([c for c in s if c in allowed])
    return s


def aliphatic_index(seq: str) -> float:
    seq = seq.upper()
    L = len(seq)
    if L == 0:
        return 0.0
    A = seq.count("A")
    V = seq.count("V")
    I = seq.count("I")
    Lc = seq.count("L")
    return 100.0 * ((A / L) + 2.9 * (V / L) + 3.9 * ((I + Lc) / L))


def polar_fraction(seq: str) -> float:
    seq = seq.upper()
    if not seq:
        return 0.0
    polar_residues = set(["S", "T", "N", "Q", "Y", "C"])
    return sum(aa in polar_residues for aa in seq) / len(seq)


def compute_peptide_features(peptides: list[str]) -> pd.DataFrame:
    uniq = list(dict.fromkeys([strip_mods(p) for p in peptides]))
    desc = GlobalDescriptor(uniq)
    desc.boman_index()
    boman_vals = [float(v[0]) for v in desc.descriptor]
    boman_map = dict(zip(uniq, boman_vals))

    rows = []
    for pep in uniq:
        seq = pep
        if not seq:
            rows.append(
                {
                    "peptide": pep,
                    "MolecularWeight_pep": 0.0,
                    "pep_len": 0,
                    "BomanIndex_pep": 0.0,
                    "Charge_pH7_pep": 0.0,
                    "PolarFraction_pep": 0.0,
                    "IsoelectricPoint_pep": 0.0,
                    "AliphaticIndex_pep": 0.0,
                    "Aromaticity_pep": 0.0,
                    "HelixFraction_pep": 0.0,
                }
            )
            continue

        analysis = ProteinAnalysis(seq)
        helix, _, _ = analysis.secondary_structure_fraction()
        rows.append(
            {
                "peptide": pep,
                "MolecularWeight_pep": analysis.molecular_weight(),
                "pep_len": len(seq),
                "BomanIndex_pep": boman_map.get(pep, 0.0),
                "Charge_pH7_pep": analysis.charge_at_pH(7.0),
                "PolarFraction_pep": polar_fraction(seq),
                "IsoelectricPoint_pep": analysis.isoelectric_point(),
                "AliphaticIndex_pep": aliphatic_index(seq),
                "Aromaticity_pep": analysis.aromaticity(),
                "HelixFraction_pep": helix,
            }
        )

    return pd.DataFrame(rows)


# -----------------------------
# App
# -----------------------------

st.set_page_config(page_title="Peptide Presence Predictor", layout="wide")

st.title("Peptide Presence Predictor")

if not MODEL_PATH.exists() or not FEATURES_PATH.exists():
    st.error("Model files not found. Run train_small_model_v2.py first.")
    st.stop()

model = joblib.load(MODEL_PATH)
with open(FEATURES_PATH, "r") as f:
    feature_list = [str(c) for c in json.load(f)["features"]]

sequence = st.text_area("Protein sequence (FASTA sequence, no header)", height=200)
missed_max = st.slider("Max missed cleavages for theoretical digest", 0, 3, 2)
threshold = st.slider("Prediction threshold", 0.0, 1.0, 0.5, 0.05)

if st.button("Predict peptides"):
    seq = strip_mods(sequence)
    if not seq:
        st.warning("Please provide a valid protein sequence.")
        st.stop()

    # Digest
    peptides = parser.cleave(seq, parser.expasy_rules["trypsin"], missed_cleavages=missed_max)
    peptides = [p for p in peptides if p]
    if not peptides:
        st.warning("No peptides generated.")
        st.stop()

    pep_df = compute_peptide_features(peptides)

    # Missed cleavages per peptide
    missed_list = [parser.num_sites(p, parser.expasy_rules["trypsin"]) for p in pep_df["peptide"]]
    pep_df["missed_cleavages"] = missed_list
    pep_df["is_missed_cleavage"] = [1 if m > 0 else 0 for m in missed_list]

    # Protein feature
    pep_df["AliphaticIndex_prot"] = aliphatic_index(seq)

    # Align to feature list (add any missing columns as zeros)
    feats = pep_df.set_index("peptide")
    feats = feats.reindex(columns=feature_list, fill_value=0)

    probs = model.predict_proba(feats)[:, 1]
    preds = (probs >= threshold).astype(int)

    out = pep_df.copy()
    out["prob_presence"] = probs
    out["predicted_presence"] = preds

    st.subheader("Predicted peptides")
    st.write(out.sort_values("prob_presence", ascending=False))

    st.download_button(
        "Download predictions as CSV",
        data=out.to_csv(index=False),
        file_name="predicted_peptides.csv",
        mime="text/csv",
    )
