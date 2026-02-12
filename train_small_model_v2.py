# Train a small-subset model and save artifacts for Streamlit app

from __future__ import annotations

from pathlib import Path
import math
import re
import json

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

from Bio.SeqUtils.ProtParam import ProteinAnalysis
from modlamp.descriptors import GlobalDescriptor

# -----------------------------
# Config
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent
UNIFIED_GLOB = "Theorie/**/unified_peptide_db*.csv"
RANDOM_STATE = 42
SAMPLE_SIZE = 500_000

MODEL_PATH = BASE_DIR / "ml_v2_small_xgb.joblib"
FEATURES_PATH = BASE_DIR / "ml_v2_small_features.json"

# -----------------------------
# Helpers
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


def binarize_presence(series: pd.Series) -> pd.Series:
    return series.replace({1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 1}).astype("Int64")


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


def compute_peptide_features(peptides: pd.Series) -> pd.DataFrame:
    uniq = peptides.dropna().astype(str).map(strip_mods).unique().tolist()
    if not uniq:
        return pd.DataFrame(index=peptides.index)

    desc = GlobalDescriptor(uniq)
    desc.boman_index()
    boman_vals = [float(v[0]) for v in desc.descriptor]
    boman_map = dict(zip(uniq, boman_vals))

    feat_map = {}
    for pep in uniq:
        seq = pep
        if not seq:
            feat_map[pep] = {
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
            continue

        try:
            analysis = ProteinAnalysis(seq)
            helix, _, _ = analysis.secondary_structure_fraction()
            feat_map[pep] = {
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
        except Exception:
            feat_map[pep] = {
                "MolecularWeight_pep": 0.0,
                "pep_len": len(seq),
                "BomanIndex_pep": boman_map.get(pep, 0.0),
                "Charge_pH7_pep": 0.0,
                "PolarFraction_pep": polar_fraction(seq),
                "IsoelectricPoint_pep": 0.0,
                "AliphaticIndex_pep": aliphatic_index(seq),
                "Aromaticity_pep": 0.0,
                "HelixFraction_pep": 0.0,
            }

    feats = peptides.astype(str).map(strip_mods).map(feat_map).apply(pd.Series)
    return feats


def compute_protein_features(proteins: pd.Series) -> pd.DataFrame:
    uniq = proteins.dropna().astype(str).unique().tolist()
    if not uniq:
        return pd.DataFrame(index=proteins.index)

    prot_map = {}
    for seq in uniq:
        s = seq.strip().upper() if isinstance(seq, str) else ""
        prot_map[seq] = {"AliphaticIndex_prot": aliphatic_index(s)}

    feats = proteins.map(prot_map).apply(pd.Series)
    return feats


def load_unified(paths: list[str]) -> pd.DataFrame:
    rows = []
    for p in paths:
        df = pd.read_csv(p, low_memory=False)
        if "presence" in df.columns:
            tmp = df.copy()
            tmp["presence_bin"] = binarize_presence(tmp["presence"])
            rows.append(tmp)
        else:
            if "presence_SILAC" in df.columns:
                tmp = df.copy()
                tmp["presence_bin"] = binarize_presence(tmp["presence_SILAC"])
                rows.append(tmp)
            if "presence_Label_free" in df.columns:
                tmp = df.copy()
                tmp["presence_bin"] = binarize_presence(tmp["presence_Label_free"])
                rows.append(tmp)

    return pd.concat(rows, ignore_index=True)


def build_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    pep_feats = compute_peptide_features(df["peptide"])
    prot_feats = compute_protein_features(df.get("protein_sequence", pd.Series(index=df.index)))

    feats = pd.concat([pep_feats, prot_feats], axis=1)

    feats["missed_cleavages"] = pd.to_numeric(df.get("missed_cleavages", 0), errors="coerce").fillna(0).astype(int)
    missed = df.get("is_missed_cleavage", None)
    if missed is None:
        feats["is_missed_cleavage"] = 0
    else:
        feats["is_missed_cleavage"] = missed.astype("boolean").fillna(False).astype(int)

    feats = feats.fillna(0)
    feats.columns = feats.columns.astype(str)
    return feats


def main():
    paths = sorted((BASE_DIR).glob(UNIFIED_GLOB))
    if not paths:
        raise FileNotFoundError("No unified_peptide_db*.csv files found.")

    df = load_unified([str(p) for p in paths])
    df = df[df["presence_bin"].notna()].copy()

    sample_n = min(SAMPLE_SIZE, len(df))
    df = df.sample(n=sample_n, random_state=RANDOM_STATE)

    X = build_feature_table(df)
    y = df["presence_bin"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )

    pos_rate = y_train.mean()
    scale_pos_weight = (1 - pos_rate) / pos_rate if pos_rate > 0 else 1.0

    model = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        n_jobs=1,
        scale_pos_weight=scale_pos_weight,
    )

    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)

    print(f"Small subset size: {sample_n:,}")
    print(f"Acc {acc:.3f} | F1 {f1:.3f} | AUC {auc:.3f}")

    joblib.dump(model, MODEL_PATH)
    with open(FEATURES_PATH, "w") as f:
        json.dump({"features": list(X.columns)}, f, indent=2)

    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved features: {FEATURES_PATH}")


if __name__ == "__main__":
    main()
