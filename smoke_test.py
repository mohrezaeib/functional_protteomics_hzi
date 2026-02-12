from __future__ import annotations

import json
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd

from Bio.SeqUtils.ProtParam import ProteinAnalysis
from modlamp.descriptors import GlobalDescriptor
from pyteomics import parser


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "ml_v2_small_xgb.joblib"
FEATURES_PATH = BASE_DIR / "ml_v2_small_features.json"
EXAMPLE_FASTA = BASE_DIR / "resources" / "example_protein_sequence.fasta"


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
        if not pep:
            continue

        analysis = ProteinAnalysis(pep)
        helix, _, _ = analysis.secondary_structure_fraction()
        rows.append(
            {
                "peptide": pep,
                "MolecularWeight_pep": analysis.molecular_weight(),
                "pep_len": len(pep),
                "BomanIndex_pep": boman_map.get(pep, 0.0),
                "Charge_pH7_pep": analysis.charge_at_pH(7.0),
                "PolarFraction_pep": polar_fraction(pep),
                "IsoelectricPoint_pep": analysis.isoelectric_point(),
                "AliphaticIndex_pep": aliphatic_index(pep),
                "Aromaticity_pep": analysis.aromaticity(),
                "HelixFraction_pep": helix,
            }
        )

    return pd.DataFrame(rows)


def read_first_fasta_sequence(path: Path) -> str:
    txt = path.read_text(encoding="utf-8", errors="replace").splitlines()
    seq_lines = [line.strip() for line in txt if line and not line.startswith(">")]
    return strip_mods("".join(seq_lines))


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model: {MODEL_PATH}")
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"Missing features: {FEATURES_PATH}")
    if not EXAMPLE_FASTA.exists():
        raise FileNotFoundError(f"Missing example FASTA: {EXAMPLE_FASTA}")

    model = joblib.load(MODEL_PATH)
    with open(FEATURES_PATH, "r", encoding="utf-8") as f:
        feature_list = [str(c) for c in json.load(f)["features"]]

    protein_seq = read_first_fasta_sequence(EXAMPLE_FASTA)
    peptides = parser.cleave(protein_seq, parser.expasy_rules["trypsin"], missed_cleavages=2)
    peptides = [p for p in peptides if p]
    if not peptides:
        raise RuntimeError("No peptides produced from example sequence.")

    pep_df = compute_peptide_features(peptides)
    missed_list = [parser.num_sites(p, parser.expasy_rules["trypsin"]) for p in pep_df["peptide"]]
    pep_df["missed_cleavages"] = missed_list
    pep_df["is_missed_cleavage"] = [1 if m > 0 else 0 for m in missed_list]
    pep_df["AliphaticIndex_prot"] = aliphatic_index(protein_seq)

    feats = pep_df.set_index("peptide").reindex(columns=feature_list, fill_value=0)
    probs = model.predict_proba(feats)[:, 1]

    top_idx = int(np.argmax(probs))
    top_pep = pep_df.iloc[top_idx]["peptide"]
    top_prob = float(probs[top_idx])

    print("Smoke test OK")
    print(f"- peptides: {len(pep_df)}")
    print(f"- features: {len(feature_list)}")
    print(f"- top peptide: {top_pep} (prob={top_prob:.3f})")


if __name__ == "__main__":
    main()

