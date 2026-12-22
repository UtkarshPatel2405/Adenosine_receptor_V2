"""Per-prediction analysis on v3 train_fit chiral neighbors and TreeSHAP attributions."""
from __future__ import annotations

import json
import logging
import pickle
from functools import lru_cache
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from rdkit import DataStructs

from src.chem_utils import standardize_structure
from src.config import (
    CANONICAL_DATA_DIR,
    MODELS_DIR,
    MORGAN_BITS,
    SUBTYPES,
    TASK_BINDING_KI_KD,
)
from src.features import _morgan_bitvect_chiral, featurize_smiles_matrix_chiral

logger = logging.getLogger(__name__)
V3_MOD = MODELS_DIR / "v3"

_GLOSSARY = {
    "MolLogP": "Lipophilicity (octanol/water partition): balances membrane permeability vs solubility",
    "MolWt": "Molecular weight: size and permeability filter",
    "TPSA": "Topological polar surface area: polar contact surface for the GPCR pocket",
    "NumHDonors": "H-bond donors: anchor to Asn6.55 in the adenosine pocket",
    "NumHAcceptors": "H-bond acceptors: H-bonding to receptor residues",
    "NumRotatableBonds": "Rotatable bonds: conformational flexibility and entropic penalty",
    "NumAromaticRings": "Aromatic rings: pi-stacking with ECL2 Phe168/Phe171",
    "FractionCSP3": "Fraction of sp3 carbons: 3D character and subtype selectivity",
    "LabuteASA": "Labute accessible surface area: shape complementarity with the binding pocket",
    "BertzCT": "Bertz molecular complexity index (correlated proxy for size/branching)",
    "NHOHCount": "Count of NH and OH groups (H-bond donor proxy)",
    "MinPartialCharge": "Most negative Gasteiger partial charge",
    "MaxPartialCharge": "Most positive Gasteiger partial charge",
}


def clear_analysis_caches() -> None:
    _load_split_cached.cache_clear()
    _load_canonical_cached.cache_clear()
    _load_fps_cached.cache_clear()
    _load_bundle_cached.cache_clear()


@lru_cache(maxsize=2)
def _load_split_cached(path_str: str, mtime_ns: int) -> Dict[str, Any]:
    with open(path_str, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=2)
def _load_canonical_cached(path_str: str, mtime_ns: int) -> pd.DataFrame:
    return pd.read_parquet(path_str)


@lru_cache(maxsize=16)
def _load_fps_cached(path_str: str, mtime_ns: int) -> list:
    with open(path_str, "rb") as f:
        return pickle.load(f)


@lru_cache(maxsize=16)
def _load_bundle_cached(path_str: str, mtime_ns: int) -> Dict[str, Any]:
    return joblib.load(path_str)


def _load_v3_train_fit_records(task: str, subtype: str):
    split_p = CANONICAL_DATA_DIR / "global_split_v3.json"
    canon_p = CANONICAL_DATA_DIR / "canonical_endpoints.parquet"
    fps_p = V3_MOD / task / f"{subtype}_train_fit_fps.pkl"
    if not (split_p.is_file() and canon_p.is_file() and fps_p.is_file()):
        return None, None, None
    try:
        split = _load_split_cached(str(split_p), split_p.stat().st_mtime_ns)
        cdf = _load_canonical_cached(str(canon_p), canon_p.stat().st_mtime_ns)
        ref_fps = _load_fps_cached(str(fps_p), fps_p.stat().st_mtime_ns)
        tr_set = set(split["train_fit"])
        sub = cdf[(cdf["endpoint_task"] == task) & (cdf["target_subtype"] == subtype)]
        tr_df = sub[sub["entity_id"].isin(tr_set)].reset_index(drop=True)
        return tr_df, ref_fps, split
    except Exception as exc:
        logger.warning("v3 train_fit lookup unavailable for %s/%s: %s", task, subtype, exc)
        return None, None, None


def _load_v3_bundle(task: str, subtype: str) -> Optional[Dict[str, Any]]:
    bp = V3_MOD / task / f"{subtype}_bundle.pkl"
    if not bp.is_file():
        return None
    try:
        return _load_bundle_cached(str(bp), bp.stat().st_mtime_ns)
    except Exception as exc:
        logger.error("v3 bundle load failed for %s/%s: %s", task, subtype, exc)
        return None


def _tanimoto_badge(sim: float) -> tuple[str, str]:
    if sim >= 0.7:
        return "green", f"High ({sim:.3f})"
    if sim >= 0.4:
        return "amber", f"Medium ({sim:.3f})"
    return "red", f"Low ({sim:.3f})"


def _activity_badge(pchembl: float) -> tuple[str, str]:
    if pchembl >= 6.0:
        return "green", "Active"
    if pchembl >= 4.5:
        return "amber", "Weak"
    return "red", "Inactive"


def _neighbor_record(smiles: str, tanimoto: float, pchembl: float, task: str) -> Dict[str, Any]:
    _, sim_label = _tanimoto_badge(tanimoto)
    _, act_label = _activity_badge(pchembl)
    return {
        "smiles": smiles,
        "tanimoto": round(float(tanimoto), 3),
        "similarity_label": sim_label,
        "pchembl": round(float(pchembl), 2),
        "activity": act_label,
        "endpoint_task": task,
        "split": "train_fit",
    }


def receptor_neighbors(
    smiles: str,
    subtype: str,
    top_k: int = 10,
    task: str = TASK_BINDING_KI_KD,
) -> Optional[List[Dict[str, Any]]]:
    """Return top-k v3 train_fit compounds with measured activity for (task, subtype), ranked by chiral Morgan Tanimoto."""
    if subtype not in SUBTYPES:
        return None
    std = standardize_structure(smiles) if isinstance(smiles, str) else None
    if std is None:
        return None

    tr_df, ref_fps, _ = _load_v3_train_fit_records(task, subtype)
    if tr_df is None or ref_fps is None or len(tr_df) == 0:
        return []

    qfp = _morgan_bitvect_chiral(std["canonical_smiles"])
    if qfp is None:
        return []

    n_items = min(len(tr_df), len(ref_fps))
    valid_pairs = [(i, ref_fps[i]) for i in range(n_items) if ref_fps[i] is not None]
    if not valid_pairs:
        return []

    valid_idx = [i for i, _ in valid_pairs]
    valid_fps = [fp for _, fp in valid_pairs]
    sims = DataStructs.BulkTanimotoSimilarity(qfp, valid_fps)

    scored = []
    seen = set()
    eids = tr_df["entity_id"].tolist()
    smis = tr_df["canonical_smiles"].tolist()
    pvals = tr_df["p_value"].to_numpy(dtype=float)

    for pos, sim in enumerate(sims):
        row_i = valid_idx[pos]
        eid = eids[row_i]
        if eid in seen:
            continue
        val = float(pvals[row_i])
        if not np.isfinite(val) or val <= 0:
            continue
        seen.add(eid)
        scored.append((float(sim), smis[row_i], val))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [_neighbor_record(smi, sim, val, task) for sim, smi, val in scored[:top_k]]


def shap_analysis(
    smiles: str,
    subtype: str,
    top_k: int = 10,
    task: str = TASK_BINDING_KI_KD,
) -> Optional[Dict[str, Any]]:
    """Compute local TreeSHAP attributions for the highest-weight active tree model (XGBoost or LightGBM) in v3."""
    if subtype not in SUBTYPES:
        return None
    std = standardize_structure(smiles) if isinstance(smiles, str) else None
    if std is None:
        return None

    bundle = _load_v3_bundle(task, subtype)
    if bundle is None:
        return None

    active = list(bundle.get("active_models") or [])
    weights = dict(bundle.get("weights") or {})
    tree_cands = [m for m in active if m in ("XGBoost", "LightGBM")]
    if not tree_cands:
        return None

    model_name = max(tree_cands, key=lambda m: float(weights.get(m, 0.0)))
    pipe = bundle["pipelines"][model_name]
    prep = pipe.named_steps["prep"]
    bagged = pipe.named_steps["model"]
    estimators = list(getattr(bagged, "estimators_", []) or [bagged])

    import shap

    try:
        X_raw, _ = featurize_smiles_matrix_chiral([std["canonical_smiles"]])
        X_proc = prep.transform(X_raw)
    except Exception as exc:
        logger.error("Feature construction failed for v3 SHAP (%s/%s): %s", task, subtype, exc)
        return None

    desc_names = list(getattr(getattr(prep, "feature_filter_", None), "feature_names", None) or [])
    fnames = [f"FP{i}" for i in range(MORGAN_BITS)] + [f"MAC{i}" for i in range(167)] + desc_names
    if len(fnames) > X_proc.shape[1]:
        fnames = fnames[: X_proc.shape[1]]
    elif len(fnames) < X_proc.shape[1]:
        fnames += [f"Feature_{i}" for i in range(len(fnames), X_proc.shape[1])]

    xdf = pd.DataFrame(X_proc, columns=fnames)

    sv_accum = np.zeros(X_proc.shape[1], dtype=float)
    base_accum = 0.0
    used = 0
    for est in estimators:
        try:
            explainer = shap.TreeExplainer(est)
            sv = explainer(xdf)
            sv_accum += np.asarray(sv.values[0], dtype=float)
            base_accum += float(np.asarray(sv.base_values).ravel()[0])
            used += 1
        except Exception as exc:
            logger.warning("SHAP failed on one bagged estimator (%s/%s): %s", task, subtype, exc)

    if used == 0:
        return None

    sv_mean = sv_accum / used
    base = base_accum / used

    sv_df = pd.DataFrame({"feature": fnames, "value": sv_mean})
    sv_df["abs"] = sv_df["value"].abs()
    sv_df = sv_df.sort_values("abs", ascending=False).head(top_k)

    features = []
    for _, row in sv_df.iterrows():
        feat = str(row["feature"])
        val = float(row["value"])
        if feat.startswith("FP"):
            label = f"Chiral Morgan bit {feat[2:]}"
            meaning = "Local chiral substructure presence (ECFP4-like radius-2 bit)"
        elif feat.startswith("MAC"):
            label = f"MACCS key {feat[3:]}"
            meaning = "Predefined structural fragment presence"
        else:
            label = feat
            meaning = _GLOSSARY.get(feat, "RDKit-calculated molecular descriptor")
        features.append(
            {
                "feature": label,
                "raw": feat,
                "meaning": meaning,
                "value": round(val, 4),
                "direction": "increases prediction" if val > 0 else "decreases prediction",
                "positive": bool(val > 0),
            }
        )

    return {
        "base_value": round(base, 3),
        "subtype": subtype,
        "best_target": subtype,
        "endpoint_task": task,
        "model_explained": model_name,
        "model_weight": round(float(weights.get(model_name, 0.0)), 4),
        "n_bagged_estimators_explained": used,
        "note": (
            f"TreeSHAP explains the highest-weight active tree model ({model_name}, weight "
            f"{float(weights.get(model_name, 0.0)):.2f}) inside the v3 consensus, not the Ridge linear component."
        ),
        "features": features,
    }
