"""Master v3 prediction API serving frozen pure-modality bundles, per-subtype AD, and abstention policies."""
from __future__ import annotations

import json
import logging
from functools import lru_cache
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski

from src.applicability_domain import check_applicability_domain_v3
from src.chem_utils import check_pains, qed_profile, standardize_structure
from src.config import (
    APP_VERSION,
    CANONICAL_DATA_DIR,
    ENDPOINT_TASK_LABELS,
    MODELS_DIR,
    OUTPUTS_DIR,
    SUBTYPES,
    TASK_BINDING_KI_KD,
    TASK_FUNCTIONAL_EC50,
    TASK_FUNCTIONAL_IC50,
)
from src.features import featurize_smiles_matrix_chiral
from src.models.admet_engine import evaluate_cns_admet
from src.models.efficacy_engine import predict_functional_efficacy
from src.models.ensemble_engine import _ensemble_predict  # noqa: F401 (re-exported for unit tests)
from src.models.interaction_engine import analyze_pocket_interactions
from src.models.ki_utils import format_ki_display, pchembl_to_ki_nm
from src.models.safety_engine import evaluate_safety_profile
from src.models.selectivity_engine import compute_selectivity_spectrum_v3

logger = logging.getLogger(__name__)
V3_MOD = MODELS_DIR / "v3"
V3_OUT = OUTPUTS_DIR / "v3"

_CANDIDATE_FAMILIES = ("Ridge", "XGBoost", "LightGBM")
_FUNC_TASKS = (TASK_FUNCTIONAL_EC50, TASK_FUNCTIONAL_IC50)


def clear_v3_caches() -> None:
    """Clear all cached v3 bundles, metadata, and canonical lookup tables."""
    _load_bundle_cached.cache_clear()
    _load_eval_report_cached.cache_clear()
    _load_split_cached.cache_clear()
    _load_lookup_tables_cached.cache_clear()


@lru_cache(maxsize=24)
def _load_bundle_cached(path_str: str, mtime_ns: int) -> Dict[str, Any]:
    return joblib.load(path_str)


@lru_cache(maxsize=2)
def _load_eval_report_cached(path_str: str, mtime_ns: int) -> Dict[str, Any]:
    with open(path_str, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=2)
def _load_split_cached(path_str: str, mtime_ns: int) -> Dict[str, Any]:
    with open(path_str, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=2)
def _load_lookup_tables_cached(path_str: str, mtime_ns: int) -> Dict[str, Dict[str, Dict[str, float]]]:
    df = pd.read_parquet(path_str, columns=["entity_id", "endpoint_task", "target_subtype", "p_value"])
    tables: Dict[str, Dict[str, Dict[str, float]]] = {}
    for row in df.itertuples(index=False):
        task_map = tables.setdefault(str(row.endpoint_task), {})
        ent_map = task_map.setdefault(str(row.entity_id), {})
        ent_map[str(row.target_subtype)] = round(float(row.p_value), 4)
    return tables


def _get_eval_report() -> Dict[str, Any]:
    p = V3_OUT / "evaluation_report_v3.json"
    if not p.is_file():
        return {}
    return _load_eval_report_cached(str(p), p.stat().st_mtime_ns)


def _get_split() -> Dict[str, Any]:
    p = CANONICAL_DATA_DIR / "global_split_v3.json"
    if not p.is_file():
        return {}
    return _load_split_cached(str(p), p.stat().st_mtime_ns)


def _get_lookup_tables() -> Dict[str, Dict[str, Dict[str, float]]]:
    p = CANONICAL_DATA_DIR / "canonical_endpoints.parquet"
    if not p.is_file():
        return {}
    return _load_lookup_tables_cached(str(p), p.stat().st_mtime_ns)


def _get_bundle(task: str, subtype: str) -> Optional[Dict[str, Any]]:
    p = V3_MOD / task / f"{subtype}_bundle.pkl"
    if not p.is_file():
        return None
    return _load_bundle_cached(str(p), p.stat().st_mtime_ns)


def _descriptors(mol: Chem.Mol) -> Dict[str, Any]:
    """Calculate standard physicochemical descriptors for 2D molecular structure."""
    return {
        "MW": round(float(Descriptors.MolWt(mol)), 2),
        "LogP": round(float(Descriptors.MolLogP(mol)), 2),
        "HBD": int(Lipinski.NumHDonors(mol)),
        "HBA": int(Lipinski.NumHAcceptors(mol)),
        "RotBonds": int(Lipinski.NumRotatableBonds(mol)),
        "AromRings": int(Lipinski.NumAromaticRings(mol)),
        "TPSA": round(float(Descriptors.TPSA(mol)), 2),
    }


def _entity_split_status(entity_id: str, split: Dict[str, Any]) -> str:
    if entity_id in set(split.get("train_fit", [])):
        return "train_fit"
    if entity_id in set(split.get("train_calib", [])):
        return "train_calib"
    if entity_id in set(split.get("test", [])):
        return "test"
    return "de_novo"


def _predict_single_bundle(
    bundle: Dict[str, Any],
    X_one: np.ndarray,
    tanimoto_max: float,
) -> Dict[str, Any]:
    active = list(bundle.get("active_models") or [])
    weights = {k: float(v) for k, v in (bundle.get("weights") or {}).items()}
    zero_wt = list(bundle.get("zero_weight_models") or [])

    model_preds: Dict[str, Optional[float]] = {m: None for m in _CANDIDATE_FAMILIES}
    active_preds: Dict[str, float] = {}
    for m in active:
        val = float(bundle["pipelines"][m].predict(X_one)[0])
        active_preds[m] = val
        model_preds[m] = round(val, 4)

    w_arr = np.array([weights[m] for m in active], dtype=float)
    w_sum = float(np.sum(w_arr))
    if w_sum > 0:
        w_arr = w_arr / w_sum
    p_arr = np.array([active_preds[m] for m in active], dtype=float)
    mu_raw = float(np.sum(w_arr * p_arr))
    epi_sd = float(np.sqrt(max(0.0, np.sum(w_arr * ((p_arr - mu_raw) ** 2)))))

    mu_cal, lo, hi = bundle["calibrator"].predict_intervals(
        np.array([mu_raw], dtype=float),
        np.array([epi_sd], dtype=float),
        np.array([float(tanimoto_max)], dtype=float),
    )
    mu_f = round(float(mu_cal[0]), 3)
    lo_f = round(float(lo[0]), 3)
    hi_f = round(float(hi[0]), 3)
    # Guarantee display containment if rounding nudges boundary by 0.001
    if lo_f > mu_f:
        lo_f = mu_f
    if hi_f < mu_f:
        hi_f = mu_f
    width_f = round(max(0.0, hi_f - lo_f), 3)

    return {
        "model_preds": model_preds,
        "consensus_raw": round(mu_raw, 4),
        "consensus_cal": mu_f,
        "epistemic_sd": round(epi_sd, 4),
        "interval_90": {
            "lower": lo_f,
            "upper": hi_f,
            "width": width_f,
            "confidence": 0.90,
        },
        "active_models": active,
        "zero_weight_models": zero_wt,
        "weights": {k: round(float(v), 5) for k, v in weights.items()},
    }


def _potency_display(pred: float, iv: Dict[str, float]) -> Dict[str, Any]:
    ki_nm = pchembl_to_ki_nm(pred)
    ki_low = pchembl_to_ki_nm(iv["upper"])
    ki_high = pchembl_to_ki_nm(iv["lower"])
    return {
        "ki_nm": round(ki_nm, 2),
        "display": format_ki_display(ki_nm),
        "interval_display": f"[{format_ki_display(ki_low)} - {format_ki_display(ki_high)}]",
    }


def predict(smiles: str, threshold: float = 6.0) -> Dict[str, Any]:
    """Run v3 pure-modality inference with per-subtype AD, marginal-only intervals, and strict abstention policies."""
    std = standardize_structure(smiles) if isinstance(smiles, str) else None
    if std is None:
        raise ValueError("Invalid SMILES")
    canon = std["canonical_smiles"]
    entity_id = std["entity_id"]
    inchikey14 = std["inchikey14"]

    mol = Chem.MolFromSmiles(canon)
    if mol is None:
        raise ValueError("Invalid SMILES")

    eval_rep = _get_eval_report()
    run_id = eval_rep.get("run_id", "unknown")
    open_blockers = list(eval_rep.get("open_blockers") or [])
    eval_cells = eval_rep.get("cells") or {}
    split = _get_split()
    lookup_tables = _get_lookup_tables()

    X_one, _ = featurize_smiles_matrix_chiral([entity_id])
    split_status = _entity_split_status(entity_id, split)

    # Binding Ki/Kd experimental lookup (strictly separated from ML prediction)
    b_lookup_map = lookup_tables.get(TASK_BINDING_KI_KD, {})
    b_raw = b_lookup_map.get(entity_id)
    in_db = b_raw is not None
    db_status = split_status if in_db else "de_novo"
    db_exp = {st: b_raw.get(st) for st in SUBTYPES} if in_db else None

    # --- Binding Ki/Kd suite (per-subtype bundle + per-subtype AD) ---
    preds: Dict[str, Dict[str, Optional[float]]] = {m: {} for m in (*_CANDIDATE_FAMILIES, "Consensus")}
    unc: Dict[str, Dict[str, Optional[float]]] = {"Consensus": {}}
    intervals: Dict[str, Dict[str, Any]] = {"Consensus": {}}
    ki_values: Dict[str, Any] = {}
    consensus_weights: Dict[str, Dict[str, float]] = {}
    ad_by_subtype: Dict[str, Dict[str, Any]] = {}
    binding_cells: Dict[str, Dict[str, Any]] = {}

    decision_grade_count = 0
    for task_cells in eval_cells.values():
        for c in task_cells.values():
            if c.get("readiness_tier") == "decision_grade_marginal_90":
                decision_grade_count += 1

    for st in SUBTYPES:
        ad = check_applicability_domain_v3(entity_id, TASK_BINDING_KI_KD, st)
        ad_by_subtype[st] = ad
        bundle = _get_bundle(TASK_BINDING_KI_KD, st)
        cmeta = (eval_cells.get(TASK_BINDING_KI_KD) or {}).get(st) or {}
        if bundle is None:
            raise RuntimeError(f"Missing v3 binding bundle for subtype {st}")

        out = _predict_single_bundle(bundle, X_one, ad["tanimoto_max"])
        dist_active = bool((cmeta.get("calibration") or {}).get("distance_scaling_active", False))
        cal_claim = cmeta.get("calibration_claim", "marginal_90_conformal_only_not_conditional")
        readiness = cmeta.get("readiness_tier", "experimental_not_decision_grade")

        iv_full = {
            **out["interval_90"],
            "claim_scope": cal_claim,
            "coverage_claim_scope": "marginal_90_only_not_conditional",
            "distance_scaling_active": dist_active,
        }

        for m in _CANDIDATE_FAMILIES:
            preds[m][st] = out["model_preds"][m]
        preds["Consensus"][st] = out["consensus_cal"]
        unc["Consensus"][st] = out["epistemic_sd"]
        intervals["Consensus"][st] = iv_full
        pot = _potency_display(out["consensus_cal"], out["interval_90"])
        ki_values[st] = pot
        consensus_weights[st] = out["weights"]

        binding_cells[st] = {
            "endpoint_task": TASK_BINDING_KI_KD,
            "endpoint_label": ENDPOINT_TASK_LABELS[TASK_BINDING_KI_KD],
            "target_subtype": st,
            "prediction_pKi": out["consensus_cal"],
            "interval_90": iv_full,
            "epistemic_sd": out["epistemic_sd"],
            "ki_nm": pot["ki_nm"],
            "ki_display": pot["display"],
            "ki_interval_display": pot["interval_display"],
            "readiness_tier": readiness,
            "excluded_from_ranking": bool(cmeta.get("excluded_from_ranking", False)),
            "confidence_tier": cmeta.get("confidence_tier", "unknown"),
            "calibration_claim": cal_claim,
            "distance_scaling_active": dist_active,
            "unresolved_blockers": list(cmeta.get("unresolved_blockers") or []),
            "unresolved_tail_blockers": list(cmeta.get("unresolved_tail_blockers") or []),
            "active_models": out["active_models"],
            "zero_weight_models": out["zero_weight_models"],
            "weights": out["weights"],
            "model_predictions": out["model_preds"],
            "applicability_domain": ad,
        }

    ref_preds = {st: float(preds["Consensus"][st]) for st in SUBTYPES}
    ref_intervals = intervals["Consensus"]

    sel_spectrum = compute_selectivity_spectrum_v3(ref_preds, ref_intervals, ad_by_subtype, threshold=threshold)
    target_hits = [st for st in SUBTYPES if ref_preds[st] >= threshold and bool(ad_by_subtype[st]["in_domain"])]
    highest_target = sel_spectrum["best_target"]
    top_pchembl = float(ref_preds.get(highest_target, 0.0))
    top_in_ad = bool(ad_by_subtype[highest_target]["in_domain"])
    any_in_ad = any(bool(ad_by_subtype[s]["in_domain"]) for s in SUBTYPES)
    primary_target = (
        highest_target
        if target_hits
        else ("No hit call (Outside AD)" if not any_in_ad else "None (Below Threshold / Outside AD)")
    )

    primary_ad = dict(ad_by_subtype[highest_target])
    primary_ad["scope"] = "per_subtype_binding_ki_kd_train_fit_only"
    primary_ad["ad_calibration_caveat"] = (
        "AD thresholds were calibrated on train_calib (no feedback into conformal quantiles); "
        "move AD calibration to train_fit OOF in v4."
    )

    efficacy_profile = predict_functional_efficacy(
        canon,
        highest_target if target_hits else "None",
        top_pchembl,
        in_domain=top_in_ad,
        threshold=threshold,
    )
    pocket_profile = analyze_pocket_interactions(canon, highest_target if highest_target in SUBTYPES else "A2A")
    safety_profile = evaluate_safety_profile(
        ref_preds,
        canon,
        in_domain=top_in_ad,
        efficacy_class=efficacy_profile["efficacy_class"],
    )
    cns_admet = evaluate_cns_admet(canon)

    # --- Functional tasks (strictly separated EC50 vs IC50, direction unverified) ---
    functional_endpoints: Dict[str, Dict[str, Any]] = {}
    for ftask in _FUNC_TASKS:
        f_lookup_map = lookup_tables.get(ftask, {})
        f_raw = f_lookup_map.get(entity_id)
        f_in_db = f_raw is not None
        f_db_status = split_status if f_in_db else "de_novo"
        f_db_exp = {st: f_raw.get(st) for st in SUBTYPES} if f_in_db else None

        f_cells_out: Dict[str, Dict[str, Any]] = {}
        for st in SUBTYPES:
            cmeta = (eval_cells.get(ftask) or {}).get(st) or {}
            readiness = cmeta.get("readiness_tier", "abstain_insufficient_validated_data")
            reasons = list(cmeta.get("readiness_reasons") or [])
            if readiness.startswith("abstain_"):
                f_cells_out[st] = {
                    "endpoint_task": ftask,
                    "endpoint_label": ENDPOINT_TASK_LABELS[ftask],
                    "target_subtype": st,
                    "status": readiness,
                    "readiness_tier": readiness,
                    "abstained": True,
                    "excluded_from_ranking": True,
                    "reason": "; ".join(str(r) for r in reasons if r) or "insufficient_validated_data",
                    "confidence_tier": cmeta.get("confidence_tier", "unknown"),
                    "calibration_claim": "none_abstained",
                    "prediction": None,
                    "interval_90": None,
                    "potency": None,
                }
                continue

            bundle = _get_bundle(ftask, st)
            if bundle is None:
                f_cells_out[st] = {
                    "endpoint_task": ftask,
                    "endpoint_label": ENDPOINT_TASK_LABELS[ftask],
                    "target_subtype": st,
                    "status": "abstain_insufficient_validated_data",
                    "readiness_tier": "abstain_insufficient_validated_data",
                    "abstained": True,
                    "excluded_from_ranking": True,
                    "reason": "bundle_missing",
                    "confidence_tier": cmeta.get("confidence_tier", "unknown"),
                    "calibration_claim": "none_abstained",
                    "prediction": None,
                    "interval_90": None,
                    "potency": None,
                }
                continue

            ad_f = check_applicability_domain_v3(entity_id, ftask, st)
            out_f = _predict_single_bundle(bundle, X_one, ad_f["tanimoto_max"])
            dist_active_f = bool((cmeta.get("calibration") or {}).get("distance_scaling_active", False))
            cal_claim_f = cmeta.get("calibration_claim", "marginal_90_conformal_only_not_conditional")
            iv_f = {
                **out_f["interval_90"],
                "claim_scope": cal_claim_f,
                "coverage_claim_scope": "marginal_90_only_not_conditional",
                "distance_scaling_active": dist_active_f,
            }
            pot_f = _potency_display(out_f["consensus_cal"], out_f["interval_90"])
            f_cells_out[st] = {
                "endpoint_task": ftask,
                "endpoint_label": ENDPOINT_TASK_LABELS[ftask],
                "target_subtype": st,
                "status": readiness,
                "readiness_tier": readiness,
                "abstained": False,
                "excluded_from_ranking": True,
                "confidence_tier": cmeta.get("confidence_tier", "unknown"),
                "calibration_claim": cal_claim_f,
                "distance_scaling_active": dist_active_f,
                "unresolved_blockers": list(cmeta.get("unresolved_blockers") or []),
                "prediction": out_f["consensus_cal"],
                "model_predictions": out_f["model_preds"],
                "epistemic_sd": out_f["epistemic_sd"],
                "interval_90": iv_f,
                "potency": pot_f,
                "active_models": out_f["active_models"],
                "zero_weight_models": out_f["zero_weight_models"],
                "weights": out_f["weights"],
                "applicability_domain": ad_f,
            }

        functional_endpoints[ftask] = {
            "endpoint_task": ftask,
            "endpoint_label": ENDPOINT_TASK_LABELS[ftask],
            "in_database": f_in_db,
            "db_status": f_db_status,
            "db_value": f_db_exp,
            "cells": f_cells_out,
        }

    return {
        "api_schema_version": APP_VERSION,
        "run_id": run_id,
        "prediction_source": "ml_consensus",
        "decision_grade_cells_count": decision_grade_count,
        "coverage_claim_scope": "marginal_90_only_not_conditional",
        "open_blockers": open_blockers,
        "smiles": canon,
        "entity_id": entity_id,
        "featurized_smiles": entity_id,
        "inchikey14": inchikey14,
        "endpoint_task": TASK_BINDING_KI_KD,
        "endpoint_label": ENDPOINT_TASK_LABELS[TASK_BINDING_KI_KD],
        "predictions": preds,
        "uncertainty": unc,
        "intervals": intervals,
        "ki_values": ki_values,
        "binding_cells": binding_cells,
        "consensus_weights": consensus_weights,
        "best_target": primary_target,
        "target_hits": target_hits,
        "selectivity_profile": sel_spectrum["pairwise_deltas"],
        "selectivity_spectrum": sel_spectrum,
        "applicability_domain": primary_ad,
        "applicability_domain_by_subtype": ad_by_subtype,
        "functional_efficacy": efficacy_profile,
        "pocket_interactions": pocket_profile,
        "safety_profile": safety_profile,
        "cns_admet": cns_admet,
        "descriptors": _descriptors(mol),
        "qed": qed_profile(canon),
        "pains": check_pains(canon),
        "db_status": db_status,
        "in_database": in_db,
        "db_value": db_exp,
        "functional_endpoints": functional_endpoints,
    }


def batch_predict(smiles_list: List[str], threshold: float = 6.0) -> List[Dict[str, Any]]:
    """Execute v3 prediction pipeline over a list of SMILES."""
    return [predict(s, threshold=threshold) for s in smiles_list if s.strip()]
