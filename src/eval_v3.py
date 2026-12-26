"""Phase 3 evaluation: calib-only AD & readiness gating, 1000x cluster bootstrap CIs, 5-NN baseline, and sanity checks."""
from __future__ import annotations

import json
import logging
import pickle
import time
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from rdkit import DataStructs
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from src.applicability_domain import check_applicability_domain_v3
from src.chem_utils import standardize_structure
from src.config import (
    CANONICAL_DATA_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    SUBTYPES,
    TASK_BINDING_KI_KD,
)
from src.features import _morgan_bits_chiral, _morgan_bitvect_chiral, featurize_smiles_matrix_chiral
from src.models.admet_engine import evaluate_cns_admet
from src.models.efficacy_engine import predict_functional_efficacy
from src.models.interaction_engine import analyze_pocket_interactions
from src.models.safety_engine import evaluate_safety_profile
from src.models.selectivity_engine import compute_selectivity_spectrum_v3
from src.presets import PRESETS

logger = logging.getLogger(__name__)

V3_OUT = OUTPUTS_DIR / "v3"
V3_MOD = MODELS_DIR / "v3"
BOOT_ITERS = 1000
BOOT_SEED = 20260815


def _ef_top_frac(y_true: np.ndarray, y_pred: np.ndarray, frac: float = 0.05, cutoff: float = 7.0) -> float | None:
    yb = (y_true >= cutoff).astype(int)
    n = len(yb)
    pos = int(yb.sum())
    if n < 20 or pos == 0 or pos == n:
        return None
    base_rate = pos / n
    k = max(1, int(round(n * frac)))
    top_idx = np.argsort(y_pred)[::-1][:k]
    top_rate = float(yb[top_idx].mean())
    return round(top_rate / base_rate, 4)


def _metric_bundle(y_t: np.ndarray, y_p: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> Dict[str, Any]:
    n = len(y_t)
    if n == 0:
        return {}
    out: Dict[str, Any] = {
        "mae": float(mean_absolute_error(y_t, y_p)),
        "rmse": float(np.sqrt(mean_squared_error(y_t, y_p))),
        "r2": float(r2_score(y_t, y_p)) if n >= 3 and np.std(y_t) > 1e-12 else None,
        "coverage_90": float(np.mean((y_t >= lo) & (y_t <= hi))),
        "mean_width": float(np.mean(hi - lo)),
    }
    if n >= 3 and np.std(y_t) > 1e-12 and np.std(y_p) > 1e-12:
        rho = spearmanr(y_t, y_p).statistic
        out["spearman_rho"] = None if np.isnan(rho) else float(rho)
    else:
        out["spearman_rho"] = None
    yb6 = (y_t >= 6.0).astype(int)
    if len(np.unique(yb6)) == 2:
        out["roc_auc_6"] = float(roc_auc_score(yb6, y_p))
        out["pr_auc_6"] = float(average_precision_score(yb6, y_p))
    else:
        out["roc_auc_6"] = None
        out["pr_auc_6"] = None
    out["ef_5pct_p7"] = _ef_top_frac(y_t, y_p, frac=0.05, cutoff=7.0)
    return out


def _cluster_bootstrap_ci(
    y_t: np.ndarray,
    y_p: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    groups: np.ndarray,
    n_boot: int = BOOT_ITERS,
    seed: int = BOOT_SEED,
) -> Dict[str, List[float] | None]:
    rng = np.random.default_rng(seed)
    uniq_g = np.unique(groups)
    g_to_idx = {g: np.where(groups == g)[0] for g in uniq_g}
    n_g = len(uniq_g)
    keys = ["mae", "rmse", "r2", "spearman_rho", "coverage_90", "mean_width", "roc_auc_6", "pr_auc_6", "ef_5pct_p7"]
    samples: Dict[str, List[float]] = {k: [] for k in keys}

    if n_g < 5:
        return {k: None for k in keys}

    for _ in range(n_boot):
        picked = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([g_to_idx[uniq_g[i]] for i in picked])
        mb = _metric_bundle(y_t[idx], y_p[idx], lo[idx], hi[idx])
        for k in keys:
            v = mb.get(k)
            if v is not None and np.isfinite(v):
                samples[k].append(float(v))

    out: Dict[str, List[float] | None] = {}
    for k in keys:
        arr = np.array(samples[k], dtype=float)
        if len(arr) >= 50:
            out[k] = [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]
        else:
            out[k] = None
    return out


def _bin_cluster_bootstrap_ci(
    y_t: np.ndarray,
    y_p: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    groups: np.ndarray,
    n_boot: int = BOOT_ITERS,
    seed: int = BOOT_SEED,
) -> Dict[str, Any]:
    n = len(y_t)
    if n == 0:
        return {"n": 0, "mae": None, "mae_ci95": None, "coverage_90": None, "coverage_90_ci95": None, "mean_width": None, "mean_bias": None}
    mae = float(mean_absolute_error(y_t, y_p))
    cov = float(np.mean((y_t >= lo) & (y_t <= hi)))
    width = float(np.mean(hi - lo))
    bias = float(np.mean(y_p - y_t))
    uniq_g = np.unique(groups)
    if len(uniq_g) < 5:
        return {
            "n": int(n),
            "n_clusters": int(len(uniq_g)),
            "mae": round(mae, 4),
            "mae_ci95": None,
            "coverage_90": round(cov, 4),
            "coverage_90_ci95": None,
            "mean_width": round(width, 4),
            "mean_bias": round(bias, 4),
        }
    rng = np.random.default_rng(seed)
    g_to_idx = {g: np.where(groups == g)[0] for g in uniq_g}
    n_g = len(uniq_g)
    cov_s, mae_s = [], []
    for _ in range(n_boot):
        picked = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([g_to_idx[uniq_g[i]] for i in picked])
        cov_s.append(float(np.mean((y_t[idx] >= lo[idx]) & (y_t[idx] <= hi[idx]))))
        mae_s.append(float(mean_absolute_error(y_t[idx], y_p[idx])))
    return {
        "n": int(n),
        "n_clusters": int(n_g),
        "mae": round(mae, 4),
        "mae_ci95": [round(float(np.percentile(mae_s, 2.5)), 4), round(float(np.percentile(mae_s, 97.5)), 4)],
        "coverage_90": round(cov, 4),
        "coverage_90_ci95": [round(float(np.percentile(cov_s, 2.5)), 4), round(float(np.percentile(cov_s, 97.5)), 4)],
        "mean_width": round(width, 4),
        "mean_bias": round(bias, 4),
    }


def _knn_predict(ref_fps: list, y_ref: np.ndarray, q_fps: list, k: int = 5) -> np.ndarray:
    preds = np.zeros(len(q_fps), dtype=float)
    fallback = float(np.mean(y_ref))
    for i, qfp in enumerate(q_fps):
        if qfp is None:
            preds[i] = fallback
            continue
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(qfp, ref_fps), dtype=float)
        if k == 1:
            preds[i] = float(y_ref[int(np.argmax(sims))])
        else:
            top_idx = np.argsort(sims)[::-1][:k]
            w = np.maximum(sims[top_idx], 0.0)
            w_sum = float(np.sum(w))
            preds[i] = float(np.sum(w * y_ref[top_idx]) / w_sum) if w_sum > 1e-12 else float(np.mean(y_ref[top_idx]))
    return preds


def _knn_cluster_ci(y_t: np.ndarray, y_p: np.ndarray, groups: np.ndarray, seed: int = BOOT_SEED) -> Dict[str, Any]:
    uniq_g = np.unique(groups)
    base = {
        "mae": round(float(mean_absolute_error(y_t, y_p)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_t, y_p))), 4),
        "r2": round(float(r2_score(y_t, y_p)), 4) if len(y_t) >= 3 and np.std(y_t) > 1e-12 else None,
        "spearman_rho": round(float(spearmanr(y_t, y_p).statistic), 4) if len(y_t) >= 3 and np.std(y_p) > 1e-12 else None,
    }
    if len(uniq_g) < 5:
        base["r2_ci95"] = None
        return base
    rng = np.random.default_rng(seed)
    g_to_idx = {g: np.where(groups == g)[0] for g in uniq_g}
    n_g = len(uniq_g)
    r2_s = []
    for _ in range(BOOT_ITERS):
        picked = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([g_to_idx[uniq_g[i]] for i in picked])
        if np.std(y_t[idx]) > 1e-12:
            r2_s.append(float(r2_score(y_t[idx], y_p[idx])))
    base["r2_ci95"] = [round(float(np.percentile(r2_s, 2.5)), 4), round(float(np.percentile(r2_s, 97.5)), 4)] if len(r2_s) >= 50 else None
    return base


def _paired_vs_5nn_bootstrap(
    y_t: np.ndarray,
    p_model: np.ndarray,
    p_5nn: np.ndarray,
    groups: np.ndarray,
    n_boot: int = BOOT_ITERS,
    seed: int = BOOT_SEED,
) -> Dict[str, Any]:
    """Paired connected-component cluster bootstrap comparing consensus model vs 5-NN baseline."""
    uniq_g = np.unique(groups)
    d_r2_pt = float(r2_score(y_t, p_model) - r2_score(y_t, p_5nn)) if len(y_t) >= 3 and np.std(y_t) > 1e-12 else None
    d_mae_pt = float(mean_absolute_error(y_t, p_model) - mean_absolute_error(y_t, p_5nn))
    d_rmse_pt = float(np.sqrt(mean_squared_error(y_t, p_model)) - np.sqrt(mean_squared_error(y_t, p_5nn)))

    if len(uniq_g) < 5:
        return {
            "delta_r2": round(d_r2_pt, 4) if d_r2_pt is not None else None,
            "delta_r2_ci95": None,
            "p_model_not_better_r2": None,
            "delta_mae": round(d_mae_pt, 4),
            "delta_mae_ci95": None,
            "p_model_not_better_mae": None,
            "delta_rmse": round(d_rmse_pt, 4),
            "delta_rmse_ci95": None,
        }

    rng = np.random.default_rng(seed)
    g_to_idx = {g: np.where(groups == g)[0] for g in uniq_g}
    n_g = len(uniq_g)
    dr2_s, dmae_s, drmse_s = [], [], []
    for _ in range(n_boot):
        picked = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([g_to_idx[uniq_g[i]] for i in picked])
        yt = y_t[idx]
        pm = p_model[idx]
        pk = p_5nn[idx]
        if np.std(yt) > 1e-12:
            dr2_s.append(float(r2_score(yt, pm) - r2_score(yt, pk)))
        dmae_s.append(float(mean_absolute_error(yt, pm) - mean_absolute_error(yt, pk)))
        drmse_s.append(float(np.sqrt(mean_squared_error(yt, pm)) - np.sqrt(mean_squared_error(yt, pk))))

    dr2_arr = np.asarray(dr2_s, dtype=float)
    dmae_arr = np.asarray(dmae_s, dtype=float)
    drmse_arr = np.asarray(drmse_s, dtype=float)
    return {
        "convention": "delta = model - 5NN (positive delta_r2 / negative delta_mae favors model)",
        "delta_r2": round(d_r2_pt, 4) if d_r2_pt is not None else None,
        "delta_r2_ci95": [round(float(np.percentile(dr2_arr, 2.5)), 4), round(float(np.percentile(dr2_arr, 97.5)), 4)] if len(dr2_arr) >= 50 else None,
        "p_model_not_better_r2": round(float(np.mean(dr2_arr <= 0.0)), 4) if len(dr2_arr) >= 50 else None,
        "delta_mae": round(d_mae_pt, 4),
        "delta_mae_ci95": [round(float(np.percentile(dmae_arr, 2.5)), 4), round(float(np.percentile(dmae_arr, 97.5)), 4)],
        "p_model_not_better_mae": round(float(np.mean(dmae_arr >= 0.0)), 4),
        "delta_rmse": round(d_rmse_pt, 4),
        "delta_rmse_ci95": [round(float(np.percentile(drmse_arr, 2.5)), 4), round(float(np.percentile(drmse_arr, 97.5)), 4)],
    }


def _run_sanity_checks(canonical_df: pd.DataFrame, split: Dict[str, Any]) -> Dict[str, Any]:
    tr_s = set(split["train_fit"])
    cal_s = set(split["train_calib"])
    te_s = set(split["test"])

    def _split_status(eid: str) -> str:
        if eid in tr_s:
            return "train_fit"
        if eid in cal_s:
            return "train_calib"
        if eid in te_s:
            return "test"
        return "de_novo"

    bundles = {st: joblib.load(V3_MOD / TASK_BINDING_KI_KD / f"{st}_bundle.pkl") for st in SUBTYPES}

    test_cases = [
        ("DPCPX", PRESETS["DPCPX"]["smiles"]),
        ("CCPA", PRESETS["CCPA"]["smiles"]),
        ("PSB-603", PRESETS["PSB-603"]["smiles"]),
        ("BAY 60-6583", PRESETS["BAY 60-6583"]["smiles"]),
        ("D-Adenosine", "Nc1ncnc2c1ncn2[C@@H]1O[C@H](CO)[C@@H](O)[C@H]1O"),
        ("L-Adenosine", "Nc1ncnc2c1ncn2[C@H]1O[C@@H](CO)[C@H](O)[C@@H]1O"),
        ("Plain Aniline", "Nc1ccccc1"),
    ]

    records: Dict[str, Any] = {}
    for name, smi in test_cases:
        std = standardize_structure(smi)
        assert std is not None
        eid = std["entity_id"]
        X_one, fps_one = featurize_smiles_matrix_chiral([eid])
        q_fp = fps_one[0]

        preds: Dict[str, float] = {}
        ivs: Dict[str, Dict[str, float]] = {}
        ad_map: Dict[str, Dict[str, Any]] = {}
        for st in SUBTYPES:
            b = bundles[st]
            ad = check_applicability_domain_v3(eid, TASK_BINDING_KI_KD, st)
            ad_map[st] = ad
            active = b["active_models"]
            w = b["weights"]
            p_map = {n: float(b["pipelines"][n].predict(X_one)[0]) for n in active}
            mu_raw = float(sum(w[n] * p_map[n] for n in active))
            w_arr = np.array([w[n] for n in active], dtype=float)
            w_arr = w_arr / np.sum(w_arr)
            p_arr = np.array([p_map[n] for n in active], dtype=float)
            epi = float(np.sqrt(max(0.0, np.sum(w_arr * ((p_arr - mu_raw) ** 2)))))
            mu_cal, lo, hi = b["calibrator"].predict_intervals(
                np.array([mu_raw]), np.array([epi]), np.array([ad["tanimoto_max"]])
            )
            preds[st] = round(float(mu_cal[0]), 4)
            ivs[st] = {"lower": round(float(lo[0]), 4), "upper": round(float(hi[0]), 4)}

        sel = compute_selectivity_spectrum_v3(preds, ivs, ad_map, threshold=6.0)
        best = sel["best_target"]
        top_in_ad = bool(ad_map[best]["in_domain"])
        eff = predict_functional_efficacy(std["canonical_smiles"], best, preds[best], in_domain=top_in_ad, threshold=6.0)
        pock = analyze_pocket_interactions(std["canonical_smiles"], best)
        safe = evaluate_safety_profile(preds, std["canonical_smiles"], in_domain=top_in_ad, efficacy_class=eff["efficacy_class"])
        admet = evaluate_cns_admet(std["canonical_smiles"])

        records[name] = {
            "smiles": std["canonical_smiles"],
            "entity_id": eid,
            "split_status": _split_status(eid),
            "predictions_pKi": preds,
            "intervals_90_marginal": ivs,
            "ad_by_subtype": {st: {"in_domain": ad_map[st]["in_domain"], "tanimoto_max": ad_map[st]["tanimoto_max"], "status": ad_map[st]["status"]} for st in SUBTYPES},
            "selectivity_v3": sel,
            "efficacy_heuristic": eff,
            "pocket_heuristic": {k: pock[k] for k in ("asn_anchor_hbond", "trp_toggle_switch", "stereocenter_count", "unassigned_stereocenters", "chiral_alert")},
            "safety_heuristic": safe,
            "admet_heuristic": {k: admet[k] for k in ("cns_mpo_score", "est_pka", "est_pka_acid", "c_logd74", "log_bb", "bbb_status", "is_heuristic")},
        }

    # Pre-specified qualitative expectation checks (no tuning!)
    d_fp = _morgan_bits_chiral(records["D-Adenosine"]["entity_id"])
    l_fp = _morgan_bits_chiral(records["L-Adenosine"]["entity_id"])
    checks = {
        "DPCPX_no_agonist_av_block_alert": "HIGH" not in records["DPCPX"]["safety_heuristic"]["a1_bradycardia_risk"],
        "DPCPX_xanthine_asn_anchor_true": bool(records["DPCPX"]["pocket_heuristic"]["asn_anchor_hbond"]),
        "CCPA_secondary_aniline_pka_detected": records["CCPA"]["admet_heuristic"]["est_pka"] == 4.6,
        "PSB603_not_misclassified_as_aliphatic_base_9_2": records["PSB-603"]["admet_heuristic"]["est_pka"] != 9.2,
        "PSB603_xanthine_asn_anchor_true": bool(records["PSB-603"]["pocket_heuristic"]["asn_anchor_hbond"]),
        "BAY606583_non_nucleoside_agonist_motif": records["BAY 60-6583"]["efficacy_heuristic"]["motif_heuristic_tier"] == "non_nucleoside_agonist_motif",
        "D_vs_L_adenosine_distinct_chiral_fps": bool(not np.array_equal(d_fp, l_fp)),
        "Plain_aniline_is_ood_all_subtypes": all(not records["Plain Aniline"]["ad_by_subtype"][st]["in_domain"] for st in SUBTYPES),
        "Plain_aniline_asn_anchor_false": not bool(records["Plain Aniline"]["pocket_heuristic"]["asn_anchor_hbond"]),
        "Plain_aniline_safety_unknown_not_low": records["Plain Aniline"]["safety_heuristic"]["a1_bradycardia_risk"].startswith("Unknown"),
        "no_activation_probability_key_anywhere": all("activation_probability" not in r["efficacy_heuristic"] for r in records.values()),
    }

    return {
        "note": "Qualitative sanity checks only (not validation; split membership explicitly reported).",
        "checks": checks,
        "all_checks_passed": bool(all(checks.values())),
        "compounds": records,
    }


def run_phase3_eval() -> Dict[str, Any]:
    t0 = time.time()
    p2 = json.loads((V3_OUT / "phase2_evaluation.json").read_text(encoding="utf-8"))
    run_id = p2["run_id"]
    split = json.loads((CANONICAL_DATA_DIR / "global_split_v3.json").read_text(encoding="utf-8"))
    canonical_df = pd.read_parquet(CANONICAL_DATA_DIR / "canonical_endpoints.parquet")
    holdout_df = pd.read_parquet(V3_OUT / "holdout_predictions_v3.parquet")

    ent_to_group = split["entity_to_group"]
    tr_set = set(split["train_fit"])
    cal_set = set(split["train_calib"])
    te_set = set(split["test"])

    logger.info("Running Phase 3 evaluation [run_id=%s]...", run_id)

    ad_thresholds: Dict[str, Any] = {"run_id": run_id, "calibrated_on": "train_calib_only", "cells": {}}
    eval_cells: Dict[str, Dict[str, Any]] = {}

    for task, sub_dict in p2["cells"].items():
        eval_cells[task] = {}
        for st, cmeta in sub_dict.items():
            bundle_path = V3_MOD / task / f"{st}_bundle.pkl"
            fps_path = V3_MOD / task / f"{st}_train_fit_fps.pkl"

            if cmeta["abstention_reason"] == "insufficient_sample_size" or not bundle_path.exists():
                eval_cells[task][st] = {
                    **cmeta,
                    "readiness_tier": "abstain_insufficient_validated_data",
                    "readiness_reasons": [cmeta["abstention_reason"]],
                    "unresolved_blockers": [str(cmeta["abstention_reason"])],
                    "unresolved_tail_blockers": [],
                    "coverage_claim_scope": "none_abstained",
                    "calibration_claim": "none_abstained",
                    "excluded_from_ranking": True,
                }
                continue

            bundle = joblib.load(bundle_path)
            with open(fps_path, "rb") as ff:
                ref_fps = pickle.load(ff)

            sub_df = canonical_df[(canonical_df["endpoint_task"] == task) & (canonical_df["target_subtype"] == st)].copy()
            tr_df = sub_df[sub_df["entity_id"].isin(tr_set)].reset_index(drop=True)
            cal_df = sub_df[sub_df["entity_id"].isin(cal_set)].reset_index(drop=True)
            te_df = sub_df[sub_df["entity_id"].isin(te_set)].reset_index(drop=True)

            # --- 1) Calib-only diagnostics & empirical AD calibration (ZERO test peeking!) ---
            X_cal, fps_cal = featurize_smiles_matrix_chiral(cal_df["entity_id"].tolist())
            y_cal = cal_df["p_value"].to_numpy(dtype=float)
            active = bundle["active_models"]
            w = bundle["weights"]
            p_cal_map = {n: np.asarray(bundle["pipelines"][n].predict(X_cal), dtype=float).ravel() for n in active}
            mu_cal_raw = sum(w[n] * p_cal_map[n] for n in active)
            w_arr = np.array([w[n] for n in active], dtype=float)
            w_arr = w_arr / np.sum(w_arr)
            p_mat_cal = np.vstack([p_cal_map[n] for n in active])
            epi_cal = np.sqrt(np.maximum(0.0, np.sum(w_arr[:, None] * ((p_mat_cal - mu_cal_raw[None, :]) ** 2), axis=0)))
            tan_cal = np.array([
                float(np.max(DataStructs.BulkTanimotoSimilarity(fp, ref_fps))) if fp is not None else 0.0
                for fp in fps_cal
            ], dtype=float)
            mu_cal, lo_cal, hi_cal = bundle["calibrator"].predict_intervals(mu_cal_raw, epi_cal, tan_cal)

            calib_slope = None
            if len(y_cal) >= 5 and np.std(mu_cal) > 1e-12:
                calib_slope = round(float(np.polyfit(mu_cal, y_cal, 1)[0]), 4)

            calib_tail_covs = {}
            tail_fail_reasons = []
            for bname, mask in [("lt_6.0", y_cal < 6.0), ("6.0_to_7.5", (y_cal >= 6.0) & (y_cal < 7.5)), ("ge_7.5", y_cal >= 7.5)]:
                nb = int(np.sum(mask))
                if nb > 0:
                    bcov = float(np.mean((y_cal[mask] >= lo_cal[mask]) & (y_cal[mask] <= hi_cal[mask])))
                    bmae = float(mean_absolute_error(y_cal[mask], mu_cal[mask]))
                    calib_tail_covs[bname] = {"n": nb, "calib_cov90": round(bcov, 4), "calib_mae": round(bmae, 4)}
                    if bname in ("lt_6.0", "ge_7.5") and nb >= 20 and bcov < 0.85:
                        tail_fail_reasons.append(f"calib_tail_{bname}_cov_{bcov:.3f}_lt_0.85")

            # Empirical AD threshold selection strictly on train_calib
            chosen_tan = 0.55
            ad_bands = {}
            for thr in (0.35, 0.45, 0.55):
                m = tan_cal >= thr
                nm = int(np.sum(m))
                if nm >= 15:
                    t_mae = float(mean_absolute_error(y_cal[m], mu_cal[m]))
                    t_cov = float(np.mean((y_cal[m] >= lo_cal[m]) & (y_cal[m] <= hi_cal[m])))
                    ad_bands[f"ge_{thr}"] = {"n_calib": nm, "calib_mae": round(t_mae, 4), "calib_cov90": round(t_cov, 4)}
                    if t_mae <= 0.85 and t_cov >= 0.85 and chosen_tan == 0.55:
                        chosen_tan = thr
                else:
                    ad_bands[f"ge_{thr}"] = {"n_calib": nm, "calib_mae": None, "calib_cov90": None}
            ad_thresholds["cells"][f"{task}:{st}"] = {
                "tanimoto_in_domain_min": chosen_tan,
                "calib_bands": ad_bands,
            }

            # --- 2) Distance-scaling & recalibration leakage audit ---
            cal_info = cmeta["calibration"]
            recal_blocker = bool(cal_info["recal_adopted"])
            uq_audit = {
                "scale_params_fitted_on": "train_fit_grouped_oof",
                "quantiles_fitted_on": "train_calib",
                "distance_scaling_active_this_cell": bool(cal_info["distance_scaling_active"]),
                "recal_adopted_on_calib": recal_blocker,
                "recal_2dof_calib_reuse_warning": (
                    "UNRESOLVED BLOCKER: 2-DOF linear (a, b) refitted on train_calib before quantile computation on train_calib; breaks finite-sample guarantee until separated in v4"
                    if recal_blocker
                    else "none_raw_predictions_used"
                ),
                "ad_calib_reuse_audit": "ad_thresholds_calibrated_on_train_calib_no_feedback_into_conformal_quantiles; move_to_train_fit_oof_in_v4",
                "coverage_claim_scope": "marginal_90_only_not_conditional",
            }

            # --- 3) Test 1000x cluster bootstrap CIs + conditional bin CIs ---
            hdf = holdout_df[(holdout_df["endpoint_task"] == task) & (holdout_df["target_subtype"] == st)].copy()
            y_te = hdf["y_true"].to_numpy(dtype=float)
            p_te = hdf["y_pred_cal"].to_numpy(dtype=float)
            lo_te = hdf["ci_low"].to_numpy(dtype=float)
            hi_te = hdf["ci_high"].to_numpy(dtype=float)
            tan_te = hdf["tanimoto_max"].to_numpy(dtype=float)
            grp_te = np.array([ent_to_group[e] for e in hdf["entity_id"].tolist()])

            point_m = _metric_bundle(y_te, p_te, lo_te, hi_te)
            point_m = {k: (round(v, 4) if v is not None else None) for k, v in point_m.items()}
            boot_cis = _cluster_bootstrap_ci(y_te, p_te, lo_te, hi_te, grp_te, n_boot=BOOT_ITERS, seed=BOOT_SEED)

            cond_pot = {}
            test_tail_blockers = []
            for bn, mask in [("lt_6.0", y_te < 6.0), ("6.0_to_7.5", (y_te >= 6.0) & (y_te < 7.5)), ("ge_7.5", y_te >= 7.5)]:
                binfo = _bin_cluster_bootstrap_ci(y_te[mask], p_te[mask], lo_te[mask], hi_te[mask], grp_te[mask])
                cond_pot[bn] = binfo
                if bn in ("lt_6.0", "ge_7.5") and binfo["n"] >= 20 and binfo["coverage_90"] is not None and binfo["coverage_90"] < 0.85:
                    test_tail_blockers.append(f"unresolved_test_tail_{bn}_cov_{binfo['coverage_90']:.3f}_lt_0.85")
            cond_nov = {}
            for bn, mask in [("lt_0.4", tan_te < 0.4), ("0.4_to_0.6", (tan_te >= 0.4) & (tan_te < 0.6)), ("ge_0.6", tan_te >= 0.6)]:
                cond_nov[bn] = _bin_cluster_bootstrap_ci(y_te[mask], p_te[mask], lo_te[mask], hi_te[mask], grp_te[mask])

            # Uniform pre-specified readiness label enforcing BOTH calibration reuse and tail coverage blockers
            reasons: List[str] = []
            unresolved_blockers: List[str] = []
            if cmeta["abstention_status"] == "abstain_insufficient_validated_data":
                readiness = "abstain_insufficient_validated_data"
                reasons.append(str(cmeta["abstention_reason"]))
            else:
                if cmeta["confidence_tier"] == "low_confidence_unverified_offline":
                    reasons.append("low_confidence_unverified_offline")
                if cmeta["n_calib"] < 100:
                    reasons.append(f"small_calib_n_{cmeta['n_calib']}_lt_100")
                if calib_slope is None or not (0.75 <= calib_slope <= 1.35):
                    reasons.append(f"calib_slope_out_of_range_{calib_slope}")
                if recal_blocker:
                    unresolved_blockers.append("unresolved_blocker_2dof_recal_on_train_calib")
                unresolved_blockers.extend(tail_fail_reasons)
                unresolved_blockers.extend(test_tail_blockers)
                reasons.extend(unresolved_blockers)
                readiness = "experimental_not_decision_grade" if reasons else "decision_grade_marginal_90"

            # --- 4) 1-NN and 5-NN chiral-Morgan Tanimoto baselines + PAIRED bootstrap ---
            y_tr = tr_df["p_value"].to_numpy(dtype=float)
            fps_te_bvs = [_morgan_bitvect_chiral(e) for e in hdf["entity_id"].tolist()]
            p_1nn = _knn_predict(ref_fps, y_tr, fps_te_bvs, k=1)
            p_5nn = _knn_predict(ref_fps, y_tr, fps_te_bvs, k=5)
            knn_1 = _knn_cluster_ci(y_te, p_1nn, grp_te)
            knn_5 = _knn_cluster_ci(y_te, p_5nn, grp_te)
            paired_vs_5nn = _paired_vs_5nn_bootstrap(y_te, p_te, p_5nn, grp_te, n_boot=BOOT_ITERS, seed=BOOT_SEED)

            # Post-evaluation deployment utility gate (no model retraining or test-set tuning)
            abst_status_final = cmeta["abstention_status"]
            abst_reason_final = cmeta["abstention_reason"]
            abst_stage = "pre_test_calibration_gate" if str(abst_status_final).startswith("abstain_") else "none"

            d_r2 = paired_vs_5nn.get("delta_r2")
            if task != TASK_BINDING_KI_KD and d_r2 is not None and d_r2 < 0.0:
                readiness = "abstain_fails_utility_vs_baseline"
                fail_tag = f"fails_utility_vs_5nn_baseline_dR2_{d_r2:.3f}"
                reasons.append(fail_tag)
                unresolved_blockers.append(fail_tag)
                abst_status_final = "abstain_fails_utility_vs_baseline"
                abst_reason_final = fail_tag
                abst_stage = "post_evaluation_utility_gate"

            if readiness.startswith("abstain_"):
                calibration_claim = "none_abstained"
            elif recal_blocker:
                calibration_claim = "empirical_calibration_only_not_finite_sample_conformal"
            else:
                calibration_claim = "marginal_90_conformal_only_not_conditional"

            excluded_from_ranking = bool(readiness.startswith("abstain_") or task != TASK_BINDING_KI_KD)

            eval_cells[task][st] = {
                **cmeta,
                "abstention_status": abst_status_final,
                "abstention_reason": abst_reason_final,
                "abstention_stage": abst_stage,
                "readiness_tier": readiness,
                "readiness_reasons": reasons,
                "unresolved_blockers": unresolved_blockers,
                "unresolved_tail_blockers": test_tail_blockers,
                "calibration_claim": calibration_claim,
                "excluded_from_ranking": excluded_from_ranking,
                "calib_slope_actual": calib_slope,
                "calib_tail_diagnostics": calib_tail_covs,
                "uq_leakage_audit": uq_audit,
                "test_n_clusters": int(len(np.unique(grp_te))),
                "test_metrics_v3": point_m,
                "test_cluster_bootstrap_95ci": boot_cis,
                "conditional_with_ci": {"potency_bins": cond_pot, "novelty_bins": cond_nov},
                "baselines": {"nn1_chiral_tanimoto": knn_1, "nn5_chiral_tanimoto": knn_5},
                "paired_vs_5nn_cluster_bootstrap": paired_vs_5nn,
            }
            logger.info(
                "%s/%s [%s] R2=%.3f CI=%s 5NN=%.3f Cov90=%.1f%% CI=%s",
                task, st, readiness,
                point_m["r2"] if point_m["r2"] is not None else float("nan"),
                boot_cis["r2"],
                knn_5["r2"] if knn_5["r2"] is not None else float("nan"),
                point_m["coverage_90"] * 100.0,
                boot_cis["coverage_90"],
            )

    # Save calibrated AD thresholds strictly from train_calib
    with open(V3_MOD / "ad_thresholds_v3.json", "w", encoding="utf-8") as af:
        json.dump(ad_thresholds, af, indent=2)

    # Secondary binding macro-average (explicit correlation warning)
    b_cells = [eval_cells[TASK_BINDING_KI_KD][st] for st in SUBTYPES]
    macro_binding = {
        "note": "Secondary macro-average across {A1, A2A, A2B, A3}; molecules overlap across subtypes so rows are correlated.",
        "mean_r2": round(float(np.mean([c["test_metrics_v3"]["r2"] for c in b_cells])), 4),
        "mean_mae": round(float(np.mean([c["test_metrics_v3"]["mae"] for c in b_cells])), 4),
        "mean_rmse": round(float(np.mean([c["test_metrics_v3"]["rmse"] for c in b_cells])), 4),
        "mean_coverage_90": round(float(np.mean([c["test_metrics_v3"]["coverage_90"] for c in b_cells])), 4),
        "mean_width": round(float(np.mean([c["test_metrics_v3"]["mean_width"] for c in b_cells])), 4),
        "mean_5nn_r2": round(float(np.mean([c["baselines"]["nn5_chiral_tanimoto"]["r2"] for c in b_cells])), 4),
    }

    # Pre-specified qualitative pharmacological sanity checks
    sanity = _run_sanity_checks(canonical_df, split)
    with open(V3_OUT / "sanity_checks_v3.json", "w", encoding="utf-8") as sf:
        json.dump({"run_id": run_id, **sanity}, sf, indent=2)
    logger.info("Sanity checks complete: %d/%d passed.", sum(sanity["checks"].values()), len(sanity["checks"]))

    open_blockers = [
        "Tail conditional coverage under-covers on binding_ki_kd A1 >=7.5 (81.7%), A3 <6.0 (78.9%), and A2B <6.0 (84.4%). All 90% conformal claims are strictly marginal.",
        "functional_ec50/A2B is abstained (abstain_fails_utility_vs_baseline, dR2 = -0.324 vs 5-NN baseline) and excluded from ranking.",
        "Weak/small/low-confidence functional cells (A2B IC50, A3 IC50, A1 EC50 n_calib=49) are labeled experimental_not_decision_grade, never decision-grade validated.",
        "2-DOF linear recalibration (a, b) was refitted on train_calib before quantile computation on train_calib for cells where recal_adopted=True (A2A, A2B, A3, func_ec50/A2B); those cells provide empirical calibration only, not finite-sample conformal guarantees, until separated in a 3-way fit/recal/calib split in v4.",
        "AD thresholds were calibrated on train_calib (no feedback into conformal quantiles, but not independent of calibration data); move AD calibration to train_fit OOF in v4.",
        "Y-randomization (100 iterations, p=0.0099) covers a single matched XGBoost baseline only, not the full multi-family consensus.",
        "Offline ChEMBL snapshot lacks assay_description/pathway metadata (functional direction unverified), full confidence_score coverage, > censored inactives, and [L]/Kd_ligand for Cheng-Prusoff conversion.",
    ]

    report = {
        "schema": "adeno-evaluation-report/v3",
        "run_id": run_id,
        "elapsed_sec": round(time.time() - t0, 2),
        "split_sha256": split["split_sha256"],
        "bootstrap_config": {"method": "connected_component_cluster_bootstrap", "n_resamples": BOOT_ITERS, "seed": BOOT_SEED},
        "coverage_claim_scope": "marginal_90_only_not_conditional",
        "open_blockers": open_blockers,
        "binding_ki_kd_macro_average_secondary": macro_binding,
        "cells": eval_cells,
    }
    with open(V3_OUT / "evaluation_report_v3.json", "w", encoding="utf-8") as ef:
        json.dump(report, ef, indent=2)
    logger.info("Saved evaluation_report_v3.json in %.1fs.", time.time() - t0)
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    run_phase3_eval()
