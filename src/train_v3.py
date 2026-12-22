"""Phase 2 leak-free training, calibration, untouched-test evaluation, and sensitivity suite."""
from __future__ import annotations

import json
import logging
import pickle
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from rdkit import DataStructs
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.config import (
    CANONICAL_DATA_DIR,
    ENDPOINT_TASK_LABELS,
    MIN_CELL_CALIB_N,
    MIN_CELL_TEST_N,
    MODELABLE_ENDPOINT_TASKS,
    MODELS_DIR,
    OUTPUTS_DIR,
    SUBTYPES,
    TASK_BINDING_KI_KD,
)
from src.features import CanonicalFeaturePreprocessor, featurize_smiles_matrix_chiral
from src.models.adaptive_conformal import MondrianNormalizedConformal
from src.models.ensemble_engine import SeedBaggedRegressor
from src.scaffold_split import build_global_group_split

logger = logging.getLogger(__name__)

SPLIT_SEED = 20260815
MODEL_SEEDS = (42, 102, 202)
MAX_CALIB_WIDTH = 4.5
V3_MODELS_DIR = MODELS_DIR / "v3"
V3_OUTPUTS_DIR = OUTPUTS_DIR / "v3"


def _safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    if len(y_true) < 3 or np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return None
    rho = spearmanr(y_true, y_pred).statistic
    return None if np.isnan(rho) else round(float(rho), 5)


def _safe_roc_auc(y_true: np.ndarray, y_pred: np.ndarray, cutoff: float = 6.0) -> float | None:
    yb = (y_true >= cutoff).astype(int)
    if len(np.unique(yb)) < 2:
        return None
    return round(float(roc_auc_score(yb, y_pred)), 5)


def _max_tanimoto(query_fps: list, ref_fps: list) -> np.ndarray:
    if not query_fps or not ref_fps:
        return np.zeros(len(query_fps), dtype=float)
    out = np.zeros(len(query_fps), dtype=float)
    for i, fp in enumerate(query_fps):
        if fp is None:
            continue
        sims = DataStructs.BulkTanimotoSimilarity(fp, ref_fps)
        out[i] = float(np.max(sims)) if sims else 0.0
    return out


def _weighted_epistemic_sd(pred_map: Dict[str, np.ndarray], weights: Dict[str, float]) -> np.ndarray:
    active = [(k, weights[k]) for k in weights if weights[k] > 0.0]
    if len(active) <= 1:
        first_k = active[0][0] if active else next(iter(pred_map))
        return np.zeros(len(pred_map[first_k]), dtype=float)
    w_arr = np.array([w for _, w in active], dtype=float)
    w_arr = w_arr / np.sum(w_arr)
    mat = np.vstack([pred_map[k] for k, _ in active])
    mean = np.sum(w_arr[:, None] * mat, axis=0)
    var = np.sum(w_arr[:, None] * ((mat - mean[None, :]) ** 2), axis=0)
    return np.sqrt(np.maximum(0.0, var))


def _fit_simplex_weights(oof_map: Dict[str, np.ndarray], y: np.ndarray, names: List[str]) -> Dict[str, float]:
    mat = np.column_stack([oof_map[n] for n in names])
    k = len(names)
    res = minimize(
        lambda w: float(np.mean((y - mat @ w) ** 2)),
        x0=np.full(k, 1.0 / k),
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
    )
    w_raw = np.maximum(0.0, np.asarray(res.x, dtype=float))
    w_raw = w_raw / max(float(np.sum(w_raw)), 1e-12)
    # Zero out negligible weights (< 0.01) and renormalize
    w_clean = np.where(w_raw < 0.01, 0.0, w_raw)
    if float(np.sum(w_clean)) <= 0.0:
        w_clean[int(np.argmax(w_raw))] = 1.0
    else:
        w_clean = w_clean / float(np.sum(w_clean))
    return {n: round(float(w_clean[i]), 5) for i, n in enumerate(names)}


def _build_candidates(ridge_alpha: float) -> Dict[str, Pipeline]:
    xgb_params = {
        "n_estimators": 500,
        "max_depth": 6,
        "learning_rate": 0.04,
        "subsample": 0.8,
        "colsample_bytree": 0.6,
        "min_child_weight": 4,
        "reg_alpha": 0.2,
        "reg_lambda": 2.0,
        "gamma": 0.1,
        "tree_method": "hist",
        "n_jobs": 4,
    }
    lgb_params = {
        "n_estimators": 500,
        "max_depth": 6,
        "num_leaves": 31,
        "learning_rate": 0.04,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.6,
        "min_child_samples": 15,
        "reg_alpha": 0.2,
        "reg_lambda": 2.0,
        "verbose": -1,
        "n_jobs": 4,
    }
    return {
        "Ridge": Pipeline([("prep", CanonicalFeaturePreprocessor()), ("model", Ridge(alpha=float(ridge_alpha)))]),
        "XGBoost": Pipeline([("prep", CanonicalFeaturePreprocessor()), ("model", SeedBaggedRegressor("xgb", xgb_params, MODEL_SEEDS))]),
        "LightGBM": Pipeline([("prep", CanonicalFeaturePreprocessor()), ("model", SeedBaggedRegressor("lgb", lgb_params, MODEL_SEEDS))]),
        "RandomForest": Pipeline([
            ("prep", CanonicalFeaturePreprocessor()),
            ("model", RandomForestRegressor(n_estimators=100, max_depth=14, min_samples_leaf=3, max_features="sqrt", n_jobs=4, random_state=42)),
        ]),
    }


def _select_ridge_alpha_cv(X: np.ndarray, y: np.ndarray, folds: np.ndarray) -> float:
    best_a = 100.0
    best_rmse = float("inf")
    unique_folds = sorted(np.unique(folds))
    for alpha in (10.0, 100.0, 500.0):
        oof = np.zeros(len(y), dtype=float)
        for f_id in unique_folds:
            tr_m = folds != f_id
            va_m = folds == f_id
            pipe = Pipeline([("prep", CanonicalFeaturePreprocessor()), ("model", Ridge(alpha=alpha))])
            pipe.fit(X[tr_m], y[tr_m])
            oof[va_m] = pipe.predict(X[va_m])
        rmse = float(np.sqrt(mean_squared_error(y, oof)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_a = alpha
    return best_a


def _compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    y_train_mean: float,
) -> Dict[str, Any]:
    n = len(y_true)
    if n == 0:
        return {"n": 0}
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if n >= 2 and np.std(y_true) > 1e-12 else None
    bias = float(np.mean(y_pred - y_true))
    base_pred = np.full(n, y_train_mean, dtype=float)
    base_mae = float(mean_absolute_error(y_true, base_pred))
    base_r2 = float(r2_score(y_true, base_pred)) if n >= 2 and np.std(y_true) > 1e-12 else None
    slope = intercept = sd_ratio = None
    if n >= 3 and np.std(y_pred) > 1e-12 and np.std(y_true) > 1e-12:
        pfit = np.polyfit(y_pred, y_true, 1)
        slope = round(float(pfit[0]), 5)
        intercept = round(float(pfit[1]), 5)
        sd_ratio = round(float(np.std(y_pred) / np.std(y_true)), 5)
    cov = float(np.mean((y_true >= low) & (y_true <= high)))
    width = float(np.mean(high - low))
    return {
        "n": int(n),
        "mae": round(mae, 5),
        "rmse": round(rmse, 5),
        "r2": round(r2, 5) if r2 is not None else None,
        "spearman_rho": _safe_spearman(y_true, y_pred),
        "mean_bias": round(bias, 5),
        "calib_slope": slope,
        "calib_intercept": intercept,
        "pred_to_true_sd_ratio": sd_ratio,
        "coverage_90": round(cov, 5),
        "mean_width": round(width, 5),
        "roc_auc_6": _safe_roc_auc(y_true, y_pred, cutoff=6.0),
        "baseline_mae": round(base_mae, 5),
        "baseline_r2": round(base_r2, 5) if base_r2 is not None else None,
    }


def _compute_conditional_bins(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    tanimoto: np.ndarray,
) -> Dict[str, Dict[str, Any]]:
    pot_bins = {
        "lt_6.0": y_true < 6.0,
        "6.0_to_7.5": (y_true >= 6.0) & (y_true < 7.5),
        "ge_7.5": y_true >= 7.5,
    }
    nov_bins = {
        "lt_0.4": tanimoto < 0.4,
        "0.4_to_0.6": (tanimoto >= 0.4) & (tanimoto < 0.6),
        "ge_0.6": tanimoto >= 0.6,
    }

    def _summarize(mask: np.ndarray) -> Dict[str, Any]:
        n = int(np.sum(mask))
        if n == 0:
            return {"n": 0, "mae": None, "r2": None, "mean_bias": None, "coverage_90": None, "mean_width": None}
        yt = y_true[mask]
        yp = y_pred[mask]
        lo = low[mask]
        hi = high[mask]
        r2 = float(r2_score(yt, yp)) if n >= 5 and np.std(yt) > 1e-12 else None
        return {
            "n": n,
            "mae": round(float(mean_absolute_error(yt, yp)), 5),
            "r2": round(r2, 5) if r2 is not None else None,
            "mean_bias": round(float(np.mean(yp - yt)), 5),
            "coverage_90": round(float(np.mean((yt >= lo) & (yt <= hi))), 5),
            "mean_width": round(float(np.mean(hi - lo)), 5),
        }

    return {
        "potency_bins": {k: _summarize(m) for k, m in pot_bins.items()},
        "novelty_bins": {k: _summarize(m) for k, m in nov_bins.items()},
    }


def _run_binding_sensitivity(
    canonical_df: pd.DataFrame,
    ent_to_idx: Dict[str, int],
    X_all: np.ndarray,
    tr_set: set[str],
    te_set: set[str],
) -> Dict[str, Any]:
    """Fast single-seed XGB sensitivity checks on binding_ki_kd using the exact same global_split_v3."""
    b_df = canonical_df[canonical_df["endpoint_task"] == TASK_BINDING_KI_KD].copy()
    variants = {
        "full_binding_ki_kd": b_df,
        "ki_only": b_df[b_df["endpoint_composition"] == "KI_only"],
        "excluding_discordant": b_df[~b_df["is_discordant"].astype(bool)],
        "verified_confidence_ge_6_only": b_df[b_df["confidence_verified_all"].astype(bool)],
    }
    xgb_fast = {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.6,
        "min_child_weight": 4,
        "reg_alpha": 0.2,
        "reg_lambda": 2.0,
        "tree_method": "hist",
        "n_jobs": 4,
        "random_state": 42,
    }
    out: Dict[str, Any] = {}
    for vname, vdf in variants.items():
        out[vname] = {}
        for st in SUBTYPES:
            sub = vdf[vdf["target_subtype"] == st]
            tr = sub[sub["entity_id"].isin(tr_set)]
            te = sub[sub["entity_id"].isin(te_set)]
            if len(tr) < 50 or len(te) < 20:
                out[vname][st] = {"n_train_fit": int(len(tr)), "n_test": int(len(te)), "skipped": True}
                continue
            X_tr = X_all[[ent_to_idx[e] for e in tr["entity_id"].tolist()]]
            y_tr = tr["p_value"].to_numpy(dtype=float)
            X_te = X_all[[ent_to_idx[e] for e in te["entity_id"].tolist()]]
            y_te = te["p_value"].to_numpy(dtype=float)
            pipe = Pipeline([("prep", CanonicalFeaturePreprocessor()), ("model", xgb.XGBRegressor(**xgb_fast))])
            pipe.fit(X_tr, y_tr)
            yp = pipe.predict(X_te)
            out[vname][st] = {
                "n_train_fit": int(len(tr)),
                "n_test": int(len(te)),
                "r2": round(float(r2_score(y_te, yp)), 5),
                "mae": round(float(mean_absolute_error(y_te, yp)), 5),
                "rmse": round(float(np.sqrt(mean_squared_error(y_te, yp))), 5),
            }
    return out


def run_phase2() -> Dict[str, Any]:
    run_id = f"ADENO_V3_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    t_start = time.time()
    logger.info("Starting Phase 2 training & calibration [run_id=%s]...", run_id)

    canonical_df = pd.read_parquet(CANONICAL_DATA_DIR / "canonical_endpoints.parquet")
    endpoint_summary = json.loads((CANONICAL_DATA_DIR / "endpoint_summary.json").read_text(encoding="utf-8"))

    split_path = CANONICAL_DATA_DIR / "global_split_v3.json"
    split = build_global_group_split(canonical_df, seed=SPLIT_SEED, out_path=split_path, n_cv_folds=5)

    tr_set = set(split["train_fit"])
    cal_set = set(split["train_calib"])
    te_set = set(split["test"])
    ent_to_group = split["entity_to_group"]
    ent_to_fold = split["entity_to_cv_fold"]

    # Precompute raw chiral features + chiral Morgan bit-vectors once for all unique entities
    unique_entities = sorted(canonical_df["entity_id"].unique().tolist())
    logger.info("Computing chiral Morgan-2048 + MACCS-167 + 97 descriptors for %d unique entities...", len(unique_entities))
    X_all, fps_all = featurize_smiles_matrix_chiral(unique_entities)
    ent_to_idx = {e: i for i, e in enumerate(unique_entities)}

    V3_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    V3_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    results_cells: Dict[str, Dict[str, Any]] = {}
    holdout_frames: List[pd.DataFrame] = []

    for task in MODELABLE_ENDPOINT_TASKS:
        task_label = ENDPOINT_TASK_LABELS[task]
        results_cells[task] = {}
        task_dir = V3_MODELS_DIR / task
        task_dir.mkdir(parents=True, exist_ok=True)

        for st in SUBTYPES:
            sub = canonical_df[(canonical_df["endpoint_task"] == task) & (canonical_df["target_subtype"] == st)].copy()
            tr_df = sub[sub["entity_id"].isin(tr_set)].reset_index(drop=True)
            cal_df = sub[sub["entity_id"].isin(cal_set)].reset_index(drop=True)
            te_df = sub[sub["entity_id"].isin(te_set)].reset_index(drop=True)

            conf_tier = endpoint_summary["cells"][task][st]["confidence_tier"]
            pct_conf = endpoint_summary["cells"][task][st]["pct_confidence_verified_all"]

            base_meta: Dict[str, Any] = {
                "endpoint_task": task,
                "endpoint_label": task_label,
                "target_subtype": st,
                "confidence_tier": conf_tier,
                "pct_confidence_verified_all": pct_conf,
                "n_train_fit": int(len(tr_df)),
                "n_calib": int(len(cal_df)),
                "n_test": int(len(te_df)),
            }

            # Pre-specified abstention check 1: sample size only
            if len(tr_df) < 50 or len(cal_df) < MIN_CELL_CALIB_N or len(te_df) < MIN_CELL_TEST_N:
                logger.info(
                    "ABSTAIN %s/%s: insufficient_sample_size (train_fit=%d, calib=%d, test=%d)",
                    task, st, len(tr_df), len(cal_df), len(te_df),
                )
                results_cells[task][st] = {
                    **base_meta,
                    "abstention_status": "abstain_insufficient_validated_data",
                    "abstention_reason": "insufficient_sample_size",
                }
                continue

            tr_idx = [ent_to_idx[e] for e in tr_df["entity_id"].tolist()]
            cal_idx = [ent_to_idx[e] for e in cal_df["entity_id"].tolist()]
            te_idx = [ent_to_idx[e] for e in te_df["entity_id"].tolist()]

            X_tr = X_all[tr_idx]
            y_tr = tr_df["p_value"].to_numpy(dtype=float)
            folds_tr = np.array([ent_to_fold[e] for e in tr_df["entity_id"].tolist()], dtype=int)
            fps_tr = [fps_all[i] for i in tr_idx]

            X_cal = X_all[cal_idx]
            y_cal = cal_df["p_value"].to_numpy(dtype=float)
            groups_cal = np.array([ent_to_group[e] for e in cal_df["entity_id"].tolist()])
            fps_cal = [fps_all[i] for i in cal_idx]

            X_te = X_all[te_idx]
            y_te = te_df["p_value"].to_numpy(dtype=float)
            fps_te = [fps_all[i] for i in te_idx]

            # Ridge alpha selected strictly on train_fit 5-fold grouped CV
            ridge_alpha = _select_ridge_alpha_cv(X_tr, y_tr, folds_tr)
            cand_names = ["Ridge", "XGBoost", "LightGBM", "RandomForest"]

            # 5-fold grouped OOF strictly inside train_fit (zero leakage to calib or test)
            oof_preds = {n: np.zeros(len(y_tr), dtype=float) for n in cand_names}
            tan_oof = np.zeros(len(y_tr), dtype=float)
            unique_folds = sorted(np.unique(folds_tr))

            for f_id in unique_folds:
                f_tr = folds_tr != f_id
                f_va = folds_tr == f_id
                fold_cands = _build_candidates(ridge_alpha)
                for n in cand_names:
                    fold_cands[n].fit(X_tr[f_tr], y_tr[f_tr])
                    oof_preds[n][f_va] = fold_cands[n].predict(X_tr[f_va])
                ref_fold_fps = [fps_tr[i] for i in np.where(f_tr)[0]]
                va_fold_fps = [fps_tr[i] for i in np.where(f_va)[0]]
                tan_oof[f_va] = _max_tanimoto(va_fold_fps, ref_fold_fps)

            weights = _fit_simplex_weights(oof_preds, y_tr, cand_names)
            active_models = [n for n in cand_names if weights[n] > 0.0]
            zero_weight_models = [n for n in cand_names if weights[n] == 0.0]

            mu_oof = sum(weights[n] * oof_preds[n] for n in cand_names)
            epi_oof = _weighted_epistemic_sd(oof_preds, weights)
            oof_rmses = {n: round(float(np.sqrt(mean_squared_error(y_tr, oof_preds[n]))), 5) for n in cand_names}

            # Fit uncertainty scale strictly on train_fit OOF residuals
            calibrator = MondrianNormalizedConformal(alpha=0.10, min_bin_n=30)
            calibrator.fit_uncertainty_scale(np.abs(y_tr - mu_oof), epi_oof, tan_oof)

            # Fit final candidate pipelines on 100% of train_fit
            final_cands = _build_candidates(ridge_alpha)
            for n in cand_names:
                final_cands[n].fit(X_tr, y_tr)

            # Save subtype+task-specific train_fit chiral fingerprints for AD
            fps_path = task_dir / f"{st}_train_fit_fps.pkl"
            with open(fps_path, "wb") as ff:
                pickle.dump(fps_tr, ff)

            # Independent calibration strictly on train_calib
            cal_preds = {n: np.asarray(final_cands[n].predict(X_cal), dtype=float).ravel() for n in cand_names}
            mu_cal_raw = sum(weights[n] * cal_preds[n] for n in cand_names)
            epi_cal = _weighted_epistemic_sd(cal_preds, weights)
            tan_cal = _max_tanimoto(fps_cal, fps_tr)
            calib_diag = calibrator.fit_calibration(y_cal, mu_cal_raw, epi_cal, tan_cal, groups_cal)

            y_tr_mean = float(np.mean(y_tr))
            calib_baseline_mae = float(mean_absolute_error(y_cal, np.full(len(y_cal), y_tr_mean)))
            calib_diag["calib_baseline_mae"] = round(calib_baseline_mae, 5)

            # Pre-specified abstention check 2 (NO R2 < 0.25 cutoff!)
            abst_status = "validated"
            abst_reason = None
            if calib_diag["calib_mae"] >= calib_baseline_mae:
                abst_status = "abstain_insufficient_validated_data"
                abst_reason = "calib_mae_not_better_than_baseline"
            elif calib_diag["calib_mean_width"] > MAX_CALIB_WIDTH:
                abst_status = "abstain_insufficient_validated_data"
                abst_reason = "calib_interval_width_exceeds_4_5"

            # Save complete frozen bundle (active pipelines + weights + calibrator + metadata)
            bundle = {
                "run_id": run_id,
                "endpoint_task": task,
                "endpoint_label": task_label,
                "target_subtype": st,
                "confidence_tier": conf_tier,
                "abstention_status": abst_status,
                "abstention_reason": abst_reason,
                "ridge_alpha": ridge_alpha,
                "weights": weights,
                "active_models": active_models,
                "zero_weight_models": zero_weight_models,
                "pipelines": {n: final_cands[n] for n in active_models},
                "calibrator": calibrator,
                "y_train_mean": y_tr_mean,
            }
            bundle_path = task_dir / f"{st}_bundle.pkl"
            joblib.dump(bundle, bundle_path, compress=3)

            # Single-pass untouched test evaluation using the exact frozen bundle
            te_preds = {n: np.asarray(final_cands[n].predict(X_te), dtype=float).ravel() for n in cand_names}
            mu_te_raw = sum(weights[n] * te_preds[n] for n in active_models)
            epi_te = _weighted_epistemic_sd({n: te_preds[n] for n in active_models}, {n: weights[n] for n in active_models})
            tan_te = _max_tanimoto(fps_te, fps_tr)
            mu_te_cal, low_te, high_te = calibrator.predict_intervals(mu_te_raw, epi_te, tan_te)

            te_metrics = _compute_regression_metrics(y_te, mu_te_cal, low_te, high_te, y_tr_mean)
            cond_bins = _compute_conditional_bins(y_te, mu_te_cal, low_te, high_te, tan_te)

            cand_test_metrics = {}
            for n in cand_names:
                c_p = te_preds[n]
                cand_test_metrics[n] = {
                    "weight": weights[n],
                    "oof_rmse": oof_rmses[n],
                    "test_mae": round(float(mean_absolute_error(y_te, c_p)), 5),
                    "test_rmse": round(float(np.sqrt(mean_squared_error(y_te, c_p))), 5),
                    "test_r2": round(float(r2_score(y_te, c_p)), 5) if np.std(y_te) > 1e-12 else None,
                }

            # Verify FeatureFilter retained descriptors properly (audit metadata)
            xgb_prep = final_cands["XGBoost"].named_steps["prep"]
            retained_descs = list(xgb_prep.feature_filter_.feature_names or [])

            results_cells[task][st] = {
                **base_meta,
                "abstention_status": abst_status,
                "abstention_reason": abst_reason,
                "ridge_alpha": ridge_alpha,
                "weights": weights,
                "active_models": active_models,
                "zero_weight_models": zero_weight_models,
                "n_descriptors_retained": int(len(retained_descs)),
                "retained_descriptors_sample_check": {
                    "MolWt": "MolWt" in retained_descs,
                    "NumHDonors": "NumHDonors" in retained_descs,
                    "MaxPartialCharge": "MaxPartialCharge" in retained_descs,
                    "MinPartialCharge": "MinPartialCharge" in retained_descs,
                },
                "calibration": calib_diag,
                "test_metrics": te_metrics,
                "conditional": cond_bins,
                "candidates": cand_test_metrics,
            }

            holdout_frames.append(pd.DataFrame({
                "run_id": run_id,
                "entity_id": te_df["entity_id"].tolist(),
                "endpoint_task": task,
                "endpoint_label": task_label,
                "target_subtype": st,
                "y_true": y_te,
                "y_pred_raw": mu_te_raw,
                "y_pred_cal": mu_te_cal,
                "sigma_epi": epi_te,
                "tanimoto_max": tan_te,
                "ci_low": low_te,
                "ci_high": high_te,
                "ci_width": high_te - low_te,
                "abstention_status": abst_status,
                "confidence_tier": conf_tier,
            }))

            logger.info(
                "%s/%s [%s]: n=(%d/%d/%d) R2=%.3f MAE=%.3f Cov90=%.1f%% W=%.2f slope=%.2f weights=%s",
                task, st, abst_status, len(tr_df), len(cal_df), len(te_df),
                te_metrics["r2"] if te_metrics["r2"] is not None else float("nan"),
                te_metrics["mae"],
                te_metrics["coverage_90"] * 100.0,
                te_metrics["mean_width"],
                te_metrics["calib_slope"] if te_metrics["calib_slope"] is not None else float("nan"),
                {k: v for k, v in weights.items() if v > 0},
            )

    # Binding sensitivity analyses on identical global_split_v3
    logger.info("Running binding_ki_kd sensitivity analyses (Ki-only, non-discordant, verified conf>=6)...")
    sensitivity = _run_binding_sensitivity(canonical_df, ent_to_idx, X_all, tr_set, te_set)
    with open(V3_OUTPUTS_DIR / "phase2_sensitivity.json", "w", encoding="utf-8") as sf:
        json.dump({"run_id": run_id, "split_sha256": split["split_sha256"], "variants": sensitivity}, sf, indent=2)

    holdout_df = pd.concat(holdout_frames, ignore_index=True)
    holdout_df.to_parquet(V3_OUTPUTS_DIR / "holdout_predictions_v3.parquet", index=False)

    eval_payload = {
        "schema": "adeno-phase2-eval/v3",
        "run_id": run_id,
        "elapsed_sec": round(time.time() - t_start, 2),
        "split_path": str(split_path.as_posix()),
        "split_sha256": split["split_sha256"],
        "split_seed": SPLIT_SEED,
        "legacy_holdout_note": "Previous outputs/evaluation_report.json split was inspected during development and is not used here.",
        "abstention_policy": {
            "min_train_fit": 50,
            "min_calib": MIN_CELL_CALIB_N,
            "min_test": MIN_CELL_TEST_N,
            "max_calib_mean_width": MAX_CALIB_WIDTH,
            "require_calib_mae_lt_baseline": True,
            "uses_r2_cutoff": False,
        },
        "cells": results_cells,
    }
    with open(V3_OUTPUTS_DIR / "phase2_evaluation.json", "w", encoding="utf-8") as ef:
        json.dump(eval_payload, ef, indent=2)
    logger.info("Phase 2 complete in %.1fs [run_id=%s].", time.time() - t_start, run_id)
    return eval_payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    run_phase2()
