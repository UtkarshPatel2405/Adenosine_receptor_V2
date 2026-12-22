"""Matched 100-iteration Y-randomization under the exact Phase 2 RUN_ID, split, preprocessing, and XGB config."""
from __future__ import annotations

import argparse
import json
import logging
import math
import time
from typing import Any, Dict

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline

from src.config import CANONICAL_DATA_DIR, OUTPUTS_DIR, SUBTYPES, TASK_BINDING_KI_KD
from src.features import CanonicalFeaturePreprocessor, featurize_smiles_matrix_chiral

logger = logging.getLogger(__name__)
V3_OUT = OUTPUTS_DIR / "v3"


def run_y_randomization_v3(n_iterations: int = 100) -> Dict[str, Any]:
    t0 = time.time()
    p2 = json.loads((V3_OUT / "phase2_evaluation.json").read_text(encoding="utf-8"))
    run_id = p2["run_id"]
    split = json.loads((CANONICAL_DATA_DIR / "global_split_v3.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(CANONICAL_DATA_DIR / "canonical_endpoints.parquet")
    b_df = df[df["endpoint_task"] == TASK_BINDING_KI_KD].copy()

    tr_set = set(split["train_fit"])
    te_set = set(split["test"])

    xgb_cfg = {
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

    per_subtype: Dict[str, Any] = {}
    for st in SUBTYPES:
        st_t0 = time.time()
        sub = b_df[b_df["target_subtype"] == st]
        tr = sub[sub["entity_id"].isin(tr_set)].reset_index(drop=True)
        te = sub[sub["entity_id"].isin(te_set)].reset_index(drop=True)

        X_tr, _ = featurize_smiles_matrix_chiral(tr["canonical_smiles"].tolist())
        y_tr = tr["p_value"].to_numpy(dtype=float)
        X_te, _ = featurize_smiles_matrix_chiral(te["canonical_smiles"].tolist())
        y_te = te["p_value"].to_numpy(dtype=float)

        real_pipe = Pipeline([
            ("prep", CanonicalFeaturePreprocessor()),
            ("model", xgb.XGBRegressor(**xgb_cfg, random_state=42)),
        ])
        real_pipe.fit(X_tr, y_tr)
        real_r2 = float(r2_score(y_te, real_pipe.predict(X_te)))

        # Fit preprocessor ONCE on X_tr for speed check? Wait: to strictly honor "rerun all supervised
        # preprocessing inside each permutation", we fit CanonicalFeaturePreprocessor inside the loop too.
        def _one_perm(i: int) -> float:
            rng = np.random.RandomState(42 + i)
            y_shuf = rng.permutation(y_tr)
            pipe_i = Pipeline([
                ("prep", CanonicalFeaturePreprocessor()),
                ("model", xgb.XGBRegressor(**xgb_cfg, random_state=42 + i)),
            ])
            pipe_i.fit(X_tr, y_shuf)
            return round(float(r2_score(y_te, pipe_i.predict(X_te))), 5)

        shuf_r2s = list(Parallel(n_jobs=3, prefer="threads")(delayed(_one_perm)(i) for i in range(n_iterations)))

        mean_s = float(np.mean(shuf_r2s))
        std_s = float(np.std(shuf_r2s, ddof=1)) if n_iterations > 1 else 0.0
        max_s = float(np.max(shuf_r2s))
        n_ge = sum(1 for r in shuf_r2s if r >= real_r2)
        p_val = float((n_ge + 1) / (n_iterations + 1))
        crp2 = float(real_r2 * math.sqrt(max(0.0, real_r2 - max(0.0, mean_s)))) if real_r2 > 0 else 0.0

        per_subtype[st] = {
            "n_train_fit": int(len(y_tr)),
            "n_test": int(len(y_te)),
            "real_r2": round(real_r2, 5),
            "shuffled_mean_r2": round(mean_s, 5),
            "shuffled_std_r2": round(std_s, 5),
            "shuffled_max_r2": round(max_s, 5),
            "p_value": round(p_val, 5),
            "rucker_cRp2": round(crp2, 5),
            "leakage_warning": bool(mean_s > 0.10),
            "shuffled_r2_scores": shuf_r2s,
        }
        logger.info(
            "%s Y-rand DONE in %.1fs: real_r2=%.4f, shuf=%.4f +/- %.4f (max=%.4f, p=%.4f, cRp2=%.4f)",
            st, time.time() - st_t0, real_r2, mean_s, std_s, max_s, p_val, crp2,
        )

    payload = {
        "schema": "adeno-y-randomization/v3",
        "run_id": run_id,
        "split_sha256": split["split_sha256"],
        "endpoint_task": TASK_BINDING_KI_KD,
        "n_iterations": int(n_iterations),
        "scope": "matched_production_xgb_baseline_with_in_permutation_preprocessing",
        "note": "Tests a single matched production XGBoost pipeline (not the full multi-family consensus). Preprocessing is refitted inside every permutation.",
        "elapsed_sec": round(time.time() - t0, 2),
        "per_subtype": per_subtype,
    }
    out_path = V3_OUT / "y_randomization_v3.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info("Saved %s in %.1fs.", out_path, time.time() - t0)
    return payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    run_y_randomization_v3(n_iterations=args.iterations)
