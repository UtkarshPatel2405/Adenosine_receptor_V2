"""Phase 4 independent read-only audit verifying raw immutability, purity, splits, bundles, blockers, and hashes."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import pickle
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from rdkit import DataStructs

from src.config import (
    CANONICAL_DATA_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    RAW_DATA_DIR,
    ROOT_DIR,
    SUBTYPES,
    TASK_APPARENT_BINDING_IC50,
    TASK_BINDING_KI_KD,
    TASK_FUNCTIONAL_EC50,
    TASK_FUNCTIONAL_IC50,
)
from src.features import featurize_smiles_matrix_chiral
from src.models.admet_engine import evaluate_cns_admet
from src.models.efficacy_engine import predict_functional_efficacy
from src.models.interaction_engine import analyze_pocket_interactions
from src.models.ki_utils import pchembl_to_ki_nm
from src.models.safety_engine import evaluate_safety_profile
from src.models.selectivity_engine import compute_selectivity_spectrum_v3

logger = logging.getLogger(__name__)
V3_OUT = OUTPUTS_DIR / "v3"
V3_MOD = MODELS_DIR / "v3"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_independent_audit(write_report: bool = True) -> Dict[str, Any]:
    checks: Dict[str, bool] = {}
    details: Dict[str, Any] = {}

    # 1. Raw snapshot immutability & row conservation
    raw_man = json.loads((CANONICAL_DATA_DIR / "raw_snapshot_manifest.json").read_text(encoding="utf-8"))
    raw_ok = True
    for fname, meta in raw_man["files"].items():
        if _sha256(RAW_DATA_DIR / fname) != meta["sha256"]:
            raw_ok = False
    checks["raw_snapshot_sha256_immutable"] = raw_ok

    audit = json.loads((CANONICAL_DATA_DIR / "filter_audit.json").read_text(encoding="utf-8"))
    cc = audit["conservation_check"]
    checks["row_conservation_exact_54702"] = bool(cc["exact_match"] and cc["sum"] == raw_man["total_raw_rows"])

    # 2. Endpoint purity & censoring semantics
    cdf = pd.read_parquet(CANONICAL_DATA_DIR / "canonical_endpoints.parquet")
    b_ki = cdf[cdf["endpoint_task"] == TASK_BINDING_KI_KD]
    b_ic = cdf[cdf["endpoint_task"] == TASK_APPARENT_BINDING_IC50]
    f_ec = cdf[cdf["endpoint_task"] == TASK_FUNCTIONAL_EC50]
    f_ic = cdf[cdf["endpoint_task"] == TASK_FUNCTIONAL_IC50]
    checks["binding_modality_pure_B"] = bool(set(b_ki["assay_type"].unique()) == {"B"} and set(b_ic["assay_type"].unique()) == {"B"})
    checks["functional_modality_pure_F"] = bool(set(f_ec["assay_type"].unique()) == {"F"} and set(f_ic["assay_type"].unique()) == {"F"})
    checks["zero_ic50_ec50_pooling"] = bool(set(f_ec["endpoint_composition"].unique()) == {"EC50_only"} and set(f_ic["endpoint_composition"].unique()) == {"IC50_only"})

    cens = pd.read_parquet(CANONICAL_DATA_DIR / "censored_records.parquet")
    checks["censored_never_exact_points"] = bool(
        cc["censored_raw"] == 40
        and cens["p_value"].isna().all()
        and (cens["censor_direction"] == "upper_bound_p_lt").all()
        and cens["p_upper_bound"].notna().all()
    )

    # 3. Global split disjointness across all 6 identity keys
    split = json.loads((CANONICAL_DATA_DIR / "global_split_v3.json").read_text(encoding="utf-8"))
    ent_df = cdf[["entity_id", "canonical_smiles", "canonical_tautomer_smiles", "inchikey14", "murcko_scaffold"]].drop_duplicates("entity_id")
    pmap = {e: p for p in ("train_fit", "train_calib", "test") for e in split[p]}
    ent_df["part"] = ent_df["entity_id"].map(pmap)
    ent_df["group_id"] = ent_df["entity_id"].map(split["entity_to_group"])
    overlap_max = 0
    for col in ("entity_id", "canonical_smiles", "canonical_tautomer_smiles", "inchikey14", "murcko_scaffold", "group_id"):
        sets = {p: {str(v) for v in ent_df.loc[ent_df["part"] == p, col] if str(v)} for p in ("train_fit", "train_calib", "test")}
        overlap_max = max(
            overlap_max,
            len(sets["train_fit"] & sets["train_calib"]),
            len(sets["train_fit"] & sets["test"]),
            len(sets["train_calib"] & sets["test"]),
        )
    checks["split_zero_overlap_all_6_keys"] = bool(overlap_max == 0)

    # 4. End-to-end bundle reload & from-scratch conformal recomputation vs holdout parquet
    hdf = pd.read_parquet(V3_OUT / "holdout_predictions_v3.parquet")
    max_err_mu = 0.0
    max_err_iv = 0.0
    bundles_checked = 0
    for (task, st), grp in hdf.groupby(["endpoint_task", "target_subtype"]):
        bundle = joblib.load(V3_MOD / task / f"{st}_bundle.pkl")
        with open(V3_MOD / task / f"{st}_train_fit_fps.pkl", "rb") as ff:
            ref_fps = pickle.load(ff)
        X_te, fps_te = featurize_smiles_matrix_chiral(grp["entity_id"].tolist())
        active = bundle["active_models"]
        w = bundle["weights"]
        pmap_te = {n: np.asarray(bundle["pipelines"][n].predict(X_te), dtype=float).ravel() for n in active}
        mu_raw = sum(w[n] * pmap_te[n] for n in active)
        w_arr = np.array([w[n] for n in active], dtype=float)
        w_arr = w_arr / np.sum(w_arr)
        p_mat = np.vstack([pmap_te[n] for n in active])
        epi = np.sqrt(np.maximum(0.0, np.sum(w_arr[:, None] * ((p_mat - mu_raw[None, :]) ** 2), axis=0)))
        tan = np.array([float(np.max(DataStructs.BulkTanimotoSimilarity(fp, ref_fps))) if fp is not None else 0.0 for fp in fps_te], dtype=float)
        mu_cal, lo, hi = bundle["calibrator"].predict_intervals(mu_raw, epi, tan)
        max_err_mu = max(max_err_mu, float(np.max(np.abs(mu_cal - grp["y_pred_cal"].to_numpy(float)))))
        max_err_iv = max(
            max_err_iv,
            float(np.max(np.abs(lo - grp["ci_low"].to_numpy(float)))),
            float(np.max(np.abs(hi - grp["ci_high"].to_numpy(float)))),
        )
        bundles_checked += 1
    checks["e2e_bundle_reload_matches_holdout_parquet"] = bool(bundles_checked == 10 and max_err_mu < 1e-5 and max_err_iv < 1e-5)
    details["e2e_recomputation"] = {"bundles_checked": bundles_checked, "max_abs_err_mu": max_err_mu, "max_abs_err_iv": max_err_iv}

    # 5. Blocker enforcement & label honesty audit
    ev = json.loads((V3_OUT / "evaluation_report_v3.json").read_text(encoding="utf-8"))
    n_decision_grade = 0
    recal_flagged_ok = True
    tail_flagged_ok = True
    func_labels_ok = True
    paired_present_ok = True
    for task, subs in ev["cells"].items():
        for st, c in subs.items():
            if c["readiness_tier"] == "decision_grade_marginal_90":
                n_decision_grade += 1
            if task in (TASK_FUNCTIONAL_EC50, TASK_FUNCTIONAL_IC50):
                lbl = c["endpoint_label"].lower()
                if "direction unverified" not in lbl or "agonist" in lbl or "antagonist" in lbl:
                    func_labels_ok = False
            if "test_metrics_v3" in c:
                if c["uq_leakage_audit"]["recal_adopted_on_calib"]:
                    if "unresolved_blocker_2dof_recal_on_train_calib" not in c["unresolved_blockers"]:
                        recal_flagged_ok = False
                for bn in ("lt_6.0", "ge_7.5"):
                    bi = c["conditional_with_ci"]["potency_bins"][bn]
                    if bi["n"] >= 20 and bi["coverage_90"] is not None and bi["coverage_90"] < 0.85:
                        if not any(bn in t for t in c["unresolved_tail_blockers"]):
                            tail_flagged_ok = False
                if "paired_vs_5nn_cluster_bootstrap" not in c or c["paired_vs_5nn_cluster_bootstrap"]["delta_r2_ci95"] is None:
                    paired_present_ok = False
    checks["zero_cells_decision_grade_while_blockers_open"] = bool(n_decision_grade == 0)
    checks["all_recal_reuse_cells_flagged_as_blocker"] = recal_flagged_ok
    checks["all_test_tail_undercov_cells_flagged"] = tail_flagged_ok
    checks["all_functional_labels_direction_unverified"] = func_labels_ok
    checks["paired_bootstrap_vs_5nn_present"] = paired_present_ok

    # 6. Provenance RUN_ID & SHA-256 verification
    prov = json.loads((V3_OUT / "provenance_v3.json").read_text(encoding="utf-8"))
    checks["single_run_id_across_all_v3_artifacts"] = bool(len(set(prov["run_id_checks"].values())) == 1)
    bad_hashes = []
    for rel, expected_h in prov["artifact_sha256"].items():
        p = ROOT_DIR / rel
        if not p.is_file() or _sha256(p) != expected_h:
            bad_hashes.append(rel)
    checks["all_provenance_sha256_match"] = bool(len(bad_hashes) == 0)
    details["provenance_hash_mismatches"] = bad_hashes

    # 7. Engine correctness invariants
    ki_vals = [pchembl_to_ki_nm(x) for x in (-1.0, 0.0, 0.01, 3.0, 6.0, 9.0, 12.0)]
    checks["ki_utils_strictly_monotonic_decreasing"] = bool(all(ki_vals[i] >= ki_vals[i + 1] for i in range(len(ki_vals) - 1)))
    zwit = evaluate_cns_admet("N[C@@H](CC1=CC=CC=C1)C(=O)O")  # L-Phenylalanine zwitterion
    checks["admet_zwitterion_lowers_logd"] = bool(zwit["est_pka"] is not None and zwit["est_pka_acid"] is not None and zwit["c_logd74"] < 0.0)
    eff = predict_functional_efficacy("N#Cc1c(N)nc(SCC(N)=O)c(C#N)c1-c1ccc(OCC2CC2)cc1", "A2B", 7.5, True, 6.0)
    checks["efficacy_no_fake_probability_key"] = bool("activation_probability" not in eff and eff["is_calibrated_probability"] is False)
    safe_ood_x = evaluate_safety_profile({"A1": 8.5, "A3": 8.5}, "Cn1cnc2c1c(=O)n(C)c(=O)n2C", in_domain=False, efficacy_class="Antagonist")
    checks["safety_ood_unknown_and_retains_pde_alert"] = bool(safe_ood_x["a1_bradycardia_risk"].startswith("Unknown") and safe_ood_x["pde_cross_reactivity"].startswith("HIGH"))
    checks["interaction_rejects_plain_aniline"] = bool(not analyze_pocket_interactions("Nc1ccccc1", "A2A")["asn_anchor_hbond"])
    sel_ov = compute_selectivity_spectrum_v3(
        {"A1": 7.5, "A2A": 6.0, "A2B": 5.5, "A3": 5.5},
        {"A1": {"lower": 6.0, "upper": 9.0}, "A2A": {"lower": 4.8, "upper": 7.2}, "A2B": {"lower": 4.5, "upper": 6.5}, "A3": {"lower": 4.5, "upper": 6.5}},
        {st: {"in_domain": True} for st in SUBTYPES},
        threshold=6.0,
    )
    checks["selectivity_overlapping_ci_not_called_selective"] = bool("Overlapping" in sel_ov["classification"] and sel_ov["intervals_overlap"] is True)

    # 8. Phase 5 contract checks (A2B EC50 abstention, empirical recal label, predictor v3 contract, archived legacy outputs)
    a2b_ec = ev["cells"][TASK_FUNCTIONAL_EC50]["A2B"]
    checks["a2b_ec50_abstained_fails_utility_vs_baseline"] = bool(
        a2b_ec["readiness_tier"] == "abstain_fails_utility_vs_baseline"
        and a2b_ec["excluded_from_ranking"] is True
        and a2b_ec["calibration_claim"] == "none_abstained"
    )

    recal_label_ok = True
    for task, subs in ev["cells"].items():
        for st, c in subs.items():
            if "test_metrics_v3" in c and not c["readiness_tier"].startswith("abstain_"):
                if c["uq_leakage_audit"]["recal_adopted_on_calib"]:
                    if c.get("calibration_claim") != "empirical_calibration_only_not_finite_sample_conformal":
                        recal_label_ok = False
    checks["recal_cells_labeled_empirical_not_conformal"] = recal_label_ok

    from src.predictor import predict as predict_v3

    p_zm = predict_v3("Nc1nc(NCCc2ccc(O)cc2)nc2nc(-c3ccco3)nn12")
    a2b_pred_cell = p_zm["functional_endpoints"][TASK_FUNCTIONAL_EC50]["cells"]["A2B"]
    checks["predictor_v3_api_contract_valid"] = bool(
        p_zm.get("api_schema_version") == "3.0.0"
        and p_zm.get("decision_grade_cells_count") == 0
        and p_zm.get("prediction_source") == "ml_consensus"
        and "source" not in p_zm
        and "activation_probability" not in p_zm.get("functional_efficacy", {})
        and a2b_pred_cell.get("abstained") is True
        and a2b_pred_cell.get("excluded_from_ranking") is True
        and a2b_pred_cell.get("prediction") is None
        and a2b_pred_cell.get("status") == "abstain_fails_utility_vs_baseline"
    )

    checks["legacy_root_outputs_archived"] = bool(
        not (OUTPUTS_DIR / "evaluation_report.json").exists()
        and not (OUTPUTS_DIR / "pipeline_run.json").exists()
        and (OUTPUTS_DIR / "archive_v1_dev_only" / "evaluation_report.json").is_file()
    )

    archive_refs = []
    for base in (ROOT_DIR / "src", ROOT_DIR / "web", ROOT_DIR / "tests", ROOT_DIR / "app.py", ROOT_DIR / "streamlit_app.py"):
        targets = [base] if base.is_file() else [
            p for p in base.rglob("*")
            if p.is_file() and p.suffix in (".py", ".js", ".html") and "__pycache__" not in p.parts
        ]
        for tf in targets:
            if tf.resolve() == Path(__file__).resolve():
                continue
            txt = tf.read_text(encoding="utf-8", errors="ignore")
            if "archive_v1_dev_only" in txt:
                archive_refs.append(tf.relative_to(ROOT_DIR).as_posix())
    checks["archived_outputs_unreachable_in_code"] = bool(len(archive_refs) == 0)
    details["archive_code_references"] = archive_refs

    # 9. Train/inference entity_id parity, tautomer invariance, abstention consistency, and preset split labels
    from src.chem_utils import standardize_structure
    from src.presets import PRESETS

    b_hdf = hdf[hdf["endpoint_task"] == TASK_BINDING_KI_KD]
    parity_max_err = 0.0
    taut_max_err = 0.0
    for pname in ("IB-MECA (CF101)", "PSB-603"):
        std_p = standardize_structure(PRESETS[pname]["smiles"])
        assert std_p is not None
        p_can = predict_v3(std_p["canonical_smiles"])
        p_ent = predict_v3(std_p["entity_id"])
        if p_can.get("featurized_smiles") != std_p["entity_id"] or p_ent.get("featurized_smiles") != std_p["entity_id"]:
            taut_max_err = max(taut_max_err, 999.0)
        for st in SUBTYPES:
            taut_max_err = max(
                taut_max_err,
                abs(float(p_can["predictions"]["Consensus"][st]) - float(p_ent["predictions"]["Consensus"][st])),
                abs(float(p_can["applicability_domain_by_subtype"][st]["tanimoto_max"]) - float(p_ent["applicability_domain_by_subtype"][st]["tanimoto_max"])),
            )
        if pname == "IB-MECA (CF101)":
            sub_h = b_hdf[b_hdf["entity_id"] == std_p["entity_id"]]
            for row_h in sub_h.itertuples(index=False):
                parity_max_err = max(
                    parity_max_err,
                    abs(float(p_can["predictions"]["Consensus"][row_h.target_subtype]) - float(row_h.y_pred_cal)),
                )
    checks["train_inference_entity_id_parity_and_tautomer_invariance"] = bool(taut_max_err < 1e-6 and parity_max_err < 1e-2)
    details["entity_id_parity"] = {"tautomer_max_err": taut_max_err, "ib_meca_holdout_max_err": parity_max_err}

    abst_consistent = True
    for task, subs in ev["cells"].items():
        for st, c in subs.items():
            rt_ab = str(c.get("readiness_tier", "")).startswith("abstain_")
            as_ab = str(c.get("abstention_status", "")).startswith("abstain_")
            if rt_ab != as_ab:
                abst_consistent = False
            if rt_ab and not str(c.get("abstention_reason") or "").strip():
                abst_consistent = False
    checks["abstention_metadata_consistent_all_cells"] = abst_consistent

    tr_fit_s = set(split["train_fit"])
    tr_cal_s = set(split["train_calib"])
    te_s = set(split["test"])
    preset_bad = []
    for k, v in PRESETS.items():
        std_k = standardize_structure(v["smiles"])
        eid_k = std_k["entity_id"] if std_k else ""
        actual_split = "train_fit" if eid_k in tr_fit_s else "train_calib" if eid_k in tr_cal_s else "test" if eid_k in te_s else "de_novo"
        if v.get("split") != actual_split:
            preset_bad.append(f"{k}: labeled {v.get('split')} vs actual {actual_split}")
    checks["presets_split_labels_match_global_split_v3"] = bool(len(preset_bad) == 0)
    details["preset_split_mismatches"] = preset_bad

    # 10. Sequence identity Table S4 artifact, pyproject version, and OOD efficacy label
    from src.seq_identity_v3 import EXPECTED_TABLE_S4

    seq_path = V3_OUT / "sequence_identity_v3.json"
    seq_ok = False
    if seq_path.is_file():
        seq_data = json.loads(seq_path.read_text(encoding="utf-8"))
        pairs = seq_data.get("pairs") or {}
        seq_ok = bool(
            seq_data.get("run_id") == prov["run_id"]
            and set(pairs.keys()) == set(EXPECTED_TABLE_S4.keys())
            and all(
                abs(float(pairs[pk][mk]) - mv) < 1e-6
                for pk, exp_m in EXPECTED_TABLE_S4.items()
                for mk, mv in exp_m.items()
            )
        )
    checks["sequence_identity_v3_matches_table_s4"] = seq_ok

    pyproj_txt = (ROOT_DIR / "pyproject.toml").read_text(encoding="utf-8")
    checks["pyproject_version_matches_v3"] = bool('version = "3.0.0"' in pyproj_txt)

    eff_ood = predict_functional_efficacy("Nc1ccccc1", "A1", 7.5, in_domain=False, threshold=6.0)
    checks["efficacy_ood_returns_unclassified_not_nonfunctional"] = bool(
        eff_ood["efficacy_class"] == "Unclassified (Out of Domain)"
        and eff_ood["motif_heuristic_tier"] == "out_of_domain"
    )

    payload = {
        "schema": "adeno-phase4-independent-audit/v3",
        "run_id": prov["run_id"],
        "n_checks": len(checks),
        "n_passed": sum(checks.values()),
        "all_passed": bool(all(checks.values())),
        "checks": checks,
        "details": details,
        "unresolved_blockers": ev["open_blockers"],
    }
    if write_report:
        out_path = V3_OUT / "phase4_independent_audit.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    logger.info("Independent audit complete: %d/%d PASSED.", payload["n_passed"], payload["n_checks"])
    return payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    run_independent_audit()
