"""Phase 2 contract tests: global zero-leakage split, FeatureFilter fix, chiral FPs, and conformal UQ invariants."""
import json
import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import CANONICAL_DATA_DIR, MODELS_DIR, OUTPUTS_DIR, SUBTYPES, TASK_BINDING_KI_KD
from src.features import FeatureFilter, _morgan_bits_chiral

V3_OUT = OUTPUTS_DIR / "v3"
V3_MOD = MODELS_DIR / "v3"


class TestPhase2LeakFreeSplit:
    def test_zero_overlap_across_all_identity_keys(self):
        split = json.loads((CANONICAL_DATA_DIR / "global_split_v3.json").read_text(encoding="utf-8"))
        df = pd.read_parquet(CANONICAL_DATA_DIR / "canonical_endpoints.parquet")
        ent_df = df[
            ["entity_id", "canonical_smiles", "canonical_tautomer_smiles", "inchikey14", "murcko_scaffold"]
        ].drop_duplicates(subset=["entity_id"])

        part_map = {}
        for p in ("train_fit", "train_calib", "test"):
            for e in split[p]:
                part_map[e] = p
        ent_df["part"] = ent_df["entity_id"].map(part_map)
        ent_df["group_id"] = ent_df["entity_id"].map(split["entity_to_group"])
        assert ent_df["part"].notna().all()

        for col in ("entity_id", "canonical_smiles", "canonical_tautomer_smiles", "inchikey14", "murcko_scaffold", "group_id"):
            sets = {
                p: {str(v) for v in ent_df.loc[ent_df["part"] == p, col] if str(v)}
                for p in ("train_fit", "train_calib", "test")
            }
            assert len(sets["train_fit"] & sets["train_calib"]) == 0, f"Leakage train_fit vs train_calib on {col}"
            assert len(sets["train_fit"] & sets["test"]) == 0, f"Leakage train_fit vs test on {col}"
            assert len(sets["train_calib"] & sets["test"]) == 0, f"Leakage train_calib vs test on {col}"


class TestPhase2FeatureAndChiralityFixes:
    def test_feature_filter_unit_invariance_and_no_cascade_drop(self):
        rng = np.random.default_rng(42)
        n = 200
        big = rng.normal(300.0, 50.0, size=n)
        small = big * 1e-4  # identical correlation, tiny raw variance
        indep_tiny = rng.normal(0.0, 0.02, size=n)  # Gasteiger-like scale
        const = np.zeros(n)
        X = np.column_stack([small, big, indep_tiny, const])
        ff = FeatureFilter(nan_threshold=0.05, var_threshold=0.01, corr_threshold=0.90)
        ff.fit(X, feature_names=["small_corr", "big_corr", "tiny_indep", "const"])
        assert "tiny_indep" in ff.feature_names, "Small-unit descriptor wrongly dropped by variance filter!"
        assert "const" not in ff.feature_names
        assert len([f for f in ff.feature_names if f in ("small_corr", "big_corr")]) == 1

    def test_chiral_morgan_distinguishes_enantiomers(self):
        d_adn = _morgan_bits_chiral("Nc1ncnc2c1ncn2[C@@H]1O[C@H](CO)[C@@H](O)[C@H]1O")
        l_adn = _morgan_bits_chiral("Nc1ncnc2c1ncn2[C@H]1O[C@@H](CO)[C@H](O)[C@@H]1O")
        assert not np.array_equal(d_adn, l_adn), "Chiral Morgan FPs must distinguish D- vs L-Adenosine"

    def test_a2b_bundle_retains_charge_and_size_proxies(self):
        bundle = joblib.load(V3_MOD / TASK_BINDING_KI_KD / "A2B_bundle.pkl")
        first_pipe = next(iter(bundle["pipelines"].values()))
        prep = first_pipe.named_steps["prep"]
        kept = set(prep.feature_filter_.feature_names or [])
        assert "MaxPartialCharge" in kept or "MinPartialCharge" in kept
        assert any(f in kept for f in ("MolWt", "ExactMolWt", "HeavyAtomCount", "BertzCT"))
        assert "NumHDonors" in kept or "NHOHCount" in kept


class TestPhase2EvaluationAndConformalContract:
    def test_honest_labels_abstention_policy_and_sensitivity_present(self):
        ev = json.loads((V3_OUT / "phase2_evaluation.json").read_text(encoding="utf-8"))
        assert ev["abstention_policy"]["uses_r2_cutoff"] is False
        assert (V3_OUT / "phase2_sensitivity.json").is_file()

        for task in ("functional_ec50", "functional_ic50"):
            for st in SUBTYPES:
                cell = ev["cells"][task][st]
                assert "direction unverified" in cell["endpoint_label"]
                assert "agonist" not in cell["endpoint_label"].lower()
                assert "antagonist" not in cell["endpoint_label"].lower()

        assert ev["cells"]["functional_ic50"]["A3"]["confidence_tier"] == "low_confidence_unverified_offline"
        assert ev["cells"]["functional_ec50"]["A2B"]["confidence_tier"] == "low_confidence_unverified_offline"
        assert ev["cells"]["functional_ec50"]["A3"]["confidence_tier"] == "low_confidence_unverified_offline"

    def test_saved_bundle_intervals_match_holdout_parquet(self):
        hdf = pd.read_parquet(V3_OUT / "holdout_predictions_v3.parquet")
        assert len(hdf) > 0
        for (task, st), grp in hdf.groupby(["endpoint_task", "target_subtype"]):
            bundle = joblib.load(V3_MOD / task / f"{st}_bundle.pkl")
            cal = bundle["calibrator"]
            mu, lo, hi = cal.predict_intervals(
                grp["y_pred_raw"].to_numpy(dtype=float),
                grp["sigma_epi"].to_numpy(dtype=float),
                grp["tanimoto_max"].to_numpy(dtype=float),
            )
            assert np.allclose(mu, grp["y_pred_cal"].to_numpy(dtype=float), atol=1e-6)
            assert np.allclose(lo, grp["ci_low"].to_numpy(dtype=float), atol=1e-6)
            assert np.allclose(hi, grp["ci_high"].to_numpy(dtype=float), atol=1e-6)
