"""Phase 1 data contract tests: immutability, row conservation, endpoint purity, censoring, and standardization."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.chem_utils import standardize_structure
from src.config import (
    CANONICAL_DATA_DIR,
    CONFLICT_SPREAD_THRESHOLD,
    RAW_DATA_DIR,
    SUBTYPES,
    TASK_APPARENT_BINDING_IC50,
    TASK_BINDING_KI_KD,
    TASK_FUNCTIONAL_EC50,
    TASK_FUNCTIONAL_IC50,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class TestPhase1CanonicalDataContract:
    def test_required_canonical_artifacts_exist(self):
        for fname in (
            "raw_snapshot_manifest.json",
            "filter_audit.json",
            "filter_audit.csv",
            "canonical_endpoints.parquet",
            "censored_records.parquet",
            "quarantined_records.parquet",
            "endpoint_summary.json",
        ):
            assert (CANONICAL_DATA_DIR / fname).is_file(), f"Missing canonical artifact: {fname}"

    def test_raw_snapshot_immutability_sha256(self):
        manifest = json.loads((CANONICAL_DATA_DIR / "raw_snapshot_manifest.json").read_text(encoding="utf-8"))
        assert manifest["snapshot_mode"] == "offline_frozen_option_a_plus"
        assert len(manifest["offline_limitations"]) >= 4
        assert len(manifest["files"]) == 6
        for fname, meta in manifest["files"].items():
            fpath = RAW_DATA_DIR / fname
            assert fpath.is_file(), f"Raw file missing: {fpath}"
            assert _sha256_file(fpath) == meta["sha256"], f"Raw file mutated: {fname}"
            assert fpath.stat().st_size == meta["size_bytes"]

    def test_exact_row_conservation(self):
        manifest = json.loads((CANONICAL_DATA_DIR / "raw_snapshot_manifest.json").read_text(encoding="utf-8"))
        audit = json.loads((CANONICAL_DATA_DIR / "filter_audit.json").read_text(encoding="utf-8"))
        cc = audit["conservation_check"]
        assert cc["exact_match"] is True
        assert cc["sum"] == manifest["total_raw_rows"]
        assert cc["exact_eligible_raw"] + cc["censored_raw"] + cc["quarantined_raw"] == manifest["total_raw_rows"]

    def test_strict_assay_modality_and_endpoint_purity(self):
        df = pd.read_parquet(CANONICAL_DATA_DIR / "canonical_endpoints.parquet")
        assert len(df) > 0
        assert set(df["target_subtype"].unique()).issubset(set(SUBTYPES))

        b_ki = df[df["endpoint_task"] == TASK_BINDING_KI_KD]
        assert len(b_ki) > 0
        assert set(b_ki["assay_type"].unique()) == {"B"}
        assert set(b_ki["endpoint_composition"].unique()).issubset({"KI_only", "KD_only", "KI_and_KD"})

        b_ic = df[df["endpoint_task"] == TASK_APPARENT_BINDING_IC50]
        assert len(b_ic) > 0
        assert set(b_ic["assay_type"].unique()) == {"B"}
        assert set(b_ic["endpoint_composition"].unique()) == {"IC50_only"}

        f_ec = df[df["endpoint_task"] == TASK_FUNCTIONAL_EC50]
        assert len(f_ec) > 0
        assert set(f_ec["assay_type"].unique()) == {"F"}
        assert set(f_ec["endpoint_composition"].unique()) == {"EC50_only"}
        assert all("direction unverified" in lbl for lbl in f_ec["endpoint_label"].unique())

        f_ic = df[df["endpoint_task"] == TASK_FUNCTIONAL_IC50]
        assert len(f_ic) > 0
        assert set(f_ic["assay_type"].unique()) == {"F"}
        assert set(f_ic["endpoint_composition"].unique()) == {"IC50_only"}
        assert all("direction unverified" in lbl for lbl in f_ic["endpoint_label"].unique())

    def test_no_censored_values_as_exact_points(self):
        audit = json.loads((CANONICAL_DATA_DIR / "filter_audit.json").read_text(encoding="utf-8"))
        cens = pd.read_parquet(CANONICAL_DATA_DIR / "censored_records.parquet")
        assert audit["conservation_check"]["censored_raw"] == 40
        assert len(cens) > 0
        assert cens["p_value"].isna().all(), "Censored records must never carry exact point p_value"
        upper_c = cens[cens["censor_direction"] == "upper_bound_p_lt"]
        assert len(upper_c) == len(cens)
        assert upper_c["p_upper_bound"].notna().all()
        assert upper_c["p_lower_bound"].isna().all()
        assert (upper_c["standard_relation"].isin({">", ">="})).all()
        assert (upper_c["bound_interpretation"].str.startswith("p_value < ")).all()

    def test_assay_metadata_preserved_and_confidence_tiers_tagged(self):
        df = pd.read_parquet(CANONICAL_DATA_DIR / "canonical_endpoints.parquet")
        for col in ("assay_ids", "standard_relation", "confidence_statuses", "sources"):
            assert col in df.columns
            assert (df[col].str.len() > 0).all()
        assert set(df["standard_relation"].unique()) == {"="}
        assert (CANONICAL_DATA_DIR / "dedup_conflicts.parquet").is_file()

        summary = json.loads((CANONICAL_DATA_DIR / "endpoint_summary.json").read_text(encoding="utf-8"))
        assert summary["cells"]["functional_ic50"]["A3"]["confidence_tier"] == "low_confidence_unverified_offline"
        assert summary["cells"]["functional_ec50"]["A2B"]["confidence_tier"] == "low_confidence_unverified_offline"
        assert summary["cells"]["functional_ec50"]["A3"]["confidence_tier"] == "low_confidence_unverified_offline"

    def test_unique_entity_subtype_task_keys_and_conflict_rule(self):
        df = pd.read_parquet(CANONICAL_DATA_DIR / "canonical_endpoints.parquet")
        dup_count = int(df.duplicated(subset=["entity_id", "target_subtype", "endpoint_task"]).sum())
        assert dup_count == 0
        assert df["p_value"].notna().all()
        assert np.isfinite(df["p_value"]).all()
        assert ((df["p_value"] >= 3.0) & (df["p_value"] <= 12.5)).all()

        expected_disc = (df["n_assays"] >= 2) & (df["p_spread"] > CONFLICT_SPREAD_THRESHOLD)
        assert (df["is_discordant"] == expected_disc).all()
        # Discordant pairs must be retained & flagged, not silently dropped
        assert int(df["is_discordant"].sum()) > 0

    def test_stereochemistry_preserved_and_tautomers_collapsed(self):
        d_adn = standardize_structure("Nc1ncnc2c1ncn2[C@@H]1O[C@H](CO)[C@@H](O)[C@H]1O")
        l_adn = standardize_structure("Nc1ncnc2c1ncn2[C@H]1O[C@@H](CO)[C@H](O)[C@@H]1O")
        assert d_adn is not None and l_adn is not None
        assert d_adn["entity_id"] != l_adn["entity_id"], "Enantiomers must keep distinct entity_ids"
        assert d_adn["inchikey14"] == l_adn["inchikey14"], "Enantiomers share connectivity key"

        keto = standardize_structure("O=c1cccc[nH]1")
        enol = standardize_structure("Oc1ccccn1")
        assert keto is not None and enol is not None
        assert keto["entity_id"] == enol["entity_id"], "Tautomers must collapse to same entity_id"
        assert keto["inchikey14"] == enol["inchikey14"]
        assert keto["murcko_scaffold"] == enol["murcko_scaffold"]
