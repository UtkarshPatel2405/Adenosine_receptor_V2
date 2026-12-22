"""Multi-source bioactivity loader, canonical offline snapshot builder, and legacy standardizer."""
import argparse
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.chem_utils import canonicalize, standardize_structure
from src.config import (
    CANONICAL_DATA_DIR,
    CHEMBL_TARGETS,
    CONFLICT_SPREAD_THRESHOLD,
    ENDPOINT_TASK_LABELS,
    MIN_CELL_CALIB_N,
    MIN_CELL_TEST_N,
    MIN_CELL_TOTAL_N,
    OFFLINE_SNAPSHOT_MODE,
    P_VALUE_MAX,
    P_VALUE_MIN,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    REQUIRED_CONFIDENCE,
    SUBTYPES,
    TASK_APPARENT_BINDING_IC50,
    TASK_BINDING_KI_KD,
    TASK_FUNCTIONAL_EC50,
    TASK_FUNCTIONAL_IC50,
)

logger = logging.getLogger(__name__)

SUBTYPE_MAP = {
    "A1R": "A1",
    "A2AR": "A2A",
    "A2BR": "A2B",
    "A3R": "A3",
    "A1": "A1",
    "A2A": "A2A",
    "A2B": "A2B",
    "A3": "A3",
}

_CHEMBL_ID_TO_SUBTYPE = {v: k for k, v in CHEMBL_TARGETS.items()}
_GPCRDB_FILES = {st: f"GPCRdb_{st}.xlsx" for st in SUBTYPES}
_GPCRDB_VALID_TYPES = {"KI", "PKI", "KD", "PKD"}
_CHEMBL_VALID_TYPES = {"KI", "KD"}
_GPCRDB_FUNCTIONAL_TYPES = {"IC50", "PIC50", "EC50", "PEC50"}
_CHEMBL_FUNCTIONAL_TYPES = {"IC50", "EC50"}
_CONFLICT_SPREAD_THRESHOLD = 2.0
_canonicalize_smiles = canonicalize


def _normalize_binding_type(val: str) -> str:
    s = str(val).strip().upper()
    if s in {"KI", "PKI"}:
        return "KI"
    if s in {"KD", "PKD"}:
        return "KD"
    if s in {"IC50", "PIC50"}:
        return "IC50"
    if s in {"EC50", "PEC50"}:
        return "EC50"
    return s


def _load_gpcrdb_sources(raw_path: Path, valid_types: set[str] = _GPCRDB_VALID_TYPES) -> list[pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    for st, fname in _GPCRDB_FILES.items():
        fpath = raw_path / fname
        if not fpath.exists() or fpath.stat().st_size < 1000:
            continue
        df = pd.read_excel(fpath)
        species = df["Species"].astype(str).str.strip()
        relation = df["Activity Relation"].astype(str).str.strip()
        act_type = df["Activity Type"].astype(str).str.strip().str.upper()
        pval = pd.to_numeric(df["p-value (-log)"], errors="coerce")

        mask = (
            (species == "Human")
            & (relation == "=")
            & (act_type.isin(valid_types))
            & (pval.notna())
        )
        filtered = df.loc[mask].copy()
        if filtered.empty:
            continue

        out = pd.DataFrame(
            {
                "smiles": filtered["Smiles"].astype(str).values,
                "pchembl_value": pd.to_numeric(filtered["p-value (-log)"], errors="coerce").values,
                "target_subtype": st,
                "standard_type": [_normalize_binding_type(t) for t in filtered["Activity Type"].values],
                "standard_relation": "=",
                "source_db": "GPCRdb",
            }
        )
        logger.info("Loaded GPCRdb %s (%s): %d rows.", st, fname, len(out))
        frames.append(out)
    return frames


def _load_chembl_parents_source(raw_path: Path, valid_types: set[str] = _CHEMBL_VALID_TYPES) -> Optional[pd.DataFrame]:
    fpath = raw_path / "AR_all_unique_parents_with_smiles.csv"
    if not fpath.exists():
        return None
    df = pd.read_csv(fpath)

    relation = df["standard_relation"].astype(str).str.strip()
    std_type = df["standard_type"].astype(str).str.strip().str.upper()
    pval = pd.to_numeric(df["pchembl_value"], errors="coerce")

    mask = (
        (relation == "=")
        & (std_type.isin(valid_types))
        & (pval.notna())
    )
    if "confidence_score" in df.columns:
        conf = pd.to_numeric(df["confidence_score"], errors="coerce")
        mask = mask & (conf >= REQUIRED_CONFIDENCE)

    filtered = df.loc[mask].copy()
    if filtered.empty:
        return None

    if "target_subtype" in filtered.columns:
        subtypes = filtered["target_subtype"].astype(str).str.strip().map(SUBTYPE_MAP)
    elif "TAG" in filtered.columns:
        subtypes = filtered["TAG"].astype(str).str.strip().map(SUBTYPE_MAP)
    elif "target_chembl_id" in filtered.columns:
        subtypes = filtered["target_chembl_id"].astype(str).str.strip().map(_CHEMBL_ID_TO_SUBTYPE)
    else:
        raise ValueError("AR_all_unique_parents_with_smiles.csv missing subtype identifier column.")

    out = pd.DataFrame(
        {
            "smiles": filtered["smiles"].astype(str).values,
            "pchembl_value": pd.to_numeric(filtered["pchembl_value"], errors="coerce").values,
            "target_subtype": subtypes.values,
            "standard_type": filtered["standard_type"].astype(str).str.strip().str.upper().values,
            "standard_relation": "=",
            "source_db": "ChEMBL_Parents",
        }
    )
    logger.info("Loaded ChEMBL Parents (%s): %d rows.", fpath.name, len(out))
    return out


def _load_chembl_api_source(raw_path: Path, valid_types: set[str] = _CHEMBL_VALID_TYPES) -> Optional[pd.DataFrame]:
    fpath = raw_path / "chembl_human_ar_bioactivities.csv"
    if not fpath.exists():
        return None
    df = pd.read_csv(fpath)

    relation = df["standard_relation"].astype(str).str.strip()
    std_type = df["standard_type"].astype(str).str.strip().str.upper()
    pval = pd.to_numeric(df["pchembl_value"], errors="coerce")

    mask = (
        (relation == "=")
        & (std_type.isin(valid_types))
        & (pval.notna())
    )
    filtered = df.loc[mask].copy()
    if filtered.empty:
        return None

    if "target_subtype" in filtered.columns:
        subtypes = filtered["target_subtype"].astype(str).str.strip().map(SUBTYPE_MAP)
    elif "target_chembl_id" in filtered.columns:
        subtypes = filtered["target_chembl_id"].astype(str).str.strip().map(_CHEMBL_ID_TO_SUBTYPE)
    elif "TAG" in filtered.columns:
        subtypes = filtered["TAG"].astype(str).str.strip().map(SUBTYPE_MAP)
    else:
        raise ValueError("chembl_human_ar_bioactivities.csv missing subtype identifier column.")

    out = pd.DataFrame(
        {
            "smiles": filtered["smiles"].astype(str).values,
            "pchembl_value": pd.to_numeric(filtered["pchembl_value"], errors="coerce").values,
            "target_subtype": subtypes.values,
            "standard_type": filtered["standard_type"].astype(str).str.strip().str.upper().values,
            "standard_relation": "=",
            "source_db": "ChEMBL_API",
        }
    )
    logger.info("Loaded ChEMBL API (%s): %d equilibrium Ki/Kd rows.", fpath.name, len(out))
    return out


def load_all_raw_data(data_dir: str | Path, assay_mode: str = "binding") -> pd.DataFrame:
    """Load and merge all verified raw sources (GPCRdb, ChEMBL_Parents, ChEMBL_API) for binding or functional mode."""
    raw_path = Path(data_dir)
    frames: list[pd.DataFrame] = []
    is_func = str(assay_mode).lower().strip() == "functional"
    gpcrdb_types = _GPCRDB_FUNCTIONAL_TYPES if is_func else _GPCRDB_VALID_TYPES
    chembl_types = _CHEMBL_FUNCTIONAL_TYPES if is_func else _CHEMBL_VALID_TYPES

    frames.extend(_load_gpcrdb_sources(raw_path, valid_types=gpcrdb_types))

    parents_df = _load_chembl_parents_source(raw_path, valid_types=chembl_types)
    if parents_df is not None:
        frames.append(parents_df)

    api_df = _load_chembl_api_source(raw_path, valid_types=chembl_types)
    if api_df is not None:
        frames.append(api_df)

    if not frames:
        raise ValueError(f"No valid datasets found in {data_dir} for assay_mode={assay_mode}")

    merged = pd.concat(frames, ignore_index=True)
    logger.info("Merged %d raw rows across %d source tables (assay_mode=%s).", len(merged), len(frames), assay_mode)
    return merged


def _build_lookup(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    lookup: dict[str, dict[str, float]] = {}
    for smi, sub, val in zip(
        df["canonical_smiles"].values,
        df["target_subtype"].values,
        df["pchembl_value"].values,
    ):
        lookup.setdefault(smi, {})[sub] = float(val)
    return lookup


def load_and_clean(
    data_dir: str | Path = "data/raw",
    save_lookup_path: str | Path | None = None,
    mode: str = "precise",
    target_role: str = "all",
    target_endpoint: str = "all",
    include_decoys: bool = False,
    save_subtype_csvs: bool = False,
    subtype_csv_dir: str | Path | None = None,
    assay_mode: str = "binding",
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Load, filter (binding Ki/Kd or functional IC50/EC50), canonicalize, conflict-filter, and median-aggregate AR data."""
    if include_decoys:
        logger.warning("Synthetic decoys are disabled by scientific policy; ignoring include_decoys=True.")

    is_func = str(assay_mode).lower().strip() == "functional"
    valid_chembl_types = _CHEMBL_FUNCTIONAL_TYPES if is_func else _CHEMBL_VALID_TYPES

    logger.info(
        "Loading %s data from %s (mode=%s, role=%s, endpoint=%s)",
        "functional IC50/EC50" if is_func else "equilibrium Ki/Kd",
        data_dir,
        mode,
        target_role,
        target_endpoint,
    )

    df = load_all_raw_data(data_dir, assay_mode=assay_mode)
    raw_count = len(df)
    raw_sources_breakdown = {
        str(k): int(v) for k, v in df["source_db"].value_counts().items()
    }

    df["standard_type"] = df["standard_type"].astype(str).str.upper().str.strip()
    df["standard_relation"] = df["standard_relation"].astype(str).str.strip()
    df["pchembl_value"] = pd.to_numeric(df["pchembl_value"], errors="coerce")
    df["target_subtype"] = df["target_subtype"].astype(str).str.strip().map(SUBTYPE_MAP)

    mask = (
        (df["standard_relation"] == "=")
        & (df["standard_type"].isin(valid_chembl_types))
        & (df["target_subtype"].isin(SUBTYPES))
        & (df["pchembl_value"].notna())
        & (df["pchembl_value"] >= 3.0)
        & (df["pchembl_value"] <= 12.5)
    )
    df = df.loc[mask].copy()

    if target_endpoint != "all":
        ep = target_endpoint.upper().strip()
        if ep in valid_chembl_types:
            df = df[df["standard_type"] == ep].copy()

    unique_raw_smiles = df["smiles"].dropna().unique()
    canon_map = {s: canonicalize(s) for s in unique_raw_smiles}
    df["canonical_smiles"] = df["smiles"].map(canon_map)
    df = df[df["canonical_smiles"].notna()].copy()

    post_filter_count = len(df)
    logger.info(
        "Quality & canonicalization filters: %d merged rows -> %d valid canonical rows.",
        raw_count,
        post_filter_count,
    )

    primary_ep = "IC50" if is_func else "KI"
    secondary_ep = "EC50" if is_func else "KD"
    grouped = df.groupby(["canonical_smiles", "target_subtype"], sort=True)
    agg = grouped.agg(
        pKi_median=("pchembl_value", "median"),
        pKi_min=("pchembl_value", "min"),
        pKi_max=("pchembl_value", "max"),
        pKi_q25=("pchembl_value", lambda s: float(s.quantile(0.25))),
        pKi_q75=("pchembl_value", lambda s: float(s.quantile(0.75))),
        n_replicates=("pchembl_value", "size"),
        sources=("source_db", lambda s: ";".join(sorted(set(s.astype(str))))),
        standard_type=("standard_type", lambda s: primary_ep if primary_ep in set(s) else secondary_ep),
    ).reset_index()

    agg["spread"] = agg["pKi_max"] - agg["pKi_min"]
    agg["iqr"] = agg["pKi_q75"] - agg["pKi_q25"]
    conflict_mask = (
        ((agg["n_replicates"] == 2) & (agg["spread"] > _CONFLICT_SPREAD_THRESHOLD))
        | ((agg["n_replicates"] >= 3) & (agg["iqr"] > 1.5))
    )
    n_dropped_conflict = int(conflict_mask.sum())
    if n_dropped_conflict > 0:
        logger.info(
            "Dropped %d severely conflicting (molecule, subtype) groups with replicate spread > %.1f log units.",
            n_dropped_conflict,
            _CONFLICT_SPREAD_THRESHOLD,
        )

    df_deduped = agg.loc[~conflict_mask].copy().reset_index(drop=True)
    df_deduped["pKi"] = df_deduped["pKi_median"].astype(float)
    df_deduped["pchembl_value"] = df_deduped["pKi"]
    df_deduped["TAG"] = df_deduped["target_subtype"].astype(str) + "R"
    df_deduped["barcode"] = df_deduped["canonical_smiles"]

    logger.info(
        "Deduplication: %d rows -> %d unique (molecule, subtype) pairs across %d compounds (dropped %d conflicts).",
        post_filter_count,
        len(df_deduped),
        df_deduped["canonical_smiles"].nunique(),
        n_dropped_conflict,
    )

    if save_subtype_csvs or subtype_csv_dir is not None:
        out_dir = Path(subtype_csv_dir) if subtype_csv_dir is not None else PROCESSED_DATA_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        suffix = "functional" if is_func else "pki"
        csv_cols = ["canonical_smiles", "pKi", "target_subtype", "n_replicates", "sources"]
        for st in SUBTYPES:
            sub_df = df_deduped.loc[df_deduped["target_subtype"] == st, csv_cols].reset_index(drop=True)
            sub_path = out_dir / f"{st}_{suffix}.csv"
            sub_df.to_csv(sub_path, index=False)
            logger.info("Saved %s subtype dataset (%d rows) to %s", st, len(sub_df), sub_path)

    lookup = _build_lookup(df_deduped)

    if save_lookup_path is not None:
        out_path = Path(save_lookup_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(lookup, f, indent=2, sort_keys=True)
        logger.info("Saved DB lookup (%d molecules) to %s", len(lookup), out_path)

    keep_cols = [
        "TAG",
        "canonical_smiles",
        "pchembl_value",
        "pKi",
        "target_subtype",
        "standard_type",
        "n_replicates",
        "sources",
        "barcode",
    ]
    out_df = df_deduped[keep_cols].copy()
    out_df.attrs["assay_filter"] = (
        "Functional IC50 and EC50 only (pIC50/pEC50)"
        if is_func
        else "Equilibrium binding Ki and Kd only (pKi)"
    )
    out_df.attrs["n_raw_records"] = int(raw_count)
    out_df.attrs["n_replicates_dropped_conflict"] = n_dropped_conflict
    out_df.attrs["raw_sources_breakdown"] = raw_sources_breakdown
    return out_df, lookup


_UNIT_MULTIPLIERS_TO_MOLAR: dict[str, float] = {
    "M": 1.0,
    "MM": 1e-3,
    "UM": 1e-6,
    "NM": 1e-9,
    "PM": 1e-12,
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _map_assay_type(raw_val: Any) -> str:
    s = str(raw_val).strip().upper() if pd.notna(raw_val) else ""
    if s in {"B", "BINDING"}:
        return "B"
    if s in {"F", "FUNCTIONAL"}:
        return "F"
    return "UNKNOWN"


def _compute_validated_p_value(row_val: Any, row_unit: Any, row_p: Any) -> tuple[float, bool]:
    """Convert numeric concentration + unit to -log10(M) and cross-check against reported p-value."""
    raw_p = pd.to_numeric(row_p, errors="coerce")
    has_p = bool(pd.notna(raw_p) and np.isfinite(float(raw_p)))

    num_val = pd.to_numeric(row_val, errors="coerce")
    unit_key = str(row_unit).strip().upper() if pd.notna(row_unit) else ""
    mult = _UNIT_MULTIPLIERS_TO_MOLAR.get(unit_key)
    has_val = bool(pd.notna(num_val) and np.isfinite(float(num_val)) and float(num_val) > 0 and mult is not None)

    if has_val:
        p_from_val = float(-np.log10(float(num_val) * mult))
        if has_p:
            disc = abs(p_from_val - float(raw_p)) > 0.15
            return float(raw_p), bool(disc)
        return p_from_val, False
    if has_p:
        return float(raw_p), False
    return float("nan"), False


def _load_canonical_raw_table(raw_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load every single raw row from the 6 immutable snapshot files with full metadata and SHA-256 manifest."""
    expected_files = [
        ("ChEMBL_API", raw_path / "chembl_human_ar_bioactivities.csv"),
        ("ChEMBL_Parents", raw_path / "AR_all_unique_parents_with_smiles.csv"),
    ] + [("GPCRdb", raw_path / f"GPCRdb_{st}.xlsx") for st in SUBTYPES]

    manifest_files: dict[str, dict[str, Any]] = {}
    frames: list[pd.DataFrame] = []

    parents_assay_conf: dict[str, float] = {}
    parents_assay_org: dict[str, str] = {}
    parents_path = raw_path / "AR_all_unique_parents_with_smiles.csv"
    if parents_path.exists():
        p_meta = pd.read_csv(parents_path, usecols=lambda c: c in {"assay_chembl_id", "confidence_score", "assay_organism"})
        if "assay_chembl_id" in p_meta.columns:
            p_meta["assay_chembl_id"] = p_meta["assay_chembl_id"].astype(str).str.strip()
            if "confidence_score" in p_meta.columns:
                p_meta["confidence_score"] = pd.to_numeric(p_meta["confidence_score"], errors="coerce")
                conf_grp = p_meta.dropna(subset=["confidence_score"]).groupby("assay_chembl_id")["confidence_score"].min()
                parents_assay_conf = {str(k): float(v) for k, v in conf_grp.items()}
            if "assay_organism" in p_meta.columns:
                org_grp = p_meta.dropna(subset=["assay_organism"]).groupby("assay_chembl_id")["assay_organism"].first()
                parents_assay_org = {str(k): str(v).strip() for k, v in org_grp.items()}

    for source_db, fpath in expected_files:
        if not fpath.exists():
            raise FileNotFoundError(f"Required immutable raw snapshot file missing: {fpath}")
        raw_df = pd.read_excel(fpath) if fpath.suffix.lower() == ".xlsx" else pd.read_csv(fpath)
        manifest_files[fpath.name] = {
            "source_db": source_db,
            "path": str(fpath.as_posix()),
            "sha256": _sha256_file(fpath),
            "size_bytes": int(fpath.stat().st_size),
            "n_rows": int(len(raw_df)),
            "columns": [str(c) for c in raw_df.columns],
        }

        if source_db == "ChEMBL_API":
            aid = raw_df["assay_chembl_id"].astype(str).str.strip() if "assay_chembl_id" in raw_df.columns else pd.Series([""] * len(raw_df))
            conf = aid.map(parents_assay_conf) if parents_assay_conf else pd.Series([np.nan] * len(raw_df))
            a_org = aid.map(parents_assay_org) if parents_assay_org else pd.Series([""] * len(raw_df))
            out = pd.DataFrame({
                "source_db": "ChEMBL_API",
                "source_subdb": "ChEMBL",
                "target_subtype": raw_df["target_subtype"].astype(str).str.strip().map(SUBTYPE_MAP) if "target_subtype" in raw_df.columns else raw_df["target_chembl_id"].astype(str).str.strip().map(_CHEMBL_ID_TO_SUBTYPE),
                "target_chembl_id": raw_df["target_chembl_id"].astype(str).str.strip() if "target_chembl_id" in raw_df.columns else "",
                "species": "Homo sapiens",
                "assay_organism": a_org.fillna(""),
                "raw_smiles": raw_df["smiles"].where(raw_df["smiles"].notna(), None),
                "standard_type_raw": raw_df["standard_type"].astype(str).str.strip(),
                "standard_relation": raw_df["standard_relation"].astype(str).str.strip(),
                "assay_type": raw_df["assay_type"].map(_map_assay_type) if "assay_type" in raw_df.columns else "UNKNOWN",
                "assay_chembl_id": aid,
                "assay_description": "",
                "confidence_score": pd.to_numeric(conf, errors="coerce"),
                "standard_value": raw_df["standard_value"] if "standard_value" in raw_df.columns else np.nan,
                "standard_units": raw_df["standard_units"].astype(str).str.strip() if "standard_units" in raw_df.columns else "",
                "raw_p_value": pd.to_numeric(raw_df["pchembl_value"], errors="coerce"),
                "document_year": pd.to_numeric(raw_df["document_year"], errors="coerce") if "document_year" in raw_df.columns else np.nan,
                "doi": "",
            })
        elif source_db == "ChEMBL_Parents":
            if "TAG" in raw_df.columns:
                st_series = raw_df["TAG"].astype(str).str.strip().map(SUBTYPE_MAP)
            elif "target_subtype" in raw_df.columns:
                st_series = raw_df["target_subtype"].astype(str).str.strip().map(SUBTYPE_MAP)
            else:
                st_series = raw_df["target_chembl_id"].astype(str).str.strip().map(_CHEMBL_ID_TO_SUBTYPE)
            out = pd.DataFrame({
                "source_db": "ChEMBL_Parents",
                "source_subdb": "ChEMBL",
                "target_subtype": st_series,
                "target_chembl_id": raw_df["target_chembl_id"].astype(str).str.strip() if "target_chembl_id" in raw_df.columns else "",
                "species": "Homo sapiens",
                "assay_organism": raw_df["assay_organism"].fillna("").astype(str).str.strip() if "assay_organism" in raw_df.columns else "",
                "raw_smiles": raw_df["smiles"].where(raw_df["smiles"].notna(), None),
                "standard_type_raw": raw_df["standard_type"].astype(str).str.strip(),
                "standard_relation": raw_df["standard_relation"].astype(str).str.strip(),
                "assay_type": raw_df["assay_type"].map(_map_assay_type) if "assay_type" in raw_df.columns else "UNKNOWN",
                "assay_chembl_id": raw_df["assay_chembl_id"].astype(str).str.strip() if "assay_chembl_id" in raw_df.columns else "",
                "assay_description": "",
                "confidence_score": pd.to_numeric(raw_df["confidence_score"], errors="coerce") if "confidence_score" in raw_df.columns else np.nan,
                "standard_value": raw_df["standard_value"] if "standard_value" in raw_df.columns else np.nan,
                "standard_units": raw_df["standard_units"].astype(str).str.strip() if "standard_units" in raw_df.columns else "",
                "raw_p_value": pd.to_numeric(raw_df["pchembl_value"], errors="coerce"),
                "document_year": np.nan,
                "doi": "",
            })
        else:
            st_code = fpath.stem.replace("GPCRdb_", "")
            rel_series = raw_df["Activity Relation"].where(raw_df["Activity Relation"].notna(), "").astype(str).str.strip()
            out = pd.DataFrame({
                "source_db": "GPCRdb",
                "source_subdb": raw_df["Source"].fillna("Unknown").astype(str).str.strip() if "Source" in raw_df.columns else "Unknown",
                "target_subtype": st_code,
                "target_chembl_id": CHEMBL_TARGETS.get(st_code, ""),
                "species": raw_df["Species"].fillna("").astype(str).str.strip() if "Species" in raw_df.columns else "",
                "assay_organism": "",
                "raw_smiles": raw_df["Smiles"].where(raw_df["Smiles"].notna(), None),
                "standard_type_raw": raw_df["Activity Type"].fillna("").astype(str).str.strip(),
                "standard_relation": rel_series,
                "assay_type": raw_df["Assay Type"].map(_map_assay_type) if "Assay Type" in raw_df.columns else "UNKNOWN",
                "assay_chembl_id": "",
                "assay_description": raw_df["Assay Description"].fillna("").astype(str).str.strip() if "Assay Description" in raw_df.columns else "",
                "confidence_score": np.nan,
                "standard_value": raw_df["Activity Value"] if "Activity Value" in raw_df.columns else np.nan,
                "standard_units": "nM",
                "raw_p_value": pd.to_numeric(raw_df["p-value (-log)"], errors="coerce"),
                "document_year": np.nan,
                "doi": raw_df["DOI"].fillna("").astype(str).str.strip() if "DOI" in raw_df.columns else "",
            })
        frames.append(out)

    full_df = pd.concat(frames, ignore_index=True)
    full_df.insert(0, "raw_row_id", np.arange(len(full_df), dtype=int))
    full_df["standard_type_norm"] = full_df["standard_type_raw"].map(_normalize_binding_type)

    conf_num = pd.to_numeric(full_df["confidence_score"], errors="coerce")
    full_df["confidence_status"] = np.where(
        conf_num.isna(),
        "unverified_offline",
        np.where(conf_num >= REQUIRED_CONFIDENCE, "verified_ge_6", "failed_lt_6"),
    )

    manifest = {
        "schema": "adeno-raw-snapshot-manifest/v1",
        "snapshot_mode": OFFLINE_SNAPSHOT_MODE,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "raw_dir": str(raw_path.as_posix()),
        "total_raw_rows": int(len(full_df)),
        "files": manifest_files,
        "offline_limitations": [
            "Missing assay_description and BAO pathway annotations in ChEMBL CSVs; functional EC50 and IC50 direction cannot be verified offline and signaling pathways are unstratified.",
            "Missing confidence_score on GPCRdb exports and unmatched ChEMBL_API rows; confidence_score is joined by assay_chembl_id from ChEMBL_Parents where available and remaining rows are flagged unverified_offline.",
            "Raw ChEMBL CSVs contain 100% standard_relation='=' (pre-filtered before snapshot); only 40 GPCRdb '>' censored rows exist offline and are preserved in censored_records.parquet rather than imputed as exact points.",
            "Zero rows contain both radioligand concentration [L] and Kd_ligand, so Cheng-Prusoff conversion of apparent binding-displacement IC50 to Ki is unavailable offline; apparent_binding_ic50 is quarantined from binding_ki_kd and functional tasks.",
            "Pre-existing holdout split has been inspected during earlier development iterations and must be reported as a development benchmark rather than an untouched external validation set.",
        ],
    }
    return full_df, manifest


def build_canonical_dataset(
    raw_dir: str | Path = RAW_DATA_DIR,
    out_dir: str | Path = CANONICAL_DATA_DIR,
) -> dict[str, Any]:
    """Build the immutable offline snapshot manifest, endpoint-pure canonical tables, and full filtering audit."""
    raw_path = Path(raw_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    full_df, snapshot_manifest = _load_canonical_raw_table(raw_path)
    total_raw = int(len(full_df))
    logger.info("Loaded %d raw rows across %d immutable files.", total_raw, len(snapshot_manifest["files"]))

    # Explicit unit conversion and range cross-check
    p_vals: list[float] = []
    disc_flags: list[bool] = []
    for val, unit, rp in zip(
        full_df["standard_value"].tolist(),
        full_df["standard_units"].tolist(),
        full_df["raw_p_value"].tolist(),
    ):
        pv, disc = _compute_validated_p_value(val, unit, rp)
        p_vals.append(pv)
        disc_flags.append(disc)
    full_df["p_value_validated"] = np.array(p_vals, dtype=float)
    full_df["unit_check_discrepancy"] = np.array(disc_flags, dtype=bool)

    # Deterministic chemical standardization with persistent disk cache
    unique_raw_smiles = [
        s for s in pd.unique(full_df["raw_smiles"].dropna()) if isinstance(s, str) and s.strip()
    ]
    cache_path = out_path / "smiles_standardization_cache.json"
    std_cache: dict[str, Any] = {}
    if cache_path.exists():
        try:
            with open(cache_path, "r", encoding="utf-8") as cf:
                std_cache = json.load(cf)
        except Exception as exc:
            logger.warning("Failed reading standardization cache %s: %s", cache_path, exc)
            std_cache = {}
    missing_smiles = [s for s in unique_raw_smiles if s not in std_cache]
    if missing_smiles:
        logger.info("Standardizing %d uncached raw SMILES (%d cached)...", len(missing_smiles), len(unique_raw_smiles) - len(missing_smiles))
        t0 = time.time()
        for s in missing_smiles:
            std_cache[s] = standardize_structure(s)
        logger.info("Chemical standardization completed in %.1fs.", time.time() - t0)
        with open(cache_path, "w", encoding="utf-8") as cf:
            json.dump(std_cache, cf, sort_keys=True)
    else:
        logger.info("Loaded all %d unique raw SMILES from cache %s.", len(unique_raw_smiles), cache_path)
    std_map = {s: std_cache.get(s) for s in unique_raw_smiles}

    n_taut_fallback = sum(1 for v in std_map.values() if v is not None and v.get("tautomer_fallback"))
    for field in (
        "entity_id",
        "canonical_smiles",
        "canonical_tautomer_smiles",
        "inchikey",
        "inchikey14",
        "murcko_scaffold",
        "has_stereocenters",
        "has_unassigned_stereocenters",
    ):
        full_df[field] = full_df["raw_smiles"].map(
            lambda s, f=field: std_map.get(s, {}).get(f) if isinstance(s, str) and std_map.get(s) is not None else None
        )

    # Exclusive disposition & endpoint classification for every single raw row
    dispositions: list[str] = []
    endpoint_tasks: list[str] = []
    quarantine_reasons: list[str] = []
    censor_dirs: list[str] = []
    bound_interps: list[str] = []
    p_exact_col: list[float] = []
    p_lower_col: list[float] = []
    p_upper_col: list[float] = []

    censored_rels = {">", "<", ">=", "<="}
    for row in full_df.itertuples(index=False):
        eid = row.entity_id
        sp = str(row.species).strip()
        st = row.target_subtype
        cstatus = row.confidence_status
        pv = row.p_value_validated
        disc = bool(row.unit_check_discrepancy)
        rel = str(row.standard_relation).strip()
        stype = str(row.standard_type_norm).strip().upper()
        atype = str(row.assay_type).strip().upper()

        if eid is None or (isinstance(eid, float) and np.isnan(eid)):
            dispositions.append("quarantined")
            endpoint_tasks.append("")
            quarantine_reasons.append("invalid_smiles")
            censor_dirs.append("")
            bound_interps.append("")
            p_exact_col.append(np.nan)
            p_lower_col.append(np.nan)
            p_upper_col.append(np.nan)
            continue
        if sp not in {"Human", "Homo sapiens"}:
            dispositions.append("quarantined")
            endpoint_tasks.append("")
            quarantine_reasons.append("non_human_species")
            censor_dirs.append("")
            bound_interps.append("")
            p_exact_col.append(np.nan)
            p_lower_col.append(np.nan)
            p_upper_col.append(np.nan)
            continue
        if st not in SUBTYPES:
            dispositions.append("quarantined")
            endpoint_tasks.append("")
            quarantine_reasons.append("invalid_subtype")
            censor_dirs.append("")
            bound_interps.append("")
            p_exact_col.append(np.nan)
            p_lower_col.append(np.nan)
            p_upper_col.append(np.nan)
            continue
        if cstatus == "failed_lt_6":
            dispositions.append("quarantined")
            endpoint_tasks.append("")
            quarantine_reasons.append("low_confidence_lt_6")
            censor_dirs.append("")
            bound_interps.append("")
            p_exact_col.append(np.nan)
            p_lower_col.append(np.nan)
            p_upper_col.append(np.nan)
            continue
        if not np.isfinite(pv) or pv < P_VALUE_MIN or pv > P_VALUE_MAX:
            dispositions.append("quarantined")
            endpoint_tasks.append("")
            quarantine_reasons.append("missing_or_out_of_range_p_value")
            censor_dirs.append("")
            bound_interps.append("")
            p_exact_col.append(np.nan)
            p_lower_col.append(np.nan)
            p_upper_col.append(np.nan)
            continue
        if disc:
            dispositions.append("quarantined")
            endpoint_tasks.append("")
            quarantine_reasons.append("unit_conversion_discrepancy")
            censor_dirs.append("")
            bound_interps.append("")
            p_exact_col.append(np.nan)
            p_lower_col.append(np.nan)
            p_upper_col.append(np.nan)
            continue
        if rel not in ({"="} | censored_rels):
            dispositions.append("quarantined")
            endpoint_tasks.append("")
            quarantine_reasons.append("ambiguous_relation")
            censor_dirs.append("")
            bound_interps.append("")
            p_exact_col.append(np.nan)
            p_lower_col.append(np.nan)
            p_upper_col.append(np.nan)
            continue
        if stype == "AC50":
            dispositions.append("quarantined")
            endpoint_tasks.append("")
            quarantine_reasons.append("ac50_quarantined")
            censor_dirs.append("")
            bound_interps.append("")
            p_exact_col.append(np.nan)
            p_lower_col.append(np.nan)
            p_upper_col.append(np.nan)
            continue
        if atype == "F" and stype in {"KI", "KD"}:
            dispositions.append("quarantined")
            endpoint_tasks.append("")
            quarantine_reasons.append("functional_ki_kd_modality_mismatch")
            censor_dirs.append("")
            bound_interps.append("")
            p_exact_col.append(np.nan)
            p_lower_col.append(np.nan)
            p_upper_col.append(np.nan)
            continue
        if atype == "B" and stype == "EC50":
            dispositions.append("quarantined")
            endpoint_tasks.append("")
            quarantine_reasons.append("binding_ec50_modality_mismatch")
            censor_dirs.append("")
            bound_interps.append("")
            p_exact_col.append(np.nan)
            p_lower_col.append(np.nan)
            p_upper_col.append(np.nan)
            continue
        if atype not in {"B", "F"}:
            dispositions.append("quarantined")
            endpoint_tasks.append("")
            quarantine_reasons.append("unknown_assay_type")
            censor_dirs.append("")
            bound_interps.append("")
            p_exact_col.append(np.nan)
            p_lower_col.append(np.nan)
            p_upper_col.append(np.nan)
            continue

        if atype == "B" and stype in {"KI", "KD"}:
            task = TASK_BINDING_KI_KD
        elif atype == "B" and stype == "IC50":
            task = TASK_APPARENT_BINDING_IC50
        elif atype == "F" and stype == "EC50":
            task = TASK_FUNCTIONAL_EC50
        elif atype == "F" and stype == "IC50":
            task = TASK_FUNCTIONAL_IC50
        else:
            dispositions.append("quarantined")
            endpoint_tasks.append("")
            quarantine_reasons.append("unsupported_endpoint_type")
            censor_dirs.append("")
            bound_interps.append("")
            p_exact_col.append(np.nan)
            p_lower_col.append(np.nan)
            p_upper_col.append(np.nan)
            continue

        if rel in censored_rels:
            dispositions.append("censored")
            endpoint_tasks.append(task)
            quarantine_reasons.append("")
            molar_um = (10.0 ** (-float(pv))) * 1e6
            if rel in {">", ">="}:
                # Molar concentration > threshold => p-value = -log10(M) < p_bound (upper-bounded p-value)
                censor_dirs.append("upper_bound_p_lt")
                bound_interps.append(f"p_value < {float(pv):.2f} (molar > {molar_um:.3g} uM)")
                p_exact_col.append(np.nan)
                p_lower_col.append(np.nan)
                p_upper_col.append(float(pv))
            else:
                censor_dirs.append("lower_bound_p_gt")
                bound_interps.append(f"p_value > {float(pv):.2f} (molar < {molar_um:.3g} uM)")
                p_exact_col.append(np.nan)
                p_lower_col.append(float(pv))
                p_upper_col.append(np.nan)
        else:
            dispositions.append("exact_eligible")
            endpoint_tasks.append(task)
            quarantine_reasons.append("")
            censor_dirs.append("")
            bound_interps.append("")
            p_exact_col.append(float(pv))
            p_lower_col.append(np.nan)
            p_upper_col.append(np.nan)

    full_df["disposition"] = dispositions
    full_df["endpoint_task"] = endpoint_tasks
    full_df["quarantine_reason"] = quarantine_reasons
    full_df["censor_direction"] = censor_dirs
    full_df["bound_interpretation"] = bound_interps
    full_df["p_value"] = p_exact_col
    full_df["p_lower_bound"] = p_lower_col
    full_df["p_upper_bound"] = p_upper_col

    exact_raw_df = full_df[full_df["disposition"] == "exact_eligible"].copy()
    censored_raw_df = full_df[full_df["disposition"] == "censored"].copy()
    quarantined_df = full_df[full_df["disposition"] == "quarantined"].copy()

    assert len(exact_raw_df) + len(censored_raw_df) + len(quarantined_df) == total_raw, (
        "Row conservation violated during disposition assignment!"
    )

    # Build deterministic assay_key and rounded p_value for provenance-first deduplication
    def _make_assay_key(df_in: pd.DataFrame) -> pd.Series:
        aid = df_in["assay_chembl_id"].fillna("").astype(str).str.strip()
        subdb = df_in["source_subdb"].fillna("").astype(str).str.strip()
        doi = df_in["doi"].fillna("").astype(str).str.strip()
        desc = df_in["assay_description"].fillna("").astype(str).str.strip().str.slice(0, 60)
        fallback = subdb + "|" + np.where(doi != "", doi, desc)
        return np.where(aid != "", aid, fallback)

    exact_raw_df["assay_key"] = _make_assay_key(exact_raw_df)
    exact_raw_df["p_round2"] = exact_raw_df["p_value"].round(2)

    # Step 6a: Drop ChEMBL_Parents duplicates already present in ChEMBL_API (and log same-assay value conflicts)
    api_rows = exact_raw_df[exact_raw_df["source_db"] == "ChEMBL_API"]
    api_keys_assay = set(
        zip(
            api_rows["entity_id"],
            api_rows["target_subtype"],
            api_rows["endpoint_task"],
            api_rows["assay_chembl_id"],
            api_rows["p_round2"],
        )
    )
    api_assay_vals = (
        api_rows.groupby(["entity_id", "target_subtype", "endpoint_task", "assay_chembl_id"])["p_value"]
        .agg(list)
        .to_dict()
    )
    parents_rows = exact_raw_df[exact_raw_df["source_db"] == "ChEMBL_Parents"]
    p_dup_mask = []
    cross_db_conflicts: list[dict[str, Any]] = []
    for row in parents_rows.itertuples(index=False):
        k_exact = (row.entity_id, row.target_subtype, row.endpoint_task, row.assay_chembl_id, row.p_round2)
        if k_exact in api_keys_assay:
            p_dup_mask.append(True)
            continue
        p_dup_mask.append(False)
        k_assay = (row.entity_id, row.target_subtype, row.endpoint_task, row.assay_chembl_id)
        if k_assay in api_assay_vals:
            api_vs = api_assay_vals[k_assay]
            min_diff = min(abs(float(row.p_value) - float(av)) for av in api_vs)
            if min_diff > 0.05:
                cross_db_conflicts.append({
                    "entity_id": row.entity_id,
                    "target_subtype": row.target_subtype,
                    "endpoint_task": row.endpoint_task,
                    "assay_chembl_id": row.assay_chembl_id,
                    "parents_p_value": round(float(row.p_value), 4),
                    "api_p_values": json.dumps([round(float(av), 4) for av in api_vs]),
                    "min_abs_diff": round(float(min_diff), 4),
                    "resolution": "both_retained_for_hierarchical_aggregation",
                })
    n_dedup_parents = int(sum(p_dup_mask))
    parents_kept = parents_rows.loc[[not m for m in p_dup_mask]].copy()
    dedup_conflicts_df = pd.DataFrame(
        cross_db_conflicts,
        columns=[
            "entity_id", "target_subtype", "endpoint_task", "assay_chembl_id",
            "parents_p_value", "api_p_values", "min_abs_diff", "resolution",
        ],
    )

    # Step 6b: Drop GPCRdb ChEMBL re-exports already present in ChEMBL_API or ChEMBL_Parents
    chembl_union = pd.concat([api_rows, parents_kept], ignore_index=True)
    chembl_keys_val = set(
        zip(
            chembl_union["entity_id"],
            chembl_union["target_subtype"],
            chembl_union["endpoint_task"],
            chembl_union["p_round2"],
        )
    )
    gpcrdb_rows = exact_raw_df[exact_raw_df["source_db"] == "GPCRdb"]
    g_dup_mask = [
        (sub == "ChEMBL") and ((e, s, t, pr) in chembl_keys_val)
        for sub, e, s, t, pr in zip(
            gpcrdb_rows["source_subdb"],
            gpcrdb_rows["entity_id"],
            gpcrdb_rows["target_subtype"],
            gpcrdb_rows["endpoint_task"],
            gpcrdb_rows["p_round2"],
        )
    ]
    n_dedup_gpcrdb_reexport = int(sum(g_dup_mask))
    gpcrdb_kept = gpcrdb_rows.loc[[not m for m in g_dup_mask]].copy()

    dedup_stage1 = pd.concat([api_rows, parents_kept, gpcrdb_kept], ignore_index=True)
    # Assign deterministic priority so best provenance survives intra-source dedup
    prio = np.where(
        dedup_stage1["source_db"] == "ChEMBL_API",
        1,
        np.where(
            dedup_stage1["source_db"] == "ChEMBL_Parents",
            2,
            np.where(dedup_stage1["source_subdb"] != "ChEMBL", 3, 4),
        ),
    )
    dedup_stage1["source_priority"] = prio
    dedup_stage1 = dedup_stage1.sort_values(
        ["source_priority", "raw_row_id"], kind="mergesort"
    ).reset_index(drop=True)

    # Step 6c: Drop exact intra-source duplicates on (source_db, entity_id, subtype, task, assay_key, p_round2)
    before_intra = len(dedup_stage1)
    dedup_df = dedup_stage1.drop_duplicates(
        subset=["source_db", "entity_id", "target_subtype", "endpoint_task", "assay_key", "p_round2"],
        keep="first",
    ).reset_index(drop=True)
    n_dedup_intra = int(before_intra - len(dedup_df))

    # Deduplicate censored records cleanly (never imputed as exact point values)
    censored_raw_df["bound_key"] = np.where(
        censored_raw_df["censor_direction"] == "upper_bound_p_lt",
        censored_raw_df["p_upper_bound"],
        censored_raw_df["p_lower_bound"],
    ).round(2)
    censored_dedup = (
        censored_raw_df.sort_values("raw_row_id")
        .drop_duplicates(
            subset=["entity_id", "target_subtype", "endpoint_task", "censor_direction", "bound_key"],
            keep="first",
        )
        .drop(columns=["bound_key"])
        .reset_index(drop=True)
    )

    # Stage 1 Hierarchical Aggregation: intra-assay median
    def _compose_endpoint(vals: pd.Series) -> str:
        s = set(vals.astype(str).str.upper())
        if s == {"KI"}:
            return "KI_only"
        if s == {"KD"}:
            return "KD_only"
        if s == {"KI", "KD"}:
            return "KI_and_KD"
        if s == {"EC50"}:
            return "EC50_only"
        if s == {"IC50"}:
            return "IC50_only"
        return "+".join(sorted(s))

    dedup_df["src_tag"] = dedup_df["source_db"].astype(str) + ":" + dedup_df["source_subdb"].astype(str)
    assay_agg = (
        dedup_df.groupby(["entity_id", "target_subtype", "endpoint_task", "assay_key"], sort=True)
        .agg(
            assay_p_median=("p_value", "median"),
            n_in_assay=("p_value", "size"),
            assay_type=("assay_type", lambda s: ";".join(sorted(set(s.astype(str))))),
            assay_endpoints=("standard_type_norm", lambda s: ";".join(sorted(set(s.astype(str))))),
            assay_sources=("src_tag", lambda s: ";".join(sorted(set(s.astype(str))))),
            assay_relations=("standard_relation", lambda s: ";".join(sorted(set(s.astype(str))))),
            conf_statuses=("confidence_status", lambda s: ";".join(sorted(set(s.astype(str))))),
            conf_verified_any=("confidence_status", lambda s: bool((s == "verified_ge_6").any())),
            conf_verified_all=("confidence_status", lambda s: bool((s == "verified_ge_6").all())),
            min_doc_year=("document_year", "min"),
            canonical_smiles=("canonical_smiles", "first"),
            canonical_tautomer_smiles=("canonical_tautomer_smiles", "first"),
            inchikey=("inchikey", "first"),
            inchikey14=("inchikey14", "first"),
            murcko_scaffold=("murcko_scaffold", "first"),
            has_stereocenters=("has_stereocenters", "first"),
            has_unassigned_stereocenters=("has_unassigned_stereocenters", "first"),
        )
        .reset_index()
    )

    # Stage 2 Hierarchical Aggregation: inter-assay summary (non-destructive conflict flag)
    def _join_unique_semi(s: pd.Series) -> str:
        toks: set[str] = set()
        for item in s.astype(str):
            for part in item.split(";"):
                if part:
                    toks.add(part)
        return ";".join(sorted(toks))

    canonical_df = (
        assay_agg.groupby(["entity_id", "target_subtype", "endpoint_task"], sort=True)
        .agg(
            p_value=("assay_p_median", "median"),
            p_mean=("assay_p_median", "mean"),
            p_min=("assay_p_median", "min"),
            p_max=("assay_p_median", "max"),
            p_sd=("assay_p_median", lambda s: float(s.std(ddof=1)) if len(s) >= 2 else 0.0),
            p_q25=("assay_p_median", lambda s: float(s.quantile(0.25))),
            p_q75=("assay_p_median", lambda s: float(s.quantile(0.75))),
            n_assays=("assay_p_median", "size"),
            n_dedup_rows=("n_in_assay", "sum"),
            assay_type=("assay_type", _join_unique_semi),
            raw_endpoints=("assay_endpoints", _join_unique_semi),
            sources=("assay_sources", _join_unique_semi),
            assay_ids=("assay_key", _join_unique_semi),
            standard_relation=("assay_relations", _join_unique_semi),
            confidence_statuses=("conf_statuses", _join_unique_semi),
            confidence_verified_any=("conf_verified_any", "any"),
            confidence_verified_all=("conf_verified_all", "all"),
            min_document_year=("min_doc_year", "min"),
            canonical_smiles=("canonical_smiles", "first"),
            canonical_tautomer_smiles=("canonical_tautomer_smiles", "first"),
            inchikey=("inchikey", "first"),
            inchikey14=("inchikey14", "first"),
            murcko_scaffold=("murcko_scaffold", "first"),
            has_stereocenters=("has_stereocenters", "first"),
            has_unassigned_stereocenters=("has_unassigned_stereocenters", "first"),
        )
        .reset_index()
    )
    canonical_df["p_iqr"] = (canonical_df["p_q75"] - canonical_df["p_q25"]).astype(float)
    canonical_df["p_spread"] = (canonical_df["p_max"] - canonical_df["p_min"]).astype(float)
    canonical_df["is_discordant"] = (canonical_df["n_assays"] >= 2) & (canonical_df["p_spread"] > CONFLICT_SPREAD_THRESHOLD)
    canonical_df["endpoint_composition"] = canonical_df["raw_endpoints"].map(
        lambda x: _compose_endpoint(pd.Series(str(x).split(";")))
    )
    canonical_df["endpoint_label"] = canonical_df["endpoint_task"].map(ENDPOINT_TASK_LABELS)
    canonical_df["pathway_status"] = np.where(
        canonical_df["assay_type"] == "F",
        "unverified_unstratified_offline",
        "not_applicable_binding",
    )
    canonical_df = canonical_df.drop(columns=["p_q25", "p_q75", "raw_endpoints"])

    # Cast parquet-friendly string columns cleanly (no FutureWarning downcasting)
    for df_out in (canonical_df, censored_dedup, quarantined_df, dedup_conflicts_df):
        for col in df_out.select_dtypes(include=["object"]).columns:
            df_out[col] = df_out[col].where(df_out[col].notna(), "").astype(str)

    # Save tables
    canonical_df.to_parquet(out_path / "canonical_endpoints.parquet", index=False)
    censored_dedup.to_parquet(out_path / "censored_records.parquet", index=False)
    quarantined_df.to_parquet(out_path / "quarantined_records.parquet", index=False)
    dedup_conflicts_df.to_parquet(out_path / "dedup_conflicts.parquet", index=False)

    # Save raw snapshot manifest
    with open(out_path / "raw_snapshot_manifest.json", "w", encoding="utf-8") as f:
        json.dump(snapshot_manifest, f, indent=2)

    # Save filter audit (JSON + CSV)
    quarantine_breakdown = {
        str(k): int(v) for k, v in quarantined_df["quarantine_reason"].value_counts().sort_index().items()
    }
    censored_breakdown = {
        f"{t}:{d}": int(c)
        for (t, d), c in censored_raw_df.groupby(["endpoint_task", "censor_direction"]).size().sort_index().items()
    }
    exact_raw_breakdown = {
        str(k): int(v) for k, v in exact_raw_df["endpoint_task"].value_counts().sort_index().items()
    }
    filter_rows = [
        {"stage": "raw_total", "bucket": "all_raw_rows", "n_rows": total_raw},
        {"stage": "disposition", "bucket": "exact_eligible_raw", "n_rows": int(len(exact_raw_df))},
        {"stage": "disposition", "bucket": "censored_raw", "n_rows": int(len(censored_raw_df))},
        {"stage": "disposition", "bucket": "quarantined_raw", "n_rows": int(len(quarantined_df))},
        {"stage": "deduplication", "bucket": "dedup_chembl_parents_in_api", "n_rows": n_dedup_parents},
        {"stage": "deduplication", "bucket": "dedup_gpcrdb_chembl_reexport", "n_rows": n_dedup_gpcrdb_reexport},
        {"stage": "deduplication", "bucket": "dedup_exact_intra_source", "n_rows": n_dedup_intra},
        {"stage": "deduplication", "bucket": "exact_after_dedup", "n_rows": int(len(dedup_df))},
        {"stage": "aggregation", "bucket": "assay_level_rows", "n_rows": int(len(assay_agg))},
        {"stage": "aggregation", "bucket": "canonical_entity_subtype_task_rows", "n_rows": int(len(canonical_df))},
        {"stage": "aggregation", "bucket": "discordant_flagged_spread_gt_2", "n_rows": int(canonical_df["is_discordant"].sum())},
        {"stage": "censored_dedup", "bucket": "censored_unique_records", "n_rows": int(len(censored_dedup))},
    ]
    for k, v in quarantine_breakdown.items():
        filter_rows.append({"stage": "quarantine_reason", "bucket": k, "n_rows": v})
    for k, v in exact_raw_breakdown.items():
        filter_rows.append({"stage": "exact_raw_by_task", "bucket": k, "n_rows": v})
    pd.DataFrame(filter_rows).to_csv(out_path / "filter_audit.csv", index=False)

    filter_audit = {
        "schema": "adeno-filter-audit/v1",
        "snapshot_mode": OFFLINE_SNAPSHOT_MODE,
        "total_raw_rows": total_raw,
        "conservation_check": {
            "exact_eligible_raw": int(len(exact_raw_df)),
            "censored_raw": int(len(censored_raw_df)),
            "quarantined_raw": int(len(quarantined_df)),
            "sum": int(len(exact_raw_df) + len(censored_raw_df) + len(quarantined_df)),
            "exact_match": bool(len(exact_raw_df) + len(censored_raw_df) + len(quarantined_df) == total_raw),
        },
        "tautomer_standardization": {
            "unique_raw_smiles": int(len(unique_raw_smiles)),
            "tautomer_fallback_count": int(n_taut_fallback),
        },
        "quarantine_breakdown": quarantine_breakdown,
        "censored_raw_breakdown": censored_breakdown,
        "censored_unique_count": int(len(censored_dedup)),
        "exact_raw_by_task": exact_raw_breakdown,
        "deduplication": {
            "exact_eligible_raw": int(len(exact_raw_df)),
            "dedup_chembl_parents_in_api": n_dedup_parents,
            "dedup_gpcrdb_chembl_reexport": n_dedup_gpcrdb_reexport,
            "dedup_exact_intra_source": n_dedup_intra,
            "cross_db_same_assay_conflicts": int(len(dedup_conflicts_df)),
            "exact_after_dedup": int(len(dedup_df)),
        },
        "aggregation": {
            "assay_level_rows": int(len(assay_agg)),
            "canonical_entity_subtype_task_rows": int(len(canonical_df)),
            "discordant_flagged_spread_gt_2": int(canonical_df["is_discordant"].sum()),
        },
    }
    with open(out_path / "filter_audit.json", "w", encoding="utf-8") as f:
        json.dump(filter_audit, f, indent=2)

    # Endpoint x Subtype Summary with modeling eligibility flags
    cells: dict[str, dict[str, Any]] = {}
    for task in [TASK_BINDING_KI_KD, TASK_FUNCTIONAL_EC50, TASK_FUNCTIONAL_IC50, TASK_APPARENT_BINDING_IC50]:
        cells[task] = {}
        for st in SUBTYPES:
            sub = canonical_df[(canonical_df["endpoint_task"] == task) & (canonical_df["target_subtype"] == st)]
            n_ent = int(len(sub))
            est_tr = int(round(0.64 * n_ent))
            est_cal = int(round(0.16 * n_ent))
            est_te = n_ent - est_tr - est_cal
            if task == TASK_APPARENT_BINDING_IC50:
                elig = "quarantined_endpoint_not_modeled"
            elif n_ent >= MIN_CELL_TOTAL_N and est_cal >= MIN_CELL_CALIB_N and est_te >= MIN_CELL_TEST_N:
                elig = "eligible"
            else:
                elig = "underpowered_abstain_candidate"
            pct_conf = round(float(100.0 * sub["confidence_verified_all"].mean()), 2) if n_ent > 0 else 0.0
            if pct_conf >= 70.0:
                conf_tier = "high_ge_70pct"
            elif pct_conf >= 50.0:
                conf_tier = "moderate_50_to_70pct"
            else:
                conf_tier = "low_confidence_unverified_offline"
            p_arr = sub["p_value"].to_numpy(dtype=float) if n_ent > 0 else np.array([], dtype=float)
            cells[task][st] = {
                "label": ENDPOINT_TASK_LABELS[task],
                "n_entities": n_ent,
                "n_scaffolds": int(sub["murcko_scaffold"].nunique()) if n_ent > 0 else 0,
                "n_inchikey14": int(sub["inchikey14"].nunique()) if n_ent > 0 else 0,
                "n_discordant": int(sub["is_discordant"].sum()) if n_ent > 0 else 0,
                "n_weak_lt6": int(np.sum(p_arr < 6.0)) if n_ent > 0 else 0,
                "pct_weak_lt6": round(float(100.0 * np.mean(p_arr < 6.0)), 2) if n_ent > 0 else 0.0,
                "p_min": round(float(np.min(p_arr)), 3) if n_ent > 0 else None,
                "p_median": round(float(np.median(p_arr)), 3) if n_ent > 0 else None,
                "p_max": round(float(np.max(p_arr)), 3) if n_ent > 0 else None,
                "endpoint_composition_counts": {
                    str(k): int(v) for k, v in sub["endpoint_composition"].value_counts().sort_index().items()
                } if n_ent > 0 else {},
                "pct_confidence_verified_all": pct_conf,
                "confidence_tier": conf_tier,
                "est_split_64_16_20": {"train_fit": est_tr, "calib": est_cal, "test": est_te},
                "modeling_eligibility": elig,
                "n_censored_unique": int(
                    len(censored_dedup[(censored_dedup["endpoint_task"] == task) & (censored_dedup["target_subtype"] == st)])
                ),
            }

    endpoint_summary = {
        "schema": "adeno-endpoint-summary/v1",
        "snapshot_mode": OFFLINE_SNAPSHOT_MODE,
        "total_canonical_rows": int(len(canonical_df)),
        "total_unique_entities": int(canonical_df["entity_id"].nunique()),
        "total_unique_scaffolds": int(canonical_df["murcko_scaffold"].nunique()),
        "total_unique_inchikey14": int(canonical_df["inchikey14"].nunique()),
        "cells": cells,
    }
    with open(out_path / "endpoint_summary.json", "w", encoding="utf-8") as f:
        json.dump(endpoint_summary, f, indent=2)

    logger.info(
        "Canonical dataset written to %s: %d rows (%d unique entities, %d censored unique, %d quarantined raw).",
        out_path,
        len(canonical_df),
        canonical_df["entity_id"].nunique(),
        len(censored_dedup),
        len(quarantined_df),
    )
    return endpoint_summary


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Adenosine Receptor data loader and canonical snapshot builder")
    parser.add_argument("--build-canonical", action="store_true", help="Build canonical endpoint-pure offline snapshot")
    parser.add_argument("--raw-dir", default=str(RAW_DATA_DIR), help="Immutable raw data directory")
    parser.add_argument("--out-dir", default=str(CANONICAL_DATA_DIR), help="Canonical output directory")
    args = parser.parse_args()

    if args.build_canonical:
        summary = build_canonical_dataset(raw_dir=args.raw_dir, out_dir=args.out_dir)
        logger.info("Canonical build complete: %d rows across %d unique entities.", summary["total_canonical_rows"], summary["total_unique_entities"])
    else:
        cleaned_df, _ = load_and_clean(args.raw_dir, save_lookup_path=None, include_decoys=False)
        logger.info(
            "Final dataset: %d rows, %d unique molecules (conflicts dropped: %d)",
            len(cleaned_df),
            cleaned_df["canonical_smiles"].nunique(),
            cleaned_df.attrs.get("n_replicates_dropped_conflict", 0),
        )
        logger.info("Per-subtype counts:\n%s", cleaned_df["target_subtype"].value_counts().to_string())
