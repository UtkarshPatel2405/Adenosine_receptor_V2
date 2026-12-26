"""FastAPI server and v3 API gateway for the Adenosine Receptor Profiler."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.analysis import receptor_neighbors, shap_analysis
from src.chem_utils import (
    check_pains,
    draw_2d_svg,
    generate_pdb_block,
    generate_sdf_block,
    qed_profile,
    standardize_structure,
)
from src.config import (
    APP_VERSION,
    CANONICAL_DATA_DIR,
    OUTPUTS_DIR,
    SUBTYPES,
    TASK_BINDING_KI_KD,
)
from src.io_utils import list_prepared_local_pdbs, parse_batch_upload_text, resolve_local_pdb_path
from src.predictor import predict
from src.presets import PRESETS, RECEPTOR_STRUCT_DB
from src.provenance import provenance_payload

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"
V3_OUT = OUTPUTS_DIR / "v3"

app = FastAPI(
    title="Adenosine Receptor Profiler API",
    version=APP_VERSION,
    description=(
        "v3 pure-modality QSAR profiler for human A1, A2A, A2B, and A3 receptors "
        "(research use only; 0/12 decision-grade cells while tail and calibration blockers remain open)."
    ),
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

_DOWNLOAD_WHITELIST: Dict[str, Path] = {
    "evaluation_report_v3.json": V3_OUT / "evaluation_report_v3.json",
    "provenance_v3.json": V3_OUT / "provenance_v3.json",
    "y_randomization_v3.json": V3_OUT / "y_randomization_v3.json",
    "phase2_sensitivity.json": V3_OUT / "phase2_sensitivity.json",
    "sanity_checks_v3.json": V3_OUT / "sanity_checks_v3.json",
    "phase4_independent_audit.json": V3_OUT / "phase4_independent_audit.json",
    "holdout_predictions_v3.parquet": V3_OUT / "holdout_predictions_v3.parquet",
    "global_split_v3.json": CANONICAL_DATA_DIR / "global_split_v3.json",
    "endpoint_summary.json": CANONICAL_DATA_DIR / "endpoint_summary.json",
    "filter_audit.json": CANONICAL_DATA_DIR / "filter_audit.json",
    "canonical_endpoints.parquet": CANONICAL_DATA_DIR / "canonical_endpoints.parquet",
}


class PredictRequest(BaseModel):
    smiles: str = Field(..., min_length=1, description="Input SMILES string")
    threshold: float = Field(6.0, ge=3.0, le=11.0, description="Hit cutoff pKi threshold")


class BatchRequest(BaseModel):
    smiles_list: List[str] = Field(..., description="List of SMILES strings (up to 250)")
    threshold: float = Field(6.0, ge=3.0, le=11.0, description="Hit cutoff pKi threshold")


class Export3DRequest(BaseModel):
    smiles: str = Field(..., min_length=1, description="Input SMILES string")
    fmt: str = Field("sdf", description="Output 3D format: 'sdf' or 'pdb'")


class BatchParseRequest(BaseModel):
    raw_text: str = Field(..., description="Raw uploaded CSV, TSV, SMI, or TXT file content")


def _normalize_qed_profile(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Ensure consistent physicochemical, Lipinski Ro5, and Veber rule fields."""
    if not raw:
        return {}
    qed = raw.get("qed", raw.get("QED", 0.0))
    mw = raw.get("mw", raw.get("MW", 0.0))
    logp = raw.get("logp", raw.get("LogP", 0.0))
    hbd = int(raw.get("hbd", raw.get("HBD", 0)))
    hba = int(raw.get("hba", raw.get("HBA", 0)))
    tpsa = raw.get("tpsa", raw.get("TPSA", 0.0))
    rot_bonds = int(raw.get("rot_bonds", raw.get("RotB", 0)))
    arom_rings = int(raw.get("aromatic_rings", raw.get("AromaticRings", 0)))

    lip_viol = raw.get("lipinski_violations")
    if lip_viol is None:
        lip_viol = int(mw > 500.0) + int(logp > 5.0) + int(hbd > 5) + int(hba > 10)
    lip_pass = raw.get("lipinski_pass", lip_viol <= 1)

    veber_tpsa_ok = raw.get("veber_tpsa_ok", tpsa <= 140.0)
    veber_rot_ok = raw.get("veber_rotbonds_ok", rot_bonds <= 10)
    veber_viol = raw.get("veber_violations")
    if veber_viol is None:
        veber_viol = int(not veber_tpsa_ok) + int(not veber_rot_ok)
    veber_pass = raw.get("veber_pass", veber_viol == 0)

    return {
        "qed": round(float(qed), 4),
        "mw": round(float(mw), 2),
        "logp": round(float(logp), 3),
        "hbd": hbd,
        "hba": hba,
        "tpsa": round(float(tpsa), 2),
        "rot_bonds": rot_bonds,
        "aromatic_rings": arom_rings,
        "lipinski_violations": int(lip_viol),
        "lipinski_pass": bool(lip_pass),
        "veber_tpsa_ok": bool(veber_tpsa_ok),
        "veber_rotbonds_ok": bool(veber_rot_ok),
        "veber_violations": int(veber_viol),
        "veber_pass": bool(veber_pass),
    }


def _safe_read_json(path: Path) -> Optional[Any]:
    if not path.exists() or not path.is_file():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        logger.warning("Failed reading JSON %s: %s", path, exc)
        return None


def _safe_read_holdout_v3_binding(path: Path) -> List[Dict[str, Any]]:
    if not path.exists() or not path.is_file():
        return []
    try:
        df = pd.read_parquet(path)
        bdf = df[df["endpoint_task"] == TASK_BINDING_KI_KD].copy()
        cols = [
            "entity_id",
            "target_subtype",
            "y_true",
            "y_pred_raw",
            "y_pred_cal",
            "ci_low",
            "ci_high",
            "ci_width",
            "tanimoto_max",
        ]
        bdf = bdf[cols].rename(columns={"target_subtype": "subtype", "entity_id": "smiles"})
        for c in ("y_true", "y_pred_raw", "y_pred_cal", "ci_low", "ci_high", "ci_width", "tanimoto_max"):
            bdf[c] = bdf[c].astype(float).round(4)
        return bdf.to_dict(orient="records")
    except Exception as exc:
        logger.warning("Failed reading v3 holdout parquet %s: %s", path, exc)
        return []


def _is_lfs_pointer(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            head = f.read(64)
        return head.startswith(b"version https://git-lfs.github.com/spec/v1")
    except Exception:
        return True


def _std_smiles_or_400(smiles: str) -> str:
    std = standardize_structure(smiles) if isinstance(smiles, str) else None
    if std is None:
        raise HTTPException(status_code=400, detail="Invalid SMILES string.")
    return std["canonical_smiles"]


@app.get("/favicon.ico", include_in_schema=False)
def serve_favicon():
    return Response(status_code=204)


@app.get("/")
def serve_index():
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path), media_type="text/html")


@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    ev = _safe_read_json(V3_OUT / "evaluation_report_v3.json") or {}
    return {
        "status": "ok",
        "version": APP_VERSION,
        "schema": "adeno-api/v3",
        "run_id": ev.get("run_id"),
        "decision_grade_cells_count": 0,
        "coverage_claim_scope": "marginal_90_only_not_conditional",
        "candidate_families": [
            "Ridge",
            "XGBoost",
            "LightGBM",
            "RandomForest (0.0 weight on all binding subtypes)",
        ],
    }


@app.get("/api/presets")
def api_presets() -> Dict[str, Any]:
    return {
        "presets": PRESETS,
        "receptors": RECEPTOR_STRUCT_DB,
        "catalog": list_prepared_local_pdbs(),
    }


@app.post("/api/batch/parse")
def api_batch_parse(req: BatchParseRequest) -> Dict[str, Any]:
    return parse_batch_upload_text(req.raw_text)


@app.get("/api/structures")
def api_structures_list() -> Dict[str, Any]:
    return {"structures": list_prepared_local_pdbs()}


@app.get("/api/structures/{pdb_id}")
def api_download_structure(pdb_id: str):
    target_path = resolve_local_pdb_path(pdb_id)
    if target_path is None or not target_path.is_file():
        raise HTTPException(status_code=404, detail=f"Prepared local PDB structure '{pdb_id}' not found.")
    if target_path.stat().st_size <= 100 or _is_lfs_pointer(target_path):
        raise HTTPException(status_code=404, detail="Structure file is incomplete.")
    return FileResponse(
        path=str(target_path),
        filename=target_path.name,
        media_type="chemical/x-pdb",
    )


@app.post("/api/predict")
def api_predict(req: PredictRequest) -> Dict[str, Any]:
    canon = _std_smiles_or_400(req.smiles)

    try:
        res = predict(canon, threshold=req.threshold)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Prediction failed for %s", canon)
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}") from exc

    svg = draw_2d_svg(canon, size=(420, 280))
    qed = _normalize_qed_profile(qed_profile(canon))
    pains = check_pains(canon)
    primary = res.get("selectivity_spectrum", {}).get("best_target", "A2A")
    if primary not in SUBTYPES:
        primary = "A2A"

    raw_neighbors = receptor_neighbors(canon, primary, top_k=5) or []
    neighbors: List[Dict[str, Any]] = []
    for nb in raw_neighbors:
        nb_item = dict(nb)
        nb_svg = draw_2d_svg(nb_item["smiles"], size=(220, 150))
        nb_item["svg"] = nb_svg if isinstance(nb_svg, str) else None
        neighbors.append(nb_item)

    res["svg_2d"] = svg if isinstance(svg, str) else None
    res["qed_profile"] = qed
    res["pains_alerts"] = pains
    res["neighbors"] = neighbors
    res["threshold"] = req.threshold
    return res


@app.post("/api/batch")
def api_batch(req: BatchRequest) -> Dict[str, Any]:
    cleaned = [s.strip() for s in req.smiles_list if isinstance(s, str) and s.strip()]
    if not cleaned:
        raise HTTPException(status_code=400, detail="No SMILES provided.")
    if len(cleaned) > 250:
        raise HTTPException(status_code=400, detail="Batch size exceeds maximum limit of 250 SMILES.")

    rows: List[Dict[str, Any]] = []
    invalid_count = 0
    invalid_entries: List[str] = []

    for idx, raw_smi in enumerate(cleaned, start=1):
        std = standardize_structure(raw_smi)
        if std is None:
            invalid_count += 1
            if len(invalid_entries) < 20:
                invalid_entries.append(raw_smi)
            continue
        canon = std["canonical_smiles"]
        try:
            res = predict(canon, threshold=req.threshold)
            cons = res.get("predictions", {}).get("Consensus", {})
            ad = res.get("applicability_domain", {})
            ad_map = res.get("applicability_domain_by_subtype", {})
            cns = res.get("cns_admet", {})
            sel = res.get("selectivity_spectrum", {})
            best_t = res.get("best_target", "None (Inactive / Outside AD)")
            top_pki = max((float(cons.get(st, 0.0) or 0.0) for st in SUBTYPES), default=0.0)
            rows.append(
                {
                    "index": idx,
                    "input_smiles": raw_smi,
                    "smiles": canon,
                    "A1": cons.get("A1"),
                    "A2A": cons.get("A2A"),
                    "A2B": cons.get("A2B"),
                    "A3": cons.get("A3"),
                    "best_target": best_t,
                    "max_pki": round(top_pki, 3),
                    "selectivity_margin": sel.get("point_margin", sel.get("selectivity_margin", 0.0)),
                    "selectivity_fold": sel.get("selectivity_fold", 1.0),
                    "selectivity_classification": sel.get("classification", "N/A"),
                    "hits": res.get("target_hits", []),
                    "is_hit": len(res.get("target_hits", [])) > 0,
                    "in_domain": bool(ad.get("in_domain", False)),
                    "in_domain_subtypes": [st for st in SUBTYPES if bool((ad_map.get(st) or {}).get("in_domain"))],
                    "tanimoto_max": ad.get("tanimoto_max", 0.0),
                    "cns_mpo": cns.get("cns_mpo_score", 0.0),
                    "db_status": res.get("db_status", "de_novo"),
                    "readiness_tier": "experimental_not_decision_grade",
                }
            )
        except Exception as exc:
            logger.warning("Batch item %d failed: %s", idx, exc)
            invalid_count += 1

    rows.sort(key=lambda r: (r["max_pki"] if r["max_pki"] is not None else -1.0), reverse=True)
    return {
        "api_schema_version": APP_VERSION,
        "total_submitted": len(cleaned),
        "valid_count": len(rows),
        "invalid_count": invalid_count,
        "invalid_samples": invalid_entries,
        "hit_count": sum(1 for r in rows if r["is_hit"]),
        "threshold": req.threshold,
        "decision_grade_cells_count": 0,
        "results": rows,
    }


@app.get("/api/neighbors")
def api_neighbors(
    smiles: str = Query(..., min_length=1),
    subtype: str = Query("A2A"),
    top_k: int = Query(5, ge=1, le=20),
) -> Dict[str, Any]:
    if subtype not in SUBTYPES:
        raise HTTPException(status_code=400, detail=f"Invalid subtype. Must be one of {SUBTYPES}.")
    canon = _std_smiles_or_400(smiles)

    raw_neighbors = receptor_neighbors(canon, subtype, top_k=top_k) or []
    enriched: List[Dict[str, Any]] = []
    for nb in raw_neighbors:
        item = dict(nb)
        svg = draw_2d_svg(item["smiles"], size=(220, 150))
        item["svg"] = svg if isinstance(svg, str) else None
        enriched.append(item)

    return {"smiles": canon, "subtype": subtype, "split": "train_fit", "neighbors": enriched}


@app.get("/api/shap")
def api_shap(
    smiles: str = Query(..., min_length=1),
    subtype: str = Query("A2A"),
    top_k: int = Query(10, ge=1, le=25),
) -> Dict[str, Any]:
    if subtype not in SUBTYPES:
        raise HTTPException(status_code=400, detail=f"Invalid subtype. Must be one of {SUBTYPES}.")
    canon = _std_smiles_or_400(smiles)

    result = shap_analysis(canon, subtype, top_k=top_k)
    if result is None:
        raise HTTPException(status_code=404, detail=f"TreeSHAP analysis unavailable for subtype {subtype}.")
    return result


@app.get("/api/benchmarks")
def api_benchmarks() -> Dict[str, Any]:
    return {
        "api_schema_version": APP_VERSION,
        "evaluation_report_v3": _safe_read_json(V3_OUT / "evaluation_report_v3.json"),
        "endpoint_summary": _safe_read_json(CANONICAL_DATA_DIR / "endpoint_summary.json"),
        "filter_audit": _safe_read_json(CANONICAL_DATA_DIR / "filter_audit.json"),
        "y_randomization_v3": _safe_read_json(V3_OUT / "y_randomization_v3.json"),
        "phase2_sensitivity": _safe_read_json(V3_OUT / "phase2_sensitivity.json"),
        "sanity_checks_v3": _safe_read_json(V3_OUT / "sanity_checks_v3.json"),
        "phase4_audit": _safe_read_json(V3_OUT / "phase4_independent_audit.json"),
        "holdout_predictions_v3": _safe_read_holdout_v3_binding(V3_OUT / "holdout_predictions_v3.parquet"),
    }


@app.get("/api/provenance")
def api_provenance() -> Dict[str, Any]:
    return provenance_payload()


@app.post("/api/export/3d")
def api_export_3d(req: Export3DRequest) -> Dict[str, Any]:
    canon = _std_smiles_or_400(req.smiles)

    fmt = req.fmt.strip().lower()
    if fmt not in ("sdf", "pdb"):
        raise HTTPException(status_code=400, detail="Format must be 'sdf' or 'pdb'.")

    content = generate_sdf_block(canon) if fmt == "sdf" else generate_pdb_block(canon)
    if not content:
        raise HTTPException(status_code=400, detail=f"Failed to generate 3D {fmt.upper()} conformer.")

    return {"format": fmt, "smiles": canon, "content": content}


@app.get("/api/download/{artifact_name}")
def api_download(artifact_name: str):
    if artifact_name not in _DOWNLOAD_WHITELIST:
        raise HTTPException(status_code=404, detail="Artifact not available for download.")

    target_path = _DOWNLOAD_WHITELIST[artifact_name]
    if not target_path.exists() or not target_path.is_file():
        raise HTTPException(status_code=404, detail="Artifact file not found on disk.")

    size = target_path.stat().st_size
    if size <= 100 or _is_lfs_pointer(target_path):
        raise HTTPException(status_code=404, detail="Artifact is unavailable or incomplete.")

    if artifact_name.endswith(".json"):
        media_type = "application/json"
    elif artifact_name.endswith(".parquet"):
        media_type = "application/octet-stream"
    else:
        media_type = "text/csv"
    return FileResponse(path=str(target_path), filename=artifact_name, media_type=media_type)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        reload=False,
    )
