"""Provenance and SHA-256 artifact integrity verification backed by v3 provenance manifest."""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

from src.config import APP_VERSION, OUTPUTS_DIR

logger = logging.getLogger(__name__)
V3_PROVENANCE_PATH = OUTPUTS_DIR / "v3" / "provenance_v3.json"


def _load_v3_provenance() -> Dict[str, Any]:
    if not V3_PROVENANCE_PATH.is_file():
        return {}
    try:
        return json.loads(V3_PROVENANCE_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed reading %s: %s", V3_PROVENANCE_PATH, exc)
        return {}


def build_manifest() -> Dict[str, Any]:
    """Return the v3 provenance manifest from outputs/v3/provenance_v3.json."""
    prov = _load_v3_provenance()
    artifact_sha256 = dict(prov.get("artifact_sha256") or {})
    return {
        "schema": prov.get("schema", "adeno-provenance/v3"),
        "app_version": APP_VERSION,
        "training_run_id": prov.get("run_id"),
        "run_id": prov.get("run_id"),
        "git": prov.get("git") or {},
        "snapshot_mode": prov.get("snapshot_mode"),
        "raw_snapshot_hashes": dict(prov.get("raw_snapshot_hashes") or {}),
        "split_manifest_sha256": prov.get("split_manifest_sha256"),
        "seeds": dict(prov.get("seeds") or {}),
        "commands": list(prov.get("commands") or []),
        "package_versions": dict(prov.get("package_versions") or {}),
        "open_blockers": list(prov.get("open_blockers") or []),
        "artifact_sha256": artifact_sha256,
        "artifacts": artifact_sha256,
        "run_id_checks": dict(prov.get("run_id_checks") or {}),
    }


def run_id() -> str:
    prov = _load_v3_provenance()
    if prov.get("run_id"):
        return str(prov["run_id"])
    from src.config import RUN_ID

    return RUN_ID


def provenance_payload() -> Dict[str, Any]:
    """Build v3 provenance API payload backed directly by outputs/v3/provenance_v3.json."""
    manifest = build_manifest()
    rid = manifest.get("run_id") or run_id()
    return {
        "schema": manifest["schema"],
        "version": APP_VERSION,
        "app_version": APP_VERSION,
        "training_run_id": rid,
        "run_id": rid,
        "git": manifest["git"],
        "snapshot_mode": manifest["snapshot_mode"],
        "raw_snapshot_hashes": manifest["raw_snapshot_hashes"],
        "split_manifest_sha256": manifest["split_manifest_sha256"],
        "seeds": manifest["seeds"],
        "commands": manifest["commands"],
        "package_versions": manifest["package_versions"],
        "open_blockers": manifest["open_blockers"],
        "run_id_checks": manifest["run_id_checks"],
        "artifact_sha256": manifest["artifact_sha256"],
        "artifacts": manifest["artifacts"],
        "data_fingerprint": (manifest["split_manifest_sha256"] or "")[:16] or None,
    }


def generate_provenance_payload(smiles: Optional[str] = None, predictions: Optional[dict] = None) -> Dict[str, Any]:
    """Generate v3 provenance block with optional query SMILES."""
    payload = provenance_payload()
    if smiles:
        payload["query_smiles"] = smiles
    return payload
