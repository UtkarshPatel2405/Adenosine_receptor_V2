"""Single-run SHA-256 provenance manifest builder for Phase 2 + Phase 3 artifacts."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import platform
import subprocess
from pathlib import Path
from typing import Any, Dict

import joblib
import lightgbm as lgb
import mapie
import numpy as np
import pandas as pd
import rdkit
import scipy
import sklearn
import xgboost as xgb

from src.config import CANONICAL_DATA_DIR, MODELS_DIR, OUTPUTS_DIR, ROOT_DIR

logger = logging.getLogger(__name__)
V3_OUT = OUTPUTS_DIR / "v3"
V3_MOD = MODELS_DIR / "v3"


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_info() -> Dict[str, str]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT_DIR), text=True).strip()
        br = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT_DIR), text=True).strip()
        return {"commit": sha, "branch": br}
    except Exception:
        return {"commit": "unknown", "branch": "unknown"}


def build_provenance_v3() -> Dict[str, Any]:
    p2 = json.loads((V3_OUT / "phase2_evaluation.json").read_text(encoding="utf-8"))
    raw_manifest = json.loads((CANONICAL_DATA_DIR / "raw_snapshot_manifest.json").read_text(encoding="utf-8"))
    split = json.loads((CANONICAL_DATA_DIR / "global_split_v3.json").read_text(encoding="utf-8"))
    ev3 = json.loads((V3_OUT / "evaluation_report_v3.json").read_text(encoding="utf-8"))
    yr_path = V3_OUT / "y_randomization_v3.json"
    yr_run_id = json.loads(yr_path.read_text(encoding="utf-8")).get("run_id") if yr_path.exists() else None
    seq_path = V3_OUT / "sequence_identity_v3.json"
    seq_run_id = json.loads(seq_path.read_text(encoding="utf-8")).get("run_id") if seq_path.exists() else None

    artifact_hashes: Dict[str, str] = {}
    for folder in (CANONICAL_DATA_DIR, V3_MOD, V3_OUT):
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.name not in ("provenance_v3.json", "phase4_independent_audit.json"):
                rel = p.relative_to(ROOT_DIR).as_posix()
                dig = _sha256(p)
                if dig:
                    artifact_hashes[rel] = dig

    payload = {
        "schema": "adeno-provenance/v3",
        "run_id": p2["run_id"],
        "run_id_checks": {
            "phase2_evaluation": p2["run_id"],
            "evaluation_report_v3": ev3["run_id"],
            "phase2_sensitivity": json.loads((V3_OUT / "phase2_sensitivity.json").read_text(encoding="utf-8"))["run_id"],
            "sanity_checks_v3": json.loads((V3_OUT / "sanity_checks_v3.json").read_text(encoding="utf-8"))["run_id"],
            "y_randomization_v3": yr_run_id,
            "sequence_identity_v3": seq_run_id,
        },
        "git": _git_info(),
        "snapshot_mode": raw_manifest["snapshot_mode"],
        "raw_snapshot_hashes": {k: v["sha256"] for k, v in raw_manifest["files"].items()},
        "split_manifest_sha256": split["split_sha256"],
        "seeds": {
            "split_seed": split["seed"],
            "model_seeds": [42, 102, 202],
            "bootstrap_seed": ev3["bootstrap_config"]["seed"],
            "y_rand_base_seed": 42,
        },
        "commands": [
            "python -m src.data_loader --build-canonical",
            "python -m src.train_v3",
            "python -m src.eval_v3",
            "python -m src.y_randomization_v3",
            "python -m src.seq_identity_v3",
            "python -m src.provenance_v3",
        ],
        "package_versions": {
            "python": platform.python_version(),
            "rdkit": rdkit.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
            "xgboost": xgb.__version__,
            "lightgbm": lgb.__version__,
            "mapie": mapie.__version__,
            "joblib": joblib.__version__,
            "shap": importlib.metadata.version("shap"),
            "fastapi": importlib.metadata.version("fastapi"),
            "uvicorn": importlib.metadata.version("uvicorn"),
            "streamlit": importlib.metadata.version("streamlit"),
            "plotly": importlib.metadata.version("plotly"),
            "openpyxl": importlib.metadata.version("openpyxl"),
            "python-dotenv": importlib.metadata.version("python-dotenv"),
        },
        "open_blockers": ev3["open_blockers"],
        "artifact_sha256": artifact_hashes,
    }
    out_path = V3_OUT / "provenance_v3.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info("Saved provenance_v3.json (%d artifacts hashed) [run_id=%s].", len(artifact_hashes), p2["run_id"])
    return payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    build_provenance_v3()
