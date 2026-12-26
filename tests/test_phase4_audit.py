"""Phase 4 contract test suite enforcing all independent audit invariants."""
import json

from src.audit_v3 import run_independent_audit
from src.config import OUTPUTS_DIR


def test_phase4_independent_audit_all_checks_pass():
    report = run_independent_audit(write_report=False)
    failed = [k for k, v in report["checks"].items() if not v]
    assert report["all_passed"] is True, f"Phase 4 independent audit failures: {failed} | details={report['details']}"


def test_phase4_audit_artifact_written_and_matches_run_id():
    audit_path = OUTPUTS_DIR / "v3" / "phase4_independent_audit.json"
    prov_path = OUTPUTS_DIR / "v3" / "provenance_v3.json"
    assert audit_path.is_file()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    assert audit["run_id"] == prov["run_id"]
    assert audit["n_checks"] >= 29
