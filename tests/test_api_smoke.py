"""Smoke tests for FastAPI backend endpoints, static web SPA assets, and Wave 2 pure pKi benchmark integration."""
import math
from pathlib import Path

import pytest
from fastapi import HTTPException

import app as fastapi_app
from app import (
    BatchParseRequest,
    BatchRequest,
    Export3DRequest,
    PredictRequest,
    api_batch,
    api_batch_parse,
    api_benchmarks,
    api_download,
    api_download_structure,
    api_export_3d,
    api_health,
    api_neighbors,
    api_predict,
    api_presets,
    api_provenance,
    api_shap,
    api_structures_list,
    serve_index,
)
from src.config import ROOT_DIR, STRUCTURES_DIR, SUBTYPES
from src.presets import PREPARED_LOCAL_PDB_CATALOG, PRESETS


class TestWebStaticAssets:
    def test_web_files_exist_and_dark_theme_configured(self):
        web_dir = Path(ROOT_DIR) / "web"
        assert (web_dir / "index.html").is_file()
        assert (web_dir / "styles.css").is_file()
        assert (web_dir / "app.js").is_file()

        css = (web_dir / "styles.css").read_text(encoding="utf-8")
        assert "#0f172a" in css
        assert "#f8fafc" in css
        assert "#38bdf8" in css

        assert (Path(ROOT_DIR) / "streamlit_app.py").is_file()
        assert not (Path(ROOT_DIR) / "src" / "ui").exists()

    def test_serve_index_returns_html_file_response(self):
        resp = serve_index()
        assert Path(resp.path).name == "index.html"

    def test_no_preset_dropdown_or_auto_predict_on_load(self):
        web_dir = Path(ROOT_DIR) / "web"
        html = (web_dir / "index.html").read_text(encoding="utf-8")
        js = (web_dir / "app.js").read_text(encoding="utf-8")
        st_code = (Path(ROOT_DIR) / "streamlit_app.py").read_text(encoding="utf-8")

        assert "preset-select" not in html
        assert 'type="button" id="btn-profile-molecule"' in html
        assert "example-pill-btn" in html

        init_block = js.split("async function initPlatform()", 1)[1].split("function bindWorkspaceNavigation()", 1)[0]
        assert "runSinglePrediction()" not in init_block
        assert "preset-select" not in js

        assert 'st.session_state["profiled_smiles"] = ""' in st_code
        assert "Reference Ligand Preset" not in st_code
        assert "preset_select_widget" not in st_code
        assert 'st.form("single_profile_form", clear_on_submit=False, enter_to_submit=False)' in st_code
        tour_block = st_code.split("def _apply_quick_tour", 1)[1].split("_GUIDE_SECTIONS =", 1)[0]
        assert 'st.session_state["profiled_smiles"] = ""' in tour_block
        assert "_std_smiles(cfg[\"smiles\"])" not in tour_block


class TestFastAPIEndpoints:
    def test_health_and_presets_endpoints(self):
        health = api_health()
        assert health["status"] == "ok"
        assert health["version"] == "3.0.0"
        assert health["decision_grade_cells_count"] == 0
        assert health["schema"] == "adeno-api/v3"

        presets_payload = api_presets()
        assert len(presets_payload["presets"]) == 12
        assert set(presets_payload["receptors"].keys()) == set(SUBTYPES)
        assert len(presets_payload["catalog"]) >= 8

    def test_predict_endpoint_on_zm241385_and_invalid_smiles(self):
        zm_smiles = PRESETS["ZM241385"]["smiles"]
        res = api_predict(PredictRequest(smiles=zm_smiles, threshold=6.0))
        assert res["api_schema_version"] == "3.0.0"
        assert res["prediction_source"] == "ml_consensus"
        assert res["decision_grade_cells_count"] == 0
        assert res["in_database"] is True
        assert res["db_status"] in ("train_fit", "train_calib", "test")
        assert res["db_value"]["A2A"] >= 8.0

        for st in SUBTYPES:
            pred = res["predictions"]["Consensus"][st]
            iv = res["intervals"]["Consensus"][st]
            assert math.isfinite(pred)
            assert iv["lower"] <= pred <= iv["upper"]

        a2b_ec = res["functional_endpoints"]["functional_ec50"]["cells"]["A2B"]
        assert a2b_ec["abstained"] is True
        assert a2b_ec["status"] == "abstain_fails_utility_vs_baseline"
        assert a2b_ec["prediction"] is None

        assert isinstance(res["svg_2d"], str) and "<svg" in res["svg_2d"]
        assert res["qed_profile"]["veber_pass"] is True
        assert res["qed_profile"]["lipinski_pass"] is True
        assert isinstance(res["neighbors"], list)

        with pytest.raises(HTTPException) as exc:
            api_predict(PredictRequest(smiles="INVALID_SMILES_123", threshold=6.0))
        assert exc.value.status_code == 400

    def test_batch_neighbors_shap_and_3d_export_endpoints(self):
        batch_res = api_batch(
            BatchRequest(
                smiles_list=[PRESETS["ZM241385"]["smiles"], PRESETS["PSB-603"]["smiles"], "BAD_SMILES"],
                threshold=6.0,
            )
        )
        assert batch_res["total_submitted"] == 3
        assert batch_res["valid_count"] == 2
        assert batch_res["invalid_count"] == 1
        assert len(batch_res["results"]) == 2

        nb = api_neighbors(smiles=PRESETS["ZM241385"]["smiles"], subtype="A2A", top_k=3)
        assert nb["subtype"] == "A2A"
        assert len(nb["neighbors"]) > 0

        sh = api_shap(smiles=PRESETS["ZM241385"]["smiles"], subtype="A2A", top_k=5)
        assert sh["subtype"] == "A2A"
        assert len(sh["features"]) == 5

        sdf = api_export_3d(Export3DRequest(smiles="CCO", fmt="sdf"))
        assert sdf["format"] == "sdf"
        assert "V2000" in sdf["content"] or "M  END" in sdf["content"]

    def test_benchmarks_provenance_and_download_whitelist(self):
        bm = api_benchmarks()
        eval_rep = bm["evaluation_report_v3"]
        es = bm["endpoint_summary"]
        assert eval_rep is not None
        assert es is not None
        assert eval_rep["schema"] == "adeno-evaluation-report/v3"
        assert eval_rep["cells"]["functional_ec50"]["A2B"]["readiness_tier"] == "abstain_fails_utility_vs_baseline"
        assert eval_rep["cells"]["functional_ec50"]["A2B"]["excluded_from_ranking"] is True
        assert es["total_canonical_rows"] == 20418
        assert len(bm["holdout_predictions_v3"]) == 3168
        assert bm["y_randomization_v3"]["n_iterations"] == 100

        prov = api_provenance()
        assert prov["version"] == fastapi_app.APP_VERSION
        assert prov["schema"] == "adeno-provenance/v3"
        assert len(prov["artifact_sha256"]) >= 30

        for name in ("evaluation_report_v3.json", "provenance_v3.json", "endpoint_summary.json", "global_split_v3.json"):
            dl = api_download(name)
            assert Path(dl.path).is_file()

        with pytest.raises(HTTPException) as exc:
            api_download("../../etc/passwd")
        assert exc.value.status_code == 404

    def test_batch_csv_parser_with_and_without_smiles_header(self):
        with_header = "ID,SMILES,Name\n1,Cn1cnc2c1c(=O)n(C)c(=O)n2C,Caffeine\n2,CCO,Ethanol\n"
        res_h = api_batch_parse(BatchParseRequest(raw_text=with_header))
        assert res_h["has_header"] is True
        assert res_h["smiles_list"] == ["Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CCO"]

        without_header = "Cmpd_A,Cn1cnc2c1c(=O)n(C)c(=O)n2C\nCmpd_B,Cn1c2nc[nH]c2c(=O)n(C)c1=O\n"
        res_nh = api_batch_parse(BatchParseRequest(raw_text=without_header))
        assert res_nh["has_header"] is False
        assert res_nh["smiles_list"] == ["Cn1cnc2c1c(=O)n(C)c(=O)n2C", "Cn1c2nc[nH]c2c(=O)n(C)c1=O"]

        alt_header = "compound_code,structure_col\nX1,Cn1cnc2c1c(=O)n(C)c(=O)n2C\n"
        res_alt = api_batch_parse(BatchParseRequest(raw_text=alt_header))
        assert res_alt["has_header"] is True
        assert res_alt["smiles_list"] == ["Cn1cnc2c1c(=O)n(C)c(=O)n2C"]

    def test_prepared_local_pdb_structures_exist_and_download(self):
        listing = api_structures_list()
        assert len(listing["structures"]) == 12
        for item in listing["structures"]:
            assert item["available_local"] is True
            assert item["size_kb"] > 50.0
            resp = api_download_structure(item["PDB ID"])
            assert Path(resp.path).is_file()
            assert Path(resp.path).parent == Path(STRUCTURES_DIR).resolve()

        with pytest.raises(HTTPException) as exc:
            api_download_structure("../../etc/passwd")
        assert exc.value.status_code == 404
