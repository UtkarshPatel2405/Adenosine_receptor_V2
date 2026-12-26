"""Adenosine Receptor Profiler - High-Contrast Scientific Streamlit Application."""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from src.analysis import receptor_neighbors, shap_analysis
from src.chem_utils import (
    canonicalize,
    check_pains,
    draw_2d_svg,
    generate_pdb_block,
    generate_sdf_block,
    qed_profile,
    standardize_structure,
)
from src.config import APP_VERSION, OUTPUTS_DIR, PROCESSED_DATA_DIR, SUBTYPES
from src.io_utils import list_prepared_local_pdbs, parse_batch_upload_text, resolve_local_pdb_path
from src.predictor import predict
from src.presets import PRESETS, RECEPTOR_STRUCT_DB
from src.provenance import provenance_payload

st.set_page_config(
    page_title="Adenosine Receptor Profiler | v3 Research & Marginal-Interval Platform",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

SUBTYPE_PAIRS = [
    ("A1", "A2A"),
    ("A1", "A2B"),
    ("A1", "A3"),
    ("A2A", "A2B"),
    ("A2A", "A3"),
    ("A2B", "A3"),
]

PLOTLY_LIGHT_LAYOUT = dict(
    paper_bgcolor="#FFFFFF",
    plot_bgcolor="#FFFFFF",
    font=dict(color="#0F172A", family="Inter, Segoe UI, system-ui, sans-serif", size=12),
    margin=dict(l=55, r=24, t=36, b=48),
)

DOWNLOAD_WHITELIST: Dict[str, Path] = {
    "evaluation_report_v3.json": OUTPUTS_DIR / "v3" / "evaluation_report_v3.json",
    "provenance_v3.json": OUTPUTS_DIR / "v3" / "provenance_v3.json",
    "y_randomization_v3.json": OUTPUTS_DIR / "v3" / "y_randomization_v3.json",
    "phase2_sensitivity.json": OUTPUTS_DIR / "v3" / "phase2_sensitivity.json",
    "sanity_checks_v3.json": OUTPUTS_DIR / "v3" / "sanity_checks_v3.json",
    "phase4_independent_audit.json": OUTPUTS_DIR / "v3" / "phase4_independent_audit.json",
    "holdout_predictions_v3.parquet": OUTPUTS_DIR / "v3" / "holdout_predictions_v3.parquet",
    "global_split_v3.json": PROCESSED_DATA_DIR / "canonical" / "global_split_v3.json",
    "endpoint_summary.json": PROCESSED_DATA_DIR / "canonical" / "endpoint_summary.json",
    "filter_audit.json": PROCESSED_DATA_DIR / "canonical" / "filter_audit.json",
    "canonical_endpoints.parquet": PROCESSED_DATA_DIR / "canonical" / "canonical_endpoints.parquet",
}

HELP_PKI = (
    "pKi = -log10(Ki in Molar). Values >= 6.0 (< 1 uM) indicate active binding; "
    "7.0 = 100 nM (strong); 8.0+ = <= 10 nM (high-potency drug range)."
)
HELP_INTERVALS = (
    "Marginal 90% intervals (alpha = 0.10; 0/12 cells are decision-grade). "
    "Tail under-coverage remains on A1 >=7.5 (81.7%), A2B <6.0 (84.4%), and A3 <6.0 (78.9%). "
    "A2A/A2B/A3 use 2-DOF empirical recalibration (empirical_calibration_only, not finite-sample conformal)."
)
HELP_AD = (
    "Per-subtype, per-task Applicability Domain measured by maximum chiral Morgan Tanimoto similarity "
    "against train_fit compounds only plus physicochemical bounds. Thresholds calibrated on train_calib (v4: train_fit OOF)."
)
HELP_SCAFFOLD = (
    "Global connected-component split uniting tautomer-canonicalized InChIKey14 and Murcko scaffolds "
    "(0 overlap verified across all 6 identity keys)."
)

QUICK_TOUR_EXAMPLES = {
    "caffeine": {
        "button": "Caffeine (Pan-Antagonist)",
        "preset": "Caffeine",
        "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "callout": (
            "Caffeine shows predicted pKi ~5.0-6.0 across all four subtypes (below the 6.0 active cutoff; "
            "A1/A3 Outside AD). Check ADMET & Safety to see its heuristic CNS-MPO-like score and PDE SMARTS alert."
        ),
    },
    "regadenoson": {
        "button": "Regadenoson (Limitation Example)",
        "preset": "Regadenoson (Lexiscan)",
        "smiles": "CNC(=O)c1cnn(-c2nc(N)c3ncn([C@@H]4O[C@H](CO)[C@@H](O)[C@H]4O)c3n2)c1",
        "callout": (
            "Limitation example: Regadenoson is a clinical A2A-selective agonist, yet v3 predicts A1 (~7.29) "
            "above A2A (~6.32) with overlapping 90% intervals. This illustrates why 0/12 cells are decision-grade "
            "and why experimental assay confirmation is required."
        ),
    },
    "ibuprofen": {
        "button": "Out-of-Domain Test",
        "preset": "Custom SMILES Input",
        "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "callout": (
            "Ibuprofen has low chiral Morgan Tanimoto similarity (0.22-0.25) to adenosine scaffolds, "
            "triggering Outside AD across all four subtypes and Inactive (< 6.0 pKi). Safety returns Unknown (Out of Domain)."
        ),
    },
}


def _esc(val: Any) -> str:
    if val is None:
        return ""
    return html.escape(str(val))


def _fmt_num(val: Any, digits: int = 2, fallback: str = "N/A") -> str:
    if val is None:
        return fallback
    try:
        num = float(val)
        if num != num:
            return fallback
        return f"{num:.{digits}f}"
    except (TypeError, ValueError):
        return fallback


def _fmt_pct(val: Any, digits: int = 1, fallback: str = "N/A") -> str:
    if val is None:
        return fallback
    try:
        return f"{float(val) * 100.0:.{digits}f}%"
    except (TypeError, ValueError):
        return fallback


def _badge_class(text: Any) -> str:
    s = str(text or "").upper()
    if any(k in s for k in ("HIGH", "OUTSIDE", "ELEVATED", "UNFAVORABLE", "FAIL")):
        return "badge-rose"
    if any(k in s for k in ("MODERATE", "BORDERLINE", "MONITORED", "UNCLASSIFIED", "ABSTAIN", "UNKNOWN", "EXPERIMENTAL")):
        return "badge-amber"
    if any(k in s for k in ("LOW", "INSIDE", "FAVORABLE", "PASS", "AGONIST", "CLEAN", "ACTIVE")):
        return "badge-emerald"
    return "badge-sky"


def _ad_pill_meta(ad: Dict[str, Any]) -> tuple[str, str]:
    tanimoto = float(ad.get("tanimoto_max") or 0.0)
    in_domain = bool(ad.get("in_domain", True))
    if not in_domain or tanimoto < 0.25:
        return "Outside AD", "badge-rose"
    if tanimoto < 0.35:
        return "Borderline AD", "badge-amber"
    return "Inside AD", "badge-emerald"


def _normalize_qed(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not raw:
        return {}
    qed_v = raw.get("qed", raw.get("QED", 0.0))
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
        "qed": round(float(qed_v), 4),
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


def _extract_ki_display(ki_entry: Any) -> str:
    if isinstance(ki_entry, dict):
        return str(ki_entry.get("display", "N/A"))
    if isinstance(ki_entry, (int, float)):
        return f"{ki_entry:,.1f} nM" if ki_entry < 100000 else "> 100 uM"
    return "N/A"


def _extract_interval_bounds(iv_entry: Any, fallback_center: float) -> tuple[float, float, float]:
    if isinstance(iv_entry, dict):
        low = float(iv_entry.get("lower", fallback_center - 0.5))
        high = float(iv_entry.get("upper", fallback_center + 0.5))
        width = float(iv_entry.get("width", high - low))
        return low, high, width
    if isinstance(iv_entry, (list, tuple)) and len(iv_entry) >= 2:
        low, high = float(iv_entry[0]), float(iv_entry[1])
        return low, high, high - low
    return fallback_center - 0.5, fallback_center + 0.5, 1.0


@st.cache_data(show_spinner=False)
def _cached_predict_bundle(smiles: str, threshold: float) -> Dict[str, Any]:
    res = predict(smiles, threshold=threshold)
    svg = draw_2d_svg(smiles, size=(440, 230))
    res["svg_2d"] = svg if isinstance(svg, str) else None
    res["qed_profile"] = _normalize_qed(qed_profile(smiles))
    res["pains_alerts"] = check_pains(smiles)
    res["threshold"] = threshold
    return res


@st.cache_data(show_spinner=False)
def _cached_3d_conformer(smiles: str) -> tuple[Optional[str], Optional[str]]:
    return generate_sdf_block(smiles), generate_pdb_block(smiles)


@st.cache_data(show_spinner=False)
def _cached_neighbors_and_shap(smiles: str, subtype: str) -> tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    raw_nb = receptor_neighbors(smiles, subtype, top_k=5) or []
    enriched = []
    for nb in raw_nb:
        item = dict(nb)
        nb_svg = draw_2d_svg(item["smiles"], size=(220, 150))
        item["svg"] = nb_svg if isinstance(nb_svg, str) else None
        enriched.append(item)
    sh = shap_analysis(smiles, subtype, top_k=10)
    return enriched, sh


@st.cache_data(show_spinner=False)
def _load_benchmarks_bundle() -> Dict[str, Any]:
    def _rj(p: Path) -> Any:
        if p.is_file():
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        return None

    h_path = OUTPUTS_DIR / "v3" / "holdout_predictions_v3.parquet"
    holdout_rows: List[Dict[str, Any]] = []
    if h_path.is_file():
        hdf = pd.read_parquet(h_path)
        bdf = hdf[hdf["endpoint_task"] == "binding_ki_kd"].copy()
        for row in bdf[["entity_id", "target_subtype", "y_true", "y_pred_raw", "y_pred_cal", "ci_low", "ci_high"]].itertuples(index=False):
            holdout_rows.append(
                {
                    "smiles": str(row.entity_id),
                    "subtype": str(row.target_subtype),
                    "y_true": float(row.y_true),
                    "y_pred_raw": float(row.y_pred_raw),
                    "y_pred_cal": float(row.y_pred_cal),
                    "ci_low": float(row.ci_low),
                    "ci_high": float(row.ci_high),
                }
            )

    return {
        "evaluation_report_v3": _rj(OUTPUTS_DIR / "v3" / "evaluation_report_v3.json"),
        "endpoint_summary": _rj(PROCESSED_DATA_DIR / "canonical" / "endpoint_summary.json"),
        "filter_audit": _rj(PROCESSED_DATA_DIR / "canonical" / "filter_audit.json"),
        "y_randomization_v3": _rj(OUTPUTS_DIR / "v3" / "y_randomization_v3.json"),
        "phase4_audit": _rj(OUTPUTS_DIR / "v3" / "phase4_independent_audit.json"),
        "holdout_predictions": holdout_rows,
    }


def _render_3dmol_ligand(sdf_block: str, style_mode: str = "ballstick", height: int = 320) -> None:
    sdf_json = json.dumps(sdf_block)
    if style_mode == "stick":
        style_js = "{ stick: { radius: 0.16, colorscheme: 'Jmol' } }"
    elif style_mode == "sphere":
        style_js = "{ sphere: { scale: 0.85, colorscheme: 'Jmol' } }"
    else:
        style_js = "{ stick: { radius: 0.14, colorscheme: 'Jmol' }, sphere: { scale: 0.28, colorscheme: 'Jmol' } }"

    viewer_html = f"""
    <style>
      html, body {{ margin: 0; padding: 0; overflow: hidden; background: #FFFFFF; }}
    </style>
    <div id="v3d" style="width:100%; height:{height}px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:10px; box-sizing:border-box; position:relative;"></div>
    <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
    <script>
      (function() {{
        const sdf = {sdf_json};
        function init() {{
          if (typeof $3Dmol === "undefined") {{
            setTimeout(init, 120);
            return;
          }}
          const el = document.getElementById("v3d");
          const viewer = $3Dmol.createViewer(el, {{ backgroundColor: "#FFFFFF" }});
          viewer.addModel(sdf, "sdf");
          viewer.setStyle({{}}, {style_js});
          viewer.zoomTo();
          viewer.render();
        }}
        init();
      }})();
    </script>
    """
    components.html(viewer_html, height=height + 20, scrolling=False)


def _render_3dmol_receptor(pdb_text: str, ccd: str = "N/A", height: int = 410) -> None:
    pdb_json = json.dumps(pdb_text)
    ccd_json = json.dumps(ccd)
    viewer_html = f"""
    <style>
      html, body {{ margin: 0; padding: 0; overflow: hidden; background: #FFFFFF; }}
    </style>
    <div id="gpcr3d" style="width:100%; height:{height}px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:10px; box-sizing:border-box; position:relative;"></div>
    <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
    <script>
      (function() {{
        const pdbData = {pdb_json};
        const ccd = {ccd_json};
        function init() {{
          if (typeof $3Dmol === "undefined") {{
            setTimeout(init, 120);
            return;
          }}
          const el = document.getElementById("gpcr3d");
          const viewer = $3Dmol.createViewer(el, {{ backgroundColor: "#FFFFFF" }});
          viewer.addModel(pdbData, "pdb");
          viewer.setStyle({{}}, {{ cartoon: {{ color: "spectrum" }} }});
          if (ccd && ccd !== "N/A") {{
            viewer.setStyle({{ resn: ccd }}, {{ stick: {{ radius: 0.25, colorscheme: "greenCarbon" }}, sphere: {{ scale: 0.35 }} }});
          }}
          viewer.zoomTo();
          viewer.render();
        }}
        init();
      }})();
    </script>
    """
    components.html(viewer_html, height=height + 20, scrolling=False)


def _inject_light_css() -> None:
    st.markdown(
        """
        <style>
        :root {
          --canvas-bg: #F1F5F9;
          --card-bg: #FFFFFF;
          --surface-muted: #F8FAFC;
          --border-slate: #E2E8F0;
          --text-primary: #0F172A;
          --text-body: #334155;
          --text-muted: #64748B;
          --brand-blue: #0284C7;
          --brand-blue-hover: #0369A1;
          --brand-blue-soft: #E0F2FE;
          --font-sans: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
          --font-mono: "JetBrains Mono", "Cascadia Code", "Fira Code", Consolas, monospace;
        }
        [data-testid="stAppViewContainer"],
        .stApp {
          background-color: #F1F5F9 !important;
          color: #0F172A !important;
          font-family: var(--font-sans) !important;
        }
        .stApp p, .stApp label, .stApp li, .stApp span {
          color: #334155;
        }
        header[data-testid="stHeader"] {
          background: rgba(241, 245, 249, 0.92) !important;
          backdrop-filter: blur(8px);
          border-bottom: 1px solid #E2E8F0 !important;
          height: 2.75rem !important;
        }
        header[data-testid="stHeader"] * {
          color: #0F172A !important;
        }
        .block-container {
          max-width: 1380px !important;
          padding-top: 3.4rem !important;
          padding-bottom: 3rem !important;
        }
        .mono {
          font-family: var(--font-mono) !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
          background-color: #FFFFFF !important;
          border: 1px solid #E2E8F0 !important;
          border-radius: 12px !important;
          box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04) !important;
        }
        .header-bar {
          background: #FFFFFF;
          border: 1px solid #E2E8F0;
          border-radius: 12px;
          box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
          padding: 15px 22px;
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 16px;
          flex-wrap: wrap;
        }
        .brand-block {
          display: flex;
          align-items: center;
          gap: 14px;
        }
        .brand-mark {
          width: 40px;
          height: 40px;
          border-radius: 10px;
          background: #0284C7;
          color: #FFFFFF !important;
          font-weight: 800;
          font-size: 15px;
          display: flex;
          align-items: center;
          justify-content: center;
        }
        .brand-title {
          margin: 0 !important;
          font-size: 21px !important;
          font-weight: 800 !important;
          color: #0F172A !important;
          line-height: 1.25 !important;
        }
        .brand-subtitle {
          margin: 2px 0 0 !important;
          font-size: 13px !important;
          color: #64748B !important;
        }
        .status-pill-light {
          font-size: 12px;
          font-weight: 700;
          padding: 5px 12px;
          border-radius: 999px;
          background: #ECFDF5;
          border: 1px solid #A7F3D0;
          color: #065F46 !important;
        }
        .tour-label {
          font-size: 12.5px;
          font-weight: 700;
          color: #475569 !important;
          text-transform: uppercase;
          letter-spacing: 0.04em;
          padding-top: 8px;
        }
        .tour-callout {
          background: #EFF6FF;
          color: #1E3A8A !important;
          border: 1px solid #BFDBFE;
          border-radius: 10px;
          padding: 12px 16px;
          margin: 8px 0 12px;
          font-size: 14px;
          font-weight: 500;
          line-height: 1.5;
        }
        .sci-card {
          background: #FFFFFF;
          border: 1px solid #E2E8F0;
          border-radius: 12px;
          box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
          padding: 18px 20px;
          margin-bottom: 16px;
          color: #334155;
        }
        .sci-card-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 12px;
          margin-bottom: 14px;
          flex-wrap: wrap;
        }
        .sci-card-title {
          margin: 0 !important;
          font-size: 16px !important;
          font-weight: 700 !important;
          color: #0F172A !important;
        }
        .muted-note {
          color: #64748B !important;
          font-size: 13px;
        }
        .svg-stage-light {
          background: #FFFFFF;
          border: 1px solid #E2E8F0;
          border-radius: 10px;
          padding: 12px;
          display: flex;
          align-items: center;
          justify-content: center;
          min-height: 240px;
        }
        .svg-stage-light svg {
          max-width: 100%;
          height: auto;
        }
        .pill-strip {
          display: flex;
          flex-wrap: wrap;
          gap: 8px;
          margin-top: 10px;
        }
        .prop-pill {
          background-color: #F8FAFC;
          border: 1px solid #E2E8F0;
          border-radius: 6px;
          padding: 5px 10px;
          font-size: 12.5px;
          color: #334155 !important;
          font-family: var(--font-mono);
        }
        .prop-pill strong {
          color: #0F172A !important;
        }
        .subtype-cards-grid {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 16px;
          margin: 10px 0 22px;
        }
        .subtype-card {
          background: #FFFFFF;
          border: 1px solid #E2E8F0;
          border-radius: 12px;
          box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
          padding: 18px 20px;
          display: flex;
          flex-direction: column;
          gap: 6px;
          color: #334155;
        }
        .subtype-card.primary-hit {
          border: 2px solid #0284C7;
          background: #FFFFFF;
        }
        .subtype-card-top {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 8px;
        }
        .subtype-name {
          font-size: 15px;
          font-weight: 700;
          color: #0F172A !important;
        }
        .subtype-pki {
          font-size: 32px;
          font-weight: 800;
          font-family: var(--font-mono);
          color: #0F172A !important;
          line-height: 1.15;
          margin-top: 2px;
        }
        .subtype-ki {
          font-size: 14px;
          font-weight: 700;
          color: #0284C7 !important;
          font-family: var(--font-mono);
        }
        .subtype-ci {
          font-size: 12.5px;
          color: #64748B !important;
          font-family: var(--font-mono);
        }
        .subtype-footer {
          margin-top: 8px;
          padding-top: 8px;
          border-top: 1px solid #E2E8F0;
        }
        .exp-pill {
          display: inline-flex;
          align-items: center;
          padding: 3px 10px;
          border-radius: 6px;
          font-size: 12px;
          font-weight: 700;
          font-family: var(--font-mono);
          background: #ECFDF5;
          color: #065F46 !important;
          border: 1px solid #A7F3D0;
        }
        .exp-pill-muted {
          background: #F8FAFC;
          color: #64748B !important;
          border: 1px solid #E2E8F0;
        }
        .badge {
          display: inline-flex;
          align-items: center;
          padding: 3px 10px;
          border-radius: 999px;
          font-size: 12px;
          font-weight: 700;
          border: 1px solid #E2E8F0;
          background: #F8FAFC;
          color: #334155 !important;
        }
        .badge-sky {
          background: #E0F2FE;
          border-color: #BAE6FD;
          color: #0369A1 !important;
        }
        .badge-emerald {
          background: #ECFDF5;
          border-color: #A7F3D0;
          color: #065F46 !important;
        }
        .badge-amber {
          background: #FEF3C7;
          border-color: #FDE68A;
          color: #92400E !important;
        }
        .badge-rose {
          background: #FFE4E6;
          border-color: #FECDD3;
          color: #9F1239 !important;
        }
        .badge-muted {
          background: #F1F5F9;
          border-color: #CBD5E1;
          color: #475569 !important;
        }
        .kv-list {
          display: flex;
          flex-direction: column;
          gap: 10px;
        }
        .kv-row {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 14px;
          padding-bottom: 8px;
          border-bottom: 1px solid #E2E8F0;
        }
        .kv-row:last-child {
          border-bottom: none;
          padding-bottom: 0;
        }
        .kv-key {
          font-size: 13.5px;
          font-weight: 700;
          color: #0F172A !important;
        }
        .kv-val {
          font-size: 13.5px;
          color: #334155 !important;
          text-align: right;
          word-break: break-word;
        }
        .table-wrap {
          overflow-x: auto;
          border-radius: 10px;
          border: 1px solid #E2E8F0;
        }
        .data-table {
          width: 100%;
          border-collapse: collapse;
          font-size: 13.5px;
          background: #FFFFFF;
        }
        .data-table th {
          background: #F8FAFC;
          color: #0F172A !important;
          font-weight: 700;
          text-align: left;
          padding: 10px 12px;
          border-bottom: 1px solid #E2E8F0;
          white-space: nowrap;
        }
        .data-table td {
          padding: 9px 12px;
          border-bottom: 1px solid #E2E8F0;
          background: #FFFFFF;
          color: #334155 !important;
          vertical-align: middle;
        }
        .kpi-grid {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
          gap: 14px;
          margin-bottom: 20px;
        }
        .kpi-card {
          background: #FFFFFF;
          border: 1px solid #E2E8F0;
          border-radius: 12px;
          box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
          padding: 15px 17px;
        }
        .kpi-label {
          font-size: 11.5px;
          font-weight: 700;
          color: #64748B !important;
          text-transform: uppercase;
          letter-spacing: 0.04em;
        }
        .kpi-value {
          font-size: 22px;
          font-weight: 800;
          color: #0F172A !important;
          margin-top: 5px;
          font-family: var(--font-mono);
        }
        .kpi-sub {
          font-size: 12.5px;
          color: #64748B !important;
          margin-top: 3px;
        }
        .caveat-banner {
          background: #FFFBEB;
          border: 1px solid #FDE68A;
          color: #92400E !important;
          padding: 12px 16px;
          border-radius: 10px;
          margin-bottom: 18px;
          font-size: 13.5px;
        }
        .status-banner-light {
          margin-top: 10px;
          padding: 10px 14px;
          border-radius: 10px;
          font-size: 13.5px;
          font-weight: 600;
          border: 1px solid #BAE6FD;
          background: #F0F9FF;
          color: #0369A1 !important;
        }
        .status-banner-light.error {
          border-color: #FECDD3;
          background: #FFF1F2;
          color: #9F1239 !important;
        }
        .mpo-bars {
          display: grid;
          grid-template-columns: repeat(2, 1fr);
          gap: 10px 14px;
          margin-top: 14px;
        }
        .mpo-bar-item {
          display: flex;
          flex-direction: column;
          gap: 4px;
        }
        .mpo-bar-head {
          display: flex;
          justify-content: space-between;
          font-size: 12.5px;
          color: #334155 !important;
        }
        .mpo-bar-track {
          height: 8px;
          background: #F1F5F9;
          border-radius: 999px;
          overflow: hidden;
          border: 1px solid #E2E8F0;
        }
        .mpo-bar-fill {
          height: 100%;
          background: #0284C7;
          border-radius: 999px;
        }
        .neighbors-grid {
          display: grid;
          grid-template-columns: repeat(auto-fill, minmax(230px, 1fr));
          gap: 14px;
        }
        .neighbor-card {
          background: #FFFFFF;
          border: 1px solid #E2E8F0;
          border-radius: 12px;
          box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
          padding: 12px;
          display: flex;
          flex-direction: column;
          gap: 8px;
        }
        .neighbor-svg {
          background: #FFFFFF;
          border: 1px solid #E2E8F0;
          border-radius: 8px;
          padding: 6px;
          display: flex;
          align-items: center;
          justify-content: center;
          min-height: 140px;
        }
        .neighbor-svg svg {
          max-width: 100%;
          height: auto;
        }
        .neighbor-meta {
          display: flex;
          justify-content: space-between;
          align-items: center;
          font-size: 12.5px;
          font-family: var(--font-mono);
          color: #334155 !important;
        }
        .neighbor-smiles {
          font-family: var(--font-mono);
          font-size: 11.5px;
          color: #64748B !important;
          overflow: hidden;
          text-overflow: ellipsis;
          white-space: nowrap;
        }
        .cheat-row {
          display: flex;
          align-items: flex-start;
          gap: 12px;
          padding: 10px 14px;
          background: #F8FAFC;
          border: 1px solid #E2E8F0;
          border-radius: 10px;
          margin-bottom: 8px;
        }
        .cheat-num {
          flex-shrink: 0;
          width: 26px;
          height: 26px;
          border-radius: 999px;
          background: #E0F2FE;
          border: 1px solid #BAE6FD;
          color: #0369A1 !important;
          font-weight: 800;
          font-size: 13px;
          display: flex;
          align-items: center;
          justify-content: center;
        }
        .cheat-text {
          font-size: 13.5px;
          color: #334155 !important;
          line-height: 1.45;
        }
        .app-footer-light {
          margin-top: 32px;
          background: #FFFFFF;
          border: 1px solid #E2E8F0;
          border-radius: 12px;
          box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
          padding: 14px 20px;
          color: #64748B !important;
          font-size: 12.5px;
          display: flex;
          justify-content: space-between;
          gap: 12px;
          flex-wrap: wrap;
        }
        .app-footer-light span {
          color: #64748B !important;
        }
        .app-footer-light .footer-accent {
          color: #0284C7 !important;
          font-weight: 700;
        }
        div[data-testid="stTabs"] [data-baseweb="tab-list"] {
          gap: 6px !important;
          padding: 6px 10px !important;
          margin-bottom: 14px !important;
          background: #FFFFFF !important;
          border-radius: 12px !important;
          border: 1px solid #E2E8F0 !important;
          box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04) !important;
        }
        div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
        div[data-testid="stTabs"] [data-baseweb="tab-border"] {
          display: none !important;
          background-color: transparent !important;
          height: 0px !important;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"] {
          position: relative !important;
          background: transparent !important;
          color: #475569 !important;
          border: none !important;
          border-bottom: 2px solid transparent !important;
          border-radius: 8px !important;
          padding: 8px 16px !important;
          height: auto !important;
          font-weight: 600 !important;
          margin: 0 !important;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"]:hover {
          background: #F8FAFC !important;
          color: #0F172A !important;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
          background: #E0F2FE !important;
          color: #0369A1 !important;
          border-bottom: 2px solid #0284C7 !important;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"] p {
          color: inherit !important;
          font-size: 13.5px !important;
          font-weight: 700 !important;
          margin: 0 !important;
        }
        div[data-testid="stTextInput"] input,
        div[data-testid="stTextArea"] textarea,
        div[data-baseweb="select"] > div {
          background-color: #FFFFFF !important;
          color: #0F172A !important;
          border: 1px solid #E2E8F0 !important;
          border-radius: 8px !important;
        }
        div[data-testid="stExpander"] details {
          background: #FFFFFF !important;
          border: 1px solid #E2E8F0 !important;
          border-radius: 12px !important;
          box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04) !important;
        }
        div[data-testid="stExpander"] summary {
          color: #0F172A !important;
          font-weight: 700 !important;
        }
        div[data-testid="stButton"] button,
        div[data-testid="stDownloadButton"] button,
        div.stButton > button,
        div.stDownloadButton > button {
          background-color: #0284C7 !important;
          color: #FFFFFF !important;
          border: none !important;
          border-radius: 8px !important;
          font-weight: 600 !important;
          box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08) !important;
        }
        div[data-testid="stButton"] button *,
        div[data-testid="stDownloadButton"] button *,
        div.stButton > button *,
        div.stDownloadButton > button * {
          color: #FFFFFF !important;
        }
        div[data-testid="stButton"] button:hover,
        div[data-testid="stDownloadButton"] button:hover,
        div.stButton > button:hover,
        div.stDownloadButton > button:focus,
        div[data-testid="stButton"] button:focus,
        div[data-testid="stDownloadButton"] button:focus,
        div.stButton > button:focus {
          background-color: #0369A1 !important;
          color: #FFFFFF !important;
          border: none !important;
        }
        /* Platform Guide & Scientific Workflow Modal Hub */
        div[data-testid="stDialog"] div[role="dialog"] {
          width: 85vw !important;
          max-width: 1100px !important;
          max-height: 82vh !important;
          background: #FFFFFF !important;
          border: 1px solid #E2E8F0 !important;
          border-radius: 14px !important;
        }
        div[data-testid="stDialog"] div[role="dialog"] > div:last-child {
          max-height: calc(82vh - 58px) !important;
          overflow-y: auto !important;
        }
        div[data-testid="stDialog"] div[role="radiogroup"] {
          display: flex !important;
          flex-direction: column !important;
          gap: 6px !important;
          background: #F8FAFC !important;
          border: 1px solid #E2E8F0 !important;
          border-radius: 10px !important;
          padding: 10px !important;
        }
        div[data-testid="stDialog"] div[role="radiogroup"] label {
          width: 100% !important;
          margin: 0 !important;
          padding: 9px 12px !important;
          border-radius: 8px !important;
          border-left: 3px solid transparent !important;
          background: transparent !important;
          transition: background-color 0.15s ease;
        }
        div[data-testid="stDialog"] div[role="radiogroup"] label:hover {
          background: #E2E8F0 !important;
        }
        div[data-testid="stDialog"] div[role="radiogroup"] label:has(input:checked) {
          background: #E0F2FE !important;
          border-left: 3px solid #0284C7 !important;
        }
        div[data-testid="stDialog"] div[role="radiogroup"] label:has(input:checked) p {
          color: #0369A1 !important;
          font-weight: 700 !important;
        }
        div[data-testid="stDialog"] div[role="radiogroup"] label > div:first-child {
          display: none !important;
        }
        div[data-testid="stDialog"] div[role="radiogroup"] p {
          font-size: 13px !important;
          font-weight: 600 !important;
          color: #334155 !important;
          margin: 0 !important;
        }
        .guide-subtitle {
          font-size: 13.5px;
          color: #475569 !important;
          margin: -4px 0 14px;
          padding-bottom: 12px;
          border-bottom: 1px solid #E2E8F0;
        }
        .guide-pane-h3 {
          margin: 0 0 8px !important;
          font-size: 17px !important;
          font-weight: 800 !important;
          color: #0F172A !important;
        }
        .guide-pane-h4 {
          margin: 16px 0 8px !important;
          font-size: 14px !important;
          font-weight: 700 !important;
          color: #0F172A !important;
          text-transform: uppercase;
          letter-spacing: 0.03em;
        }
        .guide-prose {
          font-size: 13.5px;
          line-height: 1.55;
          color: #334155 !important;
          margin: 0 0 12px;
        }
        .guide-flow-grid {
          display: grid;
          grid-template-columns: 1fr auto 1fr auto 1fr;
          align-items: stretch;
          gap: 8px;
          margin: 12px 0 16px;
        }
        .guide-step-card {
          background: #F8FAFC;
          border: 1px solid #E2E8F0;
          border-radius: 10px;
          padding: 12px 13px;
        }
        .guide-step-head {
          display: flex;
          align-items: center;
          gap: 8px;
          font-size: 13px;
          font-weight: 700;
          color: #0F172A !important;
          margin-bottom: 5px;
        }
        .guide-step-body {
          font-size: 12.5px;
          line-height: 1.45;
          color: #475569 !important;
        }
        .guide-arrow {
          display: flex;
          align-items: center;
          justify-content: center;
          color: #0284C7 !important;
          font-weight: 800;
          font-size: 18px;
        }
        .guide-table {
          width: 100%;
          border-collapse: collapse;
          font-size: 13px;
          border: 1px solid #E2E8F0;
          border-radius: 8px;
          overflow: hidden;
          margin: 8px 0 14px;
        }
        .guide-table th {
          background: #F8FAFC;
          color: #0F172A !important;
          font-weight: 700;
          text-align: left;
          padding: 9px 11px;
          border-bottom: 1px solid #E2E8F0;
        }
        .guide-table td {
          padding: 9px 11px;
          border-bottom: 1px solid #E2E8F0;
          color: #334155 !important;
          vertical-align: top;
          line-height: 1.45;
        }
        .guide-table tr:last-child td {
          border-bottom: none;
        }
        .triage-pill {
          display: inline-block;
          padding: 2px 9px;
          border-radius: 999px;
          font-size: 11.5px;
          font-weight: 700;
          border: 1px solid transparent;
          white-space: nowrap;
        }
        .triage-go {
          background: #ECFDF5;
          border-color: #A7F3D0;
          color: #065F46 !important;
        }
        .triage-opt {
          background: #FEF3C7;
          border-color: #FDE68A;
          color: #92400E !important;
        }
        .triage-drop {
          background: #FFE4E6;
          border-color: #FECDD3;
          color: #9F1239 !important;
        }
        .guide-callout {
          background: #F0F9FF;
          border: 1px solid #BAE6FD;
          border-left: 4px solid #0284C7;
          border-radius: 8px;
          padding: 11px 14px;
          font-size: 13px;
          line-height: 1.5;
          color: #0F172A !important;
          margin: 12px 0;
        }
        .guide-callout.warn {
          background: #FFFBEB;
          border-color: #FDE68A;
          border-left-color: #D97706;
          color: #78350F !important;
        }
        .guide-svg-box {
          background: #F8FAFC;
          border: 1px solid #E2E8F0;
          border-radius: 10px;
          padding: 12px;
          margin: 10px 0 14px;
        }
        .model-card-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 10px;
          margin: 10px 0 14px;
        }
        .model-card-item {
          background: #F8FAFC;
          border: 1px solid #E2E8F0;
          border-radius: 8px;
          padding: 10px 12px;
        }
        .model-card-k {
          font-size: 11px;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.04em;
          color: #64748B !important;
          margin-bottom: 3px;
        }
        .model-card-v {
          font-size: 13px;
          color: #0F172A !important;
          line-height: 1.4;
        }
        @media (max-width: 1024px) {
          .subtype-cards-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
        }
        @media (max-width: 768px) {
          div[data-testid="stDialog"] div[role="dialog"] {
            width: 96vw !important;
          }
          div[data-testid="stDialog"] div[role="radiogroup"] {
            flex-direction: row !important;
            overflow-x: auto !important;
            flex-wrap: nowrap !important;
          }
          div[data-testid="stDialog"] div[role="radiogroup"] label {
            width: auto !important;
            white-space: nowrap !important;
            border-left: none !important;
            border-bottom: 3px solid transparent !important;
          }
          div[data-testid="stDialog"] div[role="radiogroup"] label:has(input:checked) {
            border-left: none !important;
            border-bottom: 3px solid #0284C7 !important;
          }
          .guide-flow-grid,
          .model-card-grid {
            grid-template-columns: 1fr;
          }
          .guide-arrow {
            transform: rotate(90deg);
          }
        }
        @media (max-width: 640px) {
          .subtype-cards-grid,
          .mpo-bars {
            grid-template-columns: 1fr;
          }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


_inject_light_css()

if "profiled_smiles" not in st.session_state:
    first_preset_key = next(iter(PRESETS.keys()))
    st.session_state["profiled_smiles"] = PRESETS[first_preset_key]["smiles"]
if "preset_select_widget" not in st.session_state:
    st.session_state["preset_select_widget"] = next(iter(PRESETS.keys()))
if "smiles_input_widget" not in st.session_state:
    st.session_state["smiles_input_widget"] = st.session_state["profiled_smiles"]
if "quick_tour_callout" not in st.session_state:
    st.session_state["quick_tour_callout"] = None
if "batch_text" not in st.session_state:
    st.session_state["batch_text"] = ""
if "batch_results" not in st.session_state:
    st.session_state["batch_results"] = None


def _std_smiles(raw: Optional[str]) -> Optional[str]:
    std = standardize_structure(raw) if isinstance(raw, str) else None
    return std["canonical_smiles"] if std is not None else None


def _apply_quick_tour(tour_key: str) -> None:
    cfg = QUICK_TOUR_EXAMPLES[tour_key]
    st.session_state["preset_select_widget"] = cfg["preset"]
    st.session_state["smiles_input_widget"] = cfg["smiles"]
    st.session_state["profiled_smiles"] = _std_smiles(cfg["smiles"]) or cfg["smiles"]
    st.session_state["quick_tour_callout"] = cfg["callout"]


_GUIDE_SECTIONS = [
    "Quickstart & Workflow",
    "Potency & Selectivity Triage",
    "Confidence (AD & Intervals) & SHAP",
    "3D Conformers & Receptor PDBs",
    "ADMET & Off-Target Safety",
    "Batch Specs & Model Card",
]


@st.dialog("Platform Guide & Scientific Workflow", width="large")
def _open_guide_modal() -> None:
    st.markdown(
        '<div class="guide-subtitle">Decision thresholds, model methodology, and interpretation guide for Adenosine Receptor (A1, A2A, A2B, A3) discovery</div>',
        unsafe_allow_html=True,
    )
    nav_col, content_col = st.columns([0.27, 0.73], gap="large")
    with nav_col:
        active_sec = st.radio(
            "Guide Navigation",
            options=_GUIDE_SECTIONS,
            index=0,
            key="guide_nav_section",
            label_visibility="collapsed",
        )

    with content_col:
        if active_sec == "Quickstart & Workflow":
            st.markdown(
                """
                <h3 class="guide-pane-h3">End-to-End Medicinal Chemistry Workflow</h3>
                <p class="guide-prose">Go from raw SMILES or library table to uncertainty-calibrated adenosine receptor hit triage in three steps.</p>
                <div class="guide-flow-grid">
                  <div class="guide-step-card">
                    <div class="guide-step-head">
                      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true"><rect x="3" y="4" width="18" height="16" rx="3" stroke="#0284C7" stroke-width="2"/><path d="M7 12h10M7 8h6M7 16h8" stroke="#0284C7" stroke-width="2" stroke-linecap="round"/></svg>
                      <span>1. Input &amp; Screen</span>
                    </div>
                    <div class="guide-step-body">Paste any canonical/isomeric SMILES, load a curated reference preset (e.g., <em>ZM241385</em>, <em>Caffeine</em>), or upload up to 250 compounds in Batch Screening.</div>
                  </div>
                  <div class="guide-arrow" aria-hidden="true">&#8594;</div>
                  <div class="guide-step-card">
                    <div class="guide-step-head">
                      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true"><polygon points="12,3 21,12 12,21 3,12" stroke="#0284C7" stroke-width="2" fill="#E0F2FE"/><circle cx="12" cy="12" r="2.5" fill="#0369A1"/></svg>
                      <span>2. Triage &amp; Validate</span>
                    </div>
                    <div class="guide-step-body">Check potency (<code>pKi &ge; 6.0</code>), inspect subtype selectivity on the 4-axis radar, verify per-subtype <code>Inside AD</code>, and inspect marginal/empirical 90% intervals (0/12 cells are decision-grade).</div>
                  </div>
                  <div class="guide-arrow" aria-hidden="true">&#8594;</div>
                  <div class="guide-step-card">
                    <div class="guide-step-head">
                      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M12 3l7 4v10l-7 4-7-4V7l7-4z" stroke="#0284C7" stroke-width="2"/><path d="M12 12l7-4M12 12v9M12 12L5 8" stroke="#0284C7" stroke-width="1.8"/></svg>
                      <span>3. Inspect &amp; Export</span>
                    </div>
                    <div class="guide-step-body">Review TreeSHAP drivers, inspect MMFF94 3D conformers alongside pre-cleaned GPCRdb <code>.pdb</code> receptors, and download ranked CSV or SDF hits.</div>
                  </div>
                </div>

                <h4 class="guide-pane-h4">Worked Benchmark Comparison: What Good vs. Bad Looks Like</h4>
                <table class="guide-table">
                  <thead>
                    <tr>
                      <th>Reference Ligand</th>
                      <th>Expected Profile</th>
                      <th>Radar &amp; CNS-MPO Signature</th>
                      <th>Triage Verdict</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td><strong>Caffeine</strong><br><span class="muted-note">Weak pan-antagonist</span></td>
                      <td>Predicted <code>pKi ~ 4.5 - 5.0</code> across all 4 subtypes (<code>Ki &gt; 10 &mu;M</code>)</td>
                      <td>Flat, compact polygon across A1/A2A/A2B/A3; high Pfizer CNS-MPO (&ge; 4.5)</td>
                      <td><span class="triage-pill triage-drop">Deprioritize</span><br><span class="muted-note">Too weak &amp; non-selective as a lead anchor</span></td>
                    </tr>
                    <tr>
                      <td><strong>ZM241385</strong><br><span class="muted-note">Selective A2A antagonist</span></td>
                      <td><code>A2A pKi &gt; 8.5</code> (sub-10 nM) with <code>&gt; 100x</code> selectivity over A1 and A3</td>
                      <td>Sharp radial spike toward Human A2A; strong subtype separation ratios</td>
                      <td><span class="triage-pill triage-go">Advance</span><br><span class="muted-note">Benchmark potency &amp; subtype selectivity</span></td>
                    </tr>
                  </tbody>
                </table>
                <div class="guide-callout"><strong>How to Act:</strong> Start with the worked presets (<em>Caffeine</em> vs. <em>ZM241385</em>) to calibrate your visual baseline before evaluating new synthetic analogs.</div>
                """,
                unsafe_allow_html=True,
            )

        elif active_sec == "Potency & Selectivity Triage":
            st.markdown(
                """
                <h3 class="guide-pane-h3">Potency Scale &amp; Subtype Selectivity Thresholds</h3>
                <p class="guide-prose">Affinities are predicted in logarithmic equilibrium units, <code>pKi = -log10(Ki in Molar)</code>. A value of <code>pKi &ge; 6.0</code> (<code>Ki &le; 1 &mu;M</code>) marks the standard primary screening hit cutoff, while <code>pKi &ge; 8.0</code> (<code>Ki &le; 10 nM</code>) reflects lead-like binding potency.</p>

                <table class="guide-table">
                  <thead>
                    <tr>
                      <th>Evaluation Axis</th>
                      <th><span class="triage-pill triage-go">Advance</span></th>
                      <th><span class="triage-pill triage-opt">Optimize</span></th>
                      <th><span class="triage-pill triage-drop">Deprioritize</span></th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td><strong>Primary Target Potency</strong></td>
                      <td><code>&ge; 7.5 pKi</code><br>(&le; 30 nM Ki)</td>
                      <td><code>6.0 - 7.4 pKi</code><br>(40 nM - 1 &mu;M Ki)</td>
                      <td><code>&lt; 6.0 pKi</code><br>(&gt; 1 &mu;M Ki)</td>
                    </tr>
                    <tr>
                      <td><strong>Subtype Selectivity</strong><br><span class="muted-note">(&Delta;pKi vs. closest off-target)</span></td>
                      <td><code>&ge; 1.5 log units</code><br>(&ge; 30-fold selectivity)</td>
                      <td><code>0.5 - 1.4 log units</code><br>(3- to 25-fold)</td>
                      <td><code>&lt; 0.5 log units</code><br>(Promiscuous profile)</td>
                    </tr>
                  </tbody>
                </table>

                <h4 class="guide-pane-h4">Visual Radar Interpretation Schematic</h4>
                <div class="guide-svg-box">
                  <svg viewBox="0 0 640 210" width="100%" height="auto" role="img" aria-label="Comparison between a selective spiked radar profile and a promiscuous broad radar profile">
                    <!-- Left: Selective Profile -->
                    <g transform="translate(155,105)">
                      <text x="0" y="-88" text-anchor="middle" font-size="12.5" font-weight="700" fill="#065F46">Selective Profile (Ideal A2A Spike)</text>
                      <polygon points="0,-60 60,0 0,60 -60,0" fill="none" stroke="#CBD5E1" stroke-width="1"/>
                      <polygon points="0,-35 35,0 0,35 -35,0" fill="none" stroke="#E2E8F0" stroke-width="1"/>
                      <line x1="0" y1="-65" x2="0" y2="65" stroke="#CBD5E1" stroke-width="1"/>
                      <line x1="-65" y1="0" x2="65" y2="0" stroke="#CBD5E1" stroke-width="1"/>
                      <polygon points="0,-16 58,0 0,18 -16,0" fill="rgba(5,150,105,0.22)" stroke="#059669" stroke-width="2.2"/>
                      <text x="0" y="-70" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155">A1</text>
                      <text x="76" y="4" text-anchor="start" font-size="10.5" font-weight="700" fill="#065F46">A2A</text>
                      <text x="0" y="79" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155">A2B</text>
                      <text x="-76" y="4" text-anchor="end" font-size="10.5" font-weight="700" fill="#334155">A3</text>
                    </g>
                    <line x1="320" y1="16" x2="320" y2="194" stroke="#E2E8F0" stroke-width="1.2" stroke-dasharray="4 4"/>
                    <!-- Right: Promiscuous Profile -->
                    <g transform="translate(485,105)">
                      <text x="0" y="-88" text-anchor="middle" font-size="12.5" font-weight="700" fill="#9F1239">Promiscuous Profile (Pan-Binding Risk)</text>
                      <polygon points="0,-60 60,0 0,60 -60,0" fill="none" stroke="#CBD5E1" stroke-width="1"/>
                      <polygon points="0,-35 35,0 0,35 -35,0" fill="none" stroke="#E2E8F0" stroke-width="1"/>
                      <line x1="0" y1="-65" x2="0" y2="65" stroke="#CBD5E1" stroke-width="1"/>
                      <line x1="-65" y1="0" x2="65" y2="0" stroke="#CBD5E1" stroke-width="1"/>
                      <polygon points="0,-48 50,0 0,44 -46,0" fill="rgba(225,29,72,0.18)" stroke="#E11D48" stroke-width="2.2"/>
                      <text x="0" y="-70" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155">A1</text>
                      <text x="76" y="4" text-anchor="start" font-size="10.5" font-weight="700" fill="#334155">A2A</text>
                      <text x="0" y="79" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155">A2B</text>
                      <text x="-76" y="4" text-anchor="end" font-size="10.5" font-weight="700" fill="#334155">A3</text>
                    </g>
                  </svg>
                </div>
                <div class="guide-callout"><strong>How to Act:</strong> Because A1/A3 (Gi/o) and A2A/A2B (Gs) drive opposing cAMP signals in heart, brain, and immune tissue, avoid broad pan-active scaffolds unless dual-target pharmacology (e.g., dual A2A/A2B blockade in oncology) is your explicit therapeutic objective.</div>
                """,
                unsafe_allow_html=True,
            )

        elif active_sec == "Confidence (AD & Intervals) & SHAP":
            st.markdown(
                """
                <h3 class="guide-pane-h3">Applicability Domain, Marginal/Empirical Intervals &amp; Explainability</h3>
                <p class="guide-prose">v3 is an <strong>honest development benchmark (0/12 decision-grade cells)</strong>, not a validated finite-sample conformal predictor. Per-subtype applicability domain and interval calibration tags guard against over-interpreting predictions.</p>

                <table class="guide-table">
                  <thead>
                    <tr>
                      <th>Reliability Regime</th>
                      <th>Observed Signal in App</th>
                      <th>Recommended Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td><span class="triage-pill triage-opt">In-AD Research Triage</span></td>
                      <td>Per-subtype <code>Inside AD</code> badge + inspect whether interval is <code>Marginal only</code> (A1, tail &ge;7.5: 81.7%) or <code>Empirical only</code> (A2A/A2B/A3, not conformal-valid)</td>
                      <td>Exploratory hypothesis only; verify experimentally before synthesis or screening decisions.</td>
                    </tr>
                    <tr>
                      <td><span class="triage-pill triage-drop">Novelty / Blocker Warning</span></td>
                      <td><code>Outside AD</code> pill, overlapping 90% intervals, or wide interval span</td>
                      <td>Out-of-distribution or statistically unseparated; do not treat point predictions as selective or low-risk.</td>
                    </tr>
                  </tbody>
                </table>

                <h4 class="guide-pane-h4">Interpreting TreeSHAP &amp; Nearest Analogs</h4>
                <p class="guide-prose"><strong>TreeSHAP</strong> explains the highest-weight active tree model (XGBoost or LightGBM, not the Ridge component). It is an additive statistical attribution tool rather than a physics-based binding free-energy calculation.</p>
                <div class="guide-callout"><strong>How to Act:</strong> Whenever a candidate triggers <code>Outside AD</code> or overlapping intervals, open the <strong>Nearest Training Analogs</strong> panel in the <em>Explainability &amp; Provenance</em> tab and verify whether closest chiral-Morgan neighbors in <code>train_fit</code> carry comparable measured potency.</div>
                """,
                unsafe_allow_html=True,
            )

        elif active_sec == "3D Conformers & Receptor PDBs":
            st.markdown(
                """
                <h3 class="guide-pane-h3">3D Ligand Conformers &amp; GPCRdb Receptor Catalog</h3>
                <table class="guide-table">
                  <thead>
                    <tr>
                      <th>Structural Asset</th>
                      <th>Generation &amp; Preparation Method</th>
                      <th>What It Shows (and Scope Limits)</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td><strong>Ligand 3D Conformers</strong><br><span class="muted-note">Exportable <code>.sdf</code> / <code>.pdb</code></span></td>
                      <td>RDKit ETKDGv3 distance-geometry embedding followed by <strong>MMFF94</strong> force-field minimization</td>
                      <td>Represents an <em>isolated low-energy ligand conformation</em> (useful for 3D shape, sterics, and intramolecular H-bonds). <strong>Not automatically docked</strong> into the receptor pocket.</td>
                    </tr>
                    <tr>
                      <td><strong>12 GPCRdb Receptor PDBs</strong><br><span class="muted-note">Bundled local offline catalog</span></td>
                      <td>Curated active (agonist/G-protein-coupled) and inactive (antagonist-bound) structures across A1, A2A, A2B, and A3; waters/salts stripped with standardized chains</td>
                      <td>Ready for direct download and immediate setup in external docking engines such as AutoDock Vina, Glide, or GNINA.</td>
                    </tr>
                  </tbody>
                </table>
                <div class="guide-callout warn"><strong>State Selection Tip:</strong> Always match the receptor conformational state to your desired pharmacology: dock agonists into <strong>Active</strong> structures (e.g., <code>6D9H</code> A1, <code>6GDG</code> A2A, <code>8HDO</code> A2B, <code>8X16</code> A3) and antagonists or inverse agonists into <strong>Inactive</strong> structures (e.g., <code>5N2S</code>/<code>5UEN</code> A1, <code>4EIY</code>/<code>5IU4</code> A2A, <code>9EHS</code> A3).</div>
                """,
                unsafe_allow_html=True,
            )

        elif active_sec == "ADMET & Off-Target Safety":
            st.markdown(
                """
                <h3 class="guide-pane-h3">Safety Liabilities &amp; Physicochemical Filtering (Rule-Based Heuristics)</h3>
                <p class="guide-prose"><strong>Heuristic caveat:</strong> CNS-MPO-like, Clark LogBB, A1 cardiac, and A3 mast-cell flags below are deterministic formulas or binding-pKi thresholds, <strong>not validated toxicity, BBB, or functional efficacy models</strong>. Binding pKi alone does not prove agonism or clinical toxicity.</p>
                <table class="guide-table">
                  <thead>
                    <tr>
                      <th>Checkpoint</th>
                      <th>Rule / Threshold</th>
                      <th>Context-Dependent Interpretation</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td><strong>Pfizer CNS-MPO</strong><br><span class="muted-note">(0 - 6 desirability scale)</span></td>
                      <td><code>&ge; 4.0</code> favors CNS entry<br><code>&lt; 3.0</code> low BBB penetration</td>
                      <td>Target <code>&ge; 4.0</code> for CNS programs (e.g., A2A antagonists in Parkinson's disease). Scores <code>&lt; 3.0</code> are acceptable and often preferred for <em>peripherally restricted</em> oncology or inflammation leads.</td>
                    </tr>
                    <tr>
                      <td><strong>Lipinski &amp; Veber</strong></td>
                      <td><code>MW &le; 500</code>, <code>cLogP &le; 5</code>, <code>HBD &le; 5</code>, <code>HBA &le; 10</code>, <code>TPSA &le; 140 A&sup2;</code>, <code>RotBonds &le; 10</code></td>
                      <td>Standard oral absorption and permeability gates flagging excessive size, polarity, or conformational flexibility early.</td>
                    </tr>
                    <tr>
                      <td><strong>PAINS Alerts</strong></td>
                      <td>RDKit PAINS A/B/C substructure screen</td>
                      <td>Flags reactive or assay-interfering motifs (rhodanines, quinones, catechols) prone to false biochemical hits.</td>
                    </tr>
                    <tr>
                      <td><strong>A1 Cardiac Flag</strong></td>
                      <td><code>A1 pKi &ge; 6.5</code> (moderate alert at <code>&ge; 6.0</code>; high at <code>&ge; 7.5</code>)</td>
                      <td>Warns of bradycardia, AV nodal block, or negative inotropy. Expected if A1 is your primary target, but a critical off-target liability for selective A2A/A2B/A3 programs.</td>
                    </tr>
                    <tr>
                      <td><strong>A3 Mast-Cell Flag</strong></td>
                      <td><code>A3 pKi &ge; 6.5</code></td>
                      <td>Warns of potential mast-cell degranulation and histamine release (species-dependent hypersensitivity risk).</td>
                    </tr>
                  </tbody>
                </table>
                <div class="guide-callout"><strong>How to Act:</strong> Evaluate flags relative to tissue localization: reject non-selective A1 potency in peripheral A2A/A2B series, and screen out PAINS alerts prior to compound purchase.</div>
                """,
                unsafe_allow_html=True,
            )

        elif active_sec == "Batch Specs & Model Card":
            st.markdown(
                """
                <h3 class="guide-pane-h3">Batch Virtual Screening Specifications</h3>
                <ul class="guide-prose" style="padding-left:18px; margin-bottom:10px;">
                  <li><strong>Supported Formats:</strong> <code>.csv</code>, <code>.smi</code> (plus <code>.tsv</code> / <code>.txt</code>), up to <strong>250 compounds</strong> per run.</li>
                  <li><strong>CSV Columns:</strong> Include a <code>SMILES</code> column (case-insensitive; common aliases and headerless files are also auto-detected via RDKit) and an optional <code>ID</code> or <code>Name</code> column.</li>
                  <li><strong>Preprocessing:</strong> Counterions and salts are stripped automatically (retaining the largest organic fragment), SMILES are canonicalized, and invalid rows are flagged inline without halting the batch.</li>
                </ul>
                """,
                unsafe_allow_html=True,
            )
            st.markdown('<div class="model-card-k">Sample CSV Snippet (Copyable)</div>', unsafe_allow_html=True)
            st.code(
                "ID,SMILES\n"
                "ZM241385,Nc1nc(NCCc2ccc(O)cc2)nc2nc(-c3ccco3)nn12\n"
                "Istradefylline,CCn1c(=O)c2c(nc(\\C=C\\c3ccc(OC)c(OC)c3)n2C)n(CC)c1=O\n"
                "Caffeine,Cn1cnc2c1c(=O)n(C)c(=O)n2C\n",
                language="csv",
            )
            st.markdown(
                """
                <h4 class="guide-pane-h4">Model &amp; Data Provenance Card</h4>
                <div class="model-card-grid">
                  <div class="model-card-item">
                    <div class="model-card-k">Training Corpus</div>
                    <div class="model-card-v">Curated ChEMBL &amp; GPCRdb human equilibrium binding assays (<code>Ki</code> / <code>Kd</code> converted to <code>pKi</code>; zero synthetic decoys)</div>
                  </div>
                  <div class="model-card-item">
                    <div class="model-card-k">Algorithms &amp; Uncertainty</div>
                    <div class="model-card-v">Active candidate families: Ridge, XGBoost, LightGBM (Random Forest weight = 0.0 on all binding subtypes). Intervals are marginal/empirical 90% only (0/12 decision-grade; A2A/A2B/A3 empirical_calibration_only, A1 tail &ge;7.5: 81.7%). Functional EC50/IC50 are direction unverified and excluded from ranking (5/8 abstained).</div>
                  </div>
                  <div class="model-card-item">
                    <div class="model-card-k">Validation Strategy</div>
                    <div class="model-card-v">Global connected-component split uniting tautomer-canonicalized InChIKey14 and Murcko scaffolds (0 overlap verified across 6 identity keys); 1,000x cluster bootstrap CIs and paired comparison vs 5-NN baseline (A2B inconclusive, p=0.197).</div>
                  </div>
                  <div class="model-card-item">
                    <div class="model-card-k">Research Use Disclaimer</div>
                    <div class="model-card-v">Predictions support medicinal chemistry triage and hypothesis prioritization; experimental binding/functional validation is required</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


hdr_c1, hdr_c2 = st.columns([4.5, 1.1])
with hdr_c1:
    st.markdown(
        """
        <div class="header-bar">
          <div class="brand-block">
            <div class="brand-mark">AR</div>
            <div>
              <h1 class="brand-title">Adenosine Receptor Profiler</h1>
              <p class="brand-subtitle">v3 Pure-Modality Research Platform (Human A1, A2A, A2B, A3 &middot; 0/12 Decision-Grade)</p>
            </div>
          </div>
          <span class="status-pill-light">Engine Online</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
with hdr_c2:
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    if st.button("Platform Guide & Help", type="secondary", width="stretch"):
        _open_guide_modal()

qt_lbl, qt_1, qt_2, qt_3 = st.columns([1.15, 1.35, 1.35, 1.35])
with qt_lbl:
    st.markdown('<div class="tour-label">Quick Tour: Try an Example</div>', unsafe_allow_html=True)
with qt_1:
    st.button(
        QUICK_TOUR_EXAMPLES["caffeine"]["button"],
        key="qt_caffeine",
        type="secondary",
        width="stretch",
        on_click=_apply_quick_tour,
        args=("caffeine",),
    )
with qt_2:
    st.button(
        QUICK_TOUR_EXAMPLES["regadenoson"]["button"],
        key="qt_regadenoson",
        type="secondary",
        width="stretch",
        on_click=_apply_quick_tour,
        args=("regadenoson",),
    )
with qt_3:
    st.button(
        QUICK_TOUR_EXAMPLES["ibuprofen"]["button"],
        key="qt_ibuprofen",
        type="secondary",
        width="stretch",
        on_click=_apply_quick_tour,
        args=("ibuprofen",),
    )

if st.session_state.get("quick_tour_callout"):
    st.markdown(
        f'<div class="tour-callout"><strong>Quick Tour Note:</strong> {_esc(st.session_state["quick_tour_callout"])}</div>',
        unsafe_allow_html=True,
    )

ws_single, ws_batch, ws_bench = st.tabs([
    "Single Molecule Profiler",
    "Batch Virtual Screening",
    "Model Benchmarks",
])

with ws_single:
    preset_options = ["Custom SMILES Input"] + list(PRESETS.keys())

    def _on_preset_change() -> None:
        sel = st.session_state["preset_select_widget"]
        if sel != "Custom SMILES Input" and sel in PRESETS:
            st.session_state["smiles_input_widget"] = PRESETS[sel]["smiles"]

    def _on_smiles_change() -> None:
        raw_val = st.session_state["smiles_input_widget"].strip()
        canon_typed = canonicalize(raw_val) if raw_val else None
        matched_preset = "Custom SMILES Input"
        for k, v in PRESETS.items():
            if v["smiles"] == raw_val or (canon_typed is not None and canonicalize(v["smiles"]) == canon_typed):
                matched_preset = k
                break
        st.session_state["preset_select_widget"] = matched_preset

    cur_preset_sel = st.session_state.get("preset_select_widget", "Custom SMILES Input")
    preset_tooltip = (
        PRESETS[cur_preset_sel]["name"]
        if cur_preset_sel in PRESETS
        else "Choose one of 12 curated reference adenosine ligands or type a custom SMILES string."
    )

    threshold = 6.0
    hero_left, hero_right = st.columns([1.4, 1.0], gap="large")

    with hero_left:
        st.selectbox(
            "Reference Ligand Preset",
            options=preset_options,
            format_func=lambda k: PRESETS[k].get("label", PRESETS[k]["name"]) if k in PRESETS else k,
            help=preset_tooltip,
            key="preset_select_widget",
            on_change=_on_preset_change,
        )
        smiles_raw = st.text_input(
            "Canonical or Isomeric SMILES",
            key="smiles_input_widget",
            on_change=_on_smiles_change,
            help="Paste any valid SMILES string; salts are stripped and structures canonicalized automatically by RDKit.",
            placeholder="Enter SMILES string and click Profile Molecule...",
        )
        run_profile = st.button("Profile Molecule", type="primary", width="stretch")

        pending_raw = smiles_raw.strip()
        if run_profile:
            std_check = _std_smiles(pending_raw)
            if not std_check:
                st.session_state["profiled_smiles"] = ""
                st.session_state["quick_tour_callout"] = None
                st.markdown(
                    '<div class="status-banner-light error">Invalid SMILES string. Please enter a chemically valid structure and click Profile Molecule.</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.session_state["profiled_smiles"] = std_check
                st.session_state["quick_tour_callout"] = None
        elif pending_raw:
            std_pending = _std_smiles(pending_raw)
            if std_pending != st.session_state["profiled_smiles"]:
                st.markdown(
                    '<div class="status-banner-light">SMILES updated in input box. Click <strong>Profile Molecule</strong> to run predictions on this structure.</div>',
                    unsafe_allow_html=True,
                )

    target_smiles = _std_smiles(st.session_state["profiled_smiles"])
    data: Optional[Dict[str, Any]] = None
    if target_smiles:
        data = _cached_predict_bundle(target_smiles, threshold)

    with hero_right:
        if data is not None:
            svg_hero = data.get("svg_2d") or '<div class="muted-note">2D SVG unavailable</div>'
            desc_hero = data.get("descriptors", {})
            ad_hero = data.get("applicability_domain", {})
            ad_pill_text, ad_pill_cls = _ad_pill_meta(ad_hero)
            st.markdown(
                f"""
                <div class="svg-stage-light">{svg_hero}</div>
                <div class="pill-strip">
                  <span class="prop-pill">MW: <strong>{_fmt_num(desc_hero.get("MW"), 1)} Da</strong></span>
                  <span class="prop-pill">LogP: <strong>{_fmt_num(desc_hero.get("LogP"), 2)}</strong></span>
                  <span class="prop-pill">TPSA: <strong>{_fmt_num(desc_hero.get("TPSA"), 1)} &Aring;&sup2;</strong></span>
                  <span class="badge {ad_pill_cls}">{_esc(ad_pill_text)}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="svg-stage-light"><span class="muted-note">Enter a valid SMILES to preview 2D structure.</span></div>',
                unsafe_allow_html=True,
            )

    if data is None:
        st.markdown(
            '<div class="status-banner-light error">Invalid SMILES string. Please enter a chemically valid structure or choose a preset.</div>',
            unsafe_allow_html=True,
        )
    else:
        preds = data.get("predictions", {})
        cons = preds.get("Consensus", {})
        db_val = data.get("db_value") or {}
        in_db = bool(data.get("in_database"))
        db_status = data.get("db_status", "de_novo")
        desc = data.get("descriptors", {})
        ad = data.get("applicability_domain", {})
        ivs_cons = data.get("intervals", {}).get("Consensus", {})
        ki_map = data.get("ki_values", {})
        hits_set = set(data.get("target_hits") or [])

        sub_ov, sub_struct, sub_eff, sub_shap = st.tabs([
            "Potency & Selectivity",
            "3D Structures (Ligand & GPCRdb)",
            "ADMET, Efficacy & Safety",
            "Explainability & Provenance",
        ])

        with sub_ov:
            st.markdown(
                """
                <div class="caveat-banner">
                  <strong>Research-Only v3 Status (0/12 Decision-Grade Cells):</strong> All 90% intervals are
                  <strong>marginal only</strong> (tail under-coverage remains on A1 &ge;7.5, A2B &lt;6.0, A3 &lt;6.0).
                  Cells with 2-DOF recalibration (A2A, A2B, A3) are <strong>empirical calibration only</strong>, not
                  finite-sample conformal guarantees. Functional tasks are <strong>direction unverified</strong>;
                  5/8 functional cells abstain (including A2B EC50, which fails utility vs 5-NN).
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.subheader(
                "Multi-Target Equilibrium Binding Profile (Not Decision-Grade)",
                help=f"{HELP_PKI}  |  {HELP_INTERVALS}",
            )
            b_cells = data.get("binding_cells") or {}
            ad_map_cards = data.get("applicability_domain_by_subtype") or {}
            cards_html = []
            for st_name in SUBTYPES:
                is_best = data.get("best_target") == st_name
                is_hit = st_name in hits_set
                iv_obj = ivs_cons.get(st_name) or {}
                b_cell = b_cells.get(st_name) or {}
                ad_st = ad_map_cards.get(st_name) or {}
                low_b, high_b, w_b = _extract_interval_bounds(iv_obj, float(cons.get(st_name, 0.0)))
                ki_disp = _extract_ki_display(ki_map.get(st_name))
                claim_lbl = "Empirical 90% CI" if "empirical" in str(b_cell.get("calibration_claim", "")) else "Marginal 90% CI"
                dist_lbl = "Active" if b_cell.get("distance_scaling_active") else "Off"
                if is_best and is_hit:
                    badge_html = '<span class="badge badge-sky">Primary Hit</span>'
                elif is_hit:
                    badge_html = '<span class="badge badge-emerald">Active Hit</span>'
                elif not ad_st.get("in_domain", True):
                    badge_html = '<span class="badge badge-amber">Outside AD</span>'
                else:
                    badge_html = '<span class="badge badge-muted">Inactive</span>'

                exp_v = db_val.get(st_name) if in_db else None
                if exp_v is not None:
                    footer_badge = f'<span class="exp-pill">Exp. pKi: {_fmt_num(exp_v, 2)}</span>'
                else:
                    footer_badge = '<span class="exp-pill exp-pill-muted">Not assayed</span>'

                cards_html.append(
                    f'<div class="subtype-card {"primary-hit" if is_best and is_hit else ""}">'
                    f'<div class="subtype-card-top"><span class="subtype-name">Human {st_name}</span>{badge_html}</div>'
                    f'<div class="subtype-pki">{_fmt_num(cons.get(st_name), 2)}</div>'
                    f'<div class="subtype-ki">Est. Ki: {_esc(ki_disp)}</div>'
                    f'<div class="subtype-ci">{claim_lbl}: [{_fmt_num(low_b, 2)}, {_fmt_num(high_b, 2)}] (w={_fmt_num(w_b, 2)})</div>'
                    f'<div class="subtype-ci">Sim: {_fmt_num(ad_st.get("tanimoto_max"), 3)} | Dist scale: {dist_lbl}</div>'
                    f'<div class="subtype-footer">{footer_badge}</div>'
                    f"</div>"
                )
            st.markdown(f'<div class="subtype-cards-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)

            spec = data.get("selectivity_spectrum") or {}
            vis_left, vis_right = st.columns([1.15, 1.0], gap="large")
            with vis_left:
                st.markdown(
                    f"""
                    <div class="sci-card" style="margin-bottom:8px; padding: 12px 18px;">
                      <div class="sci-card-header" style="margin-bottom:0;">
                        <h2 class="sci-card-title">4-Subtype Selectivity Polygon</h2>
                        <span class="badge badge-sky">{_esc(spec.get("classification", "N/A"))}</span>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                theta = SUBTYPES + [SUBTYPES[0]]
                r_vals = [float(cons.get(s, 0.0)) for s in SUBTYPES]
                fig_radar = go.Figure()
                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=r_vals + [r_vals[0]],
                        theta=theta,
                        fill="toself",
                        fillcolor="rgba(2, 132, 199, 0.16)",
                        line=dict(color="#0284C7", width=2.5),
                        marker=dict(color="#0369A1", size=7),
                        name="Consensus pKi",
                        hovertemplate="<b>%{theta}</b><br>Predicted pKi: %{r:.2f}<extra></extra>",
                    )
                )
                if in_db and any(db_val.get(s) is not None for s in SUBTYPES):
                    exp_r = [float(db_val[s]) if db_val.get(s) is not None else None for s in SUBTYPES]
                    fig_radar.add_trace(
                        go.Scatterpolar(
                            r=exp_r + [exp_r[0]],
                            theta=theta,
                            mode="lines+markers",
                            line=dict(color="#059669", width=2.5, dash="dot"),
                            marker=dict(color="#047857", size=8),
                            name="Experimental pKi",
                            hovertemplate="<b>%{theta}</b><br>Experimental pKi: %{r:.2f}<extra></extra>",
                        )
                    )
                fig_radar.update_layout(
                    **PLOTLY_LIGHT_LAYOUT,
                    height=355,
                    polar=dict(
                        bgcolor="#FFFFFF",
                        radialaxis=dict(visible=True, range=[3.5, 10.5], gridcolor="#E2E8F0", tickfont=dict(color="#475569")),
                        angularaxis=dict(gridcolor="#E2E8F0", tickfont=dict(color="#0F172A", size=13)),
                    ),
                    legend=dict(orientation="h", y=-0.12, x=0.5, xanchor="center"),
                )
                st.plotly_chart(fig_radar, width="stretch")

            with vis_right:
                ranked_list = spec.get("rank_hierarchy")
                if not isinstance(ranked_list, list):
                    ranked_list = sorted(SUBTYPES, key=lambda s: float(cons.get(s, 0.0)), reverse=True)
                rank_rows = []
                for idx_r, st_name in enumerate(ranked_list, start=1):
                    iv_obj = ivs_cons.get(st_name) or {}
                    lo, up, _ = _extract_interval_bounds(iv_obj, float(cons.get(st_name, 0.0)))
                    claim_raw = str((spec.get("calibration_claims_by_subtype") or {}).get(st_name) or iv_obj.get("claim_scope") or "")
                    claim_lbl = "Empirical only (not conformal)" if "empirical" in claim_raw else "Marginal only (tail <85%)"
                    rank_rows.append(
                        f"<tr><td class='mono'>#{idx_r}</td><td><strong>Human {st_name}</strong></td>"
                        f"<td class='mono'>{_fmt_num(cons.get(st_name), 3)}</td>"
                        f"<td class='mono'>{_esc(_extract_ki_display(ki_map.get(st_name)))}</td>"
                        f"<td class='mono'>[{_fmt_num(lo, 2)}, {_fmt_num(up, 2)}] <span class='muted-note'>({claim_lbl})</span></td></tr>"
                    )
                sel_note = _esc(spec.get("interval_calibration_note") or "Marginal 90% intervals only.")
                st.markdown(
                    f"""
                    <div class="sci-card">
                      <div class="sci-card-header"><h2 class="sci-card-title">Rank-Ordered Subtype Hierarchy</h2></div>
                      <div class="table-wrap">
                        <table class="data-table">
                          <thead><tr><th>Rank</th><th>Subtype</th><th>Consensus pKi</th><th>Est. Ki</th><th>90% CI</th></tr></thead>
                          <tbody>{"".join(rank_rows)}</tbody>
                        </table>
                      </div>
                      <p class="muted-note" style="margin-top:8px;">{sel_note}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.subheader("Applicability Domain (OECD Principle 3)", help=HELP_AD)
                violations = ad.get("property_violations") or ad.get("violations") or []
                ad_status = ad.get("status") or ad.get("domain_status") or "Unknown"
                best_t = data.get("best_target") or "None (Inactive / Outside AD)"
                best_disp = f"Human {best_t}" if best_t in SUBTYPES else best_t
                ad_map_all = data.get("applicability_domain_by_subtype") or {}
                ad_strip = " | ".join(
                    f"{s}: {'In' if (ad_map_all.get(s) or {}).get('in_domain') else 'Out'} ({_fmt_num((ad_map_all.get(s) or {}).get('tanimoto_max'), 3)})"
                    for s in SUBTYPES
                )
                ad_caveat = ad.get("ad_calibration_caveat") or "Thresholds calibrated on train_calib; move to train_fit OOF in v4."
                st.markdown(
                    f"""
                    <div class="sci-card">
                      <div class="sci-card-header">
                        <span class="badge {_badge_class(ad_status)}">{_esc(ad_status)}</span>
                        <span class="muted-note mono">Primary Target: <strong>{_esc(best_disp)}</strong></span>
                      </div>
                      <div class="kv-list">
                        <div class="kv-row"><span class="kv-key">Per-Subtype AD (train_fit)</span><span class="kv-val mono">{_esc(ad_strip)}</span></div>
                        <div class="kv-row"><span class="kv-key">Primary Max Tanimoto</span><span class="kv-val mono">{_fmt_num(ad.get("tanimoto_max"), 3)}</span></div>
                        <div class="kv-row"><span class="kv-key">In Applicability Domain</span><span class="kv-val">{_esc(ad.get("in_domain_label") or ("Yes" if ad.get("in_domain") else "No"))}</span></div>
                        <div class="kv-row"><span class="kv-key">AD Calibration Caveat</span><span class="kv-val">{_esc(ad_caveat)}</span></div>
                        <div class="kv-row"><span class="kv-key">Property Gate Violations</span><span class="kv-val">{_esc("; ".join(violations)) if violations else "None"}</span></div>
                        <div class="kv-row"><span class="kv-key">Run ID / Schema</span><span class="kv-val mono">{_esc(data.get("run_id", "N/A"))} (v{_esc(data.get("api_schema_version", APP_VERSION))})</span></div>
                        <div class="kv-row"><span class="kv-key">Canonical SMILES</span><span class="kv-val mono">{_esc(data.get("smiles"))}</span></div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.download_button(
                    "Download Full JSON Report",
                    data=json.dumps(data, indent=2),
                    file_name="adenosine_profile_report.json",
                    mime="application/json",
                )

            def _build_model_table_html(preds_map: Dict[str, Any], ivs_map: Dict[str, Any], exp_flag: bool, exp_vals: Dict[str, Any], exp_label: str, exp_badge_cls: str) -> str:
                specs = [
                    ("Consensus prediction (not decision-grade)", "Consensus", True),
                    ("Ridge (Linear Candidate)", "Ridge", False),
                    ("XGBoost (Active Where Wt > 0)", "XGBoost", False),
                    ("LightGBM (Active Where Wt > 0)", "LightGBM", False),
                ]
                rows_str = ""
                if exp_flag and exp_vals:
                    cells = "".join(
                        f'<td class="mono"><span class="badge {exp_badge_cls}">{_fmt_num(exp_vals.get(s), 2)}</span></td>'
                        if exp_vals.get(s) is not None
                        else '<td class="mono muted-note">--</td>'
                        for s in SUBTYPES
                    )
                    rows_str += f'<tr><td><span class="badge {exp_badge_cls}">{_esc(exp_label)}</span></td>{cells}</tr>'
                for label, key, hi in specs:
                    mp = preds_map.get(key) or {}
                    mi = ivs_map.get(key) or {}
                    cells = ""
                    for s in SUBTYPES:
                        val = mp.get(s)
                        if val is None:
                            cells += '<td class="mono muted-note">-- (0.0 wt)</td>'
                        else:
                            v_fmt = f"<strong>{_fmt_num(val, 3)}</strong>" if hi else _fmt_num(val, 3)
                            if key == "Consensus" and mi.get(s):
                                lo, up, _ = _extract_interval_bounds(mi.get(s), float(val))
                                cells += f'<td class="mono">{v_fmt} <span class="muted-note">[{_fmt_num(lo, 2)}, {_fmt_num(up, 2)}]</span></td>'
                            else:
                                cells += f'<td class="mono">{v_fmt}</td>'
                    lbl_fmt = f"<strong>{label}</strong>" if hi else label
                    rows_str += f"<tr><td>{lbl_fmt}</td>{cells}</tr>"
                return rows_str

            def _fmt_func_status(raw_status: Any) -> str:
                s = str(raw_status or "")
                mapping = {
                    "abstain_fails_utility_vs_baseline": "Abstained (Fails Utility vs 5-NN)",
                    "abstain_insufficient_validated_data": "Abstained (Insufficient Data)",
                    "experimental_not_decision_grade": "Experimental (Direction Unverified)",
                }
                return mapping.get(s, s.replace("_", " ").strip().title())

            def _fmt_conf_tier(raw_tier: Any) -> str:
                t = str(raw_tier or "")
                mapping = {
                    "high_ge_70pct": "High conf. (>=70% verified)",
                    "moderate_50_to_70pct": "Moderate conf. (50-70% verified)",
                    "low_confidence_unverified_offline": "Low conf. (<50% verified offline)",
                }
                return mapping.get(t, t.replace("_", " ").strip())

            def _fmt_abstain_reason(raw_status: Any, raw_reason: Any) -> str:
                r = str(raw_reason or "")
                st_key = str(raw_status or "")
                if st_key == "abstain_fails_utility_vs_baseline" or "fails_utility_vs_5nn_baseline" in r:
                    import re as _re
                    m = _re.search(r"dR2_(-?\d+\.\d+)", r)
                    dr2_txt = f"dR2 = {m.group(1)}" if m else "dR2 < 0"
                    return f"Worse than 5-NN baseline ({dr2_txt}); small calibration set"
                if "calib_mae_not_better_than_baseline" in r:
                    return "Calibration MAE did not beat mean baseline"
                if "insufficient_sample_size" in r:
                    return "Insufficient calibration/test sample size"
                return r.replace("_", " ").strip() or "Insufficient validated data"

            def _build_func_rows_html(task_obj: Dict[str, Any]) -> str:
                cmap = task_obj.get("cells") or {}
                out_rows = []
                for s in SUBTYPES:
                    c = cmap.get(s) or {"abstained": True, "status": "abstain_insufficient_validated_data", "reason": "insufficient_sample_size"}
                    conf_disp = _fmt_conf_tier(c.get("confidence_tier"))
                    if c.get("abstained"):
                        st_disp = _fmt_func_status(c.get("status"))
                        rsn_disp = _fmt_abstain_reason(c.get("status"), c.get("reason"))
                        out_rows.append(
                            f"<tr><td><strong>Human {s}</strong></td>"
                            f"<td><span class='badge badge-amber'>{_esc(st_disp)}</span></td>"
                            f"<td class='muted-note'>Abstained (excluded from ranking)</td>"
                            f"<td class='muted-note'>{_esc(rsn_disp)}</td>"
                            f"<td class='muted-note'>{_esc(conf_disp)}</td></tr>"
                        )
                    else:
                        iv = c.get("interval_90") or {}
                        ad_f = c.get("applicability_domain") or {}
                        claim_tag = "Empirical only" if "empirical" in str(c.get("calibration_claim", "")).lower() else "Marginal only"
                        out_rows.append(
                            f"<tr><td><strong>Human {s}</strong></td>"
                            f"<td><span class='badge badge-amber'>Experimental (Direction Unverified)</span></td>"
                            f"<td class='mono'><strong>{_fmt_num(c.get('prediction'), 3)}</strong></td>"
                            f"<td class='mono'>[{_fmt_num(iv.get('lower'), 2)}, {_fmt_num(iv.get('upper'), 2)}] (w={_fmt_num(iv.get('width'), 2)}) <span class='muted-note'>({claim_tag})</span></td>"
                            f"<td class='muted-note'>{_esc(conf_disp)} | AD: {'In' if ad_f.get('in_domain') else 'Out'} ({_fmt_num(ad_f.get('tanimoto_max'), 3)})</td></tr>"
                        )
                return "".join(out_rows)

            with st.expander("Equilibrium Binding (Ki/Kd) - Candidate Breakdown (RF=0.0 wt)", expanded=False):
                m1_rows_html = _build_model_table_html(
                    preds,
                    data.get("intervals", {}),
                    in_db,
                    db_val,
                    f"Experimental Binding pKi ({db_status})",
                    "badge-emerald",
                )
                st.markdown(
                    f"""
                    <div class="table-wrap">
                      <table class="data-table">
                        <thead><tr><th>Model / Source</th><th>A1 (pKi)</th><th>A2A (pKi)</th><th>A2B (pKi)</th><th>A3 (pKi)</th></tr></thead>
                        <tbody>{m1_rows_html}</tbody>
                      </table>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            fe = data.get("functional_endpoints") or {}
            with st.expander("Functional EC50 - direction unverified (Excluded from Ranking)", expanded=False):
                ec_rows = _build_func_rows_html(fe.get("functional_ec50") or {})
                st.markdown(
                    f"""
                    <div class="table-wrap">
                      <table class="data-table">
                        <thead><tr><th>Subtype</th><th>Status</th><th>pEC50</th><th>90% CI / Abstention Reason</th><th>Confidence &amp; AD</th></tr></thead>
                        <tbody>{ec_rows}</tbody>
                      </table>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with st.expander("Functional IC50 - direction unverified (Excluded from Ranking)", expanded=False):
                ic_rows = _build_func_rows_html(fe.get("functional_ic50") or {})
                st.markdown(
                    f"""
                    <div class="table-wrap">
                      <table class="data-table">
                        <thead><tr><th>Subtype</th><th>Status</th><th>pIC50</th><th>90% CI / Abstention Reason</th><th>Confidence &amp; AD</th></tr></thead>
                        <tbody>{ic_rows}</tbody>
                      </table>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with st.expander("Pairwise Selectivity Differentials (All 6 Receptor Pairs)", expanded=False):
                deltas = spec.get("pairwise_deltas") or data.get("selectivity_profile") or {}
                pair_rows = []
                for a, b in SUBTYPE_PAIRS:
                    d = deltas.get(f"{a}_vs_{b}")
                    if d is not None:
                        d_f = float(d)
                        fold = 10.0 ** abs(d_f)
                        fold_str = f"{fold:.0f}x" if fold >= 1000 else f"{fold:.1f}x"
                        fav = a if d_f > 0.05 else b if d_f < -0.05 else "Equipotent"
                        d_str = f"+{d_f:.2f}" if d_f >= 0 else f"{d_f:.2f}"
                    else:
                        fold_str, fav, d_str = "N/A", "N/A", "N/A"
                    pair_rows.append(
                        f"<tr><td><strong>{a} vs {b}</strong></td><td class='mono'>{d_str}</td>"
                        f"<td class='mono'>{fold_str}</td>"
                        f"<td><span class='badge {'badge-muted' if fav == 'Equipotent' else 'badge-sky'}'>{fav}</span></td></tr>"
                    )
                st.markdown(
                    f"""
                    <div class="table-wrap">
                      <table class="data-table">
                        <thead><tr><th>Pair (A vs B)</th><th>Delta pKi (A - B)</th><th>Fold Selectivity</th><th>Favored Subtype</th></tr></thead>
                        <tbody>{"".join(pair_rows)}</tbody>
                      </table>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with sub_struct:
            st_c1, st_c2 = st.columns(2, gap="large")
            with st_c1:
                with st.container(border=True):
                    svg_str = data.get("svg_2d") or '<div class="muted-note">2D SVG unavailable</div>'
                    pills = [
                        ("MW", f"{_fmt_num(desc.get('MW'), 1)} Da"),
                        ("LogP", _fmt_num(desc.get("LogP"), 2)),
                        ("TPSA", f"{_fmt_num(desc.get('TPSA'), 1)} A^2"),
                        ("HBD", desc.get("HBD")),
                        ("HBA", desc.get("HBA")),
                        ("RotBonds", desc.get("RotBonds")),
                        ("AromRings", desc.get("AromRings")),
                    ]
                    pills_html = "".join(f'<span class="prop-pill">{k}: <strong>{_esc(v)}</strong></span>' for k, v in pills)
                    st.markdown(
                        f"""
                        <div class="sci-card-header">
                          <h2 class="sci-card-title">2D Depiction (RDKit)</h2>
                          <span class="muted-note">Canonical 2D Coordinates</span>
                        </div>
                        <div class="svg-stage-light">{svg_str}</div>
                        <div class="pill-strip">{pills_html}</div>
                        """,
                        unsafe_allow_html=True,
                    )
            with st_c2:
                with st.container(border=True):
                    st.markdown(
                        '<div class="sci-card-header"><h2 class="sci-card-title">3D MMFF94 Ligand Conformer (3Dmol.js)</h2><span class="muted-note">Interactive 3D Viewer</span></div>',
                        unsafe_allow_html=True,
                    )
                    style_choice = st.radio(
                        "3D Rendering Style",
                        options=["ballstick", "stick", "sphere"],
                        format_func=lambda s: {"ballstick": "Ball & Stick", "stick": "Stick", "sphere": "Spacefill"}[s],
                        horizontal=True,
                        key="ligand_3d_style",
                    )
                    sdf_block, pdb_block = _cached_3d_conformer(target_smiles)
                    if sdf_block:
                        _render_3dmol_ligand(sdf_block, style_mode=style_choice, height=320)
                        dl_c1, dl_c2 = st.columns(2)
                        with dl_c1:
                            st.download_button(
                                "Download Ligand SDF",
                                data=sdf_block,
                                file_name="ligand_conformer.sdf",
                                mime="chemical/x-mdl-sdfile",
                                width="stretch",
                            )
                        with dl_c2:
                            if pdb_block:
                                st.download_button(
                                    "Download Ligand PDB",
                                    data=pdb_block,
                                    file_name="ligand_conformer.pdb",
                                    mime="chemical/x-pdb",
                                    width="stretch",
                                )
                    else:
                        st.warning("Could not embed 3D conformer for this molecule.")

            st.divider()
            st.subheader("GPCRdb Experimental & AlphaFold Receptor Structures (Local Library)")
            gp_c1, gp_c2, gp_c3 = st.columns([1.5, 1.5, 1.5])
            with gp_c1:
                gpcr_sub = st.selectbox(
                    "Receptor Subtype",
                    options=SUBTYPES,
                    index=1,
                    format_func=lambda s: {
                        "A1": "Human A1 (6D9H / 5N2S)",
                        "A2A": "Human A2A (6GDG / 4EIY)",
                        "A2B": "Human A2B (8HDO / AF-P29275)",
                        "A3": "Human A3 (8X16 / 9EHS)",
                    }[s],
                    key="gpcr_sub_select",
                )
            with gp_c2:
                gpcr_state = st.radio(
                    "Conformational State",
                    options=["active", "inactive"],
                    format_func=lambda s: "Active State" if s == "active" else "Inactive State",
                    horizontal=True,
                    key="gpcr_state_radio",
                )

            rec_info = RECEPTOR_STRUCT_DB[gpcr_sub][gpcr_state]
            active_pdb_id = rec_info["pdb_id"]
            active_pdb_path = resolve_local_pdb_path(active_pdb_id)
            with gp_c3:
                st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
                if active_pdb_path and active_pdb_path.is_file():
                    st.download_button(
                        f"Download Prepared {active_pdb_path.name}",
                        data=active_pdb_path.read_bytes(),
                        file_name=active_pdb_path.name,
                        mime="chemical/x-pdb",
                        width="stretch",
                    )

            gv_c1, gv_c2 = st.columns([1.25, 1.0], gap="large")
            with gv_c1:
                if active_pdb_path and active_pdb_path.is_file():
                    _render_3dmol_receptor(
                        active_pdb_path.read_text(encoding="utf-8", errors="ignore"),
                        ccd=rec_info.get("ccd", "N/A"),
                        height=410,
                    )
                else:
                    st.warning(f"Local structure {active_pdb_id} not found on disk.")
            with gv_c2:
                st.markdown(
                    f"""
                    <div class="sci-card">
                      <div class="sci-card-header">
                        <h2 class="sci-card-title">{_esc(rec_info.get("title"))}</h2>
                        <span class="badge badge-sky">{_esc(active_pdb_id)}</span>
                      </div>
                      <div class="kv-list">
                        <div class="kv-row"><span class="kv-key">Subtype &amp; State</span><span class="kv-val">Human {_esc(gpcr_sub)} ({_esc(gpcr_state)})</span></div>
                        <div class="kv-row"><span class="kv-key">PDB Identifier</span><span class="kv-val mono">{_esc(active_pdb_id)}</span></div>
                        <div class="kv-row"><span class="kv-key">Prepared Local File</span><span class="kv-val mono">{_esc(rec_info.get("local_file"))}</span></div>
                        <div class="kv-row"><span class="kv-key">Experimental Method</span><span class="kv-val">{_esc(rec_info.get("method"))}</span></div>
                        <div class="kv-row"><span class="kv-key">Resolution</span><span class="kv-val mono">{_esc(rec_info.get("resolution"))}</span></div>
                        <div class="kv-row"><span class="kv-key">Co-Complex Ligand</span><span class="kv-val">{_esc(rec_info.get("ligand_name"))} ({_esc(rec_info.get("ccd"))})</span></div>
                        <div class="kv-row"><span class="kv-key">Activation Mechanism</span><span class="kv-val">{_esc(rec_info.get("mechanism"))}</span></div>
                        <div class="kv-row"><span class="kv-key">CADD Structural Note</span><span class="kv-val">{_esc(rec_info.get("cadd_note"))}</span></div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            catalog_items = list_prepared_local_pdbs()
            with st.expander("Prepared Local GPCRdb & RCSB Receptor Structure Catalog (12 PDBs)", expanded=False):
                cat_rows = "".join(
                    f"<tr><td><strong>{_esc(r['Subtype'])}</strong></td>"
                    f"<td><span class='badge {'badge-emerald' if r['State'] == 'Active' else 'badge-sky'}'>{_esc(r['State'])}</span></td>"
                    f"<td class='mono'>{_esc(r['PDB ID'])}</td><td>{_esc(r['Method'])}</td>"
                    f"<td class='mono'>{_esc(r['Resolution'])}</td><td>{_esc(r['Ligand / Complex'])}</td>"
                    f"<td>{_esc(r['Reference'])}</td><td class='mono'>{_esc(r['File'])} ({_fmt_num(r['size_kb'], 0)} KB)</td></tr>"
                    for r in catalog_items
                )
                st.markdown(
                    f"""
                    <div class="table-wrap">
                      <table class="data-table">
                        <thead><tr><th>Subtype</th><th>State</th><th>PDB ID</th><th>Method</th><th>Resolution</th><th>Ligand / Complex</th><th>Structural Note</th><th>Local File</th></tr></thead>
                        <tbody>{cat_rows}</tbody>
                      </table>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            dl_sel_c1, dl_sel_c2 = st.columns([2, 1])
            with dl_sel_c1:
                chosen_cat = st.selectbox(
                    "Download Any Structure from Prepared Local Catalog (12 PDBs)",
                    options=catalog_items,
                    format_func=lambda r: f"{r['Subtype']} ({r['State']}) - {r['PDB ID']} [{r['Ligand / Complex']}]",
                    key="prepared_pdb_dl_picker",
                )
            with dl_sel_c2:
                st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
                chosen_path = resolve_local_pdb_path(chosen_cat["PDB ID"])
                if chosen_path and chosen_path.is_file():
                    st.download_button(
                        f"Download {chosen_path.name}",
                        data=chosen_path.read_bytes(),
                        file_name=chosen_path.name,
                        mime="chemical/x-pdb",
                        key="btn_dl_catalog_pdb",
                        width="stretch",
                    )

        with sub_eff:
            eff = data.get("functional_efficacy") or {}
            pocket = data.get("pocket_interactions") or {}
            safety = data.get("safety_profile") or {}
            cns = data.get("cns_admet") or {}
            qed_p = data.get("qed_profile") or {}
            pains_list = data.get("pains_alerts") or []

            st.markdown(
                """
                <div class="caveat-banner">
                  <strong>Scientific Scope Notice:</strong> Functional efficacy and orthosteric pocket flags below are
                  <strong>2D SMARTS Pharmacophore Heuristics</strong> (deterministic substructure rules, not ML probabilities).
                  Agonism vs antagonism, G-protein coupling bias, and binding pose require experimental cAMP/GTPgS functional assays.
                </div>
                """,
                unsafe_allow_html=True,
            )

            ef_c1, ef_c2 = st.columns(2, gap="large")
            with ef_c1:
                eff_cls = eff.get("efficacy_class", "Unclassified")
                asn_badge = '<span class="badge badge-emerald">Present</span>' if pocket.get("asn_anchor_hbond") else '<span class="badge badge-muted">Not Detected</span>'
                trp_badge = '<span class="badge badge-emerald">Present</span>' if pocket.get("trp_toggle_switch") else '<span class="badge badge-muted">Not Detected</span>'
                phe_badge = '<span class="badge badge-emerald">Present (&ge;2 Arom Rings)</span>' if pocket.get("phe_pi_stacking") else '<span class="badge badge-muted">Low</span>'
                st.markdown(
                    f"""
                    <div class="sci-card">
                      <div class="sci-card-header">
                        <h2 class="sci-card-title">2D SMARTS Pharmacophore Heuristic</h2>
                        <span class="badge {_badge_class(eff_cls)}">{_esc(eff_cls)}</span>
                      </div>
                      <div class="kv-list">
                        <div class="kv-row"><span class="kv-key">2D SMARTS MoA Hypothesis</span><span class="kv-val"><strong>{_esc(eff.get("mode_of_action", "N/A"))}</strong></span></div>
                        <div class="kv-row"><span class="kv-key">Signaling Pathway (Gs / Gi)</span><span class="kv-val">{_esc(eff.get("signaling_pathway", "N/A"))}</span></div>
                        <div class="kv-row"><span class="kv-key">Translational Indication</span><span class="kv-val">{_esc(eff.get("therapeutic_indication", "N/A"))}</span></div>
                        <div class="kv-row"><span class="kv-key">{_esc(pocket.get("asn_residue", "Asn6.55"))} H-Bond Motif (2D)</span><span class="kv-val">{asn_badge}</span></div>
                        <div class="kv-row"><span class="kv-key">{_esc(pocket.get("trp_residue", "Trp6.48"))} Toggle Motif (2D)</span><span class="kv-val">{trp_badge}</span></div>
                        <div class="kv-row"><span class="kv-key">ECL2 Phe168/171 Pi-Stacking (2D)</span><span class="kv-val">{phe_badge}</span></div>
                        <div class="kv-row"><span class="kv-key">Stereocenters ({_esc(pocket.get("stereocenter_count", 0))})</span><span class="kv-val">{_esc(pocket.get("chiral_alert", "N/A"))}</span></div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with ef_c2:
                ov_safe = safety.get("overall_safety_index", "Unknown")
                st.markdown(
                    f"""
                    <div class="sci-card">
                      <div class="sci-card-header">
                        <h2 class="sci-card-title">Cardiac, Mast-Cell &amp; PDE1-10 Safety Alerts</h2>
                        <span class="badge {_badge_class(ov_safe)}">{_esc(ov_safe.split("(")[0].strip())}</span>
                      </div>
                      <div class="kv-list">
                        <div class="kv-row"><span class="kv-key">Overall Safety Index</span><span class="kv-val">{_esc(ov_safe)}</span></div>
                        <div class="kv-row"><span class="kv-key">A1 Cardiac / AV-Block Risk</span><span class="kv-val"><span class="badge {_badge_class(safety.get('a1_bradycardia_risk'))}">{_esc(safety.get("a1_bradycardia_risk", "N/A"))}</span></span></div>
                        <div class="kv-row"><span class="kv-key">A3 Mast-Cell Degranulation</span><span class="kv-val"><span class="badge {_badge_class(safety.get('a3_mast_cell_risk'))}">{_esc(safety.get("a3_mast_cell_risk", "N/A"))}</span></span></div>
                        <div class="kv-row"><span class="kv-key">PDE1-10 Off-Target Alert</span><span class="kv-val"><span class="badge {_badge_class(safety.get('pde_cross_reactivity'))}">{_esc(safety.get("pde_cross_reactivity", "N/A"))}</span></span></div>
                      </div>
                      <p class="muted-note" style="margin-top:10px;">Note: A1 AV-block and rodent A3 mast-cell alerts apply to agonists; binding pKi alone does not determine functional efficacy. Thresholds: High &ge; 7.5 pKi (&le; 32 nM), Moderate 6.0&ndash;7.5 pKi (32 nM&ndash;1 &mu;M); PDE alerts screen xanthine/purine SMARTS only.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            ad_c1, ad_c2 = st.columns(2, gap="large")
            with ad_c1:
                mpo_score = float(cns.get("cns_mpo_score") or 0.0)
                ad_map_eff = data.get("applicability_domain_by_subtype") or {}
                all_ood_eff = all(not bool((ad_map_eff.get(s) or {}).get("in_domain")) for s in SUBTYPES)
                if all_ood_eff:
                    mpo_cls = "badge-amber"
                    mpo_lbl = f"Outside AD &middot; CNS-MPO-like: {_fmt_num(mpo_score, 2)} / 6.0"
                    ood_cns_note = '<div class="muted-note" style="margin-bottom:8px; color:#B45309;"><strong>Outside Adenosine AD across all subtypes:</strong> RDKit physicochemical heuristic only (not receptor-validated or BBB-calibrated).</div>'
                else:
                    mpo_cls = "badge-emerald" if mpo_score >= 4.0 else "badge-amber" if mpo_score >= 3.0 else "badge-sky"
                    mpo_lbl = f"CNS-MPO-like: {_fmt_num(mpo_score, 2)} / 6.0"
                    ood_cns_note = ""
                mpo_comps = cns.get("mpo_components") or {}
                bars_html = "".join(
                    f'<div class="mpo-bar-item"><div class="mpo-bar-head"><span>{_esc(k)}</span><span class="mono">{_fmt_num(v, 2)}</span></div>'
                    f'<div class="mpo-bar-track"><div class="mpo-bar-fill" style="width:{max(0.0, min(100.0, float(v) * 100.0)):.1f}%"></div></div></div>'
                    for k, v in mpo_comps.items()
                )
                pka_disp = cns.get("est_pka_display") or ("None (Acidic/Neutral)" if cns.get("est_pka") is None else _fmt_num(cns.get("est_pka"), 1))
                st.markdown(
                    f"""
                    <div class="sci-card">
                      <div class="sci-card-header">
                        <h2 class="sci-card-title">CNS-MPO-like (0-6, RDKit/SMARTS) &amp; Clark Empirical LogBB</h2>
                        <span class="badge {mpo_cls}">{mpo_lbl}</span>
                      </div>
                      {ood_cns_note}
                      <div class="kv-list">
                        <div class="kv-row"><span class="kv-key">CNS Distribution Class</span><span class="kv-val">{_esc(cns.get("cns_class", "N/A"))}</span></div>
                        <div class="kv-row"><span class="kv-key">Clark Empirical LogBB</span><span class="kv-val mono">{_fmt_num(cns.get("log_bb"), 2)} ({_esc(cns.get("bbb_status", "N/A"))})</span></div>
                        <div class="kv-row"><span class="kv-key">Est. Basic pKa / cLogD7.4</span><span class="kv-val mono">{_esc(pka_disp)} / {_fmt_num(cns.get("c_logd74"), 2)}</span></div>
                      </div>
                      <div class="mpo-bars">{bars_html}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with ad_c2:
                pains_cls = "badge-emerald" if not pains_list else "badge-rose"
                pains_lbl = "PAINS Clean (0)" if not pains_list else f"PAINS Alerts ({len(pains_list)})"
                lip_pass = qed_p.get("lipinski_pass", True)
                veb_pass = qed_p.get("veber_pass", True)
                st.markdown(
                    f"""
                    <div class="sci-card">
                      <div class="sci-card-header">
                        <h2 class="sci-card-title">Drug-Likeness: Lipinski Ro5, Veber, QED &amp; PAINS</h2>
                        <span class="badge {pains_cls}">{pains_lbl}</span>
                      </div>
                      <div class="kv-list">
                        <div class="kv-row"><span class="kv-key">QED (Drug-Likeness 0-1)</span><span class="kv-val mono"><strong>{_fmt_num(qed_p.get("qed"), 4)}</strong></span></div>
                        <div class="kv-row"><span class="kv-key">Lipinski Rule of 5</span><span class="kv-val"><span class="badge {'badge-emerald' if lip_pass else 'badge-rose'}">{'PASS' if lip_pass else 'FAIL'} ({qed_p.get('lipinski_violations', 0)} violations)</span></span></div>
                        <div class="kv-row"><span class="kv-key">Veber's Rules (TPSA &le; 140, RotB &le; 10)</span><span class="kv-val"><span class="badge {'badge-emerald' if veb_pass else 'badge-rose'}">{'PASS' if veb_pass else 'FAIL'} (TPSA: {_fmt_num(qed_p.get('tpsa'), 1)}, RotB: {qed_p.get('rot_bonds', 0)})</span></span></div>
                        <div class="kv-row"><span class="kv-key">Ro5 Descriptors (MW / LogP / HBD / HBA)</span><span class="kv-val mono">{_fmt_num(qed_p.get("mw"), 1)} / {_fmt_num(qed_p.get("logp"), 2)} / {qed_p.get("hbd", 0)} / {qed_p.get("hba", 0)}</span></div>
                        <div class="kv-row"><span class="kv-key">PAINS A/B/C Substructure Filter</span><span class="kv-val">{_esc("; ".join(pains_list)) if pains_list else "No PAINS structural alerts detected"}</span></div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with sub_shap:
            default_st_idx = SUBTYPES.index(data["best_target"]) if data.get("best_target") in SUBTYPES else 1
            shap_subtype = st.selectbox(
                "Inspect Subtype Model",
                options=SUBTYPES,
                index=default_st_idx,
                format_func=lambda s: f"Human {s}",
                help="Inspect local TreeSHAP contributions and top-5 nearest training analogs for this receptor subtype.",
                key="shap_subtype_select",
            )
            neighbors_list, shap_data = _cached_neighbors_and_shap(target_smiles, shap_subtype)

            if shap_data and shap_data.get("features"):
                if shap_data.get("note"):
                    st.markdown(
                        f'<div class="muted-note" style="margin-bottom:6px;"><strong>Explained Model:</strong> '
                        f'{_esc(shap_data.get("model_explained", "N/A"))} (weight {_fmt_num(shap_data.get("model_weight"), 2)}) &middot; {_esc(shap_data["note"])}</div>',
                        unsafe_allow_html=True,
                    )
                feats = shap_data["features"]
                rev_feats = list(reversed(feats))
                fig_shap = go.Figure(
                    go.Bar(
                        orientation="h",
                        y=[f["feature"] for f in rev_feats],
                        x=[f["value"] for f in rev_feats],
                        marker=dict(color=["#059669" if f["positive"] else "#E11D48" for f in rev_feats]),
                    )
                )
                fig_shap.update_layout(
                    **PLOTLY_LIGHT_LAYOUT,
                    height=340,
                    title=f"Local TreeSHAP Feature Attribution - Human {shap_subtype} (Base value: {_fmt_num(shap_data.get('base_value'), 3)} pKi)",
                    xaxis=dict(title="SHAP Contribution (delta pKi)", zeroline=True, zerolinecolor="#94A3B8", gridcolor="#E2E8F0"),
                    yaxis=dict(automargin=True, gridcolor="#E2E8F0"),
                )
                st.plotly_chart(fig_shap, width="stretch")

                with st.expander("TreeSHAP Attribution Table (Top 10 Drivers)", expanded=False):
                    sh_rows = "".join(
                        f"<tr><td class='mono'>{_esc(f['feature'])}</td>"
                        f"<td class='mono'><span class='badge {'badge-emerald' if f['positive'] else 'badge-rose'}'>{'+' if f['value'] >= 0 else ''}{_fmt_num(f['value'], 4)}</span></td>"
                        f"<td>{_esc(f['direction'])}</td><td>{_esc(f['meaning'])}</td></tr>"
                        for f in feats
                    )
                    st.markdown(
                        f"""
                        <div class="table-wrap">
                          <table class="data-table">
                            <thead><tr><th>Feature</th><th>SHAP Contribution</th><th>Direction</th><th>Physicochemical / Structural Meaning</th></tr></thead>
                            <tbody>{sh_rows}</tbody>
                          </table>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            st.subheader("Nearest Training Analogs (Top 5 by Morgan Tanimoto)", help=HELP_AD)
            if neighbors_list:
                nb_cards = "".join(
                    f'<div class="neighbor-card">'
                    f'<div class="neighbor-svg">{nb["svg"] if nb.get("svg") and "<svg" in nb["svg"] else "<span class=muted-note>No SVG</span>"}</div>'
                    f'<div class="neighbor-meta"><span>Sim: <strong>{_fmt_num(nb.get("tanimoto"), 3)}</strong></span>'
                    f'<span class="badge {"badge-emerald" if float(nb.get("pchembl", 0)) >= 6.0 else "badge-amber"}">pKi: {_fmt_num(nb.get("pchembl"), 2)}</span></div>'
                    f'<div class="neighbor-smiles" title="{_esc(nb.get("smiles"))}">{_esc(nb.get("smiles"))}</div></div>'
                    for nb in neighbors_list
                )
                st.markdown(f'<div class="neighbors-grid">{nb_cards}</div>', unsafe_allow_html=True)
            else:
                st.info("No training-set analogs found for this subtype.")

            st.divider()
            st.subheader("Model & Dataset Provenance Manifest (v3)")
            prov = provenance_payload()
            prov_kpis = [
                ("Run ID", prov.get("run_id") or "N/A"),
                ("Platform Version", f"v{prov.get('version', APP_VERSION)}"),
                ("Snapshot Mode", prov.get("snapshot_mode") or "offline_frozen_option_a_plus"),
                ("Git Commit", (prov.get("git") or {}).get("commit", "N/A")[:12]),
                ("Split SHA-256", (prov.get("split_manifest_sha256") or "N/A")[:16]),
                ("Hashed Artifacts", len(prov.get("artifact_sha256") or {})),
            ]
            kpi_html = "".join(
                f'<div class="kpi-card"><div class="kpi-label">{_esc(lbl)}</div>'
                f'<div class="kpi-value" style="font-size:15px; word-break:break-all;">{_esc(val)}</div></div>'
                for lbl, val in prov_kpis
            )
            st.markdown(f'<div class="kpi-grid">{kpi_html}</div>', unsafe_allow_html=True)

            with st.expander("SHA-256 Artifact Checksums", expanded=False):
                hash_rows = []
                for k, v in (prov.get("raw_snapshot_hashes") or {}).items():
                    hash_rows.append(("Raw Immutable Snapshot", k, str(v)[:16]))
                for k, v in (prov.get("artifact_sha256") or {}).items():
                    hash_rows.append(("v3 Artifact", k, str(v)[:16]))
                h_html = "".join(
                    f"<tr><td><span class='badge {'badge-sky' if 'Raw' in c else 'badge-emerald'}'>{c}</span></td>"
                    f"<td class='mono'>{_esc(p)}</td><td class='mono'>{_esc(h)}</td></tr>"
                    for c, p, h in hash_rows
                )
                st.markdown(
                    f"""
                    <div class="table-wrap">
                      <table class="data-table">
                        <thead><tr><th>Artifact Category</th><th>Artifact Path</th><th>SHA-256 Digest (16-hex)</th></tr></thead>
                        <tbody>{h_html}</tbody>
                      </table>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

with ws_batch:
    st.subheader(
        "Batch Virtual Screening (Up to 250 SMILES)",
        help="Upload CSV, TSV, SMI, or TXT files with or without a 'SMILES' column header; valid SMILES columns are auto-detected.",
    )
    b_top1, b_top2 = st.columns([1, 2])
    with b_top1:
        if st.button("Load 12 Reference Ligands", width="stretch"):
            st.session_state["batch_text"] = "\n".join(p["smiles"] for p in PRESETS.values())
    with b_top2:
        uploaded_file = st.file_uploader(
            "Upload CSV / TSV / TXT / SMI (header optional)",
            type=["csv", "tsv", "txt", "smi"],
            key="batch_uploader",
        )
        if uploaded_file is not None:
            raw_content = uploaded_file.getvalue().decode("utf-8", errors="ignore")
            parsed_info = parse_batch_upload_text(raw_content)
            st.session_state["batch_text"] = "\n".join(parsed_info["smiles_list"])
            st.markdown(
                f'<div class="tour-callout">Loaded {parsed_info["rows_parsed"]} SMILES from <strong>{_esc(uploaded_file.name)}</strong> (detected column: {_esc(parsed_info["detected_column"])}).</div>',
                unsafe_allow_html=True,
            )

    batch_textarea = st.text_area(
        "SMILES List (one SMILES per line, or uploaded from CSV)",
        value=st.session_state["batch_text"],
        height=160,
    )
    st.session_state["batch_text"] = batch_textarea

    batch_thresh = 6.0
    run_batch_btn = st.button("Run Batch Screening", type="primary", width="stretch")

    if run_batch_btn:
        parsed_manual = parse_batch_upload_text(batch_textarea)
        lines = parsed_manual["smiles_list"]
        if not lines:
            st.markdown(
                '<div class="status-banner-light error">Paste or upload at least one SMILES string.</div>',
                unsafe_allow_html=True,
            )
        elif len(lines) > 250:
            st.markdown(
                f'<div class="status-banner-light error">Submitted {len(lines)} SMILES. Maximum batch size is 250.</div>',
                unsafe_allow_html=True,
            )
        else:
            rows_out = []
            invalid_cnt = 0
            with st.spinner(f"Screening {len(lines)} compounds across A1, A2A, A2B, and A3..."):
                for idx_b, raw_smi in enumerate(lines, start=1):
                    canon_b = _std_smiles(raw_smi)
                    if canon_b is None:
                        invalid_cnt += 1
                        continue
                    r_b = predict(canon_b, threshold=float(batch_thresh))
                    c_b = r_b["predictions"]["Consensus"]
                    ad_b = r_b["applicability_domain"]
                    ad_map_b = r_b.get("applicability_domain_by_subtype") or {}
                    in_ad_subs = [s for s in SUBTYPES if bool((ad_map_b.get(s) or {}).get("in_domain"))]
                    cns_b = r_b["cns_admet"]
                    sel_b = r_b["selectivity_spectrum"]
                    max_p = max(float(c_b.get(s, 0.0)) for s in SUBTYPES)
                    rows_out.append({
                        "#": idx_b,
                        "Canonical SMILES": canon_b,
                        "Best Target": r_b["best_target"],
                        "Max pKi": round(max_p, 3),
                        "A1": round(float(c_b["A1"]), 2),
                        "A2A": round(float(c_b["A2A"]), 2),
                        "A2B": round(float(c_b["A2B"]), 2),
                        "A3": round(float(c_b["A3"]), 2),
                        "Delta pKi": round(float(sel_b.get("point_margin", sel_b.get("selectivity_margin", 0.0))), 2),
                        "Selectivity Class": sel_b.get("classification", "N/A"),
                        "Max Sim": round(float(ad_b.get("tanimoto_max", 0.0)), 3),
                        "In-AD Subtypes": ", ".join(in_ad_subs) if in_ad_subs else "None",
                        "CNS-MPO": round(float(cns_b.get("cns_mpo_score", 0.0)), 2),
                        "Dataset": r_b.get("db_status", "de_novo"),
                        "Readiness": "experimental_not_decision_grade",
                        "Is Hit": len(r_b.get("target_hits", [])) > 0,
                    })
            rows_out.sort(key=lambda x: x["Max pKi"], reverse=True)
            st.session_state["batch_results"] = {
                "submitted": len(lines),
                "valid": len(rows_out),
                "invalid": invalid_cnt,
                "hits": sum(1 for r in rows_out if r["Is Hit"]),
                "rows": rows_out,
            }

    if st.session_state["batch_results"]:
        br = st.session_state["batch_results"]
        bk_html = "".join(
            f'<div class="kpi-card"><div class="kpi-label">{lbl}</div><div class="kpi-value">{val}</div></div>'
            for lbl, val in [
                ("Submitted", br["submitted"]),
                ("Valid Screened", br["valid"]),
                (f"Hits (>= {batch_thresh:.1f} pKi)", br["hits"]),
                ("Invalid SMILES", br["invalid"]),
            ]
        )
        st.markdown(f'<div class="kpi-grid">{bk_html}</div>', unsafe_allow_html=True)
        df_batch = pd.DataFrame(br["rows"])
        st.dataframe(df_batch, width="stretch", hide_index=True)
        st.download_button(
            "Download Ranked Screening CSV",
            data=df_batch.to_csv(index=False).encode("utf-8"),
            file_name="adenosine_batch_screening.csv",
            mime="text/csv",
        )

with ws_bench:
    st.subheader("v3 Global Connected-Component Split Holdout Benchmarks (0/12 Decision-Grade)", help=HELP_SCAFFOLD)
    bdata = _load_benchmarks_bundle()
    ev = bdata.get("evaluation_report_v3") or {}
    macro = ev.get("binding_ki_kd_macro_average_secondary") or {}
    b_cells = (ev.get("cells") or {}).get("binding_ki_kd") or {}
    p4 = bdata.get("phase4_audit") or {}

    bench_kpis = [
        ("Macro R2 (Secondary*)", _fmt_num(macro.get("mean_r2"), 3), "*Correlated overlapping molecules"),
        ("Macro MAE (Secondary*)", _fmt_num(macro.get("mean_mae"), 3), "pKi units"),
        ("Macro 5-NN R2", _fmt_num(macro.get("mean_5nn_r2"), 3), "Chiral Morgan Tanimoto"),
        ("Macro 90% Cov. (Marg.)", _fmt_pct(macro.get("mean_coverage_90"), 1), f"Width: {_fmt_num(macro.get('mean_width'), 2)}"),
        ("Decision-Grade Cells", "0 / 12", "Open tail & recal blockers"),
        ("Independent Audit", f"{p4.get('n_passed', 0)}/{p4.get('n_checks', 0)} PASS", f"Run: {(ev.get('run_id') or 'N/A')[:18]}"),
    ]
    st.markdown(
        '<div class="kpi-grid">'
        + "".join(
            f'<div class="kpi-card"><div class="kpi-label">{l}</div><div class="kpi-value">{v}</div><div class="kpi-sub">{s}</div></div>'
            for l, v, s in bench_kpis
        )
        + "</div>",
        unsafe_allow_html=True,
    )

    sub_rows = []
    for s in SUBTYPES:
        c = b_cells.get(s) or {}
        m = c.get("test_metrics_v3") or {}
        ci = (c.get("test_cluster_bootstrap_95ci") or {}).get("r2") or []
        ci_str = f" [{_fmt_num(ci[0], 2)}, {_fmt_num(ci[1], 2)}]" if len(ci) == 2 else ""
        nn5 = (c.get("baselines") or {}).get("nn5_chiral_tanimoto") or {}
        p5 = c.get("paired_vs_5nn_cluster_bootstrap") or {}
        claim = "Empirical only (not conformal)" if "empirical" in str(c.get("calibration_claim", "")) else "Marginal only (tail >=7.5: 81.7%)"
        p_val = p5.get("p_model_not_better_r2")
        d_val = p5.get("delta_r2")
        if d_val is not None:
            inc_tag = ", inconclusive" if p_val is not None and p_val >= 0.05 else ""
            d_str = f"{'+' if d_val >= 0 else ''}{_fmt_num(d_val, 3)} (p={_fmt_num(p_val, 3)}{inc_tag})"
        else:
            d_str = "N/A"
        sub_rows.append(
            f"<tr><td><strong>Human {s}</strong></td><td class='mono'>{c.get('n_test', 'N/A')}</td>"
            f"<td class='mono'><strong>{_fmt_num(m.get('r2'), 3)}</strong>{ci_str}</td>"
            f"<td class='mono'>{_fmt_num(m.get('spearman_rho'), 3)}</td>"
            f"<td class='mono'>{_fmt_num(m.get('mae'), 3)}</td>"
            f"<td class='mono'>{_fmt_num(nn5.get('r2'), 3)}</td>"
            f"<td class='mono'>{d_str}</td>"
            f"<td class='mono'>{_fmt_pct(m.get('coverage_90'), 1)} ({_fmt_num(m.get('mean_width'), 2)})</td>"
            f"<td><span class='badge badge-amber'>{claim}</span></td></tr>"
        )
    st.markdown(
        f"""
        <div class="sci-card">
          <div class="sci-card-header"><h2 class="sci-card-title">Primary Binding Ki/Kd Holdout Metrics (Global Connected-Component Split)</h2></div>
          <div class="table-wrap">
            <table class="data-table">
              <thead><tr><th>Subtype</th><th>Test N</th><th>Consensus R2 (95% CI)</th><th>Spearman</th><th>MAE</th><th>5-NN R2</th><th>Paired dR2 (p)</th><th>Marg. 90% Cov (Width)</th><th>Status / Claim</th></tr></thead>
              <tbody>{"".join(sub_rows)}</tbody>
            </table>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    fig_r2 = go.Figure()
    fig_r2.add_trace(go.Bar(name="v3 Consensus", x=SUBTYPES, y=[(b_cells.get(s) or {}).get("test_metrics_v3", {}).get("r2") for s in SUBTYPES], marker_color="#0284C7"))
    fig_r2.add_trace(go.Bar(name="5-NN Chiral Tanimoto", x=SUBTYPES, y=[((b_cells.get(s) or {}).get("baselines") or {}).get("nn5_chiral_tanimoto", {}).get("r2") for s in SUBTYPES], marker_color="#64748B"))
    fig_r2.update_layout(
        **PLOTLY_LIGHT_LAYOUT,
        height=320,
        barmode="group",
        title="v3 Consensus vs 5-NN Chiral Tanimoto R2",
        yaxis=dict(title="Held-Out Dev Test R2", gridcolor="#E2E8F0", zerolinecolor="#94A3B8"),
        legend=dict(orientation="h", y=1.14, x=0.5, xanchor="center"),
    )
    st.plotly_chart(fig_r2, width="stretch")

    blockers = ev.get("open_blockers") or []
    if blockers:
        with st.expander("Open Blockers & Limitations (0/12 Decision-Grade)", expanded=True):
            for b in blockers:
                st.markdown(f"- {b}")

    es = bdata.get("endpoint_summary") or {}
    fa = bdata.get("filter_audit") or {}
    cc = fa.get("conservation_check") or {}
    if es:
        st.subheader("Canonical Endpoint Summary (Offline Frozen Snapshot Option A+)")
        exact_n = int(cc.get("exact_eligible_raw", cc.get("exact_raw", 0)) or 0)
        st.caption(
            f"Raw: {int(cc.get('sum', 0) or 0):,} rows -> exact conservation: "
            f"{'YES' if cc.get('exact_match') else 'NO'} "
            f"(exact={exact_n:,}, censored={int(cc.get('censored_raw', 0) or 0):,}, "
            f"quarantined={int(cc.get('quarantined_raw', 0) or 0):,})"
        )
        es_kpis = [
            ("Canonical Rows", f"{int(es.get('total_canonical_rows', 0) or 0):,}"),
            ("Unique Entities", f"{int(es.get('total_unique_entities', 0) or 0):,}"),
            ("Murcko Scaffolds", f"{int(es.get('total_unique_scaffolds', 0) or 0):,}"),
            ("Unique InChIKey14", f"{int(es.get('total_unique_inchikey14', 0) or 0):,}"),
            ("Snapshot Mode", str(es.get("snapshot_mode", "offline_frozen_option_a_plus"))),
        ]
        st.markdown(
            '<div class="kpi-grid">'
            + "".join(f'<div class="kpi-card"><div class="kpi-label">{_esc(l)}</div><div class="kpi-value" style="font-size:17px;">{_esc(v)}</div></div>' for l, v in es_kpis)
            + "</div>",
            unsafe_allow_html=True,
        )
        ev_cells = ev.get("cells") or {}
        es_rows = []
        for task, subs in (es.get("cells") or {}).items():
            for st_n in SUBTYPES:
                d = (subs or {}).get(st_n)
                if not d:
                    continue
                tier = ((ev_cells.get(task) or {}).get(st_n) or {}).get("readiness_tier") or d.get("modeling_eligibility") or "N/A"
                es_rows.append(
                    f"<tr><td><strong>{_esc(d.get('label', task))}</strong></td><td>{_esc(st_n)}</td>"
                    f"<td class='mono'>{int(d.get('n_entities', 0) or 0):,}</td>"
                    f"<td class='mono'>{int(d.get('n_scaffolds', 0) or 0):,}</td>"
                    f"<td class='mono'>{_fmt_num(d.get('pct_confidence_verified_all'), 1)}%</td>"
                    f"<td><span class='badge {_badge_class(tier)}'>{_esc(tier)}</span></td></tr>"
                )
        st.markdown(
            f'<div class="sci-card"><div class="table-wrap"><table class="data-table">'
            f'<thead><tr><th>Task</th><th>Subtype</th><th>Entities</th><th>Scaffolds</th><th>Verified Conf%</th><th>Readiness Tier</th></tr></thead>'
            f'<tbody>{"".join(es_rows)}</tbody></table></div></div>',
            unsafe_allow_html=True,
        )

    yr = bdata.get("y_randomization_v3") or {}
    if yr and yr.get("per_subtype"):
        st.subheader("100-Iteration Y-Randomization (Matched XGBoost Baseline Only)")
        yr_sub = st.selectbox("Select Subtype for Y-Randomization", SUBTYPES, index=1, key="yrand_sub_st")
        ys = (yr.get("per_subtype") or {}).get(yr_sub) or {}
        if ys.get("shuffled_r2_scores"):
            fig_yr = go.Figure(go.Histogram(x=ys["shuffled_r2_scores"], nbinsx=15, marker=dict(color="#64748B", line=dict(color="#FFFFFF", width=1)), name="Shuffled Null R2"))
            fig_yr.add_vline(x=ys["real_r2"], line_dash="dash", line_color="#059669", line_width=3, annotation_text=f"Real XGB R2 = {_fmt_num(ys['real_r2'], 3)}", annotation_position="top left")
            fig_yr.update_layout(
                **PLOTLY_LIGHT_LAYOUT,
                height=320,
                xaxis=dict(title="Holdout R2 (Matched XGBoost Baseline Only)", gridcolor="#E2E8F0"),
                yaxis=dict(title="Null Permutations (n=100)", gridcolor="#E2E8F0"),
            )
            st.plotly_chart(fig_yr, width="stretch")
            st.caption(
                f"Scope: Single matched XGBoost baseline only (not full consensus) | Real R2: {_fmt_num(ys.get('real_r2'), 3)} | "
                f"Shuffled Mean R2: {_fmt_num(ys.get('shuffled_mean_r2'), 3)} (SD: {_fmt_num(ys.get('shuffled_std_r2'), 3)}) | "
                f"p-value: {_fmt_num(ys.get('p_value'), 4)} | Leakage warning: {'Yes' if ys.get('leakage_warning') else 'No'}"
            )

    pf1, pf2 = st.columns(2)
    with pf1:
        p_sub = st.selectbox("Filter Parity Subtype", ["ALL"] + SUBTYPES, key="parity_sub")
    with pf2:
        p_mod = st.selectbox(
            "Filter Parity Prediction",
            ["y_pred_cal", "y_pred_raw"],
            format_func=lambda k: {"y_pred_cal": "Consensus (Calibrated)", "y_pred_raw": "Consensus (Raw)"}[k],
            key="parity_mod",
        )

    h_rows = [
        r for r in bdata["holdout_predictions"]
        if (p_sub == "ALL" or r.get("subtype") == p_sub) and r.get("y_true") is not None and r.get(p_mod) is not None
    ]
    if h_rows:
        pc1, pc2 = st.columns(2, gap="large")
        y_t = [r["y_true"] for r in h_rows]
        y_p = [r[p_mod] for r in h_rows]
        resids = [p - t for t, p in zip(y_t, y_p)]
        mn, mx = min(min(y_t), min(y_p)), max(max(y_t), max(y_p))
        with pc1:
            fig_par = go.Figure()
            fig_par.add_trace(go.Scattergl(x=y_t, y=y_p, mode="markers", marker=dict(color="#0284C7", size=5, opacity=0.65), name="Held-Out Dev Test Compounds"))
            fig_par.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines", line=dict(color="#059669", dash="dash", width=2.5), name="Ideal y = x"))
            fig_par.update_layout(
                **PLOTLY_LIGHT_LAYOUT,
                height=340,
                title=f"v3 Holdout Parity (n={len(h_rows)})",
                xaxis=dict(title="Experimental pKi", gridcolor="#E2E8F0"),
                yaxis=dict(title="Predicted pKi", gridcolor="#E2E8F0"),
            )
            st.plotly_chart(fig_par, width="stretch")
        with pc2:
            fig_res = go.Figure(go.Histogram(x=resids, nbinsx=40, marker=dict(color="#0284C7", line=dict(color="#FFFFFF", width=1))))
            fig_res.update_layout(
                **PLOTLY_LIGHT_LAYOUT,
                height=340,
                title="Holdout Residual Distribution (y_pred - y_true)",
                xaxis=dict(title="Residual (pKi)", gridcolor="#E2E8F0", zerolinecolor="#94A3B8"),
                yaxis=dict(title="Count", gridcolor="#E2E8F0"),
            )
            st.plotly_chart(fig_res, width="stretch")

    with st.expander("Verified v3 Artifact Downloads", expanded=False):
        dl_cols = st.columns(3)
        for idx_a, (art_name, art_path) in enumerate(DOWNLOAD_WHITELIST.items()):
            if art_path.is_file():
                with dl_cols[idx_a % 3]:
                    mime = "application/json" if art_name.endswith(".json") else "application/octet-stream" if art_name.endswith(".parquet") else "text/csv"
                    st.download_button(
                        f"Download {art_name}",
                        data=art_path.read_bytes(),
                        file_name=art_name,
                        mime=mime,
                        key=f"dl_art_{art_name}",
                        width="stretch",
                    )

st.markdown(
    f"""
    <div class="app-footer-light">
      <span>Adenosine Receptor Profiler &middot; <span class="mono footer-accent">v{_esc(APP_VERSION)}</span> &middot; v3 Pure-Modality Research Platform (Human A1, A2A, A2B, A3 &middot; 0/12 Decision-Grade)</span>
      <span>Research use only. Experimental assay confirmation required for pharmacological claims.</span>
    </div>
    """,
    unsafe_allow_html=True,
)
