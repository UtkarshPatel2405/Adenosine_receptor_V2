"use strict";

const SUBTYPES = ["A1", "A2A", "A2B", "A3"];
const SUBTYPE_PAIRS = [
  ["A1", "A2A"],
  ["A1", "A2B"],
  ["A1", "A3"],
  ["A2A", "A2B"],
  ["A2A", "A3"],
  ["A2B", "A3"],
];

const PLOTLY_DARK_LAYOUT = {
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "#162032",
  font: { color: "#cbd5e1", family: "Inter, Segoe UI, system-ui, sans-serif", size: 12 },
  margin: { l: 55, r: 24, t: 30, b: 48 },
};

const state = {
  presets: {},
  receptors: {},
  catalog: [],
  currentPrediction: null,
  conformerSdf: null,
  conformerSmiles: null,
  mol3dViewer: null,
  mol3dStyle: "ballstick",
  gpcrViewer: null,
  gpcrState: "active",
  gpcrLoadedKey: null,
  provenanceLoaded: false,
  benchmarksLoaded: false,
  benchmarksData: null,
  batchData: null,
  batchSort: { key: "max_pki", dir: "desc" },
};


function escapeHtml(val) {
  if (val === null || val === undefined) return "";
  return String(val)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fmtNum(val, digits = 2, fallback = "N/A") {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return fallback;
  return Number(val).toFixed(digits);
}

function fmtPct(val, digits = 1, fallback = "N/A") {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return fallback;
  return `${(Number(val) * 100).toFixed(digits)}%`;
}

function metricPick(obj, primary, legacy) {
  if (!obj) return null;
  if (obj[primary] !== undefined && obj[primary] !== null) return obj[primary];
  if (legacy && obj[legacy] !== undefined && obj[legacy] !== null) return obj[legacy];
  return null;
}

function setBanner(el, msg, type = "info") {
  if (!el) return;
  if (!msg) {
    el.className = "status-banner hidden";
    el.textContent = "";
    return;
  }
  el.className = `status-banner ${type}`;
  el.textContent = msg;
}

function badgeClassFromText(text) {
  const s = String(text || "").toUpperCase();
  if (s.includes("HIGH") || s.includes("OUTSIDE") || s.includes("ELEVATED") || s.includes("UNFAVORABLE") || s.includes("FAIL")) {
    return "badge-red";
  }
  if (s.includes("MODERATE") || s.includes("BORDERLINE") || s.includes("MONITORED") || s.includes("UNCLASSIFIED") || s.includes("ABSTAIN") || s.includes("UNKNOWN") || s.includes("EXPERIMENTAL")) {
    return "badge-amber";
  }
  if (s.includes("LOW") || s.includes("INSIDE") || s.includes("FAVORABLE") || s.includes("PASS") || s.includes("AGONIST") || s.includes("CLEAN")) {
    return "badge-green";
  }
  return "badge-cyan";
}

function downloadBlob(content, filename, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function renderPlotlyOrFallback(containerId, traces, layout, config = {}) {
  const el = document.getElementById(containerId);
  if (!el) return;
  if (typeof Plotly === "undefined") {
    el.innerHTML = `<div class="chart-fallback">Plotly.js CDN unavailable offline. Tabular metrics remain available below.</div>`;
    return;
  }
  el.innerHTML = "";
  const mergedLayout = Object.assign({}, PLOTLY_DARK_LAYOUT, layout);
  const mergedConfig = Object.assign({ responsive: true, displayModeBar: true, displaylogo: false }, config);
  Plotly.newPlot(el, traces, mergedLayout, mergedConfig);
}

async function apiJson(url, options = {}) {
  const resp = await fetch(url, options);
  const text = await resp.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = null;
  }
  if (!resp.ok) {
    const detail = (data && (data.detail || data.message)) || `HTTP ${resp.status}`;
    throw new Error(detail);
  }
  return data;
}


document.addEventListener("DOMContentLoaded", () => {
  bindWorkspaceNavigation();
  bindSingleWorkspaceEvents();
  bindBatchWorkspaceEvents();
  bindBenchmarkFilters();
  initPlatform();
});

async function initPlatform() {
  const statusPill = document.getElementById("api-status-pill");
  const versionTag = document.getElementById("app-version-tag");

  try {
    const [health, presetPayload] = await Promise.all([
      apiJson("/api/health"),
      apiJson("/api/presets"),
    ]);

    statusPill.textContent = "API Online";
    statusPill.classList.add("ok");
    if (health && health.version) {
      versionTag.textContent = `v${health.version}`;
    }

    state.presets = presetPayload.presets || {};
    state.receptors = presetPayload.receptors || {};
    state.catalog = presetPayload.catalog || [];

    populatePresetsDropdown();
    renderGpcrCatalogTable();

    const presetKeys = Object.keys(state.presets);
    if (presetKeys.length > 0) {
      const firstKey = presetKeys[0];
      const select = document.getElementById("preset-select");
      const input = document.getElementById("smiles-input");
      select.value = firstKey;
      input.value = state.presets[firstKey].smiles;
      runSinglePrediction();
    }
  } catch (err) {
    statusPill.textContent = "API Offline";
    statusPill.classList.add("err");
    setBanner(document.getElementById("single-status-bar"), `Backend connection failed: ${err.message}`, "error");
  }
}

function populatePresetsDropdown() {
  const select = document.getElementById("preset-select");
  select.innerHTML = `<option value="__custom__">Custom SMILES Input</option>`;
  for (const [key, entry] of Object.entries(state.presets)) {
    const opt = document.createElement("option");
    opt.value = key;
    opt.textContent = entry.name || key;
    select.appendChild(opt);
  }
}


function bindWorkspaceNavigation() {
  const wsButtons = document.querySelectorAll(".ws-tab");
  wsButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.workspace;
      switchWorkspace(target);
    });
  });

  const subButtons = document.querySelectorAll(".subtab-btn");
  subButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.subtab;
      switchSubtab(target);
    });
  });
}

function switchWorkspace(name) {
  document.querySelectorAll(".ws-tab").forEach((b) => {
    const active = b.dataset.workspace === name;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".workspace-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `ws-${name}`);
  });

  if (name === "benchmarks" && !state.benchmarksLoaded) {
    loadBenchmarks();
  }
}

function switchSubtab(name) {
  document.querySelectorAll(".subtab-btn").forEach((b) => {
    const active = b.dataset.subtab === name;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".subtab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `subtab-${name}`);
  });

  if (name === "structure" && state.currentPrediction) {
    load3DConformerOnDemand();
  } else if (name === "selectivity" && state.currentPrediction) {
    renderSelectivityRadar(state.currentPrediction);
  } else if (name === "shap" && state.currentPrediction) {
    const st = document.getElementById("shap-subtype-select").value || "A2A";
    loadChemicalSpaceAndShap(state.currentPrediction.smiles, st);
    if (!state.provenanceLoaded) {
      loadProvenance();
    }
  } else if (name === "gpcrdb") {
    loadGpcrStructure();
  } else if (name === "provenance" && !state.provenanceLoaded) {
    loadProvenance();
  }
}


function bindSingleWorkspaceEvents() {
  const presetSelect = document.getElementById("preset-select");
  const smilesInput = document.getElementById("smiles-input");
  const thresholdSlider = document.getElementById("threshold-slider");
  const thresholdValue = document.getElementById("threshold-value");
  const form = document.getElementById("single-predict-form");

  presetSelect.addEventListener("change", () => {
    const val = presetSelect.value;
    if (val !== "__custom__" && state.presets[val]) {
      smilesInput.value = state.presets[val].smiles;
    }
  });

  smilesInput.addEventListener("input", () => {
    const cur = smilesInput.value.trim();
    const matchedKey = Object.keys(state.presets).find((k) => state.presets[k].smiles === cur);
    presetSelect.value = matchedKey || "__custom__";
  });

  if (thresholdSlider && thresholdValue) {
    thresholdSlider.addEventListener("input", () => {
      thresholdValue.textContent = Number(thresholdSlider.value).toFixed(1);
    });
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    runSinglePrediction();
  });

  document.getElementById("btn-export-json").addEventListener("click", () => {
    if (!state.currentPrediction) return;
    downloadBlob(
      JSON.stringify(state.currentPrediction, null, 2),
      "adenosine_profile_report.json",
      "application/json"
    );
  });

  document.getElementById("btn-load-3d").addEventListener("click", () => load3DConformerOnDemand(true));
  document.getElementById("btn-dl-sdf").addEventListener("click", () => export3DFile("sdf"));
  document.getElementById("btn-dl-pdb").addEventListener("click", () => export3DFile("pdb"));

  document.querySelectorAll("[data-3d-style]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.mol3dStyle = btn.dataset["3dStyle"];
      applyMol3dStyle();
    });
  });

  document.getElementById("shap-subtype-select").addEventListener("change", (e) => {
    if (state.currentPrediction) {
      loadChemicalSpaceAndShap(state.currentPrediction.smiles, e.target.value);
    }
  });

  document.getElementById("gpcr-subtype-select").addEventListener("change", () => {
    state.gpcrLoadedKey = null;
    loadGpcrStructure();
  });

  document.querySelectorAll("[data-gpcr-state]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.gpcrState = btn.dataset.gpcrState;
      document.querySelectorAll("[data-gpcr-state]").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      state.gpcrLoadedKey = null;
      loadGpcrStructure();
    });
  });
}

async function runSinglePrediction() {
  const smiles = document.getElementById("smiles-input").value.trim();
  const sliderEl = document.getElementById("threshold-slider");
  const threshold = sliderEl ? Number(sliderEl.value) : 6.0;
  const statusBar = document.getElementById("single-status-bar");
  const btn = document.getElementById("btn-profile-molecule");

  if (!smiles) {
    state.currentPrediction = null;
    document.getElementById("single-results-shell").classList.add("hidden");
    document.getElementById("db-lookup-banner").classList.add("hidden");
    setBanner(statusBar, "Please enter a valid SMILES string or choose a reference ligand preset.", "error");
    return;
  }

  btn.disabled = true;
  btn.querySelector(".btn-label").textContent = "Profiling...";
  setBanner(statusBar, "Running v3 pure-modality consensus (active Ridge / XGBoost / LightGBM candidates)...", "loading");

  try {
    const data = await apiJson("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ smiles, threshold }),
    });

    state.currentPrediction = data;
    state.conformerSdf = null;
    state.conformerSmiles = null;

    setBanner(statusBar, null);
    document.getElementById("single-results-shell").classList.remove("hidden");

    renderDatabaseLookupBanner(data);
    renderOverviewTab(data);
    renderStructureTab(data);
    renderSelectivityTab(data);
    renderEfficacySafetyAdmetTab(data);

    const bestTarget = SUBTYPES.includes(data.best_target) ? data.best_target : "A2A";
    document.getElementById("shap-subtype-select").value = bestTarget;
    renderNeighborsCards(data.neighbors || []);

    const activeSub = document.querySelector(".subtab-btn.active")?.dataset.subtab;
    if (activeSub === "structure") {
      load3DConformerOnDemand();
    } else if (activeSub === "selectivity") {
      renderSelectivityRadar(data);
    } else if (activeSub === "shap") {
      loadChemicalSpaceAndShap(data.smiles, bestTarget);
    }
  } catch (err) {
    state.currentPrediction = null;
    document.getElementById("single-results-shell").classList.add("hidden");
    document.getElementById("db-lookup-banner").classList.add("hidden");
    setBanner(statusBar, `Prediction failed: ${err.message}`, "error");
  } finally {
    btn.disabled = false;
    btn.querySelector(".btn-label").textContent = "Profile Molecule";
  }
}

function renderDatabaseLookupBanner(data) {
  const banner = document.getElementById("db-lookup-banner");
  const preds = data.predictions || {};
  const cons = preds.Consensus || {};
  const ridge = preds.Ridge || {};
  const xgb = preds.XGBoost || {};
  const lgb = preds.LightGBM || {};
  const dbVal = data.db_value || {};
  const inDb = Boolean(data.in_database);
  const splitLabels = {
    train_fit: "Train-Fit",
    train_calib: "Train-Calib",
    test: "Held-Out Dev Test",
    de_novo: "De Novo",
  };
  const splitLabel = splitLabels[data.db_status] || data.db_status || "De Novo";

  banner.classList.remove("hidden", "known", "de-novo");
  banner.classList.add(inDb ? "known" : "de-novo");

  const headerHtml = inDb
    ? `<div class="db-banner-header">
         <div class="db-banner-title">Experimental Equilibrium Binding Ki/Kd Lookup (${escapeHtml(splitLabel)}) &middot; ML Consensus Shown Separately</div>
         <span class="badge badge-amber">0/12 Decision-Grade (${escapeHtml(splitLabel)})</span>
       </div>`
    : `<div class="db-banner-header">
         <div class="db-banner-title">De Novo Candidate (Not in Canonical Binding Ki/Kd Dataset)</div>
         <span class="badge badge-cyan">v3 ML Consensus (Not Decision-Grade)</span>
       </div>`;

  const chipsHtml = SUBTYPES.map((st) => {
    const expVal = inDb && dbVal[st] !== null && dbVal[st] !== undefined ? fmtNum(dbVal[st], 2) : null;
    const expLine = inDb
      ? `<div class="db-chip-exp">${expVal !== null ? `Exp. pKi: ${expVal}` : "Exp. pKi: Not assayed"}</div>`
      : `<div class="db-chip-exp" style="color: var(--accent);">Consensus: ${fmtNum(cons[st], 2)}</div>`;

    const parts = [];
    if (ridge[st] !== null && ridge[st] !== undefined) parts.push(`Ridge: ${fmtNum(ridge[st], 2)}`);
    if (xgb[st] !== null && xgb[st] !== undefined) parts.push(`XGB: ${fmtNum(xgb[st], 2)}`);
    if (lgb[st] !== null && lgb[st] !== undefined) parts.push(`LGB: ${fmtNum(lgb[st], 2)}`);
    const predsLine = inDb ? `Ens: ${fmtNum(cons[st], 2)} | ${parts.join(" | ")}` : parts.join(" | ");

    return `<div class="db-chip">
      <div class="db-chip-label">Human ${st}</div>
      ${expLine}
      <div class="db-chip-preds">${predsLine}</div>
    </div>`;
  }).join("");

  banner.innerHTML = `${headerHtml}<div class="db-banner-grid">${chipsHtml}</div>`;
}


function renderOverviewTab(data) {
  const grid = document.getElementById("subtype-cards-grid");
  const cons = (data.predictions && data.predictions.Consensus) || {};
  const ivs = (data.intervals && data.intervals.Consensus) || {};
  const bCells = data.binding_cells || {};
  const ki = data.ki_values || {};
  const hits = new Set(data.target_hits || []);
  const dbVal = data.db_value || {};
  const inDb = Boolean(data.in_database);

  grid.innerHTML = SUBTYPES.map((st) => {
    const isBest = data.best_target === st;
    const isHit = hits.has(st);
    const iv = ivs[st] || {};
    const cell = bCells[st] || {};
    const kiInfo = ki[st] || {};
    const adSt = (data.applicability_domain_by_subtype && data.applicability_domain_by_subtype[st]) || {};
    const claimShort = String(cell.calibration_claim || "").includes("empirical")
      ? "Empirical 90% CI"
      : "Marginal 90% CI";
    const badge = isHit
      ? `<span class="badge badge-green">${isBest ? "Primary Hit" : "Hit"}</span>`
      : `<span class="badge badge-amber">${adSt.in_domain === false ? "Outside AD" : "Below Cutoff"}</span>`;

    const expHtml =
      inDb && dbVal[st] !== null && dbVal[st] !== undefined
        ? `<div class="subtype-exp-line">Experimental pKi: ${fmtNum(dbVal[st], 2)}</div>`
        : "";

    return `<div class="subtype-card ${isBest ? "primary-hit" : ""}">
      <div class="subtype-card-top">
        <span class="subtype-name">Human ${st}</span>
        ${badge}
      </div>
      <div class="subtype-pki">${fmtNum(cons[st], 2)}</div>
      <div class="subtype-ki">Ki: ${escapeHtml(kiInfo.display || "N/A")}</div>
      <div class="subtype-ci">${claimShort}: [${fmtNum(iv.lower, 2)}, ${fmtNum(iv.upper, 2)}] (w=${fmtNum(iv.width, 2)})</div>
      <div class="subtype-ci">Sim: ${fmtNum(adSt.tanimoto_max, 3)} | Dist scale: ${cell.distance_scaling_active ? "Active" : "Off"}</div>
      ${expHtml}
    </div>`;
  }).join("");

  const ad = data.applicability_domain || {};
  const adBadge = document.getElementById("ad-status-badge");
  adBadge.textContent = ad.status || ad.domain_status || "Unknown";
  adBadge.className = `badge ${badgeClassFromText(ad.status)}`;

  const violations = ad.property_violations || ad.violations || [];
  const adMap = data.applicability_domain_by_subtype || {};
  const adPerSubtype = SUBTYPES.map((st) => {
    const a = adMap[st] || {};
    return `${st}: ${a.in_domain ? "In" : "Out"} (${fmtNum(a.tanimoto_max, 3)})`;
  }).join(" | ");
  document.getElementById("ad-card-body").innerHTML = `
    <div class="kv-list">
      <div class="kv-row">
        <span class="kv-key">Per-Subtype AD (train_fit)</span>
        <span class="kv-val mono">${escapeHtml(adPerSubtype)}</span>
      </div>
      <div class="kv-row">
        <span class="kv-key">Primary Max Tanimoto</span>
        <span class="kv-val mono">${fmtNum(ad.tanimoto_max, 3)}</span>
      </div>
      <div class="kv-row">
        <span class="kv-key">In Applicability Domain</span>
        <span class="kv-val">${escapeHtml(ad.in_domain_label || (ad.in_domain ? "Yes" : "No (Extrapolation Warning)"))}</span>
      </div>
      <div class="kv-row">
        <span class="kv-key">AD Calibration Caveat</span>
        <span class="kv-val">${escapeHtml(ad.ad_calibration_caveat || "Thresholds calibrated on train_calib; move to train_fit OOF in v4.")}</span>
      </div>
      <div class="kv-row">
        <span class="kv-key">Property Gate Violations</span>
        <span class="kv-val">${violations.length ? escapeHtml(violations.join("; ")) : "None"}</span>
      </div>
    </div>`;

  const desc = data.descriptors || {};
  document.getElementById("identity-card-body").innerHTML = `
    <div class="kv-list">
      <div class="kv-row">
        <span class="kv-key">Canonical SMILES</span>
        <span class="kv-val mono">${escapeHtml(data.smiles)}</span>
      </div>
      <div class="kv-row">
        <span class="kv-key">Run ID / Schema</span>
        <span class="kv-val mono">${escapeHtml(data.run_id || "N/A")} (v${escapeHtml(data.api_schema_version || "3.0.0")})</span>
      </div>
      <div class="kv-row">
        <span class="kv-key">Primary Predicted Target</span>
        <span class="kv-val">${data.best_target && SUBTYPES.includes(data.best_target) ? `Human ${escapeHtml(data.best_target)}` : escapeHtml(data.best_target || "None (Inactive / Outside AD)")}</span>
      </div>
      <div class="kv-row">
        <span class="kv-key">Hits (&ge; ${fmtNum(data.threshold, 1)} pKi &amp; In-AD)</span>
        <span class="kv-val">${(data.target_hits && data.target_hits.length) ? escapeHtml(data.target_hits.join(", ")) : "None"}</span>
      </div>
      <div class="kv-row">
        <span class="kv-key">MW / LogP / TPSA</span>
        <span class="kv-val mono">${fmtNum(desc.MW, 1)} Da / ${fmtNum(desc.LogP, 2)} / ${fmtNum(desc.TPSA, 1)} A^2</span>
      </div>
    </div>`;

  const tbody = document.querySelector("#model-comparison-table tbody");
  const modelRows = [
    { label: "Consensus prediction (not decision-grade)", key: "Consensus", highlight: true },
    { label: "Ridge (Linear Baseline Candidate)", key: "Ridge" },
    { label: "XGBoost (Active Where Weight > 0)", key: "XGBoost" },
    { label: "LightGBM (Active Where Weight > 0)", key: "LightGBM" },
  ];

  let rowsHtml = modelRows
    .map((m) => {
      const mPreds = (data.predictions && data.predictions[m.key]) || null;
      const mIvs = (data.intervals && data.intervals[m.key]) || {};
      const cells = SUBTYPES.map((st) => {
        const val = mPreds ? mPreds[st] : null;
        if (val === undefined || val === null) {
          return `<td class="mono muted-note">-- (0.0 wt)</td>`;
        }
        const iv = m.key === "Consensus" ? mIvs[st] : null;
        const ciStr = iv ? ` <span class="muted-note">[${fmtNum(iv.lower, 2)}, ${fmtNum(iv.upper, 2)}]</span>` : "";
        return `<td class="mono">${m.highlight ? `<strong>${fmtNum(val, 3)}</strong>` : fmtNum(val, 3)}${ciStr}</td>`;
      }).join("");
      return `<tr><td>${m.highlight ? `<strong>${m.label}</strong>` : m.label}</td>${cells}</tr>`;
    })
    .join("");

  if (inDb) {
    const expCells = SUBTYPES.map((st) => {
      const v = dbVal[st];
      return `<td class="mono" style="color: var(--green); font-weight: 700;">${v !== null && v !== undefined ? fmtNum(v, 2) : "--"}</td>`;
    }).join("");
    rowsHtml = `<tr><td><strong style="color: var(--green);">Experimental Binding pKi (${escapeHtml(data.db_status)})</strong></td>${expCells}</tr>` + rowsHtml;
  }

  tbody.innerHTML = rowsHtml;

  const fmtFuncStatus = (raw) => {
    const s = String(raw || "");
    if (s === "abstain_fails_utility_vs_baseline") return "Abstained (Fails Utility vs 5-NN)";
    if (s === "abstain_insufficient_validated_data") return "Abstained (Insufficient Data)";
    if (s === "experimental_not_decision_grade") return "Experimental (Direction Unverified)";
    return s.replace(/_/g, " ").trim();
  };

  const fmtConfTier = (raw) => {
    const t = String(raw || "");
    if (t === "high_ge_70pct") return "High conf. (>=70% verified)";
    if (t === "moderate_50_to_70pct") return "Moderate conf. (50-70% verified)";
    if (t === "low_confidence_unverified_offline") return "Low conf. (<50% verified offline)";
    return t.replace(/_/g, " ").trim() || "N/A";
  };

  const fmtAbstainReason = (rawStatus, rawReason) => {
    const r = String(rawReason || "");
    if (rawStatus === "abstain_fails_utility_vs_baseline" || r.includes("fails_utility_vs_5nn_baseline")) {
      const m = r.match(/dR2_(-?\d+\.\d+)/);
      return `Worse than 5-NN baseline (${m ? `dR2 = ${m[1]}` : "dR2 < 0"}); small calibration set`;
    }
    if (r.includes("calib_mae_not_better_than_baseline")) return "Calibration MAE did not beat mean baseline";
    if (r.includes("insufficient_sample_size")) return "Insufficient calibration/test sample size";
    return r.replace(/_/g, " ").trim() || "Insufficient validated data";
  };

  const renderFuncTable = (tableId, taskKey) => {
    const ft = document.querySelector(`#${tableId} tbody`);
    if (!ft) return;
    const taskObj = (data.functional_endpoints && data.functional_endpoints[taskKey]) || {};
    const cellsMap = taskObj.cells || {};
    ft.innerHTML = SUBTYPES.map((st) => {
      const c = cellsMap[st] || { abstained: true, status: "abstain_insufficient_validated_data", reason: "insufficient_sample_size" };
      const confDisp = fmtConfTier(c.confidence_tier);
      if (c.abstained) {
        return `<tr>
          <td><strong>Human ${st}</strong></td>
          <td><span class="badge badge-amber">${escapeHtml(fmtFuncStatus(c.status))}</span></td>
          <td class="muted-note">Abstained (excluded from ranking)</td>
          <td class="muted-note">${escapeHtml(fmtAbstainReason(c.status, c.reason))}</td>
          <td class="muted-note">${escapeHtml(confDisp)}</td>
        </tr>`;
      }
      const iv = c.interval_90 || {};
      const adF = c.applicability_domain || {};
      const claimTag = String(c.calibration_claim || "").toLowerCase().includes("empirical") ? "Empirical only" : "Marginal only";
      return `<tr>
        <td><strong>Human ${st}</strong></td>
        <td><span class="badge badge-amber">Experimental (Direction Unverified)</span></td>
        <td class="mono"><strong>${fmtNum(c.prediction, 3)}</strong></td>
        <td class="mono">[${fmtNum(iv.lower, 2)}, ${fmtNum(iv.upper, 2)}] (w=${fmtNum(iv.width, 2)}) <span class="muted-note">(${claimTag})</span></td>
        <td class="muted-note">${escapeHtml(confDisp)} | AD: ${adF.in_domain ? "In" : "Out"} (${fmtNum(adF.tanimoto_max, 3)})</td>
      </tr>`;
    }).join("");
  };

  renderFuncTable("functional-ec50-table", "functional_ec50");
  renderFuncTable("functional-ic50-table", "functional_ic50");
}


function renderStructureTab(data) {
  const svgBox = document.getElementById("mol-2d-container");
  if (data.svg_2d && data.svg_2d.includes("<svg")) {
    svgBox.innerHTML = data.svg_2d;
  } else {
    svgBox.innerHTML = `<div class="muted-note">2D SVG rendering unavailable for this structure.</div>`;
  }

  const desc = data.descriptors || {};
  const strip = document.getElementById("struct-desc-strip");
  const pills = [
    ["MW", `${fmtNum(desc.MW, 1)} Da`],
    ["LogP", fmtNum(desc.LogP, 2)],
    ["TPSA", `${fmtNum(desc.TPSA, 1)} A^2`],
    ["HBD", desc.HBD],
    ["HBA", desc.HBA],
    ["RotBonds", desc.RotBonds],
    ["AromRings", desc.AromRings],
  ];
  strip.innerHTML = pills
    .map(([k, v]) => `<span class="desc-pill">${k}: <strong>${escapeHtml(v ?? "N/A")}</strong></span>`)
    .join("");

  const overlay = document.getElementById("mol-3d-status");
  overlay.classList.remove("hidden");
  overlay.textContent = "Click 'Generate 3D' or wait for ETKDGv3/MMFF94 conformer...";
}

async function load3DConformerOnDemand(force = false) {
  if (!state.currentPrediction) return;
  const smiles = state.currentPrediction.smiles;
  const overlay = document.getElementById("mol-3d-status");

  if (typeof $3Dmol === "undefined") {
    overlay.classList.remove("hidden");
    overlay.textContent = "3Dmol.js CDN unavailable offline. Use Download SDF / PDB buttons to inspect locally.";
    return;
  }

  if (!force && state.conformerSdf && state.conformerSmiles === smiles) {
    renderMol3d(state.conformerSdf);
    return;
  }

  overlay.classList.remove("hidden");
  overlay.textContent = "Generating ETKDGv3 / MMFF94 3D conformer...";

  try {
    const res = await apiJson("/api/export/3d", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ smiles, fmt: "sdf" }),
    });
    state.conformerSdf = res.content;
    state.conformerSmiles = smiles;
    renderMol3d(res.content);
  } catch (err) {
    overlay.classList.remove("hidden");
    overlay.textContent = `3D conformer failed: ${err.message}`;
  }
}

function renderMol3d(sdfBlock) {
  const el = document.getElementById("mol-3d-viewer");
  const overlay = document.getElementById("mol-3d-status");
  if (typeof $3Dmol === "undefined") return;

  el.innerHTML = "";
  const viewer = $3Dmol.createViewer(el, { backgroundColor: "#0b1120" });
  viewer.addModel(sdfBlock, "sdf");
  state.mol3dViewer = viewer;
  applyMol3dStyle();
  viewer.zoomTo();
  viewer.render();
  overlay.classList.add("hidden");
}

function applyMol3dStyle() {
  if (!state.mol3dViewer) return;
  const v = state.mol3dViewer;
  if (state.mol3dStyle === "stick") {
    v.setStyle({}, { stick: { radius: 0.16, colorscheme: "Jmol" } });
  } else if (state.mol3dStyle === "sphere") {
    v.setStyle({}, { sphere: { scale: 0.85, colorscheme: "Jmol" } });
  } else {
    v.setStyle({}, { stick: { radius: 0.14, colorscheme: "Jmol" }, sphere: { scale: 0.28, colorscheme: "Jmol" } });
  }
  v.render();
}

async function export3DFile(fmt) {
  if (!state.currentPrediction) return;
  try {
    const res = await apiJson("/api/export/3d", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ smiles: state.currentPrediction.smiles, fmt }),
    });
    downloadBlob(res.content, `ligand_conformer.${fmt}`, "chemical/x-mdl-sdfile");
  } catch (err) {
    alert(`Failed to export ${fmt.toUpperCase()}: ${err.message}`);
  }
}


function renderSelectivityTab(data) {
  const spec = data.selectivity_spectrum || {};
  const cons = (data.predictions && data.predictions.Consensus) || {};
  const ivs = (data.intervals && data.intervals.Consensus) || {};
  const ki = data.ki_values || {};

  const selBadge = document.getElementById("selectivity-class-badge");
  selBadge.textContent = spec.classification || "N/A";
  if (spec.interval_calibration_note) {
    selBadge.title = spec.interval_calibration_note;
  }

  const rankBody = document.querySelector("#selectivity-rank-table tbody");
  const ranked = spec.rank_hierarchy || SUBTYPES;
  rankBody.innerHTML = ranked
    .map((st, i) => {
      const iv = ivs[st] || {};
      const kInfo = ki[st] || {};
      const claimRaw = String((spec.calibration_claims_by_subtype && spec.calibration_claims_by_subtype[st]) || iv.claim_scope || "");
      const claimShort = claimRaw.includes("empirical") ? "Empirical only (not conformal)" : "Marginal only (tail <85%)";
      return `<tr>
        <td class="mono">#${i + 1}</td>
        <td><strong>Human ${st}</strong></td>
        <td class="mono">${fmtNum(cons[st], 3)}</td>
        <td class="mono">${escapeHtml(kInfo.display || "N/A")}</td>
        <td class="mono">[${fmtNum(iv.lower, 2)}, ${fmtNum(iv.upper, 2)}] <span class="muted-note">(${claimShort})</span></td>
      </tr>`;
    })
    .join("");

  const pairBody = document.querySelector("#pairwise-delta-table tbody");
  const deltas = spec.pairwise_deltas || data.selectivity_profile || {};
  pairBody.innerHTML = SUBTYPE_PAIRS.map(([a, b]) => {
    const key = `${a}_vs_${b}`;
    const d = deltas[key];
    const absD = d !== undefined && d !== null ? Math.abs(Number(d)) : null;
    const fold = absD !== null ? Math.pow(10, absD) : null;
    const favored = d > 0.05 ? a : d < -0.05 ? b : "Equipotent";
    const foldStr = fold !== null ? (fold >= 1000 ? `${fold.toFixed(0)}x` : `${fold.toFixed(1)}x`) : "N/A";
    return `<tr>
      <td><strong>${a} vs ${b}</strong></td>
      <td class="mono">${d !== undefined && d !== null ? (d >= 0 ? `+${fmtNum(d, 2)}` : fmtNum(d, 2)) : "N/A"}</td>
      <td class="mono">${foldStr}</td>
      <td><span class="badge ${favored === "Equipotent" ? "" : "badge-cyan"}">${favored}</span></td>
    </tr>`;
  }).join("");

  renderSelectivityRadar(data);
}

function renderSelectivityRadar(data) {
  const cons = (data.predictions && data.predictions.Consensus) || {};
  const dbVal = data.db_value || {};
  const rVals = SUBTYPES.map((st) => Number(cons[st] || 0));
  const theta = [...SUBTYPES, SUBTYPES[0]];
  const rClosed = [...rVals, rVals[0]];

  const traces = [
    {
      type: "scatterpolar",
      r: rClosed,
      theta,
      fill: "toself",
      fillcolor: "rgba(56, 189, 248, 0.22)",
      line: { color: "#38bdf8", width: 2.5 },
      marker: { color: "#38bdf8", size: 7 },
      name: "Consensus pKi",
    },
  ];

  if (data.in_database && SUBTYPES.some((st) => dbVal[st] !== null && dbVal[st] !== undefined)) {
    const expR = SUBTYPES.map((st) => (dbVal[st] !== null && dbVal[st] !== undefined ? Number(dbVal[st]) : null));
    traces.push({
      type: "scatterpolar",
      r: [...expR, expR[0]],
      theta,
      mode: "lines+markers",
      line: { color: "#4ade80", width: 2, dash: "dot" },
      marker: { color: "#4ade80", size: 8 },
      name: "Experimental pKi",
    });
  }

  renderPlotlyOrFallback("selectivity-radar-chart", traces, {
    margin: { l: 40, r: 40, t: 30, b: 30 },
    polar: {
      bgcolor: "#162032",
      radialaxis: { visible: true, range: [3.5, 10.5], gridcolor: "#334155", tickfont: { color: "#94a3b8" } },
      angularaxis: { gridcolor: "#334155", tickfont: { color: "#f8fafc", size: 13 } },
    },
    legend: { orientation: "h", y: -0.1, x: 0.5, xanchor: "center" },
  });
}


function renderEfficacySafetyAdmetTab(data) {
  const eff = data.functional_efficacy || {};
  const pocket = data.pocket_interactions || {};
  const safety = data.safety_profile || {};
  const cns = data.cns_admet || {};
  const qed = data.qed_profile || {};
  const pains = data.pains_alerts || [];

  const effBadge = document.getElementById("efficacy-class-badge");
  effBadge.textContent = eff.efficacy_class || "Unclassified";
  effBadge.className = `badge ${badgeClassFromText(eff.efficacy_class)}`;

  document.getElementById("efficacy-body").innerHTML = `
    <div class="kv-list">
      <div class="kv-row">
        <span class="kv-key">2D SMARTS MoA Hypothesis</span>
        <span class="kv-val"><strong>${escapeHtml(eff.mode_of_action || "N/A")}</strong></span>
      </div>
      <div class="kv-row">
        <span class="kv-key">Signaling Pathway (Gs / Gi)</span>
        <span class="kv-val">${escapeHtml(eff.signaling_pathway || "N/A")}</span>
      </div>
      <div class="kv-row">
        <span class="kv-key">Translational Indication</span>
        <span class="kv-val">${escapeHtml(eff.therapeutic_indication || "N/A")}</span>
      </div>
      <div class="kv-row">
        <span class="kv-key">${escapeHtml(pocket.asn_residue || "Asn6.55")} H-Bond Motif (2D)</span>
        <span class="kv-val">${pocket.asn_anchor_hbond ? `<span class="badge badge-green">Present</span>` : `<span class="badge">Not Detected</span>`}</span>
      </div>
      <div class="kv-row">
        <span class="kv-key">${escapeHtml(pocket.trp_residue || "Trp6.48")} Toggle Motif (2D)</span>
        <span class="kv-val">${pocket.trp_toggle_switch ? `<span class="badge badge-green">Present</span>` : `<span class="badge">Not Detected</span>`}</span>
      </div>
      <div class="kv-row">
        <span class="kv-key">ECL2 Phe168/171 Pi-Stacking (2D)</span>
        <span class="kv-val">${pocket.phe_pi_stacking ? `<span class="badge badge-green">Present (&ge;2 Arom Rings)</span>` : `<span class="badge">Low</span>`}</span>
      </div>
      <div class="kv-row">
        <span class="kv-key">Stereocenters (${escapeHtml(pocket.stereocenter_count ?? 0)})</span>
        <span class="kv-val">${escapeHtml(pocket.chiral_alert || "N/A")}</span>
      </div>
    </div>`;

  const safeBadge = document.getElementById("safety-overall-badge");
  safeBadge.textContent = (safety.overall_safety_index || "Unknown").split("(")[0].trim();
  safeBadge.className = `badge ${badgeClassFromText(safety.overall_safety_index)}`;

  document.getElementById("safety-body").innerHTML = `
    <div class="kv-list">
      <div class="kv-row">
        <span class="kv-key">Overall Safety Index</span>
        <span class="kv-val">${escapeHtml(safety.overall_safety_index || "N/A")}</span>
      </div>
      <div class="kv-row">
        <span class="kv-key">A1 Cardiac / AV-Block Risk</span>
        <span class="kv-val"><span class="badge ${badgeClassFromText(safety.a1_bradycardia_risk)}">${escapeHtml(safety.a1_bradycardia_risk || "N/A")}</span></span>
      </div>
      <div class="kv-row">
        <span class="kv-key">A3 Mast-Cell Degranulation</span>
        <span class="kv-val"><span class="badge ${badgeClassFromText(safety.a3_mast_cell_risk)}">${escapeHtml(safety.a3_mast_cell_risk || "N/A")}</span></span>
      </div>
      <div class="kv-row">
        <span class="kv-key">PDE1-10 Off-Target Alert</span>
        <span class="kv-val"><span class="badge ${badgeClassFromText(safety.pde_cross_reactivity)}">${escapeHtml(safety.pde_cross_reactivity || "N/A")}</span></span>
      </div>
    </div>
    <p class="muted-note mt-sm">Thresholds: High &ge; 7.5 pKi (&le;32 nM), Moderate 6.0-7.5 pKi (32 nM-1 &mu;M). Note: A1 AV-block and rodent A3 mast-cell liabilities are agonist-mediated; binding models do not determine agonism vs. antagonism.</p>`;

  const cnsBadge = document.getElementById("cns-mpo-badge");
  const mpoScore = Number(cns.cns_mpo_score || 0);
  const adMapAll = data.applicability_domain_by_subtype || {};
  const allOod = SUBTYPES.every((st) => !(adMapAll[st] && adMapAll[st].in_domain));
  cnsBadge.textContent = allOod
    ? `Outside AD · CNS-MPO-like: ${fmtNum(mpoScore, 2)} / 6.0`
    : `CNS-MPO-like: ${fmtNum(mpoScore, 2)} / 6.0`;
  cnsBadge.className = allOod
    ? "badge badge-amber"
    : `badge ${mpoScore >= 4.0 ? "badge-green" : mpoScore >= 3.0 ? "badge-amber" : "badge-cyan"}`;

  const mpoComps = cns.mpo_components || {};
  const barsHtml = Object.entries(mpoComps)
    .map(([k, v]) => {
      const pct = Math.max(0, Math.min(100, Number(v) * 100));
      return `<div class="mpo-bar-item">
        <div class="mpo-bar-head"><span>${escapeHtml(k)}</span><span class="mono">${fmtNum(v, 2)}</span></div>
        <div class="mpo-bar-track"><div class="mpo-bar-fill" style="width:${pct}%"></div></div>
      </div>`;
    })
    .join("");

  const oodNotice = allOod
    ? `<div class="muted-note" style="margin-bottom:8px; color: var(--amber);"><strong>Outside Adenosine AD across all subtypes:</strong> RDKit physicochemical heuristic only (not receptor-validated or BBB-calibrated).</div>`
    : "";

  document.getElementById("cns-admet-body").innerHTML = `
    ${oodNotice}
    <div class="kv-list">
      <div class="kv-row">
        <span class="kv-key">CNS Distribution Class</span>
        <span class="kv-val">${escapeHtml(cns.cns_class || "N/A")}</span>
      </div>
      <div class="kv-row">
        <span class="kv-key">Clark Empirical LogBB</span>
        <span class="kv-val mono">${fmtNum(cns.log_bb, 2)} (${escapeHtml(cns.bbb_status || "N/A")})</span>
      </div>
      <div class="kv-row">
        <span class="kv-key">Est. Basic pKa / cLogD7.4</span>
        <span class="kv-val mono">${escapeHtml(cns.est_pka_display || (cns.est_pka !== null && cns.est_pka !== undefined ? fmtNum(cns.est_pka, 1) : "None (Acidic/Neutral)"))} / ${fmtNum(cns.c_logd74, 2)}</span>
      </div>
    </div>
    <div class="mpo-bars">${barsHtml}</div>`;

  const painsBadge = document.getElementById("pains-badge");
  painsBadge.textContent = pains.length === 0 ? "PAINS Clean (0)" : `PAINS Alerts (${pains.length})`;
  painsBadge.className = `badge ${pains.length === 0 ? "badge-green" : "badge-red"}`;

  document.getElementById("druglikeness-body").innerHTML = `
    <div class="kv-list">
      <div class="kv-row">
        <span class="kv-key">QED (Drug-Likeness 0-1)</span>
        <span class="kv-val mono"><strong>${fmtNum(qed.qed, 4)}</strong></span>
      </div>
      <div class="kv-row">
        <span class="kv-key">Lipinski Rule of 5</span>
        <span class="kv-val">
          <span class="badge ${qed.lipinski_pass ? "badge-green" : "badge-red"}">
            ${qed.lipinski_pass ? "PASS" : "FAIL"} (${qed.lipinski_violations ?? 0} violations)
          </span>
        </span>
      </div>
      <div class="kv-row">
        <span class="kv-key">Veber's Rules (TPSA &le; 140, RotB &le; 10)</span>
        <span class="kv-val">
          <span class="badge ${qed.veber_pass ? "badge-green" : "badge-red"}">
            ${qed.veber_pass ? "PASS" : "FAIL"} (TPSA: ${fmtNum(qed.tpsa, 1)}, RotB: ${qed.rot_bonds ?? "N/A"})
          </span>
        </span>
      </div>
      <div class="kv-row">
        <span class="kv-key">Ro5 Descriptors (MW / LogP / HBD / HBA)</span>
        <span class="kv-val mono">${fmtNum(qed.mw, 1)} / ${fmtNum(qed.logp, 2)} / ${qed.hbd ?? 0} / ${qed.hba ?? 0}</span>
      </div>
      <div class="kv-row">
        <span class="kv-key">PAINS A/B/C Substructure Filter</span>
        <span class="kv-val">${pains.length ? escapeHtml(pains.join("; ")) : "No PAINS structural alerts detected"}</span>
      </div>
    </div>`;
}


async function loadChemicalSpaceAndShap(smiles, subtype) {
  const statusNote = document.getElementById("shap-status-note");
  statusNote.textContent = `Fetching nearest training analogs and local TreeSHAP attributions for Human ${subtype}...`;

  const [nbRes, shapRes] = await Promise.allSettled([
    apiJson(`/api/neighbors?smiles=${encodeURIComponent(smiles)}&subtype=${encodeURIComponent(subtype)}&top_k=5`),
    apiJson(`/api/shap?smiles=${encodeURIComponent(smiles)}&subtype=${encodeURIComponent(subtype)}&top_k=10`),
  ]);

  if (nbRes.status === "fulfilled") {
    renderNeighborsCards(nbRes.value.neighbors || []);
  } else {
    document.getElementById("neighbors-grid").innerHTML = `<div class="muted-note">Failed to load neighbors: ${escapeHtml(nbRes.reason.message)}</div>`;
  }

  if (shapRes.status === "fulfilled") {
    renderLocalShap(shapRes.value);
    statusNote.textContent = `Loaded local TreeSHAP and top-5 training analogs for Human ${subtype}.`;
  } else {
    document.getElementById("local-shap-chart").innerHTML = `<div class="chart-fallback">Local TreeSHAP unavailable: ${escapeHtml(shapRes.reason.message)}</div>`;
    document.querySelector("#local-shap-table tbody").innerHTML = "";
    statusNote.textContent = `TreeSHAP unavailable for Human ${subtype}.`;
  }
}

function renderLocalShap(shapData) {
  document.getElementById("shap-base-value").textContent = `Base expected value: ${fmtNum(shapData.base_value, 3)} pKi`;
  const feats = shapData.features || [];
  const reversed = [...feats].reverse();

  renderPlotlyOrFallback(
    "local-shap-chart",
    [
      {
        type: "bar",
        orientation: "h",
        y: reversed.map((f) => f.feature),
        x: reversed.map((f) => f.value),
        marker: { color: reversed.map((f) => (f.positive ? "#4ade80" : "#f87171")) },
        hovertemplate: "%{y}<br>SHAP: %{x:+.4f} pKi<extra></extra>",
      },
    ],
    {
      margin: { l: 150, r: 24, t: 20, b: 45 },
      xaxis: { title: "SHAP Contribution (delta pKi)", zeroline: true, zerolinecolor: "#94a3b8", gridcolor: "#334155" },
      yaxis: { automargin: true },
    }
  );

  const tbody = document.querySelector("#local-shap-table tbody");
  tbody.innerHTML = feats
    .map(
      (f) => `<tr>
        <td class="mono">${escapeHtml(f.feature)}</td>
        <td class="mono" style="color:${f.positive ? "var(--green)" : "var(--red)"}; font-weight:700;">${f.value >= 0 ? "+" : ""}${fmtNum(f.value, 4)}</td>
        <td>${escapeHtml(f.direction)}</td>
        <td>${escapeHtml(f.meaning)}</td>
      </tr>`
    )
    .join("");
}

function renderNeighborsCards(neighbors) {
  const grid = document.getElementById("neighbors-grid");
  if (!neighbors || !neighbors.length) {
    grid.innerHTML = `<div class="muted-note">No training-set analogs with measured experimental activity found for this subtype.</div>`;
    return;
  }

  grid.innerHTML = neighbors
    .map(
      (nb) => `<div class="neighbor-card">
        <div class="neighbor-svg">${nb.svg && nb.svg.includes("<svg") ? nb.svg : `<span class="muted-note">No 2D SVG</span>`}</div>
        <div class="neighbor-meta">
          <span>Sim: <strong>${fmtNum(nb.tanimoto, 3)}</strong></span>
          <span class="badge ${nb.pchembl >= 6.0 ? "badge-green" : "badge-amber"}">pKi: ${fmtNum(nb.pchembl, 2)}</span>
        </div>
        <div class="neighbor-smiles" title="${escapeHtml(nb.smiles)}">${escapeHtml(nb.smiles)}</div>
      </div>`
    )
    .join("");
}


function renderGpcrCatalogTable() {
  const tbody = document.querySelector("#gpcr-catalog-table tbody");
  if (!tbody) return;
  tbody.innerHTML = (state.catalog || [])
    .map((r) => {
      const pdbId = r["PDB ID"] || "";
      const dlHtml =
        r.available_local !== false && pdbId && pdbId !== "N/A"
          ? `<a class="btn btn-secondary btn-sm" href="/api/structures/${encodeURIComponent(pdbId)}" download="${escapeHtml(r.File || `${pdbId}.pdb`)}">Download PDB${r.size_kb ? ` (${fmtNum(r.size_kb, 0)} KB)` : ""}</a>`
          : `<span class="muted-note">Unavailable</span>`;
      return `<tr>
        <td><strong>${escapeHtml(r.Subtype)}</strong></td>
        <td><span class="badge ${r.State === "Active" ? "badge-green" : "badge-cyan"}">${escapeHtml(r.State)}</span></td>
        <td class="mono">${escapeHtml(pdbId)}</td>
        <td>${escapeHtml(r.Method)}</td>
        <td class="mono">${escapeHtml(r.Resolution)}</td>
        <td>${escapeHtml(r["Ligand / Complex"])}</td>
        <td>${escapeHtml(r.Reference)}</td>
        <td>${dlHtml}</td>
      </tr>`;
    })
    .join("");
}

async function loadGpcrStructure() {
  const subtype = document.getElementById("gpcr-subtype-select").value || "A2A";
  const confState = state.gpcrState || "active";
  const key = `${subtype}_${confState}`;

  const info = state.receptors[subtype] && state.receptors[subtype][confState];
  if (!info) return;

  const pdbId = info.pdb_id;
  document.getElementById("gpcr-viewer-title").textContent = info.title || `Human ${subtype} (${confState})`;
  document.getElementById("gpcr-pdb-badge").textContent = pdbId.startsWith("AF-") ? `AlphaFold ${pdbId}` : `PDB: ${pdbId}`;

  const dlBtn = document.getElementById("btn-dl-active-gpcr-pdb");
  if (dlBtn) {
    dlBtn.href = `/api/structures/${encodeURIComponent(pdbId)}`;
    dlBtn.setAttribute("download", info.local_file || `${pdbId}.pdb`);
    dlBtn.textContent = `Download ${pdbId}.pdb`;
  }

  document.getElementById("gpcr-meta-body").innerHTML = `
    <div class="kv-list">
      <div class="kv-row"><span class="kv-key">Subtype &amp; State</span><span class="kv-val">Human ${escapeHtml(subtype)} (${escapeHtml(confState)})</span></div>
      <div class="kv-row"><span class="kv-key">PDB Identifier</span><span class="kv-val mono">${escapeHtml(pdbId)}</span></div>
      <div class="kv-row"><span class="kv-key">Prepared Local File</span><span class="kv-val mono">${escapeHtml(info.local_file || `${pdbId}.pdb`)}</span></div>
      <div class="kv-row"><span class="kv-key">Experimental Method</span><span class="kv-val">${escapeHtml(info.method)}</span></div>
      <div class="kv-row"><span class="kv-key">Resolution</span><span class="kv-val mono">${escapeHtml(info.resolution)}</span></div>
      <div class="kv-row"><span class="kv-key">Co-Complex Ligand</span><span class="kv-val">${escapeHtml(info.ligand_name)} (${escapeHtml(info.ccd)})</span></div>
      <div class="kv-row"><span class="kv-key">Activation Mechanism</span><span class="kv-val">${escapeHtml(info.mechanism)}</span></div>
      <div class="kv-row"><span class="kv-key">CADD Structural Note</span><span class="kv-val">${escapeHtml(info.cadd_note)}</span></div>
    </div>`;

  if (state.gpcrLoadedKey === key) return;

  const container = document.getElementById("gpcr-3d-viewer");
  const overlay = document.getElementById("gpcr-3d-status");

  if (typeof $3Dmol === "undefined") {
    overlay.classList.remove("hidden");
    overlay.textContent = `3Dmol.js CDN unavailable offline. Use the Download ${pdbId}.pdb button above to inspect locally.`;
    return;
  }

  overlay.classList.remove("hidden");
  overlay.textContent = `Loading prepared local structure ${pdbId}.pdb...`;
  container.innerHTML = "";

  try {
    const resp = await fetch(`/api/structures/${encodeURIComponent(pdbId)}`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const pdbText = await resp.text();
    const viewer = $3Dmol.createViewer(container, { backgroundColor: "#0b1120" });
    viewer.addModel(pdbText, "pdb");
    viewer.setStyle({}, { cartoon: { color: "spectrum" } });
    if (info.ccd && info.ccd !== "N/A") {
      viewer.setStyle({ resn: info.ccd }, { stick: { radius: 0.25, colorscheme: "greenCarbon" }, sphere: { scale: 0.35 } });
    }
    viewer.zoomTo();
    viewer.render();
    overlay.classList.add("hidden");
    state.gpcrViewer = viewer;
    state.gpcrLoadedKey = key;
  } catch (err) {
    overlay.classList.remove("hidden");
    overlay.textContent = `Failed loading local structure ${pdbId}: ${err.message}`;
  }
}


async function loadProvenance() {
  try {
    const prov = await apiJson("/api/provenance");
    state.provenanceLoaded = true;
    document.getElementById("prov-schema-badge").textContent = prov.schema || "adeno-provenance/v3";

    const kpis = [
      ["Run ID", prov.run_id || "N/A"],
      ["Platform Version", `v${prov.version || prov.app_version || "3.0.0"}`],
      ["Snapshot Mode", prov.snapshot_mode || "offline_frozen_option_a_plus"],
      ["Git Commit", (prov.git && prov.git.commit) ? prov.git.commit.slice(0, 12) : "N/A"],
      ["Split SHA-256", prov.split_manifest_sha256 ? prov.split_manifest_sha256.slice(0, 16) : "N/A"],
      ["Hashed Artifacts", Object.keys(prov.artifact_sha256 || prov.artifacts || {}).length],
    ];

    document.getElementById("provenance-summary-grid").innerHTML = kpis
      .map(
        ([label, val]) => `<div class="kpi-card">
          <div class="kpi-label">${escapeHtml(label)}</div>
          <div class="kpi-value" style="font-size:15px; word-break:break-all;">${escapeHtml(val)}</div>
        </div>`
      )
      .join("");

    const rows = [];
    for (const [k, v] of Object.entries(prov.raw_snapshot_hashes || {})) {
      rows.push(["Raw Immutable Snapshot", k, String(v || "").slice(0, 16)]);
    }
    for (const [k, v] of Object.entries(prov.artifact_sha256 || prov.artifacts || {})) {
      rows.push(["v3 Artifact", k, String(v || "").slice(0, 16)]);
    }

    document.querySelector("#provenance-hashes-table tbody").innerHTML = rows
      .map(
        ([cat, path, hash]) => `<tr>
          <td><span class="badge ${cat.includes("Raw") ? "badge-cyan" : "badge-green"}">${cat}</span></td>
          <td class="mono">${escapeHtml(path)}</td>
          <td class="mono">${escapeHtml(hash)}</td>
        </tr>`
      )
      .join("");
  } catch (err) {
    document.getElementById("provenance-summary-grid").innerHTML = `<div class="muted-note">Failed loading provenance: ${escapeHtml(err.message)}</div>`;
  }
}


function bindBatchWorkspaceEvents() {
  const slider = document.getElementById("batch-threshold-slider");
  const valEl = document.getElementById("batch-threshold-value");
  if (slider && valEl) {
    slider.addEventListener("input", () => {
      valEl.textContent = Number(slider.value).toFixed(1);
    });
  }

  document.getElementById("btn-load-sample-batch").addEventListener("click", () => {
    const lines = Object.values(state.presets).map((p) => p.smiles);
    document.getElementById("batch-smiles-textarea").value = lines.join("\n");
  });

  document.getElementById("batch-file-input").addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = async () => {
      const text = String(reader.result || "");
      const statusBar = document.getElementById("batch-status-bar");
      try {
        const parsed = await apiJson("/api/batch/parse", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ raw_text: text }),
        });
        const list = parsed.smiles_list || [];
        document.getElementById("batch-smiles-textarea").value = list.join("\n");
        setBanner(
          statusBar,
          `Loaded ${list.length} SMILES from "${file.name}" (detected column: ${parsed.detected_column || "auto"}).`,
          "info"
        );
      } catch {
        const fallback = parseSmilesFromUpload(text);
        document.getElementById("batch-smiles-textarea").value = fallback.join("\n");
      }
    };
    reader.readAsText(file);
    e.target.value = "";
  });

  document.getElementById("btn-run-batch").addEventListener("click", runBatchScreening);
  document.getElementById("btn-export-batch-csv").addEventListener("click", exportBatchCsv);

  document.querySelectorAll("#batch-results-table th[data-sort-key]").forEach((th) => {
    th.addEventListener("click", () => {
      const key = th.dataset.sortKey;
      if (state.batchSort.key === key) {
        state.batchSort.dir = state.batchSort.dir === "desc" ? "asc" : "desc";
      } else {
        state.batchSort.key = key;
        state.batchSort.dir = "desc";
      }
      renderBatchTable();
    });
  });
}

function parseSmilesFromUpload(rawText) {
  const lines = rawText.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  if (!lines.length) return [];
  const firstCols = lines[0].split(/[,\t]/).map((c) => c.trim().toLowerCase());
  const smiColIdx = firstCols.findIndex((c) => c === "smiles" || c === "canonical_smiles");
  const startIdx = smiColIdx >= 0 ? 1 : 0;
  const colIdx = smiColIdx >= 0 ? smiColIdx : 0;

  const out = [];
  for (let i = startIdx; i < lines.length; i++) {
    const parts = lines[i].split(/[,\t\s]+/);
    const cand = parts[colIdx] || parts[0];
    if (cand) out.push(cand.trim());
  }
  return out;
}

async function runBatchScreening() {
  const raw = document.getElementById("batch-smiles-textarea").value;
  const lines = raw
    .split(/\r?\n/)
    .map((l) => l.trim().split(/[\s,]+/)[0])
    .filter(Boolean);

  const batchSliderEl = document.getElementById("batch-threshold-slider");
  const threshold = batchSliderEl ? Number(batchSliderEl.value) : 6.0;
  const statusBar = document.getElementById("batch-status-bar");
  const btn = document.getElementById("btn-run-batch");

  if (!lines.length) {
    setBanner(statusBar, "Paste or upload at least one SMILES string.", "error");
    return;
  }
  if (lines.length > 250) {
    setBanner(statusBar, `Submitted ${lines.length} SMILES. Maximum batch size is 250.`, "error");
    return;
  }

  btn.disabled = true;
  btn.textContent = "Screening...";
  setBanner(statusBar, `Screening ${lines.length} compounds across A1, A2A, A2B, and A3...`, "loading");

  try {
    const res = await apiJson("/api/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ smiles_list: lines, threshold }),
    });
    state.batchData = res;
    setBanner(statusBar, null);
    document.getElementById("batch-results-shell").classList.remove("hidden");

    const kpis = [
      ["Submitted", res.total_submitted],
      ["Valid Screened", res.valid_count],
      [`Hits (>= ${fmtNum(threshold, 1)} pKi)`, res.hit_count],
      ["Invalid SMILES", res.invalid_count],
    ];
    document.getElementById("batch-kpi-grid").innerHTML = kpis
      .map(([l, v]) => `<div class="kpi-card"><div class="kpi-label">${l}</div><div class="kpi-value">${v}</div></div>`)
      .join("");

    renderBatchTable();
  } catch (err) {
    setBanner(statusBar, `Batch screening failed: ${err.message}`, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Batch Screening";
  }
}

function renderBatchTable() {
  if (!state.batchData) return;
  const rows = [...(state.batchData.results || [])];
  const { key, dir } = state.batchSort;

  rows.sort((a, b) => {
    const va = a[key];
    const vb = b[key];
    if (va === vb) return 0;
    if (va === null || va === undefined) return 1;
    if (vb === null || vb === undefined) return -1;
    if (typeof va === "number" && typeof vb === "number") {
      return dir === "asc" ? va - vb : vb - va;
    }
    return dir === "asc" ? String(va).localeCompare(String(vb)) : String(vb).localeCompare(String(va));
  });

  const tbody = document.querySelector("#batch-results-table tbody");
  tbody.innerHTML = rows
    .map(
      (r) => `<tr>
        <td class="mono">${r.index}</td>
        <td class="smiles-cell" title="${escapeHtml(r.smiles)}">${escapeHtml(r.smiles)}</td>
        <td><span class="badge ${r.is_hit ? "badge-green" : ""}">${escapeHtml(r.best_target)}</span></td>
        <td class="mono"><strong>${fmtNum(r.max_pki, 2)}</strong></td>
        <td class="mono">${fmtNum(r.A1, 2)}</td>
        <td class="mono">${fmtNum(r.A2A, 2)}</td>
        <td class="mono">${fmtNum(r.A2B, 2)}</td>
        <td class="mono">${fmtNum(r.A3, 2)}</td>
        <td class="mono">${fmtNum(r.selectivity_margin, 2)}</td>
        <td class="mono">${fmtNum(r.tanimoto_max, 3)}</td>
        <td class="mono">${fmtNum(r.cns_mpo, 2)}</td>
        <td><span class="badge ${r.db_status === "de_novo" ? "badge-cyan" : "badge-green"}">${escapeHtml(r.db_status)}</span></td>
        <td><button type="button" class="btn btn-secondary btn-sm" data-profile-smiles="${escapeHtml(r.smiles)}">Profile</button></td>
      </tr>`
    )
    .join("");

  tbody.querySelectorAll("[data-profile-smiles]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const smi = btn.dataset.profileSmiles;
      document.getElementById("preset-select").value = "__custom__";
      document.getElementById("smiles-input").value = smi;
      switchWorkspace("single");
      runSinglePrediction();
    });
  });
}

function exportBatchCsv() {
  if (!state.batchData || !state.batchData.results) return;
  const cols = ["index", "smiles", "best_target", "max_pki", "A1", "A2A", "A2B", "A3", "selectivity_margin", "selectivity_fold", "tanimoto_max", "in_domain", "cns_mpo", "db_status"];
  const header = cols.join(",");
  const body = state.batchData.results
    .map((r) => cols.map((c) => `"${String(r[c] ?? "").replace(/"/g, '""')}"`).join(","))
    .join("\n");
  downloadBlob(`${header}\n${body}\n`, "adenosine_batch_screening.csv", "text/csv;charset=utf-8");
}


function bindBenchmarkFilters() {
  document.getElementById("parity-subtype-filter").addEventListener("change", renderParityAndResiduals);
  document.getElementById("parity-model-filter").addEventListener("change", renderParityAndResiduals);
  const gShapEl = document.getElementById("global-shap-subtype");
  if (gShapEl) gShapEl.addEventListener("change", renderGlobalShapChart);
  document.getElementById("yrand-subtype").addEventListener("change", renderYRandChart);
}

async function loadBenchmarks() {
  const statusBar = document.getElementById("bench-status-bar");
  setBanner(statusBar, "Loading v3 evaluation metrics, canonical endpoint summary, open blockers, and XGBoost Y-randomization...", "loading");

  try {
    const data = await apiJson("/api/benchmarks");
    state.benchmarksData = data;
    state.benchmarksLoaded = true;
    setBanner(statusBar, null);
    document.getElementById("bench-content").classList.remove("hidden");

    renderBenchmarkKpisAndTables(data);
    renderParityAndResiduals();
    renderOpenBlockers(data);
    renderDatasetDiagnostics(data);
    renderYRandChart();
  } catch (err) {
    setBanner(statusBar, `Failed to load benchmarks: ${err.message}`, "error");
  }
}

function renderBenchmarkKpisAndTables(data) {
  const ev = data.evaluation_report_v3 || {};
  const macro = ev.binding_ki_kd_macro_average_secondary || {};
  const bCells = (ev.cells && ev.cells.binding_ki_kd) || {};
  const p4 = data.phase4_audit || {};

  const kpis = [
    ["Macro R2 (Secondary*)", fmtNum(macro.mean_r2, 3), "*Overlapping molecules across subtypes"],
    ["Macro MAE (Secondary*)", fmtNum(macro.mean_mae, 3), "pKi units"],
    ["Macro 5-NN R2", fmtNum(macro.mean_5nn_r2, 3), "Chiral Morgan Tanimoto baseline"],
    ["Macro 90% Cov. (Marg.)", fmtPct(macro.mean_coverage_90, 1), `Mean width: ${fmtNum(macro.mean_width, 2)}`],
    ["Decision-Grade Cells", "0 / 12", "Open tail & recal blockers"],
    ["Independent Audit", p4.n_checks ? `${p4.n_passed}/${p4.n_checks} PASS` : "N/A", `Run: ${(ev.run_id || "N/A").slice(0, 18)}`],
  ];

  document.getElementById("bench-kpi-grid").innerHTML = kpis
    .map(
      ([label, val, sub]) => `<div class="kpi-card">
        <div class="kpi-label">${escapeHtml(label)}</div>
        <div class="kpi-value">${escapeHtml(val)}</div>
        <div class="kpi-sub">${escapeHtml(sub)}</div>
      </div>`
    )
    .join("");

  const tbody = document.querySelector("#bench-subtype-table tbody");
  tbody.innerHTML = SUBTYPES.map((st) => {
    const c = bCells[st] || {};
    const m = c.test_metrics_v3 || {};
    const ci = (c.test_cluster_bootstrap_95ci && c.test_cluster_bootstrap_95ci.r2) || [];
    const nn5 = (c.baselines && c.baselines.nn5_chiral_tanimoto) || {};
    const p5 = c.paired_vs_5nn_cluster_bootstrap || {};
    const claimShort = String(c.calibration_claim || "").includes("empirical")
      ? "Empirical only (not conformal)"
      : "Marginal only (tail >=7.5: 81.7%)";
    const isInconclusive = p5.p_model_not_better_r2 !== undefined && p5.p_model_not_better_r2 !== null && p5.p_model_not_better_r2 >= 0.05;
    const dStr = p5.delta_r2 !== undefined && p5.delta_r2 !== null
      ? `${p5.delta_r2 >= 0 ? "+" : ""}${fmtNum(p5.delta_r2, 3)} (p=${fmtNum(p5.p_model_not_better_r2, 3)}${isInconclusive ? ", inconclusive" : ""})`
      : "N/A";
    const ciStr = ci.length === 2 ? ` [${fmtNum(ci[0], 2)}, ${fmtNum(ci[1], 2)}]` : "";
    return `<tr>
      <td><strong>Human ${st}</strong></td>
      <td class="mono">${c.n_test ?? "N/A"}</td>
      <td class="mono"><strong>${fmtNum(m.r2, 3)}</strong>${ciStr}</td>
      <td class="mono">${fmtNum(m.spearman_rho, 3)}</td>
      <td class="mono">${fmtNum(m.mae, 3)}</td>
      <td class="mono">${fmtNum(nn5.r2, 3)}</td>
      <td class="mono">${dStr}</td>
      <td class="mono">${fmtPct(m.coverage_90, 1)} (${fmtNum(m.mean_width, 2)})</td>
      <td><span class="badge badge-amber">${escapeHtml(claimShort)}</span></td>
    </tr>`;
  }).join("");

  const traces = [
    { name: "v3 Consensus", x: SUBTYPES, y: SUBTYPES.map((st) => ((bCells[st] || {}).test_metrics_v3 || {}).r2), type: "bar", marker: { color: "#38bdf8" } },
    { name: "5-NN Chiral Tanimoto", x: SUBTYPES, y: SUBTYPES.map((st) => (((bCells[st] || {}).baselines || {}).nn5_chiral_tanimoto || {}).r2), type: "bar", marker: { color: "#64748b" } },
  ];

  renderPlotlyOrFallback("bench-r2-bar-chart", traces, {
    barmode: "group",
    yaxis: { title: "Held-Out Dev Test R2", gridcolor: "#334155", zerolinecolor: "#94a3b8" },
    legend: { orientation: "h", y: 1.12, x: 0.5, xanchor: "center" },
  });
}

function renderParityAndResiduals() {
  const rows = (state.benchmarksData && state.benchmarksData.holdout_predictions_v3) || [];
  const subFilter = document.getElementById("parity-subtype-filter").value;
  const modelKey = document.getElementById("parity-model-filter").value;

  const filtered = rows.filter((r) => {
    const matchSub = subFilter === "ALL" || r.subtype === subFilter;
    return matchSub && r.y_true !== null && r[modelKey] !== null && r[modelKey] !== undefined;
  });

  if (!filtered.length) {
    document.getElementById("bench-parity-chart").innerHTML = `<div class="chart-fallback">No holdout predictions available for the selected filter.</div>`;
    document.getElementById("bench-residual-chart").innerHTML = `<div class="chart-fallback">No residuals available.</div>`;
    return;
  }

  const yTrue = filtered.map((r) => r.y_true);
  const yPred = filtered.map((r) => r[modelKey]);
  const residuals = filtered.map((r) => r[modelKey] - r.y_true);
  const minVal = Math.min(...yTrue, ...yPred);
  const maxVal = Math.max(...yTrue, ...yPred);

  renderPlotlyOrFallback(
    "bench-parity-chart",
    [
      {
        type: "scattergl",
        mode: "markers",
        x: yTrue,
        y: yPred,
        text: filtered.map((r) => `${r.subtype} | ${r.smiles}`),
        marker: { color: "#38bdf8", size: 5, opacity: 0.55 },
        name: "Held-Out Dev Test Compounds",
        hovertemplate: "%{text}<br>True: %{x:.2f}<br>Pred: %{y:.2f}<extra></extra>",
      },
      {
        type: "scatter",
        mode: "lines",
        x: [minVal, maxVal],
        y: [minVal, maxVal],
        line: { color: "#4ade80", dash: "dash", width: 2 },
        name: "Ideal Parity (y = x)",
      },
    ],
    {
      title: { text: `v3 Holdout Parity (n=${filtered.length})`, font: { size: 13 } },
      xaxis: { title: "Experimental pKi (y_true)", gridcolor: "#334155" },
      yaxis: { title: "Predicted pKi", gridcolor: "#334155" },
      legend: { orientation: "h", y: -0.2, x: 0.5, xanchor: "center" },
    }
  );

  renderPlotlyOrFallback(
    "bench-residual-chart",
    [
      {
        type: "histogram",
        x: residuals,
        nbinsx: 40,
        marker: { color: "#38bdf8", line: { color: "#0f172a", width: 1 } },
        name: "Residuals",
      },
    ],
    {
      title: { text: "Residual Distribution (y_pred - y_true)", font: { size: 13 } },
      xaxis: { title: "Prediction Residual (pKi)", gridcolor: "#334155", zeroline: true, zerolinecolor: "#f87171" },
      yaxis: { title: "Compound Count", gridcolor: "#334155" },
    }
  );
}

function renderOpenBlockers(data) {
  const el = document.getElementById("bench-blockers-list");
  if (!el) return;
  const blockers = ((data.evaluation_report_v3 || {}).open_blockers) || [];
  if (!blockers.length) {
    el.innerHTML = `<div class="muted-note">No blockers reported.</div>`;
    return;
  }
  el.innerHTML = `<ul class="guide-list">${blockers.map((b) => `<li>${escapeHtml(b)}</li>`).join("")}</ul>`;
}

function renderDatasetDiagnostics(data) {
  const es = data.endpoint_summary || {};
  const fa = data.filter_audit || {};
  const cc = fa.conservation_check || {};
  const evCells = ((data.evaluation_report_v3 || {}).cells) || {};

  document.getElementById("diag-assay-breakdown").textContent =
    `Raw: ${Number(cc.sum || 0).toLocaleString()} rows -> exact conservation: ${cc.exact_match ? "YES" : "NO"} (exact=${Number(cc.exact_eligible_raw ?? cc.exact_raw ?? 0).toLocaleString()}, censored=${Number(cc.censored_raw || 0).toLocaleString()}, quarantined=${Number(cc.quarantined_raw || 0).toLocaleString()})`;

  const kpis = [
    ["Canonical Rows", Number(es.total_canonical_rows || 0).toLocaleString()],
    ["Unique Entities", Number(es.total_unique_entities || 0).toLocaleString()],
    ["Murcko Scaffolds", Number(es.total_unique_scaffolds || 0).toLocaleString()],
    ["Unique InChIKey14", Number(es.total_unique_inchikey14 || 0).toLocaleString()],
    ["Snapshot Mode", es.snapshot_mode || "offline_frozen_option_a_plus"],
  ];

  document.getElementById("diag-kpi-grid").innerHTML = kpis
    .map(([l, v]) => `<div class="kpi-card"><div class="kpi-label">${escapeHtml(l)}</div><div class="kpi-value" style="font-size:17px;">${escapeHtml(v)}</div></div>`)
    .join("");

  const rows = [];
  for (const [task, subs] of Object.entries(es.cells || {})) {
    for (const st of SUBTYPES) {
      const d = subs[st];
      if (!d) continue;
      const tier = (evCells[task] && evCells[task][st] && evCells[task][st].readiness_tier) || d.modeling_eligibility || "N/A";
      rows.push(`<tr>
        <td><strong>${escapeHtml(d.label || task)}</strong></td>
        <td>${escapeHtml(st)}</td>
        <td class="mono">${Number(d.n_entities || 0).toLocaleString()}</td>
        <td class="mono">${Number(d.n_scaffolds || 0).toLocaleString()}</td>
        <td class="mono">${fmtNum(d.pct_confidence_verified_all, 1)}%</td>
        <td><span class="badge ${badgeClassFromText(tier)}">${escapeHtml(tier)}</span></td>
      </tr>`);
    }
  }
  document.querySelector("#diag-subtype-table tbody").innerHTML = rows.join("");
}

function renderGlobalShapChart() {
  return;
}

function renderYRandChart() {
  const yr = state.benchmarksData && state.benchmarksData.y_randomization_v3;
  const st = document.getElementById("yrand-subtype").value;
  const sub = yr && yr.per_subtype && yr.per_subtype[st];

  if (!sub || !sub.shuffled_r2_scores) {
    document.getElementById("bench-yrand-chart").innerHTML = `<div class="chart-fallback">Y-Randomization control data unavailable for ${st}.</div>`;
    return;
  }

  renderPlotlyOrFallback(
    "bench-yrand-chart",
    [
      {
        type: "histogram",
        x: sub.shuffled_r2_scores,
        nbinsx: 15,
        marker: { color: "#64748b", line: { color: "#0f172a", width: 1 } },
        name: "Shuffled Null R2",
      },
    ],
    {
      margin: { l: 50, r: 24, t: 28, b: 45 },
      xaxis: { title: "Holdout R2 (Matched XGBoost Baseline Only)", range: [Math.min(-0.30, ...sub.shuffled_r2_scores) - 0.05, Math.max(0.75, sub.real_r2 + 0.08)], gridcolor: "#334155" },
      yaxis: { title: "Null Permutations (n=100)", gridcolor: "#334155" },
      shapes: [
        {
          type: "line",
          x0: sub.real_r2,
          x1: sub.real_r2,
          y0: 0,
          y1: 1,
          yref: "paper",
          line: { color: "#4ade80", width: 3, dash: "dash" },
        },
      ],
      annotations: [
        {
          x: sub.real_r2,
          y: 0.95,
          yref: "paper",
          text: `Real XGB R2 = ${fmtNum(sub.real_r2, 3)}`,
          showarrow: false,
          xanchor: "right",
          font: { color: "#4ade80", size: 12 },
        },
      ],
    }
  );

  document.getElementById("bench-yrand-meta").textContent =
    `Scope: Single matched XGBoost baseline only (not full consensus) | Real R2: ${fmtNum(sub.real_r2, 3)} | Shuffled Mean R2: ${fmtNum(sub.shuffled_mean_r2, 3)} (SD: ${fmtNum(sub.shuffled_std_r2, 3)}) | p-value: ${fmtNum(sub.p_value, 4)} | Leakage warning: ${sub.leakage_warning ? "Yes" : "No"}`;
}
