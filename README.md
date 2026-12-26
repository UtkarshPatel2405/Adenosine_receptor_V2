# Adenosine Receptor Profiler (v3.0.0)

Multi-target cheminformatics and QSAR research platform for human adenosine GPCR subtypes (`A1`, `A2A`, `A2B`, `A3`).

> **Submission Framing — Honest Development Benchmark Only (`0/12` Decision-Grade Cells, `RUN_ID: ADENO_V3_20261222_144241_1429bb`).**
> v3 is defensible as an **honest development benchmark with documented limitations**, not a validated decision-grade or finite-sample conformal predictor. Claiming finite-sample conformal validity or decision-grade performance requires resolving the open blockers below in a v4 rebuild evaluated on a fresh, never-inspected external test set.
> All 90% prediction intervals are **marginal only** (`A1`'s `marginal_90_conformal_only` label does **not** imply conditional or tail 90% coverage; `A1 >=7.5` covers at `81.7%`, `A2B <6.0` at `84.4%`, `A3 <6.0` at `78.9%`). Cells with 2-DOF linear recalibration refitted on `train_calib` (`A2A`, `A2B`, `A3`) provide **`empirical_calibration_only` (not conformal-valid)**. Functional models are strictly labeled **direction unverified** and excluded from ranking (`5/8` functional cells abstain, including `A2B EC50`, which fails utility vs the `5-NN` baseline).

## Scope & Scientific Remediation (v3)

This v3 production pipeline replaces legacy mixed-modality v1/v2 outputs (archived under `outputs/archive_v1_dev_only/` as superseded development artifacts) with:

- **Option A+ Immutable Offline Snapshot (`data/raw/`):** `6` raw files SHA-256 hashed (`54,702` raw rows) with exact row conservation (`51,313` exact + `40` censored + `3,349` quarantined = `54,702`).
- **Strict Endpoint Separation (`data/processed/canonical/canonical_endpoints.parquet`):**
  - `binding_ki_kd`: pure `assay_type = B` (`Ki`/`Kd` only; `20,418` total canonical rows across all tasks, `10,664` unique entities, `3,810` Murcko scaffolds, `10,272` `InChIKey14`).
  - `functional_ec50`: labeled **`Functional EC50 - direction unverified`** (pure `assay_type = F`, `EC50_only`).
  - `functional_ic50`: labeled **`Functional IC50 - direction unverified`** (pure `assay_type = F`, `IC50_only`).
  - `apparent_binding_ic50`: quarantined (`assay_type = B`, `IC50_only`), never modeled or pooled with functional tasks.
  - Censored records (`38` unique upper-bounded records) stored in `censored_records.parquet` with `censor_direction = "upper_bound_p_lt"`, `p_upper_bound`, and `p_value = NaN` (never imputed as exact points). Cross-database dedup conflict (`1`) logged and retained.
- **Global Leak-Free Split (`data/processed/canonical/global_split_v3.json`):** Connected components uniting tautomer-canonicalized `InChIKey14` and Bemis-Murcko scaffolds (`split_sha256: baafb45f59e6b880503461de78f77e5d2347a9f6315b86b8228f50def1135d33`), yielding `train_fit = 6,825`, `train_calib = 1,706`, and `test = 2,133` entities with **0 overlap verified across all 6 identity keys** (`entity_id`, `canonical_smiles`, `canonical_tautomer_smiles`, `inchikey14`, `murcko_scaffold`, `group_id`). Stereochemistry is preserved in `entity_id` and Morgan fingerprints (`includeChirality=True`).
- **Candidate Models & Honest Reporting:** Candidate families are `Ridge`, `XGBoost`, `LightGBM`, and `RandomForest` inside fold-safe `CanonicalFeaturePreprocessor` pipelines. On `binding_ki_kd`, **Random Forest receives weight `0.0` on all four subtypes** and is not part of any active binding ensemble.

## Primary Benchmark Results (`RUN_ID: ADENO_V3_20261222_144241_1429bb`)

All confidence intervals use **1,000-resample connected-component cluster bootstrap** on the held-out development `test` partition (previously inspected during remediation; not used for fitting/calibration; `outputs/v3/evaluation_report_v3.json`).

### Binding `binding_ki_kd` (Primary Per-Subtype Results)

| Subtype | n (fit / cal / test) | R² (95% CI) | MAE | RMSE | Spearman ρ | 5-NN R² | Paired ΔR² vs 5-NN (95% CI, p) | Marg. 90% Cov (95% CI) | Width | Active Weights (RF=0) | Dist. Scale | Calibration Claim |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | --- | --- | --- |
| A1 | 2,768 / 746 / 893 | 0.451 (0.301–0.566) | 0.608 | 0.794 | 0.669 | 0.361 | +0.090 (+0.021–+0.167, p=0.004) | 91.2% (86.1–94.4%) | 2.64 | XGB 0.80, Ridge 0.20 | Off | Marginal 90% only (tail >=7.5: 81.7%) |
| A2A | 3,155 / 860 / 1,023 | 0.651 (0.537–0.723) | 0.537 | 0.703 | 0.803 | 0.599 | +0.051 (+0.008–+0.100, p=0.011) | 91.7% (89.2–93.9%) | 2.42 | XGB 0.45, LGB 0.32, Ridge 0.23 | Active | `empirical_calibration_only` (not conformal-valid) |
| A2B | 1,146 / 295 / 363 | 0.548 (0.299–0.670) | 0.561 | 0.738 | 0.722 | 0.410 | +0.138 (-0.119–+0.441, p=0.197, inconclusive) | 93.4% (90.2–96.2%) | 2.59 | LGB 0.74, Ridge 0.26 | Off | `empirical_calibration_only` (not conformal-valid) |
| A3 | 2,754 / 742 / 889 | 0.515 (0.308–0.660) | 0.664 | 0.850 | 0.697 | 0.422 | +0.093 (+0.033–+0.168, p<0.001) | 89.8% (86.2–93.4%) | 2.72 | LGB 0.42, XGB 0.42, Ridge 0.16 | Off | `empirical_calibration_only` (not conformal-valid) |

*Paired gains vs `5-NN`:* Supported on `A1` (`p=0.004`), `A2A` (`p=0.011`), and `A3` (`p<0.001`, 0/1,000 bootstrap resamples). **`A2B` (`dR2 = +0.138`, 95% CI `[-0.119, +0.441]`, `p=0.197`) is statistically inconclusive vs `5-NN` and must not be claimed superior.**

*Secondary binding macro-average (correlated overlapping molecules across subtypes):* mean `R² = 0.541`, `MAE = 0.593`, `RMSE = 0.771`, marginal `90% coverage = 91.5%`, mean width `2.593`, mean `5-NN R² = 0.448`.

### Functional Tasks (`direction unverified`, Excluded from Ranking)

| Task | Subtype | n (fit / cal / test) | Verified Conf% | Readiness Status | R² (95% CI) | 5-NN R² | Paired ΔR² (p) | Notes |
| --- | --- | ---: | ---: | --- | --- | ---: | --- | --- |
| EC50 - direction unverified | A1 | 194 / 49 / 61 | 67.8% | `experimental_not_decision_grade` | 0.809 (0.222–0.861) | 0.787 | +0.023 (0.365) | Small `n_calib = 49` |
| EC50 - direction unverified | A2A | 148 / 49 / 55 | 49.2% | `abstain_insufficient_validated_data` | — | — | — | Abstained (`calib_mae >= baseMAE`) |
| EC50 - direction unverified | A2B | 141 / 35 / 44 | 34.1% | `abstain_fails_utility_vs_baseline` | 0.136 (-0.644–0.523) | 0.459 | -0.324 (0.902) | Abstained (worse than 5-NN) |
| EC50 - direction unverified | A3 | 110 / 28 / 34 | 39.5% | `abstain_insufficient_validated_data` | — | — | — | Abstained (`insufficient_sample_size`) |
| IC50 - direction unverified | A1 | 98 / 24 / 30 | 76.3% | `abstain_insufficient_validated_data` | — | — | — | Abstained (`insufficient_sample_size`) |
| IC50 - direction unverified | A2A | 260 / 66 / 82 | 66.4% | `abstain_insufficient_validated_data` | — | — | — | Abstained (`calib_mae >= baseMAE`) |
| IC50 - direction unverified | A2B | 275 / 70 / 87 | 44.0% | `experimental_not_decision_grade` | 0.299 (-0.014–0.585) | 0.198 | +0.101 (0.134) | Low confidence verified offline |
| IC50 - direction unverified | A3 | 158 / 40 / 49 | 23.5% | `experimental_not_decision_grade` | 0.153 (-0.097–0.320) | -0.078 | +0.232 (0.047) | Low confidence verified offline |

### Sensitivity, Y-Randomization & Sanity Checks

- **Binding Sensitivity (`outputs/v3/phase2_sensitivity.json`, single-seed XGB on identical `global_split_v3`):**
  - `full_binding_ki_kd` R²: `A1 0.439`, `A2A 0.635`, `A2B 0.566`, `A3 0.501`
  - `ki_only` R²: `A1 0.419`, `A2A 0.619`, `A2B 0.561`, `A3 0.497`
  - `excluding_discordant` R²: `A1 0.419`, `A2A 0.627`, `A2B 0.551`, `A3 0.481`
  - `verified_confidence_ge_6_only` R²: `A1 0.436`, `A2A 0.514`, `A2B 0.489`, `A3 0.487`
- **Y-Randomization (`outputs/v3/y_randomization_v3.json`, `100` iterations, matched XGBoost baseline ONLY — not full consensus):** Preprocessing refitted inside every permutation on `entity_id` (canonical tautomer SMILES). All 4 binding subtypes: `p = 0.0099`, `leakage_warning = false` (`A1: 0.435 vs -0.129`, `A2A: 0.633 vs -0.165`, `A2B: 0.556 vs -0.131`, `A3: 0.506 vs -0.133`).
- **Qualitative Sanity Checks (`outputs/v3/sanity_checks_v3.json`, `11/11` passed — NOT validation):** Split membership disclosed explicitly: `DPCPX` (`train_fit`), `CCPA` (`train_calib`), `PSB-603` (`train_calib`), `BAY 60-6583` (`test`, never used for tuning), `D-Adenosine` (`train_calib`), `L-Adenosine` (`de_novo`), `Plain Aniline` (`de_novo`).

## Heuristic Modules (Non-ML / Uncalibrated)

`efficacy_engine.py` (no `activation_probability` key; `is_calibrated_probability = False`), `safety_engine.py` (binding pKi does not prove agonist-driven toxicity; returns `Unknown` when OOD), `interaction_engine.py`, and `admet_engine.py` (RDKit/SMARTS CNS-MPO-like score and Clark empirical LogBB) are deterministic heuristics, not validated predictive models.

## Open Blockers & Limitations

1. **Tail Conditional Coverage:** Under-covers on `binding_ki_kd` `A1 >= 7.5` (`81.7%`), `A3 < 6.0` (`78.9%`), and `A2B < 6.0` (`84.4%`). All coverage claims are marginal only.
2. **2-DOF Recalibration Reuse:** For `A2A`, `A2B`, and `A3` (and abstained `EC50 A2B`), linear recalibration `(a, b)` was refitted on `train_calib` before quantile computation on `train_calib`; those cells are labeled **empirical calibration only**, not finite-sample conformal guarantees.
3. **AD Threshold Reuse:** Per-subtype/task AD thresholds were calibrated on `train_calib` (no feedback into conformal quantiles, but not independent of calibration data; move to `train_fit` OOF in v4).
4. **Y-Randomization Scope:** Covers a single matched XGBoost baseline only, not the full multi-family consensus.
5. **Offline ChEMBL Snapshot Gaps (Option A+):** Missing `assay_description` / pathway metadata (hence functional direction unverified), partial `confidence_score` coverage, ChEMBL `=`-only rows (missing left-censored inactives), and missing `[L]/Kd_ligand` for Cheng-Prusoff conversion.
6. **Per-Cell Distance Scaling:** Distance scaling is active only on selected cells (`A2A` binding; `IC50 A2B/A3`) and off on `A1/A2B/A3` binding (`A1`, `A2B`, `A3`). There is no global adaptive/distance-aware scaling claim.

## Reproducibility & API

```bash
# Run v3 pipeline stages
.venv\Scripts\python.exe -m src.data_loader --build-canonical
.venv\Scripts\python.exe -m src.train_v3
.venv\Scripts\python.exe -m src.eval_v3
.venv\Scripts\python.exe -m src.y_randomization_v3
.venv\Scripts\python.exe -m src.seq_identity_v3
.venv\Scripts\python.exe -m src.provenance_v3
.venv\Scripts\python.exe -m src.audit_v3

# Run automated test suite
.venv\Scripts\pytest.exe -v

# Start FastAPI (port 8000) or Streamlit (port 8501)
python app.py
streamlit run streamlit_app.py
```

Legacy v1/v2 design docs are preserved in `docs/v2/` for reference and are not cited as implemented v3 methods.

## License

MIT License. See [LICENSE](LICENSE).
