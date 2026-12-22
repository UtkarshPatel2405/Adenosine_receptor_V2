# Adenosine Receptor Potency & Uncertainty Engine v2: Master Engineering Plan

## 1. Mission & Non-Negotiable Isolation Rules

This document specifies the additive v2 redesign of the Adenosine Receptor (`A1`, `A2A`, `A2B`, `A3`) QSAR, uncertainty quantification (UQ), conditional evaluation, and context-aware ranking pipeline.

### Hard Isolation & Reproducibility Invariants
1. **Strict Additive Namespace:** All v2 code lives under `src/v2/`, documentation under `docs/v2/`, curated v2 datasets under `data/processed/v2/`, and run outputs under `outputs/v2/<RUN_ID>/`.
2. **Zero Mutation of Legacy Artifacts:** Existing v1 files (`outputs/*`, `models/*`, `outputs/holdout_predictions.csv`, `data/processed/*.csv`, `data/processed/*.json`, `src/*.py`, `README.md`, `streamlit_app.py`, `app.py`, `web/*`) remain untouched throughout Phases 0 through 6. `README.md` and `streamlit_app.py` claims will only be updated after Phase 6/7 produces a frozen, test-verified `<RUN_ID>` and receives explicit approval.
3. **Train-Only Fitting:** Every data-dependent transform (`FeatureFilter`, `StandardScaler`, empirical-Bayes variance shrinkage prior, linear/isotonic post-hoc recalibrator, Mondrian conformal quantiles, context-cell ensemble weights `w(c)`, and lower-confidence-bound `lambda`) is fitted strictly on `train_fit` or `train_calib` partitions. The held-out test split is read-only and evaluated once per frozen configuration.
4. **Single Deterministic `RUN_ID`:** Every run binds a fixed seed (`SEED = 20260815`), sorted entity/scaffold ordering, pinned environment manifest (`python 3.12.14`, `rdkit 2026.03.3`, `scikit-learn 1.9.0`, `xgboost 3.3.0`, `lightgbm 4.7.0`, `scipy 1.18.0`, `mapie 1.4.1`, `pyarrow 24.0.0`), and full 64-hex-character (256-bit) SHA-256 digests of inputs and artifacts.

---

## 2. Phase 0 Ground-Truth Audit Findings (Verified on `data/raw/` and `.venv`)

Before designing Phases 1 through 7, all legacy modules (`src/*.py`), artifacts (`outputs/*.json`), raw tables (`data/raw/*`), and environment packages were inspected directly.

### 2.1 Raw Data Reconciliation Baseline (`54,702` Total Raw Rows; `44,880` Legacy Binding Subset)
- `data/raw/chembl_human_ar_bioactivities.csv`: `24,278` rows (`100%` have `standard_relation == "="`; `assay_type == "B"`: `16,544` `Ki`, `436` `Kd`, `2,936` `IC50`, `392` `EC50`, `481` `AC50`; `assay_type == "F"`: `952` `Ki`, `70` `Kd`, `1,360` `IC50`, `1,107` `EC50`). Includes `assay_chembl_id` and `document_year` (`24,016 / 24,278` non-null, years `1989` to `2025`, 80th percentile `2021`).
- `data/raw/AR_all_unique_parents_with_smiles.csv`: `9,618` rows (`100%` have `standard_relation == "="`; `confidence_score` is `8` on `1,111` rows and `9` on `8,507` rows; `98.4%` of `assay_chembl_id` values already exist in `chembl_human_ar_bioactivities.csv`). Contains `assay_organism` (`Homo sapiens`, `NaN`, and minor expression-host labels).
- `data/raw/GPCRdb_{A1,A2A,A2B,A3}.xlsx`: `20,806` rows (`100%` `Species == "Human"`, `100%` labelled `Assay Type == "Binding"`). Breakdown by `Activity Type`: `17,954` `Ki`, `1,119` `pKi`, `428` `Kd`, `20` `pKd`, `617` `IC50`, `182` `EC50`, `486` `AC50`. Breakdown by `Activity Relation`: `20,642` `"="`, `40` `">"` (censored), `1` `"~"`, `123` `NaN`. Of the `19,357` legacy GPCRdb binding rows, `18,382` (`95.0%`) are re-exports with `Source == "ChEMBL"`, plus `514` PDSP KiDatabase, `363` Guide to Pharmacology, and `98` DrugCentral rows.
- **How Legacy v1 Produced `44,880`:** `19,357` (GPCRdb `Ki/pKi/Kd/pKd` with `"="`) + `18,002` (ChEMBL API `Ki/Kd` across both `B` and `F` assays) + `7,521` (ChEMBL Parents `Ki/Kd` across both `B` and `F` assays) = `44,880` merged rows (~`2.47x` cross-source duplication over ~`17.7k` distinct `(molecule, subtype, pKi@0.1)` measurements).

### 2.2 Critical Rule 8 Stop-and-Report Constraints Discovered in `data/raw/`
Per Non-Negotiable Rule 8 (*"If a requirement is ambiguous or data is missing, STOP and report. Do not guess"*), four concrete data/environment constraints were identified and require explicit sign-off before Phase 1 code execution:

1. **Missing Functional Signaling-Pathway Column in Raw ChEMBL Exports (Affects Phase 1 Task B & Phase 6):**
   - *Verified fact:* `100%` of `assay_type == "F"` rows reside in the two ChEMBL CSVs (`3,489` API rows; `1,162` Parents rows), neither of which contains `assay_description`, `bao_format`, or pathway annotations (`cAMP/Gs-Gi`, `Ca2+/Gq`, `beta-arrestin`). All `20,806` GPCRdb rows carry `Assay Type == "Binding"`.
   - *Proposed v2 handling (default offline-safe):* Stratify Task B strictly by `assay_type == "F"` and functional mode (`EC50` agonist-mode vs `IC50` antagonist/inhibitor-mode), tag `pathway = "UNVERIFIED_UNSTRATIFIED"`, and enforce Reporting Rule 4 (never label Task B a "functional efficacy model"; abstain on `A3` functional and any cell failing calibration gates). *Optional alternative if approved by user:* Run a one-time, deterministic ChEMBL API lookup by `assay_chembl_id` to cache `assay_description` in `data/raw/v2_chembl_assay_metadata.csv` for regex pathway stratification.
2. **Missing Radioligand `[L]` and `Kd_ligand` Metadata for Cheng-Prusoff Conversion (Affects Phase 1 Task A Variant & Phase 6 Ablation `A3`):**
   - *Verified fact:* Neither ChEMBL CSV includes `[L]` or `Kd_ligand`, and in GPCRdb's `617` binding-`IC50` rows, `Assay Description` mentions ligand concentration in `13` rows and mentions **both concentration and `Kd` in `0` rows** (`0 / 617`).
   - *Proposed v2 handling:* Implement the exact Cheng-Prusoff converter `Ki = IC50 / (1 + [L] / Kd_ligand)` in `src/v2/data.py` gated on non-null `[L]` and `Kd_ligand`; on the frozen offline raw files, log `n_cheng_prusoff_eligible = 0` honestly in `filter_log.csv` and `ablation.csv` (`A3` explicitly marked `UNAVAILABLE_WITHOUT_ASSAY_TEXT`, never guessed from assumed `[L] = Kd`).
3. **Pre-Filtered ChEMBL Censored Rows and GPCRdb Inequality Direction (Affects Phase 1 Censoring & Phase 6 Ablation `D`):**
   - *Verified fact:* Both raw ChEMBL CSVs contain `0` censored rows (`<`, `<=`, `>`, `>=` were stripped when the raw CSVs were originally exported). Only GPCRdb retains censored rows: **40 rows** with `Activity Relation == ">"`. Direct inspection of those 40 rows (e.g., `BAY 60-6583` on `A1`, `PSB-603` on `A1`, `preladenant` on `A1`, `regadenoson` on `A1/A2B/A3`, all from `Guide to Pharmacology` with `Activity Type == "pKi"` and `p-value (-log)` in `{4.30, 4.52, 5.00, 6.00, 6.52}`) confirms that `">"` denotes **molar `Ki > threshold`** (off-target inactivity counter-screens), which corresponds to **upper-bounded / left-censored potency `pKi < p_bound`** in `-log10(M)` space.
   - *Proposed v2 handling:* Rescue all `40` GPCRdb censored counter-screen records as left-censored observations (`y_upper = p_bound`, `censor_type = "LEFT_PKI"`) using a Gaussian Tobit log-likelihood loss (plus weighted boundary fallback) and log the exact count (`40` raw rows). Note that rescuing these 40 rows directly restores missing off-target selectivity bounds on key reference drugs such as Regadenoson (`A2B` and `A3` `pKi < 5.00`).
4. **Deep Learning Package Availability in `.venv` (Affects Phase 3 Model Choice):**
   - *Verified fact:* Neither `chemprop` nor `torch` is installed in `.venv` (offline sandbox; 1 GB Streamlit Community Cloud memory budget). Installed and verified packages include `xgboost 3.3.0`, `lightgbm 4.7.0`, `scikit-learn 1.9.0`, `scipy 1.18.0`, `optuna 4.9.0`, `mapie 1.4.1`, `pyarrow 24.0.0`, `pydantic 2.13.4`, and `jsonschema 4.26.0`.
   - *Proposed v2 handling:* Use the permitted multi-task GBDT architecture (shared molecular features + subtype/task one-hot encodings + explicit descriptor-by-subtype interaction terms + custom heteroscedastic / censored Tobit gradient-hessian objective across a `>= 5`-seed ensemble of XGBoost and LightGBM models) as the deterministic primary engine.

---

## 3. Phased Execution Architecture, Checkpoints, and Risks

### Phase 0: Specification & Data Contract Lock (Current Phase)
- **Deliverables:** `docs/v2/PLAN.md`, `docs/v2/DATA_CONTRACT.md`, `docs/v2/SCHEMA.md`.
- **Checkpoint Gate 0:** User reviews the 3 specification documents and approves resolution of the 4 Rule 8 items above before any `src/v2/` code is written.

### Phase 1: Deterministic Curation & Hierarchical Aggregation (`src/v2/data.py`)
- **Implementation:**
  - Parse all `54,702` raw rows across the 6 raw files with full row-accounting (`data/processed/v2/filter_log.csv`) reconciling both `54,702` total rows and the legacy `44,880` subset to every final task count.
  - Standardize structures via RDKit (`LargestFragmentChooser`, `Uncharger`, canonical isomeric SMILES), compute standard InChI, 14-character connectivity InChIKey (`inchikey14`), and canonical tautomer (`rdMolStandardize.TautomerEnumerator().Canonicalize`) yielding `tautomer_group_id` (standard InChIKey of canonical tautomer) while retaining `canonical_smiles` for stereoisomer distinction.
  - Collapse cross-source database re-exports *prior* to statistical aggregation (deduplicating GPCRdb `Source == "ChEMBL"` and `ChEMBL_Parents` copies that match `ChEMBL_API` on `(entity_id, subtype, endpoint_class, round(p_val, 2))`).
  - Aggregate in two stages: (1) intra-assay median and SD per `assay_key`, then (2) inter-assay weighted/unweighted median, mean, inter-assay SD, IQR, spread, and replicate count per `(entity_id, subtype, endpoint_class)`. Never drop high-spread groups; retain `y_sd` and flag `is_discordant` (`spread > 2.0` or `IQR > 1.5`) + `is_tautomer_cliff`.
  - Apply empirical-Bayes variance shrinkage on training splits only to convert replicate `n` and `SD` into bounded inverse-variance sample weights.
  - Run the `Homo sapiens` strict organism sensitivity check (`CHEMBL226/251/255/256` with vs without explicit `assay_organism == "Homo sapiens"`).
- **Outputs:** `data/processed/v2/curated.parquet`, `data/processed/v2/filter_log.csv`, `data/processed/v2/data_contract.json`.
- **Checkpoint Gate 1:** Reconciliation sum equals `54,702` (and legacy subset equals `44,880`) with zero unaccounted rows; zero pooling of `assay_type == "B"` and `assay_type == "F"`.
- **Key Risk & Mitigation:** `TautomerEnumerator` can stall on highly conjugated macrocycles (`maxTransforms` cap reached). *Mitigation:* Instantiate `TautomerEnumerator` with deterministic `SetMaxTransforms(200)` and `SetMaxTautomers(200)` plus Standard InChI mobile-H layer fallback, logging every capped molecule.

### Phase 2: Leak-Free Splits & Novelty Stratification (`src/v2/splits.py`)
- **Implementation:**
  - **Comparative Murcko Scaffold Split (`scaffold_v2`):** Reuse `data/processed/global_split.json` (`80/20` seed `42`) for maximum comparability with v1, then deterministically resolve the `7` cross-split tautomer collisions (moving test tautomer members of any `tautomer_group_id` or Murcko scaffold present in `train` into `train`, and assigning any newly rescued molecules strictly by existing Murcko scaffold side first, then deterministic scaffold hash for unseen scaffolds).
  - ** Calibration Sub-Split (`train_fit` / `train_calib`):** Partition `train` (`80%` / `20%` of train = `64%` / `16%` overall) strictly by `tautomer_group_id` + Murcko scaffold (`GroupShuffleSplit` / deterministic scaffold partition) for post-hoc recalibration, Mondrian conformal quantiles, `w(c)`, and `lambda`.
  - **Temporal Split (`temporal_2021`):** Propagate `document_year` via `assay_chembl_id` (covers `~99%` of ChEMBL rows); assign `molecule_min_year` per `tautomer_group_id` so early analogs never leak forward (`train <= 2021`, `test > 2021`; rows lacking year excluded from temporal split only and logged).
  - **Novelty Bins:** Compute maximum 2,048-bit Morgan ECFP4 Tanimoto similarity of each test/calib molecule against subtype-specific `train_fit` molecules: `HIGH_NOVELTY (< 0.40)`, `MODERATE_NOVELTY (0.40 - 0.60)`, `LOW_NOVELTY (> 0.60)`.
  - **External Validation Stub:** Deterministic schema + evaluation hook for future ChEMBL v35+ / PDSP holdout files (no network calls).
- **Checkpoint Gate 2:** Automated property tests pass (`0` exact SMILES overlap, `0` Murcko scaffold overlap, `0` `tautomer_group_id` overlap across `train_fit`, `train_calib`, and `test`).

### Phase 3: Baselines & Masked Multi-Task Heteroscedastic Ensembles (`src/v2/models.py`)
- **Implementation:**
  - **Baselines:** (B-0) Per-subtype training median; (B-1) Ridge / GBDT on curated RDKit physicochemical descriptors only (`~97` features filtered/scaled on `train_fit`). Always report centered within-subtype `R2` against the per-subtype mean baseline.
  - **Featurization Cache:** Hash-addressed disk cache (`data/processed/v2/feature_cache.parquet` / `.npz` keyed by SHA-256 of canonical SMILES + featurizer version): 2,048-bit Morgan ECFP4 (with chirality enabled in v2 to distinguish D/L nucleoside stereocenters), 167-bit MACCS keys, and curated continuous RDKit descriptors (`FeatureFilter` + `StandardScaler` fit strictly on `train_fit`).
  - **Main Multi-Task Model:** Shared molecular feature backbone across `(subtype x endpoint_class)` tasks using target-task one-hot indicators + subtype-projected descriptor interactions, trained with a `>= 5`-seed ensemble (`seeds = [101, 102, 103, 104, 105]`) of XGBoost and LightGBM learners:
    - Custom twice-differentiable censored/uncensored Gaussian Tobit / heteroscedastic loss supporting exact observations (`=`) and left/right-censored bounds (`<`, `>`) weighted by shrunk replicate inverse-variance weights.
    - Dual variance decomposition: **epistemic variance** (`sigma_epistemic^2` across seeds and model families) + **aleatoric variance** (`sigma_aleatoric^2` predicted by a dedicated log-residual-variance GBDT head trained on out-of-fold squared residuals + replicate variance).
    - **Nested Scaffold-Grouped CV:** 5 outer x 3 inner `GroupKFold(groups=murcko_scaffold)` for hyperparameter selection (`Optuna` deterministic `TPESampler(seed=20260815)`), zero `test` or `train_calib` exposure.
  - **Screening vs Context-Aware Modes:** Default screening mode receives *only* `(SMILES, subtype, endpoint_class)`. Separate `context_aware` ablation model may additionally view assay format metadata (`standard_type` `Ki` vs `Kd` vs apparent `IC50`), strictly quarantined from default screening inference.
- **Checkpoint Gate 3:** Within-subtype centered `R2` exceeds both subtype-mean and physicochemical-only baselines on inner scaffold CV; featurization cache hits 100% determinism across runs.

### Phase 4: Post-Hoc Recalibration & Mondrian Conformal UQ (`src/v2/uq.py`)
- **Implementation:**
  - Using `train_calib` (scaffold-disjoint from `train_fit` and `test`), fit per-`(subtype, endpoint_class)` post-hoc linear and regularized isotonic recalibrators to mitigate extreme-potency regression dilution (`slope ~ 1.17 -> ~ 1.00`), selecting linear vs isotonic strictly via nested cross-validation inside `train_calib` (checking monotonic MAE and tail bias without touching `test`).
  - **Mondrian Normalized Conformal Prediction (Target 90%, `alpha = 0.10`):** Partition `train_calib` into Mondrian cells defined by `(subtype, endpoint_class, predicted_potency_tertile)` (weak `< 6.0`, moderate `6.0 - 7.5`, potent `> 7.5`, falling back to subtype-level quantile with finite-sample `ceil((n_cell + 1) * (1 - alpha)) / n_cell` correction whenever `n_cell < 30`) using normalized nonconformity scores `s_i = abs(y_i - mu_cal(x_i)) / sigma_total(x_i)`.
  - **Selective Abstention:** Define explicit abstention triggers on `train_calib` when `sigma_total > tau_sigma(subtype, endpoint)`, `ad_tanimoto < 0.25`, or cell calibration `R2 < 0.25` / cell empirical coverage `< 0.80` (automatically abstaining on `A3` functional if weak).
- **Outputs:** Written exclusively to `outputs/v2/<RUN_ID>/`.
- **Checkpoint Gate 4:** Pre/post calibration slope, intercept, and MAE logged on `train_calib`; identical conformal interval formula shared by batch evaluation and single-molecule inference (eliminating the v1 evaluator-vs-predictor mismatch).

### Phase 5: Prediction Card, LCB Ranking & Frozen Context Policy (`src/v2/policy.py`)
- **Implementation:**
  - Emit schema-validated Prediction Cards conforming to `docs/v2/SCHEMA.md`.
  - Tune lower-confidence-bound risk parameter `lambda >= 0` (`score = mu - lambda * sigma`) per objective on `train_calib` only (grid `lambda in {0.0, 0.25, 0.5, 0.75, 1.0, 1.28, 1.645}` optimizing top-5% enrichment `EF5%` / hit precision at `pKi >= 7.0`).
  - Compute frozen context-level head weights `w(c)` per `(subtype, endpoint_class, novelty_bin)` cell on `train_calib` (`1 / MSE` simplex weights across base model families / multi-task vs single-task heads; no learned per-molecule neural router) and export `docs/v2/POLICY_TABLE.md`.
  - Support 4 ranking objectives: `binding_affinity`, `functional_agonist`, `functional_antagonist`, and `selectivity` (conservative LCB selectivity margin + non-dominated Pareto front over `(potency_lcb, selectivity_lcb, ad_tanimoto)`).
- **Checkpoint Gate 5:** `jsonschema` validates 100% of emitted cards; policy outputs are bit-identical across repeated calls.

### Phase 6: Conditional Surface Evaluation & Ablation Matrix (`src/v2/evaluate.py`)
- **Implementation:**
  - Compute the full conditional evaluation table (`outputs/v2/<RUN_ID>/metrics_conditional.csv`): rows indexed by `subtype x endpoint_class x potency_bin x novelty_bin x assay_format`, columns reporting `n`, centered `R2`, raw `R2`, `MAE`, `RMSE`, `Spearman_rho`, `calib_slope`, `calib_intercept`, `coverage_90`, `mean_width`, `EF1%`, `EF5%`, `BEDROC_alpha20`, plus 1,000-resample scaffold-cluster bootstrap 95% CIs.
  - Report novel-scaffold (`Tanimoto < 0.40` and `< 0.60`) slices and context-policy regret vs an oracle head selector per compound.
  - Execute the exact 9-arm Ablation Matrix (`A0`, `A1`, `A2`, `A3`, `B0`, `B1`, `C`, `D`, `E`) on identical splits, seeds, and feature caches (`outputs/v2/<RUN_ID>/ablation.csv`), applying the strict entry decision rule: an auxiliary endpoint class enters a production head *only* if it improves conditional novel-scaffold `R2` and `90%` coverage on validation without degrading calibration slope.

### Phase 7: Frozen Deliverables, Documentation & Test Suite
- **Deliverables:**
  - `outputs/v2/<RUN_ID>/`: `metrics_conditional.csv`, `ablation.csv`, `predictions.csv`, `calibration.json`, `coverage.json`, serialized v2 models, and full 256-bit `provenance.json`.
  - `docs/v2/`: `RESULTS.md`, `MODEL_CARD.md`, `PREDICTION_CARD.md`, `POLICY_TABLE.md`.
  - `tests/v2/`: automated `pytest` suite verifying zero split/tautomer leakage, train-only scaler/calibrator fitting, exact conformal coverage recomputation, policy determinism, and `SCHEMA.md` validation.
  - Single CLI entrypoint: `python -m src.v2.cli run-all --seed 20260815 --run-id <RUN_ID>`.

---

## 4. Risk Register

| Risk ID | Failure Mode | Impact | Structural Mitigation in v2 |
| :--- | :--- | :--- | :--- |
| **R1** | Post-hoc linear recalibration (`mu_cal = a * mu + b`) inflates extreme predictions on OOD scaffolds and increases tail RMSE. | High | Dampened/regularized shrinkage recalibration selected against raw predictions via scaffold-grouped CV inside `train_calib`; clipped to physical assay bounds `[3.0, 11.5]`. |
| **R2** | Small sample counts (`n < 30`) in extreme Mondrian cells (`A2B` or `Task B` x `potent > 7.5`) yield noisy conformal quantiles. | High | Hierarchical empirical-Bayes / backoff conformal quantile: cells with `n_calib < 30` back off smoothly to `max(q_cell, q_subtype)` with exact finite-sample `(n+1)/n` inflation, and cells with `n_calib < 15` set `coverage_ok = false` + abstain. |
| **R3** | Replicate `SD = 0` on 2-measurement exact pairs causes infinite inverse-variance weights (`1 / SD^2`). | High | Hierarchical empirical-Bayes prior variance `sigma_0^2` fitted on `train_fit` (`df_prior = 3`), bounding all sample weights within `[0.25, 4.0]` normalized to mean `1.0`. |
| **R4** | Tautomer enumeration runtime explosion on poly-heterocyclic compounds. | Medium | Bounded `maxTransforms = 200`, `maxTautomers = 200`, deterministic InChI mobile-H fallback, and persistent SMILES-hash parquet caching. |
| **R5** | Accidental mutation of v1 `outputs/` or `models/` breaks the currently deployed Streamlit app. | Critical | Read-only filesystem path guard in `src/v2/io_guard.py` raising `RuntimeError` if any v2 writer targets a path outside `outputs/v2/`, `data/processed/v2/`, or `docs/v2/`. |
