# Adenosine Receptor Engine v2: Data Contract (`DATA_CONTRACT.md`)

**Contract Version:** `adeno-data-contract/v2.0.0`  
**Determinism Seed:** `20260815`  
**Primary Output Artifacts:** `data/processed/v2/curated.parquet`, `data/processed/v2/filter_log.csv`, `data/processed/v2/data_contract.json`

---

## 1. Raw Source Inventory & Exact Row Reconciliation

All curation starts from six immutable local raw files under `data/raw/` totaling **54,702 raw rows**:

| Source ID | Local Path | Total Raw Rows | Legacy v1 Binding Subset (`44,880`) | Provenance & Cross-Duplication Note |
| :--- | :--- | ---: | ---: | :--- |
| `CHEMBL_API` | `data/raw/chembl_human_ar_bioactivities.csv` | `24,278` | `18,002` (`17,496` `Ki` + `506` `Kd`, mixed `B` + `F`) | ChEMBL human target extract (`CHEMBL226/251/255/256`); pre-filtered at export to `standard_relation == "="`; includes `document_year` (`98.9%` non-null) and `assay_chembl_id`. |
| `CHEMBL_PARENTS` | `data/raw/AR_all_unique_parents_with_smiles.csv` | `9,618` | `7,521` (`7,397` `Ki` + `124` `Kd`, mixed `B` + `F`) | Parent-mapped ChEMBL table (`confidence_score` `8` or `9`); `98.4%` of `assay_chembl_id` values duplicate `CHEMBL_API`; includes `assay_organism`. |
| `GPCRDB_A1` | `data/raw/GPCRdb_A1.xlsx` | `5,693` | `5,281` | GPCRdb human A1 export (`Assay Type == "Binding"` on `100%` of rows). |
| `GPCRDB_A2A` | `data/raw/GPCRdb_A2A.xlsx` | `6,423` | `5,939` | GPCRdb human A2A export (`Assay Type == "Binding"` on `100%` of rows). |
| `GPCRDB_A2B` | `data/raw/GPCRdb_A2B.xlsx` | `2,461` | `2,263` | GPCRdb human A2B export (`Assay Type == "Binding"` on `100%` of rows). |
| `GPCRDB_A3` | `data/raw/GPCRdb_A3.xlsx` | `6,229` | `5,874` | GPCRdb human A3 export (`Assay Type == "Binding"` on `100%` of rows). |
| **Total** | **6 Files** | **54,702** | **44,880** | GPCRdb binding rows (`19,357`) are `95.0%` ChEMBL re-exports (`18,382` `ChEMBL`, `514` `PDSP KiDatabase`, `363` `Guide to Pharmacology`, `98` `Drug Central`). |

### Mandatory Row-Accounting Rule
`src/v2/data.py` must write `data/processed/v2/filter_log.csv` recording `(step_id, step_name, source_id, task_id, subtype, rows_in, rows_kept, rows_dropped_or_routed, reason)` at every transformation so that:
1. Every single row of the `54,702` total raw rows is accounted for (zero silent drops).
2. An explicit reconciliation block maps the `44,880` legacy v1 raw rows to the v2 cross-source deduplicated measurement count (`~17.7k` distinct `(molecule, subtype, p@0.1)` measurements) and final effective `n` per `(task, subtype)`.

---

## 2. Chemical Entity Resolution & Deduplication Keys

Every raw SMILES string passes through a deterministic 5-step RDKit (`v2026.03.3`) standardization pipeline:

1. **Parse & Sanitise:** `Chem.MolFromSmiles(raw_smiles)`. Unparseable strings (`"-"`, `"nan"`, empty, or valence-invalid) are logged to `filter_log.csv` with `reason = "INVALID_SMILES"` and excluded.
2. **Desalt & Fragment Selection:** `rdMolStandardize.LargestFragmentChooser(preferOrganic=True).choose(mol)` strips counterions, waters, and salts.
3. **Charge Neutralization:** `rdMolStandardize.Uncharger().uncharge(mol)` neutralizes ionizable groups consistently.
4. **Isomeric Entity Key (`entity_smiles`, `inchikey27`, `inchikey14`):**
   - `entity_smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)` preserves defined `R/S` and `E/Z` stereochemistry (critical for D- vs L-ribofuranosyl nucleosides).
   - `inchikey27 = Chem.MolToInchiKey(mol)` and `inchikey14 = inchikey27[:14]` (2D connectivity skeleton).
5. **Tautomer Group Key (`tautomer_smiles`, `tautomer_group_id`):**
   - Apply `enumerator = rdMolStandardize.TautomerEnumerator()` with `SetMaxTransforms(200)` and `SetMaxTautomers(200)` -> `mol_taut = enumerator.Canonicalize(mol)`.
   - `tautomer_smiles = Chem.MolToSmiles(mol_taut, canonical=True, isomericSmiles=True)`.
   - `tautomer_group_id = Chem.MolToInchiKey(mol_taut)[:14]` (fallback: Standard InChI mobile-H layer hash if `Canonicalize` hits transform cap).

### Key Usage Contract
- **Model Aggregation Key (Primary Entity):** `(tautomer_smiles, target_subtype, endpoint_class)`. Prototropic tautomers with identical stereochemistry merge into a single chemical entity so unstandardized keto/enol or purine `N7-H`/`N9-H` tautomers (`F11` in audit) are never scored as separate molecules.
- **Stereoisomer & Tautomer Cliff Flags:** If two distinct raw canonical SMILES merge into the same `tautomer_smiles` with raw `p_value` difference `> 1.0` log unit, set `tautomer_cliff_flag = True`. If two stereoisomers share `inchikey14` (same 2D skeleton, different `tautomer_smiles`) with `p_value` difference `> 1.0` log unit, set `stereo_cliff_flag = True`.
- **Split Partition Key:** `murcko_scaffold_id = MurckoScaffoldSmiles(mol_taut, includeChirality=False)` unioned with `tautomer_group_id` (`inchikey14`). Two records sharing *either* `murcko_scaffold_id` or `tautomer_group_id` are mathematically forbidden from landing on opposite sides of any train/calibration/test split.

---

## 3. Endpoint Taxonomy (Strict Separation of Modalities)

Binding (`assay_type == "B"`) and functional (`assay_type == "F"`) measurements are **never** pooled into a single target column. Every retained row is assigned to exactly one `endpoint_class`:

| Task / Head ID | `endpoint_class` | Exact Inclusion Rule | Exclusion / Routing Rule |
| :--- | :--- | :--- | :--- |
| **Task A (Primary)** | `BINDING_KI_KD` | `assay_type == "B"` (ChEMBL) OR (`Assay Type == "Binding"` in GPCRdb), `standard_type in {"KI", "KD"}`. **Hierarchical rule:** For a given `(tautomer_smiles, target_subtype)`, retain `KI` exclusively whenever `>= 1` valid `KI` measurement exists; include `KD` **only** when `KI` is absent for that `(tautomer_smiles, target_subtype)`. (Ablation `A0` restricts strictly to `KI` only; `A1` enables the `KD`-when-`KI`-absent rule.) | `assay_type == "F"` rows with `standard_type in {"KI", "KD"}` (`952 + 70` API rows; `486 + 34` Parents rows) are routed to `QUARANTINE_FUNC_DERIVED_KI_KD` (logged, evaluated only in sensitivity diagnostics, **never** mixed into Task A primary training). |
| **Task A (Variant)** | `BINDING_APPARENT_IC50` | `assay_type == "B"` (ChEMBL) OR (`Assay Type == "Binding"` in GPCRdb), `standard_type == "IC50"`. Stored as apparent displacement affinity (`pIC50_binding`). **Cheng-Prusoff sub-variant (`BINDING_CP_KI`):** Computed via `pKi_cp = pIC50 + log10(1 + [L] / Kd_ligand)` *only* when both radioligand concentration `[L]` and `Kd_ligand` are explicitly verified (`n = 0` in frozen offline `data/raw/`; never imputed). | Kept strictly separate from `BINDING_KI_KD` in baseline/primary models; tested only in Ablations `A2` and `A3` under a dedicated head/format flag and admitted only if novel-scaffold validation metrics improve without calibration degradation. |
| **Task B (Agonist)** | `FUNCTIONAL_EC50` | ChEMBL `assay_type == "F"` AND `standard_type == "EC50"`. Tagged with `functional_mode = "AGONIST_EC50"` and `pathway` (`cAMP_Gs_Gi`, `Ca2_Gq`, `BETA_ARRESTIN`, `GTPGAMMAS`, or `UNVERIFIED_UNSTRATIFIED` when `assay_description` is absent offline). | Binding-assay `EC50` rows (`392` API, `102` Parents, `182` GPCRdb) are routed to `QUARANTINE_BINDING_EC50` and excluded from Task B. |
| **Task B (Antagonist)** | `FUNCTIONAL_IC50` | ChEMBL `assay_type == "F"` AND `standard_type == "IC50"`. Tagged with `functional_mode = "ANTAGONIST_IC50"` and `pathway` as above. | Never pooled with `FUNCTIONAL_EC50` into a single undirected label. |
| **Quarantined** | `EXCLUDED_OTHER` | `standard_type == "AC50"` (`481` API, `20` Parents, `486` GPCRdb), GPCRdb `Activity Relation == "~"` (`1` row) or `NaN` (`123` rows), and out-of-range numeric values outside `[2.0, 13.0]` `-log10(M)`. | Logged in `filter_log.csv` with exact counts; never trained on. |

### Target & Organism Inclusion Policy
- **Target Filter (Mandatory):** Human adenosine receptor sub-targets only: `A1` (`CHEMBL226`), `A2A` (`CHEMBL251`), `A2B` (`CHEMBL255`), `A3` (`CHEMBL256`), and `Species == "Human"` in GPCRdb.
- **Confidence Gate:** Where `confidence_score` is present (`CHEMBL_PARENTS`), require `confidence_score >= 8` (satisfied by `100%` of `9,618` rows).
- **Organism Sensitivity Mask (`is_strict_homo_sapiens`):** Flag rows where `assay_organism` is explicitly `"Homo sapiens"` (or verified via exact `(tautomer_smiles, subtype, assay_chembl_id)` match to human-target `CHEMBL_API`). Quantify and report exact pair delta (`~5` `A1` pairs, `~0.03%`) as a sensitivity check in `data_contract.json` and `RESULTS.md`.

---

## 4. Censoring Policy (Zero Silent Dropping of Inequalities)

1. **Polarity Mapping from Molar Units to Logarithmic `-log10(M)` (`p_val`) Space:**
   - Raw assays report inequalities on **molar concentration** (`Ki`, `KD`, `IC50`, `EC50` in `nM` or `uM`), even in GPCRdb where `Activity Type` displays `pKi` alongside `p-value (-log)` (verified on `40` Guide to Pharmacology counter-screen rows such as `BAY 60-6583`, `PSB-603`, `preladenant`, and `regadenoson`).
   - Because `p = -log10(C_Molar)` reverses inequality direction:
     - **Molar `C > C_max` or `C >= C_max`** (compound inactive up to `C_max`, e.g., `Ki > 10 uM`): **Left-censored in `p`-space**, `y in (-inf, p_bound]` where `p_bound = -log10(C_max)` (`censor_type = "LEFT"`, `y_lower = -inf`, `y_upper = p_bound`).
     - **Molar `C < C_min` or `C <= C_min`** (compound more potent than assay floor): **Right-censored in `p`-space**, `y in [p_bound, +inf)` (`censor_type = "RIGHT"`, `y_lower = p_bound`, `y_upper = +inf`).
     - **Exact `C = C_obs`**: **Uncensored**, `y_obs = p_obs` (`censor_type = "EXACT"`, `y_lower = y_upper = p_obs`).
2. **Aggregation Interaction:**
   - If a `(tautomer_smiles, subtype, endpoint_class)` entity has `>= 1` uncensored (`EXACT`) measurement, uncensored measurements define `y_median` and `y_sd`, while concordant/discordant censored bounds are recorded in `n_censored_bounds` and `censor_conflict_flag` (e.g., Regadenoson on `A3`: ChEMBL `Ki = 5.00`, Guide to Pharmacology `pKi < 5.00`, vs discordant DrugCentral `pKi = 8.30` -> flagged `is_discordant = True` and `censor_conflict_flag = True`).
   - If an entity has **only** censored measurements (e.g., Regadenoson on `A2B`: Guide to Pharmacology `pKi < 5.00`), it is retained as a censored training record (`censor_type = "LEFT"`, `y_upper = min(p_bounds)`).
3. **Training Likelihood & Documented Fallback:**
   - **Primary (`Tobit` Gaussian NLL custom GBDT objective):** For exact rows, minimize `(y - mu)^2 / (2 * sigma^2)`; for left-censored rows (`y <= y_upper`), minimize `-log Phi((y_upper - mu) / sigma)`; for right-censored rows (`y >= y_lower`), minimize `-log(1 - Phi((y_lower - mu) / sigma))`.
   - **Documented Fallback (for standard sklearn/MAPIE wrappers requiring scalar `y`):** Impute boundary surrogate `y_surrogate = y_upper - 0.30` (left-censored, half-fold below limit) or `y_lower + 0.30` (right-censored) with `sample_weight = 0.5 * w_prior` and `is_censored = True`. Censored-only rows are **never** used as ground-truth point targets in `R2`/`MAE` test scoring (scored separately via censored bound consistency rate).

---

## 5. Three-Stage Cross-Source Deduplication & Aggregation Policy

To eliminate the `2.47x` database re-export bias (`F1` in audit) and preserve genuine experimental spread:

### Stage 0: Cross-Source Re-Export Collapse (Pre-Aggregation)
1. Standardize source provenance labels: for GPCRdb rows, record `origin_db = GPCRdb.Source` (`ChEMBL`, `PDSP KiDatabase`, `Guide to Pharmacology`, `Drug Central`). For `CHEMBL_API` and `CHEMBL_PARENTS`, `origin_db = "ChEMBL"`.
2. Collapse exact ChEMBL re-exports before counting replicates:
   - Any `CHEMBL_PARENTS` row matching a `CHEMBL_API` row on `(tautomer_smiles, target_subtype, endpoint_class, assay_chembl_id, round(p_val, 2))` is merged into a single measurement record (inheriting `assay_organism` and `confidence_score` metadata).
   - Any GPCRdb row with `origin_db == "ChEMBL"` matching an existing ChEMBL record on `(tautomer_smiles, target_subtype, endpoint_class, censor_type, round(p_val, 2))` is merged into that ChEMBL measurement record (inheriting `Assay Description` and `DOI`), rather than counted as an independent replicate.
3. Log both `n_raw_rows_merged` and `n_distinct_measurements` per entity.

### Stage 1: Intra-Assay Aggregation
Group distinct measurements by `(tautomer_smiles, target_subtype, endpoint_class, assay_key)`, where `assay_key` is `assay_chembl_id` (when available) or `origin_db + "::" + sha1(Assay_Description + "::" + DOI)[:12]` (for non-ChEMBL GPCRdb sources: PDSP, Guide to Pharmacology, DrugCentral):
- Compute `p_assay_median = median(p_vals)` and `p_assay_sd = std(p_vals, ddof=1)` (`0.0` if `n_in_assay == 1`).

### Stage 2: Molecule-Level Inter-Assay Aggregation (Zero IQR Dropping)
Group Stage 1 assay summaries across distinct `assay_key`s per `(tautomer_smiles, target_subtype, endpoint_class)`:
- `y_target = median(p_assay_median)` (primary regression target).
- `y_mean = mean(p_assay_median)`.
- `n_assays = count(distinct assay_key)`.
- `y_sd`: sample standard deviation across distinct `p_assay_median` values (`ddof = 1` when `n_assays >= 2`; `NaN` when `n_assays == 1`, or pooled intra-assay SD if `n_in_assay >= 2`).
- `y_iqr = Q75(p_assay_median) - Q25(p_assay_median)` and `y_spread = max(p_assay_median) - min(p_assay_median)`.
- **No-Drop Rule:** High-variance groups (`y_spread > 2.0` or `y_iqr > 1.5`) are **never deleted**. They are kept with `is_discordant = True` and downweighted naturally through their large `y_sd` in the sample-weight formula below.

---

## 6. Empirical-Bayes Replicate Weight Policy (Fit on Train Only)

To incorporate replicate count `n_assays` and inter-assay spread `y_sd` without allowing `y_sd = 0` on two identical assays to blow up weights:

1. **Prior Variance Estimation (`train_fit` only):** Across all `train_fit` entities of `(subtype, endpoint_class)` having `n_assays >= 2`, compute the median inter-assay variance `sigma_0^2 = median(y_sd^2)` (with floor `0.09` log^2, corresponding to typical inter-lab assay noise `sigma_0 >= 0.30` log units) and prior degrees of freedom `nu_0 = 3.0`.
2. **Posterior Shrunk Variance per Entity `i`:**
   - For uncensored entities with `n_i = n_assays >= 2` and observed variance `s_i^2 = y_sd_i^2`:
     `sigma_shrunk_i^2 = ((n_i - 1) * s_i^2 + nu_0 * sigma_0^2) / (n_i - 1 + nu_0)`
     `var_mean_i = sigma_shrunk_i^2 / eff_n_i`, where `eff_n_i = min(n_i, 5)` caps single-compound dominance.
   - For single-assay uncensored entities (`n_i == 1`):
     `sigma_shrunk_i^2 = sigma_0^2`, `var_mean_i = sigma_0^2`.
3. **Bounded Normalized Sample Weight:**
   - Raw precision weight: `w_raw_i = sigma_0^2 / var_mean_i`.
   - Clip `w_raw_i` to `[0.25, 4.0]` (and multiply by `0.5` if `censor_type != "EXACT"` in scalar-fallback mode), then normalize within each `(subtype, endpoint_class)` training split so `mean(w_train) = 1.0`.

---

## 7. Split & Novelty Stratification Policy

1. **Primary Benchmark Split (`split_scaffold_v2`):**
   - Anchored to `data/processed/global_split.json` (`80/20` Murcko split, seed `42`) for backward comparability with v1.
   - **Leak-Repair Rule:** Map all `train` SMILES in `global_split.json` to their `murcko_scaffold_id` and `tautomer_group_id` sets (`S_train`, `T_train`). Any compound whose `murcko_scaffold_id in S_train` OR `tautomer_group_id in T_train` is assigned deterministically to `train` (resolving the `7` cross-split tautomer leaks in v1). Compounds whose scaffold/tautomer is exclusively in `global_split.json["test"]` stay in `test`. Any newly curated molecules absent from `global_split.json` inherit `train` or `test` if their `murcko_scaffold_id` already exists in `train` or `test`; truly unseen scaffolds are partitioned `80/20` by deterministic Murcko group shuffle (`seed = 20260815`).
2. **Calibration Partition (`train_fit` vs `train_calib`):**
   - `train` is partitioned `80/20` (`64%` / `16%` of total) by `murcko_scaffold_id` + `tautomer_group_id` (`seed = 20260815`). `train_fit` trains base learners and feature scalers; `train_calib` fits post-hoc recalibrators, Mondrian conformal quantiles, `w(c)`, and `lambda`.
3. **Temporal Split (`split_temporal_2021`):**
   - `entity_year = min(document_year)` across all records sharing `tautomer_group_id` (transferring `document_year` via `assay_chembl_id` across `CHEMBL_API` and `CHEMBL_PARENTS`).
   - `temporal_train`: `entity_year <= 2021`; `temporal_test`: `entity_year > 2021` (`2022 - 2025`), enforcing scaffold/tautomer non-overlap by grouping on `tautomer_group_id` earliest publication year. Entities lacking `document_year` receive `temporal_role = "UNASSIGNED_NO_YEAR"`.
4. **Subtype-Specific Tanimoto Novelty Bins (`novelty_bin`):**
   - Computed per `(tautomer_smiles, target_subtype)` as maximum 2,048-bit Morgan ECFP4 (`radius = 2`, `includeChirality = True`) Tanimoto similarity `s_max` against `train_fit` molecules **assayed on that specific `target_subtype`** (fixing `F12` subtype-agnostic AD):
     - `NOVEL_LT040`: `s_max < 0.40` (true scaffold hop / extrapolation regime)
     - `MODERATE_040_060`: `0.40 <= s_max <= 0.60` (analog expansion regime)
     - `KNOWN_GT060`: `s_max > 0.60` (dense SAR congeneric neighborhood)

---

## 8. Curated Table Column Schema (`data/processed/v2/curated.parquet`)

| Column | Type | Description |
| :--- | :--- | :--- |
| `entity_id` | `string` | Deterministic SHA-256 prefix (`16` hex) of `(tautomer_smiles, target_subtype, endpoint_class)`. |
| `tautomer_smiles` | `string` | Canonical isomeric tautomer-standardized SMILES (primary entity structure). |
| `raw_canonical_smiles_list` | `string` | Semicolon-delimited distinct pre-tautomer canonical SMILES merged into this entity. |
| `inchikey27` | `string` | Full 27-character Standard InChIKey of `tautomer_smiles`. |
| `tautomer_group_id` | `string` | 14-character Standard InChIKey connectivity layer (`inchikey14`) of `tautomer_smiles`. |
| `murcko_scaffold_id` | `string` | Achiral canonical Bemis-Murcko scaffold SMILES of `tautomer_smiles`. |
| `target_subtype` | `string` | One of `{"A1", "A2A", "A2B", "A3"}`. |
| `target_chembl_id` | `string` | One of `{"CHEMBL226", "CHEMBL251", "CHEMBL255", "CHEMBL256"}`. |
| `task_group` | `string` | `"TASK_A_BINDING"` or `"TASK_B_FUNCTIONAL"`. |
| `endpoint_class` | `string` | `"BINDING_KI_KD"`, `"BINDING_APPARENT_IC50"`, `"FUNCTIONAL_EC50"`, or `"FUNCTIONAL_IC50"`. |
| `primary_standard_type` | `string` | Underlying measurement type (`"KI"`, `"KD"`, `"IC50"`, `"EC50"`). |
| `functional_mode` | `string` | `"EQUILIBRIUM_BINDING"`, `"DISPLACEMENT_BINDING"`, `"AGONIST_EC50"`, or `"ANTAGONIST_IC50"`. |
| `pathway` | `string` | `"NONE_BINDING"`, `"cAMP_Gs_Gi"`, `"Ca2_Gq"`, `"BETA_ARRESTIN"`, `"GTPGAMMAS"`, or `"UNVERIFIED_UNSTRATIFIED"`. |
| `censor_type` | `string` | `"EXACT"`, `"LEFT"` (`p < y_upper`), or `"RIGHT"` (`p > y_lower`). |
| `y_target` | `float64` | Stage-2 inter-assay median potency (`-log10 M`); `NaN` if censored-only. |
| `y_mean` | `float64` | Stage-2 inter-assay mean potency (`-log10 M`); `NaN` if censored-only. |
| `y_lower` | `float64` | Lower bound in `-log10 M` (`-inf` for `LEFT`, `y_target` for `EXACT`). |
| `y_upper` | `float64` | Upper bound in `-log10 M` (`+inf` for `RIGHT`, `y_target` for `EXACT`). |
| `y_sd` | `float64` | Stage-2 inter-assay SD across distinct `assay_key`s (`NaN` if `n_assays < 2`). |
| `y_iqr` | `float64` | Interquartile range across distinct `assay_key`s (`0.0` if `n_assays == 1`). |
| `y_spread` | `float64` | Max minus min across distinct `assay_key`s (`0.0` if `n_assays == 1`). |
| `n_raw_rows` | `int32` | Total raw rows merged before cross-source deduplication. |
| `n_distinct_measurements` | `int32` | Distinct measurements after Stage-0 cross-source re-export collapse. |
| `n_assays` | `int32` | Count of distinct Stage-1 `assay_key`s contributing to this entity. |
| `n_censored_bounds` | `int32` | Count of censored counter-screen bounds associated with this entity. |
| `is_discordant` | `bool` | `True` if `y_spread > 2.0` (`n_assays == 2`) or `y_iqr > 1.5` (`n_assays >= 3`) or `censor_conflict_flag`. |
| `tautomer_cliff_flag` | `bool` | `True` if merged prototropic tautomers differed by `> 1.0` log unit. |
| `stereo_cliff_flag` | `bool` | `True` if distinct stereoisomers sharing `tautomer_group_id` differed by `> 1.0` log unit. |
| `is_strict_homo_sapiens` | `bool` | `True` if backed by explicit `"Homo sapiens"` organism annotation or human-target API assay match. |
| `min_document_year` | `float64` | Earliest publication year across contributing records (`NaN` if unavailable). |
| `origin_sources` | `string` | Sorted semicolon-delimited original databases (`ChEMBL`, `PDSP KiDatabase`, `Guide to Pharmacology`, `Drug Central`). |
| `split_scaffold_v2` | `string` | `"train_fit"`, `"train_calib"`, or `"test"`. |
| `split_temporal_2021` | `string` | `"train"`, `"test"`, or `"UNASSIGNED_NO_YEAR"`. |
| `tanimoto_to_subtype_train` | `float64` | Max ECFP4 Tanimoto similarity to `train_fit` molecules of the *same* `target_subtype`. |
| `novelty_bin` | `string` | `"NOVEL_LT040"`, `"MODERATE_040_060"`, or `"KNOWN_GT060"`. |
| `sample_weight` | `float64` | Train-fitted empirical-Bayes shrunk precision weight (`1.0` placeholder on test until evaluation). |
