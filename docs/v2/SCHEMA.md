# Adenosine Receptor Engine v2: Prediction Card Schema & Ranking Policy (`SCHEMA.md`)

**Schema ID:** `https://adenosine-profiler.org/schemas/v2/prediction-card.schema.json`  
**JSON Schema Dialect:** `https://json-schema.org/draft/2020-12/schema`  
**Validator Stack:** `jsonschema 4.26.0` and `pydantic 2.13.4`

---

## 1. Design Principles

1. **Uncertainty-Propagated Decisions Only:** Every point estimate (`mu`, rounded to **2 decimal places**, never 3) is accompanied by its decomposed uncertainty `sigma` (`total`, `aleatoric`, `epistemic`), its post-hoc recalibrated Mondrian 90% interval `[lower, upper]`, and cell-level `coverage_ok` / `abstain` flags.
2. **Explicit Separation of Equilibrium Binding and Functional Modes:** `pKi` (`BINDING_KI_KD`), `pEC50` (`FUNCTIONAL_EC50`, agonist mode), and `pIC50_antagonist` (`FUNCTIONAL_IC50`, antagonist/inhibitor mode) are distinct top-level blocks. No functional output is ever called a "functional efficacy model" unless stratified by verified signaling pathway (`assay_type == "F"`), and any `(subtype, endpoint)` cell failing calibration quality gates (`R2_calib < 0.25` or `coverage_90_calib < 0.80`, explicitly including `A3` functional) returns `abstain: true` and `decision_grade: false`.
3. **Frozen Context-Level Routing (`w(c)`), Zero Learned Per-Molecule Gating:** Ensemble head weights `w(c)` depend strictly on the discrete context cell `c = (subtype, endpoint_class, novelty_bin)`, estimated once on `train_calib` and published in `docs/v2/POLICY_TABLE.md`.
4. **Always Serve Live Model Predictions:** Even when a query compound exists in the historical database, `pKi`, `pEC50`, `sigma`, and `intervals` always reflect the live v2 model (`source: "v2_model"`), while any curated database record is attached separately under `literature_reference` so demos never mask model error.

---

## 2. Input Context Request Schema (`PredictionContext`)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://adenosine-profiler.org/schemas/v2/prediction-context.schema.json",
  "title": "PredictionContext",
  "type": "object",
  "additionalProperties": false,
  "required": ["smiles"],
  "properties": {
    "smiles": {
      "type": "string",
      "minLength": 1,
      "description": "Raw input SMILES string to standardize and profile."
    },
    "objective": {
      "type": "string",
      "enum": [
        "binding_affinity",
        "functional_agonist",
        "functional_antagonist",
        "selectivity"
      ],
      "default": "binding_affinity",
      "description": "Primary ranking objective controlling which calibrated lambda and LCB score are surfaced."
    },
    "primary_subtype": {
      "type": "string",
      "enum": ["A1", "A2A", "A2B", "A3"],
      "default": "A2A",
      "description": "Target receptor subtype for potency ranking or on-target selectivity numerator."
    },
    "off_target_subtypes": {
      "type": "array",
      "items": {
        "type": "string",
        "enum": ["A1", "A2A", "A2B", "A3"]
      },
      "uniqueItems": true,
      "default": ["A1", "A2B", "A3"],
      "description": "Counter-target subtypes penalized in selectivity mode."
    },
    "mode": {
      "type": "string",
      "enum": ["screening", "context_aware"],
      "default": "screening",
      "description": "Default 'screening' forbids assay metadata features. 'context_aware' is restricted to retrospective assay-conditioned evaluation."
    },
    "assay_context": {
      "type": ["object", "null"],
      "default": null,
      "additionalProperties": false,
      "description": "Ignored when mode == 'screening'. Permitted only when mode == 'context_aware'.",
      "properties": {
        "assay_format": {
          "type": "string",
          "enum": ["KI", "KD", "APPARENT_IC50", "EC50", "FUNC_IC50"]
        },
        "pathway": {
          "type": "string",
          "enum": ["cAMP_Gs_Gi", "Ca2_Gq", "BETA_ARRESTIN", "GTPGAMMAS", "UNVERIFIED_UNSTRATIFIED"]
        }
      }
    }
  }
}
```

---

## 3. Output Prediction Card JSON Schema (`PredictionCardV2`)

Every call to `src/v2/policy.py:predict_card(smiles, context)` must emit a JSON object validating against the schema below (containing every required Phase 5 top-level key: `pKi`, `pEC50`, `sigma`, `ad`, `novelty`, `censoring_risk`, `tautomer_risk`, `coverage_ok`, plus structured intervals, abstention flags, LCB scores, and 256-bit provenance):

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://adenosine-profiler.org/schemas/v2/prediction-card.schema.json",
  "title": "PredictionCardV2",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "schema_version",
    "run_id",
    "entity",
    "pKi",
    "pEC50",
    "pIC50_antagonist",
    "sigma",
    "intervals_90",
    "ad",
    "novelty",
    "censoring_risk",
    "tautomer_risk",
    "coverage_ok",
    "abstention",
    "ranking",
    "literature_reference",
    "provenance"
  ],
  "$defs": {
    "SubtypeFloatMap": {
      "type": "object",
      "additionalProperties": false,
      "required": ["A1", "A2A", "A2B", "A3"],
      "properties": {
        "A1": { "type": ["number", "null"] },
        "A2A": { "type": ["number", "null"] },
        "A2B": { "type": ["number", "null"] },
        "A3": { "type": ["number", "null"] }
      }
    },
    "SubtypeBoolMap": {
      "type": "object",
      "additionalProperties": false,
      "required": ["A1", "A2A", "A2B", "A3"],
      "properties": {
        "A1": { "type": "boolean" },
        "A2A": { "type": "boolean" },
        "A2B": { "type": "boolean" },
        "A3": { "type": "boolean" }
      }
    },
    "SigmaDecomposition": {
      "type": "object",
      "additionalProperties": false,
      "required": ["total", "aleatoric", "epistemic"],
      "properties": {
        "total": { "type": "number", "minimum": 0.0 },
        "aleatoric": { "type": "number", "minimum": 0.0 },
        "epistemic": { "type": "number", "minimum": 0.0 }
      }
    },
    "ConformalInterval": {
      "type": "object",
      "additionalProperties": false,
      "required": ["lower", "upper", "width", "mondrian_cell", "nominal_coverage", "empirical_cell_coverage"],
      "properties": {
        "lower": { "type": ["number", "null"] },
        "upper": { "type": ["number", "null"] },
        "width": { "type": ["number", "null"], "minimum": 0.0 },
        "mondrian_cell": { "type": "string" },
        "nominal_coverage": { "type": "number", "const": 0.90 },
        "empirical_cell_coverage": { "type": ["number", "null"], "minimum": 0.0, "maximum": 1.0 }
      }
    }
  },
  "properties": {
    "schema_version": {
      "type": "string",
      "const": "adeno-prediction-card/v2.0"
    },
    "run_id": {
      "type": "string",
      "pattern": "^ADENO_V2_[0-9]{8}_[0-9]{6}_[a-f0-9]{8}$"
    },
    "entity": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "input_smiles",
        "tautomer_smiles",
        "inchikey27",
        "tautomer_group_id",
        "murcko_scaffold_id",
        "n_tautomers_enumerated",
        "stereocenter_count",
        "undefined_stereocenters"
      ],
      "properties": {
        "input_smiles": { "type": "string" },
        "tautomer_smiles": { "type": "string" },
        "inchikey27": { "type": "string", "minLength": 27, "maxLength": 27 },
        "tautomer_group_id": { "type": "string", "minLength": 14, "maxLength": 14 },
        "murcko_scaffold_id": { "type": "string" },
        "n_tautomers_enumerated": { "type": "integer", "minimum": 1 },
        "stereocenter_count": { "type": "integer", "minimum": 0 },
        "undefined_stereocenters": { "type": "integer", "minimum": 0 }
      }
    },
    "pKi": {
      "$ref": "#/$defs/SubtypeFloatMap",
      "description": "Recalibrated equilibrium binding affinity (-log10 M, 2 decimals) for TASK_A BINDING_KI_KD. Null if abstained."
    },
    "pEC50": {
      "$ref": "#/$defs/SubtypeFloatMap",
      "description": "Recalibrated agonist-mode functional potency (-log10 M, 2 decimals) for TASK_B FUNCTIONAL_EC50 (unstratified pathway unless noted). Null when gated/abstained (A3 always gated unless cell passes quality gate)."
    },
    "pIC50_antagonist": {
      "$ref": "#/$defs/SubtypeFloatMap",
      "description": "Recalibrated antagonist/inhibitor-mode functional potency (-log10 M, 2 decimals) for TASK_B FUNCTIONAL_IC50. Null when gated/abstained."
    },
    "sigma": {
      "type": "object",
      "additionalProperties": false,
      "required": ["pKi", "pEC50", "pIC50_antagonist"],
      "properties": {
        "pKi": {
          "type": "object",
          "required": ["A1", "A2A", "A2B", "A3"],
          "properties": {
            "A1": { "$ref": "#/$defs/SigmaDecomposition" },
            "A2A": { "$ref": "#/$defs/SigmaDecomposition" },
            "A2B": { "$ref": "#/$defs/SigmaDecomposition" },
            "A3": { "$ref": "#/$defs/SigmaDecomposition" }
          }
        },
        "pEC50": {
          "type": "object",
          "required": ["A1", "A2A", "A2B", "A3"],
          "properties": {
            "A1": { "$ref": "#/$defs/SigmaDecomposition" },
            "A2A": { "$ref": "#/$defs/SigmaDecomposition" },
            "A2B": { "$ref": "#/$defs/SigmaDecomposition" },
            "A3": { "$ref": "#/$defs/SigmaDecomposition" }
          }
        },
        "pIC50_antagonist": {
          "type": "object",
          "required": ["A1", "A2A", "A2B", "A3"],
          "properties": {
            "A1": { "$ref": "#/$defs/SigmaDecomposition" },
            "A2A": { "$ref": "#/$defs/SigmaDecomposition" },
            "A2B": { "$ref": "#/$defs/SigmaDecomposition" },
            "A3": { "$ref": "#/$defs/SigmaDecomposition" }
          }
        }
      }
    },
    "intervals_90": {
      "type": "object",
      "additionalProperties": false,
      "required": ["pKi", "pEC50", "pIC50_antagonist"],
      "properties": {
        "pKi": {
          "type": "object",
          "required": ["A1", "A2A", "A2B", "A3"],
          "properties": {
            "A1": { "$ref": "#/$defs/ConformalInterval" },
            "A2A": { "$ref": "#/$defs/ConformalInterval" },
            "A2B": { "$ref": "#/$defs/ConformalInterval" },
            "A3": { "$ref": "#/$defs/ConformalInterval" }
          }
        },
        "pEC50": {
          "type": "object",
          "required": ["A1", "A2A", "A2B", "A3"],
          "properties": {
            "A1": { "$ref": "#/$defs/ConformalInterval" },
            "A2A": { "$ref": "#/$defs/ConformalInterval" },
            "A2B": { "$ref": "#/$defs/ConformalInterval" },
            "A3": { "$ref": "#/$defs/ConformalInterval" }
          }
        },
        "pIC50_antagonist": {
          "type": "object",
          "required": ["A1", "A2A", "A2B", "A3"],
          "properties": {
            "A1": { "$ref": "#/$defs/ConformalInterval" },
            "A2A": { "$ref": "#/$defs/ConformalInterval" },
            "A2B": { "$ref": "#/$defs/ConformalInterval" },
            "A3": { "$ref": "#/$defs/ConformalInterval" }
          }
        }
      }
    },
    "ad": {
      "type": "object",
      "additionalProperties": false,
      "required": ["in_domain_per_subtype", "tanimoto_per_subtype", "physchem_ok", "violations"],
      "properties": {
        "in_domain_per_subtype": { "$ref": "#/$defs/SubtypeBoolMap" },
        "tanimoto_per_subtype": { "$ref": "#/$defs/SubtypeFloatMap" },
        "physchem_ok": { "type": "boolean" },
        "violations": { "type": "array", "items": { "type": "string" } }
      }
    },
    "novelty": {
      "type": "object",
      "additionalProperties": false,
      "required": ["bin_per_subtype", "min_tanimoto_across_subtypes", "max_tanimoto_across_subtypes"],
      "properties": {
        "bin_per_subtype": {
          "type": "object",
          "additionalProperties": false,
          "required": ["A1", "A2A", "A2B", "A3"],
          "properties": {
            "A1": { "type": "string", "enum": ["NOVEL_LT040", "MODERATE_040_060", "KNOWN_GT060"] },
            "A2A": { "type": "string", "enum": ["NOVEL_LT040", "MODERATE_040_060", "KNOWN_GT060"] },
            "A2B": { "type": "string", "enum": ["NOVEL_LT040", "MODERATE_040_060", "KNOWN_GT060"] },
            "A3": { "type": "string", "enum": ["NOVEL_LT040", "MODERATE_040_060", "KNOWN_GT060"] }
          }
        },
        "min_tanimoto_across_subtypes": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
        "max_tanimoto_across_subtypes": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
      }
    },
    "censoring_risk": {
      "type": "object",
      "additionalProperties": false,
      "required": ["level", "prob_below_assay_limit_p5", "flag_reason"],
      "properties": {
        "level": { "type": "string", "enum": ["LOW", "MODERATE", "HIGH"] },
        "prob_below_assay_limit_p5": { "$ref": "#/$defs/SubtypeFloatMap" },
        "flag_reason": { "type": ["string", "null"] }
      }
    },
    "tautomer_risk": {
      "type": "object",
      "additionalProperties": false,
      "required": ["level", "n_tautomers", "input_changed_by_canonical_tautomer", "max_tautomer_pred_spread", "undefined_stereo_flag"],
      "properties": {
        "level": { "type": "string", "enum": ["LOW", "MODERATE", "HIGH"] },
        "n_tautomers": { "type": "integer", "minimum": 1 },
        "input_changed_by_canonical_tautomer": { "type": "boolean" },
        "max_tautomer_pred_spread": { "type": "number", "minimum": 0.0 },
        "undefined_stereo_flag": { "type": "boolean" }
      }
    },
    "coverage_ok": {
      "type": "object",
      "additionalProperties": false,
      "required": ["pKi", "pEC50", "pIC50_antagonist"],
      "properties": {
        "pKi": { "$ref": "#/$defs/SubtypeBoolMap" },
        "pEC50": { "$ref": "#/$defs/SubtypeBoolMap" },
        "pIC50_antagonist": { "$ref": "#/$defs/SubtypeBoolMap" }
      },
      "description": "True only if the assigned Mondrian cell has >= 30 calibration samples and empirical cell coverage >= 0.85 on train_calib."
    },
    "abstention": {
      "type": "object",
      "additionalProperties": false,
      "required": ["pKi_abstain", "pEC50_abstain", "pIC50_abstain", "reasons"],
      "properties": {
        "pKi_abstain": { "$ref": "#/$defs/SubtypeBoolMap" },
        "pEC50_abstain": { "$ref": "#/$defs/SubtypeBoolMap" },
        "pIC50_abstain": { "$ref": "#/$defs/SubtypeBoolMap" },
        "reasons": {
          "type": "array",
          "items": { "type": "string" }
        }
      }
    },
    "ranking": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "objective",
        "primary_subtype",
        "lambda_used",
        "context_cell_key",
        "context_weights_used",
        "lcb_score",
        "selectivity_lcb_margin",
        "intervals_overlap_top2",
        "pareto_metrics"
      ],
      "properties": {
        "objective": {
          "type": "string",
          "enum": ["binding_affinity", "functional_agonist", "functional_antagonist", "selectivity"]
        },
        "primary_subtype": { "type": "string", "enum": ["A1", "A2A", "A2B", "A3"] },
        "lambda_used": { "type": "number", "minimum": 0.0 },
        "context_cell_key": { "type": "string" },
        "context_weights_used": {
          "type": "object",
          "additionalProperties": { "type": "number" }
        },
        "lcb_score": { "type": ["number", "null"] },
        "selectivity_lcb_margin": { "type": ["number", "null"] },
        "intervals_overlap_top2": { "type": "boolean" },
        "pareto_metrics": {
          "type": "object",
          "additionalProperties": false,
          "required": ["potency_lcb", "selectivity_lcb", "ad_tanimoto"],
          "properties": {
            "potency_lcb": { "type": ["number", "null"] },
            "selectivity_lcb": { "type": ["number", "null"] },
            "ad_tanimoto": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
          }
        }
      }
    },
    "literature_reference": {
      "type": "object",
      "additionalProperties": false,
      "required": ["in_curated_db", "split_membership", "observed_pKi", "observed_n_assays", "is_discordant"],
      "properties": {
        "in_curated_db": { "type": "boolean" },
        "split_membership": {
          "type": "string",
          "enum": ["train_fit", "train_calib", "test", "de_novo"]
        },
        "observed_pKi": { "$ref": "#/$defs/SubtypeFloatMap" },
        "observed_n_assays": { "$ref": "#/$defs/SubtypeFloatMap" },
        "is_discordant": { "$ref": "#/$defs/SubtypeBoolMap" }
      }
    },
    "provenance": {
      "type": "object",
      "additionalProperties": false,
      "required": ["run_id", "data_contract_sha256", "model_bundle_sha256", "policy_table_sha256"],
      "properties": {
        "run_id": { "type": "string" },
        "data_contract_sha256": { "type": "string", "pattern": "^[a-f0-9]{64}$" },
        "model_bundle_sha256": { "type": "string", "pattern": "^[a-f0-9]{64}$" },
        "policy_table_sha256": { "type": "string", "pattern": "^[a-f0-9]{64}$" }
      }
    }
  }
}
```

---

## 4. Ranking, Context Routing, and Abstention Policy Rules

### 4.1 Frozen Context-Level Routing Policy `w(c)` (`docs/v2/POLICY_TABLE.md`)
1. **Discrete Context Cell Definition:**
   `c = (subtype, endpoint_class, novelty_bin)`
   - `subtype` in `{"A1", "A2A", "A2B", "A3"}`
   - `endpoint_class` in `{"BINDING_KI_KD", "FUNCTIONAL_EC50", "FUNCTIONAL_IC50"}`
   - `novelty_bin` in `{"NOVEL_LT040", "MODERATE_040_060", "KNOWN_GT060"}`
2. **Estimation Rule (Calibration Split Only):**
   - Candidate heads `h in H` (e.g., `mt_xgb`, `mt_lgb`, `st_xgb`, `st_lgb`, `physchem_baseline`) are evaluated strictly on `train_calib` rows falling into cell `c`.
   - Simplex weights `w_h(c) >= 0`, `sum_h w_h(c) = 1` are fitted by constrained non-negative least squares / inverse regularized MSE on `train_calib` (backing off to subtype-marginal `w_h(subtype, endpoint_class)` whenever `n_calib(c) < 25`).
   - **Prohibition:** Per-molecule learned neural or tree gating functions `g(x)` are forbidden in v2.0. All weights `w_h(c)` are frozen into `outputs/v2/<RUN_ID>/policy_table.json` and rendered cleanly in `docs/v2/POLICY_TABLE.md`.

### 4.2 Total Uncertainty Decomposition (`sigma`)
For a given molecule `x` in context cell `c`:
- **Mean prediction:** `mu_raw(x) = sum_h w_h(c) * mu_h(x)`, followed by post-hoc cell/subtype recalibrator `mu(x) = g_cal(mu_raw(x))`.
- **Epistemic variance (`sigma_epistemic^2`):** Weighted variance across the `M >= 5` random seeds and model families `h in H`.
- **Aleatoric variance (`sigma_aleatoric^2`):** Predicted residual variance from the out-of-fold variance head floored at the empirical-Bayes assay noise floor `sigma_0^2(subtype, endpoint_class)`.
- **Total standard deviation:** `sigma_total(x) = sqrt(sigma_aleatoric^2(x) + sigma_epistemic^2(x))`.

### 4.3 Lower Confidence Bound (LCB) & Pareto Selectivity Ranking
1. **Single-Target Objectives (`binding_affinity`, `functional_agonist`, `functional_antagonist`):**
   - `LCB(x; s, e) = mu_{s,e}(x) - lambda_{s,e} * sigma_{total,s,e}(x)`
   - `lambda_{s,e}` is selected from `{0.0, 0.25, 0.50, 0.75, 1.00, 1.28, 1.645}` strictly on `train_calib` to maximize top-5% enrichment factor (`EF5%` for true `y >= 7.0` on binding or `y >= 6.5` on functional) subject to calibration coverage constraints.
2. **Selectivity Objective (`selectivity` for primary subtype `s*` against off-target set `O`):**
   - **Conservative LCB Selectivity Margin:**
     `Delta_LCB(x; s*, O) = (mu_{s*}(x) - lambda_sel * sigma_{s*}(x)) - max_{o in O} (mu_o(x) + lambda_sel * sigma_o(x))`
   - **Interval-Overlap Gate:** `intervals_overlap_top2` is `true` whenever `intervals_90.pKi[s*].lower <= max_{o in O} intervals_90.pKi[o].upper`. No compound with `intervals_overlap_top2 == true` may be badged as confidently selective regardless of its point delta `mu_{s*} - mu_o`.
   - **Multi-Objective Batch Pareto Front:** Across a batch library, non-dominated Pareto rank (`rank = 1, 2, ...`) is computed over the three maximization axes:
     `(potency_lcb = LCB(x; s*), selectivity_lcb = Delta_LCB(x; s*, O), ad_tanimoto = tanimoto_per_subtype[s*])`.

### 4.4 Risk Indicators & Mandatory Abstention Gates
- **`censoring_risk`:** Computes Gaussian tail probability `P(Y <= 5.0) = Phi((5.0 - mu(x)) / sigma_total(x))`; `HIGH` if `>= 0.50`, `MODERATE` if `0.20 - 0.50`, `LOW` if `< 0.20`.
- **`tautomer_risk`:** Enumerates up to `8` dominant RDKit tautomers at inference if `n_tautomers > 1` and evaluates `max_tautomer_pred_spread = max(mu) - min(mu)` across tautomers: `HIGH` if spread `> 0.75` log units or `undefined_stereocenters >= 2`; `MODERATE` if spread `0.30 - 0.75` or `undefined_stereocenters == 1`; `LOW` otherwise.
- **Mandatory Abstention (`abstention.*_abstain[s] == true`, returning `null` point estimate in decision mode):**
  1. Cell calibration quality gate failure: `R2_calib(s, e) < 0.25` OR `n_calib_cell < 15` OR `empirical_cell_coverage < 0.80` (this hard-gates `A3` functional automatically rather than serving unreliable numbers).
  2. Severe out-of-domain extrapolation: `tanimoto_per_subtype[s] < 0.20` OR `>= 2` physicochemical gate violations (`MW not in [120, 850]`, `LogP not in [-3, 7]`, `TPSA > 250`, `RotBonds > 18`).
  3. Excessive predictive uncertainty: `sigma_total(x) > Q99_calib(sigma_total)` for `(s, e)`.
