# Adenosine Receptor Profiler

Multi-target QSAR and cheminformatics platform for predicting equilibrium binding affinity (`pKi` and derived `Ki`), subtype selectivity, conformal uncertainty bounds, and applicability domain across the four human adenosine GPCR subtypes (`A1`, `A2A`, `A2B`, `A3`).

## Overview

Human adenosine receptors (`A1`, `A2A`, `A2B`, `A3`) are Class A GPCRs with conserved orthosteric binding pockets. This repository combines scaffold-split 3-model QSAR ensembles trained on curated human equilibrium binding data with deterministic RDKit physicochemical and SMARTS profiling modules served via a FastAPI and HTML/JS web application.

### Pure `Ki` / `Kd` (`pKi`) Data Curation

- **Sources**: Combines GPCRdb ligand exports (`data/raw/GPCRdb_*.xlsx`, aggregating ChEMBL and PDSP KiDatabase measurements) with human ChEMBL binding records (`CHEMBL226`, `CHEMBL251`, `CHEMBL255`, `CHEMBL256`).
- **Standardization**: Strictly retains experimental equilibrium binding constants (`Ki` and `Kd`, converted to `pKi = -log10(M)`), excluding functional/mixed potency endpoints and using zero synthetic decoys.
- **Structure Hygiene**: RDKit salt-stripping (largest organic fragment), charge neutralization, canonical SMILES generation, and median `pKi` deduplication per unique canonical structure and subtype.
- **Processed Outputs**: Four subtype-specific training tables (`data/processed/A1_pki.csv`, `data/processed/A2A_pki.csv`, `data/processed/A2B_pki.csv`, `data/processed/A3_pki.csv`).

### Predictive Modeling & Uncertainty Quantification

- **Molecular Featurization (`src/features.py`)**: 2048-bit Morgan fingerprints (radius 2), 167-bit MACCS keys, and RDKit physicochemical descriptors filtered by missingness, variance, and pairwise correlation (`FeatureFilter`) and standardized (`StandardScaler`).
- **Validation-Weighted Consensus (`src/retrain_production.py`, `src/models/ensemble_engine.py`)**: Per-subtype non-negative least-squares (NNLS) consensus of **XGBoost** and **LightGBM** regressors (weights fitted via 5-fold scaffold-grouped out-of-fold predictions; compact 40-tree Random Forest retained at weight `0.0` solely as a comparator baseline), predicting `pKi` with equilibrium conversion to `Ki` (`pM`, `nM`, or `µM`).
- **Scaffold-Grouped Conformal Prediction Intervals (`MAPIE`)**: 5-fold cross-conformal Jackknife+ calibration (`CrossConformalRegressor`, `cv=GroupKFold(n_splits=5)` grouped by training Bemis-Murcko scaffold, nominal 90% coverage, `alpha = 0.10`), achieving `91.8%` empirical coverage on unseen test scaffolds.
- **Validation Protocol**: Out-of-distribution Bemis-Murcko scaffold split evaluated with `R2`, `RMSE`, `MAE`, and `Spearman rho`, alongside Y-randomization controls and TreeSHAP feature attribution (`src/shap_analysis.py`, `src/analysis.py`).
- **OECD Principle 3 Applicability Domain (`src/applicability_domain.py`, `src/models/adaptive_conformal.py`)**: Maximum 2048-bit Morgan Tanimoto similarity check against the curated training fingerprints in `data/processed/train_fps.pkl` paired with physicochemical property bounds and distance-aware interval scaling.
- **Selectivity & Provenance (`src/models/selectivity_engine.py`, `src/provenance.py`)**: Pairwise `Delta pKi` selectivity ratios across all four subtypes and SHA-256 artifact provenance tracking.

### Drug-Likeness, ADMET & 2D SMARTS Heuristics

The following modules are deterministic RDKit calculations, empirical formulas, or 2D SMARTS rule screens rather than models trained on experimental efficacy or toxicity endpoints:

- **Drug-Likeness & Physicochemical Filters (`src/models/admet_engine.py`, `src/chem_utils.py`)**: Lipinski Rule-of-5, **Veber's Rules** (`TPSA <= 140 Å²` and `Rotatable Bonds <= 10`), PAINS A/B/C structural alerts, RDKit QED, an RDKit/SMARTS **CNS-MPO-like** desirability score (`0.0 - 6.0`, Wager et al. piecewise functions with Wildman-Crippen `MolLogP` and SMARTS basic `pKa`), Clark's empirical `LogBB`, and ETKDGv3/MMFF94 3D conformer generation.
- **2D SMARTS Heuristics (clearly labeled as rule-based screens)**:
  - **Efficacy Motif Hints (`src/models/efficacy_engine.py`)**: 2D SMARTS matching for ribose/carboxamide agonist motifs versus xanthine/triazolopyrimidine antagonist cores, mapped to canonical `Gs` (`A2A`, `A2B`) or `Gi/o` (`A1`, `A3`) coupling descriptions. Binding `pKi` alone does not establish functional efficacy.
  - **Orthosteric Pharmacophore Screen (`src/models/interaction_engine.py`)**: 2D SMARTS screening for `Asn6.55` hydrogen-bonding motifs, `Trp6.48` purine-ribose toggle motifs, aromatic ring count (`Phe168` pi-stacking), and stereocenter annotations.
  - **Cardiac & Anti-Target Safety Alerts (`src/models/safety_engine.py`)**: Rule-based potency thresholds on predicted `A1` (`>= 7.5 pKi` / `<= 32 nM` High; `6.0-7.5 pKi` / `32 nM-1 µM` Moderate) and `A3` affinity with explicit caveats that A1 cardiac/AV-block and rodent A3 mast-cell degranulation alerts apply to **agonists**, paired with 2D SMARTS screening for xanthine/purine scaffolds linked to phosphodiesterase (`PDE`) cross-reactivity (absence of xanthine motif indicates PDE activity is unassayed, not selective).
- **Reference Structures (`src/presets.py`, `data/structures/`)**: Curated reference ligand presets and 12 prepared local receptor structures (`11` experimental PDB entries: `6D9H`, `7LD3`, `5N2S`, `5UEN`, `6GDG`, `2YDO`, `4EIY`, `5IU4`, `8HDO`, `8X16`, `9EHS`, plus `1` unassigned-state AlphaFold Monomer v2.0 model `AF-P29275` for A2B) rendered interactively and available for direct offline `.pdb` download.
- **Flexible Batch CSV Screening (`src/io_utils.py`)**: Batch uploader accepts `.csv`, `.tsv`, `.smi`, or `.txt` files. A `'SMILES'` header column is **optional** — the parser recognizes common header aliases (`SMILES`, `canonical_smiles`, `isomeric_smiles`, `smi`, `mol_smiles`) and automatically detects the valid SMILES column via RDKit validation even for headerless or multi-column exports.

## Platform Compatibility (Windows, macOS, Linux)

The platform is cross-platform and tested natively on **Windows 10/11 (PowerShell & cmd)**, **macOS**, and **Linux** using `pathlib.Path` and pre-built wheels (`Python 3.12`).

## Installation (Python 3.12)

Python `3.12` is required (`>=3.12,<3.14`).

### Option A: Conda (Recommended)

#### 1. Create environment directly from `conda-environment.yml`

```bash
conda env create -f conda-environment.yml && conda activate adenosine-profiler && python app.py
```

#### 2. Step-by-step `conda` + `pip` setup

Installing `rdkit` from `conda-forge` avoids native binary compilation issues on Python 3.12:

```bash
conda create -n adenosine-profiler -c conda-forge python=3.12 rdkit -y && conda activate adenosine-profiler && pip install -r requirements.txt && python app.py
```

### Option B: Python `venv` + `pip`

```bash
python -m venv .venv

# Windows (PowerShell or cmd)
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
python app.py
```

To install optional training and development extras (`optuna`, `pytest`, `ruff`) from `pyproject.toml`:

```bash
pip install -e ".[train,dev]"
```

## Accessing & Sharing the Web App (FastAPI & Streamlit)

Start the FastAPI server (`http://localhost:8000`) or the matching Streamlit app (`http://localhost:8501`):

```bash
# Option 1: FastAPI + HTML/JS Web App (Port 8000)
python app.py

# Option 2: Streamlit Web App with Identical Dark-Mode UI & Graphics (Port 8501)
streamlit run streamlit_app.py
```

- **Local URL**: `http://localhost:8000`
- **Shareable public HTTPS link from localhost (port forwarding)**:
  1. **Cloudflare Quick Tunnel (no account required)**:
     ```bash
     cloudflared tunnel --url http://localhost:8000
     ```
  2. **VS Code Ports panel**: Open the **Ports** tab in VS Code, forward port `8000`, and set its visibility to **Public**.

## Benchmark Metrics (Out-of-Distribution Scaffold Split)

Metrics below reflect the Bemis-Murcko scaffold split evaluation (`outputs/evaluation_report.json`) for the pure `pKi` 3-model ensemble (`XGBoost + LightGBM + Random Forest`).

<!-- BENCHMARKS_TABLE -->
All metrics below were generated from a single reproducible run (`run_id: ADENO_20261217_161842_954a24`) using **4 independent per-subtype feature scalers** (`models/precise/scaler_A1.pkl`, `scaler_A2A.pkl`, `scaler_A2B.pkl`, `scaler_A3.pkl`, each fitted strictly on that subtype's training split), **5-fold scaffold-grouped (`GroupKFold`) MAPIE Jackknife+ conformal prediction**, and **5-fold scaffold-grouped out-of-fold NNLS consensus weights** (`XGBoost + LightGBM`, with `RandomForest = 0.0` retained as a comparator baseline; `models/precise/consensus_weights.json`). Raw equilibrium binding (`Ki`/`Kd`) exports (`44,880` overlapping rows across GPCRdb `19,357`, ChEMBL API `18,002`, and ChEMBL Parents `7,521`) were deduplicated after salt-stripping, charge neutralization, and conflict filtering (`106` discordant groups dropped) into `16,355` unique `(molecule, subtype)` pairs across `9,015` unique molecules (`3,272` Bemis-Murcko scaffolds; `4,674` multi-subtype ligands; `3,853` weak entries with `pKi < 6.0`; `KI = 16,158`, `KD = 197`), partitioned strictly `80/20` with zero scaffold overlap (`2,641` train / `631` test scaffolds; `13,082` train / `3,273` test pairs).

| Target / Scope | Train N | Test N | Consensus R² (95% Boot CI) | XGB / LGB / RF R² | 5-NN Tan. R² | Spearman ρ | Consensus MAE | Consensus RMSE | 90% Coverage (Mean Width) |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| Human A1 (`A1_pki.csv`) | 3,686 | 890 | 0.504 (0.380–0.598) | 0.504 / 0.490 / 0.278 | 0.347 | 0.719 | 0.589 | 0.765 | 90.8% (2.56) |
| Human A2A (`A2A_pki.csv`) | 4,305 | 1,066 | 0.657 (0.589–0.716) | 0.659 / 0.648 / 0.518 | 0.625 | 0.811 | 0.539 | 0.706 | 91.1% (2.45) |
| Human A2B (`A2B_pki.csv`) | 1,531 | 471 | 0.724 (0.597–0.794) | 0.724 / 0.720 / 0.632 | 0.634 | 0.832 | 0.521 | 0.655 | 91.9% (2.29) |
| Human A3 (`A3_pki.csv`) | 3,560 | 846 | 0.592 (0.483–0.666) | 0.592 / 0.583 / 0.437 | 0.473 | 0.762 | 0.568 | 0.727 | 93.9% (2.71) |
| **Overall Pooled** | **13,082** | **3,273** | **0.621 (0.563–0.670)** | **0.622 / 0.612 / 0.468** | **0.529** | **0.789** | **0.558** | **0.721** | **91.8% (2.52)** |

Baselines on the identical holdout split (`N = 3,273`): Training Mean (`R² = 0.000`, `MAE = 0.961`, `RMSE = 1.171`), 1-NN ECFP4 Tanimoto (`R² = 0.356`, `MAE = 0.685`), 5-NN ECFP4 Tanimoto (`R² = 0.529`, `MAE = 0.609`). Active-versus-weak discrimination (`pKi >= 6.0` among assayed `Ki/Kd` records): pooled `ROC-AUC = 0.902`.
<!-- /BENCHMARKS_TABLE -->

## Reproducibility & Pipeline

To run the full pure `pKi` curation, 3-model ensemble training, 5-fold MAPIE conformal calibration, Y-randomization, TreeSHAP, and scaffold-split evaluation pipeline, followed by the automated test suite:

```bash
# 1. Run full curation, training, calibration, and evaluation pipeline
python -m src.run_pipeline

# 2. Run automated tests
pytest
```

## Repository Layout

```text
Adenosine_Receptor_Profiler-main/
├── app.py                  # FastAPI web server and REST API entrypoint
├── web/                    # HTML/CSS/JS frontend application
├── environment.yml         # Conda Python 3.12 environment specification (conda-forge)
├── requirements.txt        # Core runtime Python dependencies
├── pyproject.toml          # Package metadata, optional extras, ruff/mypy/pytest config
├── README.md               # Project documentation
├── LICENSE                 # MIT License
├── src/                    # Curation, featurization, training, evaluation, and inference
│   ├── presets.py          # Curated reference ligands and GPCRdb/PDB structure metadata
│   ├── analysis.py         # Nearest-neighbor lookup and local TreeSHAP helpers
│   └── models/             # Ensemble loaders, conformal scaling, ADMET, and SMARTS screens
├── data/
│   ├── raw/                # GPCRdb_*.xlsx and raw ChEMBL source files
│   └── processed/          # A1_pki.csv, A2A_pki.csv, A2B_pki.csv, A3_pki.csv, train_fps.pkl
├── models/                 # Trained XGBoost, LightGBM, Random Forest models and scaler
├── outputs/                # Evaluation JSONs, Y-randomization, SHAP, and diagnostics
└── tests/                  # Pytest unit and integration suite
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
