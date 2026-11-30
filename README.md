# Physically Aware Radiomics Without Intensity Interpolation

This repository contains the downstream reproducibility package for **"Physically Aware Radiomics Without Intensity Interpolation: Disentangling Voxel Geometry and Signal Modification in CT and MRI"** (Paper 1), extended with the extracted radiomic feature tables used in the CHARMER study.

The original Paper 1 scripts, datasets, and reference outputs are retained without modification. The CHARMER extension provides additional feature datasets and methodological documentation to support the evaluation of complementary radiomic harmonization strategies.

## Scope

This repository supports downstream reproducibility from derived radiomic feature tables. It does **not** contain raw CT/MRI images, segmentation masks, or the modified PyRadiomics implementation.

The modified PyRadiomics implementation, including voxel-spacing-aware feature extraction and voxel-volume normalization, belongs to the companion technical study (Paper 2).

The original reproducibility snapshot associated with Paper 1 is frozen as Git tag `v1.0.0-paper1`.

The original Paper 1 data and reference outputs correspond exclusively to Axis A:

- `A = NR, RS, VS, FK`
- `B = OFF`
- `N = OFF`
- `C = OFF`
- No ComBat harmonization.
- No voxel-volume normalization.
- No additional intensity normalization.

The original general-purpose analysis scripts also support the additional CHARMER factors. This extension adds the required extracted feature CSV tables and documentation without modifying or duplicating the original scientific scripts.

No CHARMER predictions, feature rankings, selected feature lists, model checkpoints, or intermediate experimental outputs are bundled.

## CHARMER: Methodological Framework

CHARMER extends the geometry-focused methodology introduced in Paper 1 by integrating complementary harmonization strategies at the image and feature levels.

The framework distinguishes four methodological components:

| Component | Operation | Processing level |
|---|---|---|
| A | Voxel geometry handling (NR, RS, VS, FK) | Image geometry and feature extraction |
| B | Voxel-volume normalization (VVN) | Image intensity representation |
| N | Intensity normalization | Image preprocessing |
| C | ComBat harmonization | Extracted radiomic features |

### Geometry Handling (A)

Four alternative geometry strategies are considered:

- **NR (No Resampling):** conventional feature extraction on the original voxel grid without spatial interpolation.
- **RS (Resampling):** conventional spatial resampling to a predefined isotropic voxel spacing.
- **VS (Voxel-Spacing-Aware):** physically aware feature extraction using the original voxel spacing without intensity interpolation.
- **FK (Fake Isotropic):** synthetic isotropic voxel spacing assigned without spatial interpolation or modification of the voxel array.

### Voxel-Volume Normalization (B)

Voxel-volume normalization (VVN) is implemented through the custom `densityNormalization` functionality in the modified PyRadiomics backend.

The term `DENSITY` is retained in filenames and analysis scripts for compatibility with the original implementation.

VVN and conventional intensity normalization represent distinct methodological operations.

### Intensity Normalization (N)

Intensity normalization modifies the image intensity representation before radiomic feature extraction.

Its application is modality-dependent and follows the experimental configurations described in the CHARMER manuscript.

For CT, the distributed feature tables include original HU-based representations, VVN representations, and representations combining intensity normalization with VVN.

### Feature-Level Harmonization (C)

ComBat is applied subsequently to extracted radiomic feature tables.

Unlike image-level preprocessing, ComBat operates directly on the feature space and does not modify the original images.

ComBat-enabled configurations are generated during downstream analysis rather than distributed as separate pre-harmonized feature tables.

### Methodological Workflow

The conceptual organization of the CHARMER framework is:

```text
Input image and segmentation mask
              |
              v
Optional intensity normalization (N)
              |
              v
Geometry handling (A: NR / RS / VS / FK)
              |
              v
Optional voxel-volume normalization (B)
              |
              v
Radiomic feature extraction
              |
              v
Extracted feature CSV
              |
              v
Optional ComBat harmonization (C)
              |
              v
Feature selection
              |
              v
Predictive modeling and evaluation
```

The image-level operations are already represented in the distributed feature tables. Therefore, the downstream workflow does not require the modified PyRadiomics implementation.

The diagram describes the conceptual methodological hierarchy rather than the complete internal execution sequence of the feature extraction backend.

## CHARMER: Experimental Design

The distributed CSV tables represent the following modality-specific combinations:

| Modality | Geometry strategies | Intensity representations | ComBat | Final configurations |
|---|---|---|---|---:|
| CT | NR, RS, VS, FK | Original HU, VVN, normalized intensity + VVN | OFF / ON | 24 |
| MRI | NR, RS, VS, FK | Baseline, VVN | OFF / ON | 16 |

The CT experimental design comprises:

```text
4 geometry strategies
x 3 intensity representations
x 2 ComBat configurations
= 24 experimental configurations
```

The MRI experimental design comprises:

```text
4 geometry strategies
x 2 intensity representations
x 2 ComBat configurations
= 16 experimental configurations
```

Each image-level extraction configuration is provided for both the internal and external cohorts.

Because ComBat is performed during downstream analysis, separate CSV files are not required for ComBat-enabled configurations.

The CHARMER extension therefore distributes 40 additional feature tables:

| Modality | Internal CSVs | External CSVs | Total CSVs |
|---|---:|---:|---:|
| CT | 12 | 12 | 24 |
| MRI | 8 | 8 | 16 |
| **Total** | **20** | **20** | **40** |

## CHARMER: Feature Datasets

The additional feature datasets are located in:

```text
data/charmer/
├── CT/
│   ├── internal/
│   │   └── merged_homogeneous/
│   └── external/
│       └── merged_homogeneous/
└── MRI/
    ├── internal/
    │   └── merged_homogeneous/
    └── external/
        └── merged_homogeneous/
```

The distributed tables contain 196 radiomic feature columns, together with the corresponding outcome labels, split definitions where applicable, and available batch/covariate metadata.

The original Paper 1 feature inputs remain unchanged under:

```text
data/derived_features/
```

The separate CHARMER directory provides the additional feature configurations and metadata required by the existing full-factor analysis pipeline while preserving the original Paper 1 datasets.

### Filename Conventions

The original experimental filenames are retained to maintain compatibility with the existing analysis scripts.

The following terminology is used:

| Filename terminology | Methodological interpretation |
|---|---|
| `NR` or `no_resample` | No resampling |
| `RS` or `resample` | Conventional resampling |
| `VS` | Voxel-spacing-aware extraction |
| `FK` or `fake` | Fake isotropic geometry |
| `density` | Voxel-volume normalization (VVN) |
| `density_norm` | Combined VVN and intensity normalization |

The existing modeling pipeline discovers the geometry and intensity configurations from the distributed CSV filenames.

The `--include_combat_arms` option enables the additional ComBat configurations, producing 24 CT or 16 MRI final experimental configurations.

## Cohorts

### Internal Predictive Cohorts

- CT: 673 patients total; 538 training and 135 held-out test patients.
- MRI: 208 patients total; 163 training and 45 held-out test patients.

### External Validation Cohorts

- CT: 46 patients.
- MRI: 63 patients.

The original Paper 1 CSVs retain their privacy-reduced schema.

CHARMER inputs additionally retain batch metadata and the relevant internal CT ComBat covariates.

Private external clinical covariates, image/mask paths, dates, and redundant identifiers are excluded.

Both sets use pseudonymized `patient_id` values.

## Repository Structure

```text
data/derived_features/        Original Paper 1 feature inputs, unchanged.
data/charmer/                 Additional CHARMER feature datasets.
scripts/statistics/           ICC, SRAD, Friedman/Wilcoxon, biological discrimination scripts.
scripts/feature_selection/    Auxiliary recurrence/stability feature-selection script.
scripts/modeling/             Internal LR/XGB/MLP modeling pipeline and example commands.
scripts/validation/           External frozen validation and bootstrap AUC CI scripts.
scripts/figures/              Modeling figure helper.
configs/                      Axis A release-local path map.
results/reference_outputs/    Original Paper 1 machine-readable reference outputs.
docs/                         Audit report, analysis map, data dictionary and reproducibility notes.
```

The original analysis scripts are reused without modification for the CHARMER extension.

## Installation

Create and activate a Python virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`torch`, `xgboost`, and `lightgbm` are required for full model regeneration.

The original Paper 1 reference-output checks do not retrain models.

For CHARMER analyses involving ComBat, install the additional dependencies required by the existing ComBat import path:

```bash
pip install 'neuroCombat>=0.2.12,<1' 'nibabel>=3,<6'
```

The modified PyRadiomics implementation is not required for downstream analyses using the distributed feature tables.

## CHARMER: End-to-End Downstream Example

The original modeling pipeline supports the additional CHARMER experimental configurations without requiring changes to the scientific scripts.

The following examples illustrate the downstream workflow from extracted feature tables to predictive modeling and held-out internal test evaluation.

### CT: Full Experimental Design

Run the following command from the repository root:

```bash
python scripts/modeling/modeling.py \
  --ready_dir data/charmer/CT/internal \
  --outdir results/reproduced/charmer \
  --analysis_label CT_per_arm_ensemble_full_arms \
  --modality CT \
  --include_combat_arms \
  --batch_mode from_column \
  --drop_shape \
  --feature_mode PER_ARM_ENSEMBLE \
  --per_arm_top_k 30 \
  --ensemble_min_votes 4 \
  --inner_cv_splits 5 \
  --seed 1337
```

This command:

1. Loads the distributed CT feature tables.
2. Identifies the geometry and intensity configurations.
3. Retains the embedded training/test split.
4. Enables ComBat OFF and ON configurations.
5. Performs feature selection using training data.
6. Fits ComBat using training data and within inner cross-validation.
7. Performs model tuning and training.
8. Evaluates the held-out internal test cohort.

The example includes logistic regression (LR) and XGBoost (XGB).

Feature selection is computed once before inner hyperparameter cross-validation.

The generated outputs, including `results_models.csv`, are written under:

```text
results/reproduced/charmer/CT_per_arm_ensemble_full_arms/
```

### MRI: Full Experimental Design

The corresponding MRI example is:

```bash
python scripts/modeling/modeling.py \
  --ready_dir data/charmer/MRI/internal \
  --outdir results/reproduced/charmer \
  --analysis_label MRI_per_arm_ensemble_full_arms \
  --modality MRI \
  --target_col pCR \
  --include_combat_arms \
  --batch_mode from_column \
  --drop_shape \
  --feature_mode PER_ARM_ENSEMBLE \
  --per_arm_top_k 30 \
  --ensemble_min_votes 4 \
  --inner_cv_splits 5 \
  --seed 1337
```

The generated outputs are written under:

```text
results/reproduced/charmer/MRI_per_arm_ensemble_full_arms/
```

### Additional Modeling Options

The original modeling script provides additional options for controlling the downstream analysis:

| Option | Description |
|---|---|
| `--include_combat_arms` | Includes ComBat-enabled configurations |
| `--batch_mode from_column` | Uses the available batch information |
| `--drop_shape` | Excludes shape features from predictive modeling |
| `--feature_mode PER_ARM_ENSEMBLE` | Uses per-arm ensemble feature selection |
| `--per_arm_top_k 30` | Sets the maximum number of selected features per arm |
| `--ensemble_min_votes 4` | Sets the minimum ensemble feature-selection votes |
| `--inner_cv_splits 5` | Sets the number of inner cross-validation folds |
| `--include_mlp` | Includes multilayer perceptron modeling |
| `--seed 1337` | Sets the random seed |

To evaluate configurations without ComBat, omit `--include_combat_arms`.

Do not use `--axisA_only` when evaluating the full CHARMER experimental design.

Other feature-selection modes remain available through the original script options.

For the complete list of supported arguments:

```bash
python scripts/modeling/modeling.py --help
```

### Reproducibility Scope

The commands above follow the existing modeling pipeline and illustrate the downstream CHARMER workflow. Full model retraining was not performed during preparation of this repository extension.

The examples evaluate the internal held-out cohorts.

Complete regeneration of the external CHARMER evaluation additionally requires the compatible external evaluation workflow, trained model objects, and private external ComBat covariates.

These additional resources are not included in this repository.

## Paper 1: Reproducibility Quick Check

From the repository root:

```bash
python scripts/validation/reproducibility_check.py
```

This validates cohort sizes, feature counts, per-arm predictive signature sizes, recurrence counts, bootstrap AUC tables, and paired delta-AUC counts against the packaged authoritative Paper 1 reference outputs.

This quick check refers to the original Paper 1 reproducibility package and does not validate the complete CHARMER experimental design.

## Paper 1: Example Commands

### Pairwise ICC for Axis A

```bash
python scripts/statistics/icc_pairwise_axisA.py \
  --root_dir data/derived_features/CT/internal \
  --modality CT \
  --B no_density \
  --C OFF \
  --out_dir results/reproduced/statistics/CT_pairwise_icc
```

### Auxiliary Relaxed Recurrence

```bash
python scripts/feature_selection/ensemble.py \
  --data_dir data/derived_features/CT/internal \
  --out_dir results/reproduced/feature_selection/CT_relaxed \
  --axisA_only \
  --min_votes 4 \
  --stable_frac 0.4 \
  --random_state 42
```

### Internal Common-Neutral Modeling with MLP

```bash
python scripts/modeling/modeling.py \
  --ready_dir data/derived_features/CT/internal \
  --outdir results/reproduced/modeling \
  --analysis_label CT_axisA_common_neutral_mlp \
  --axisA_only \
  --modality CT \
  --feature_mode COMMON_NEUTRAL \
  --drop_shape \
  --include_mlp \
  --seed 1337
```

Model binaries are not included in this release.

Therefore, external validation cannot be regenerated from trained model objects using this repository alone.

The final patient-level external predictions and machine-readable summary outputs used in Paper 1 are provided under:

```text
results/reference_outputs/external_validation/
```

### Bootstrap Confidence Intervals

Bootstrap confidence intervals can be calculated from the packaged Paper 1 prediction outputs:

```bash
python scripts/validation/bootstrap_auc_ci.py
```

## Paper 1: Expected Key Outputs

The original Paper 1 reference outputs remain unchanged.

- Common-neutral internal and external AUC CIs: `results/reference_outputs/bootstrap/axisA_auc_bootstrap_ci.csv`
- Paired delta-AUC results: `results/reference_outputs/bootstrap/axisA_auc_paired_differences.csv`
- Final model summaries: `results/reference_outputs/modeling/*/results_models.csv`
- External validation summaries: `results/reference_outputs/external_validation/*/external_validation_summary_all.csv`
- Final selected feature lists: `results/reference_outputs/modeling/*/selected_features/`
- Auxiliary recurrence summaries: `results/reference_outputs/feature_selection/*/master_arm_summary.csv`

No additional CHARMER reference outputs or intermediate experimental results are distributed.

## Random Seeds

- Internal modeling and bootstrap: `1337` where applicable.
- Auxiliary cross-fold recurrence analysis: `42`.

## Data Availability and Privacy

This repository distributes derived radiomic feature tables and the original Paper 1 reference outputs.

The CHARMER extension includes additional derived feature tables from the internal and external cohorts, together with the available metadata required by the existing downstream analysis scripts.

Patient identifiers are pseudonymized.

Private external clinical covariates, direct image/mask paths, dates, and redundant identifiers are excluded.

Sharing of the derived feature tables from the external cohorts was confirmed by the researcher under the applicable hospital ethics approvals.

The repository does not distribute:

- Raw medical images.
- Segmentation masks.
- Direct patient identifiers.
- Private external clinical covariates.
- Modified PyRadiomics source code.
- Image-level extraction configuration files.
- Trained model binaries.
- CHARMER intermediate experimental outputs.

The modified PyRadiomics implementation and image-level extraction methodology belong to the companion technical study (Paper 2).

## Citation

If you use the software, derived feature tables, or reference outputs distributed in this repository, please cite the corresponding study and archived software release.

- **Paper 1:** citation to be added upon publication.
- **CHARMER:** citation to be added upon publication.
- **Software release DOI:** to be added after archival.

### Versioned Reproducibility Snapshots

| Git tag | Description |
|---|---|
| `v1.0.0-paper1` | Original Paper 1 reproducibility package |
| `v1.0.1-paper1` | Revised Paper 1 reproducibility package |
| `v2.0.0-charmer` | Extended reproducibility package including CHARMER feature datasets and downstream analysis documentation |

The original Paper 1 reproducibility snapshots remain preserved.

The CHARMER extension builds upon the original scientific scripts and provides the additional feature datasets required to investigate the expanded radiomic harmonization framework.

The modified PyRadiomics implementation, including voxel-spacing-aware feature extraction and voxel-volume normalization, is not distributed in this repository and belongs to the companion technical study (Paper 2).