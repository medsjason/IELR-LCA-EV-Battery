# IELR-LCA-EV-Battery

## Version 2.0.0 — revision software

The complete revision software and reproducibility materials are distributed in [IELR_v2.0.0 (22).zip](./IELR_v2.0.0%20%2822%29.zip). Download and extract the archive, then follow `revision_v2/README.md` and the stage-specific instructions. See [RELEASE_v2.0.0.md](./RELEASE_v2.0.0.md) for integrity checks and verification scope.

The archive contains the physical-configuration-disjoint model comparison, direct and empirical accounting, IELR and CP-IELR, external component benchmarks, fixed-retained-mass scenarios and the verified local application. The original 1,000-scenario dataset is unchanged. The root-level scripts and original manifest below document the earlier v1.0.0 implementation; use the extracted v2 archive to reproduce the revised manuscript. The new version-specific Zenodo DOI is assigned after the GitHub release is published.

## Overview

This repository provides the Python implementation of an interaction-enhanced linear regression (IELR) framework for contributor-resolved environmental decision support in laser-welded electric vehicle battery modules.

The framework integrates life cycle assessment (LCA) with machine learning to predict environmental impacts and their associated contributor-level burdens across alternative manufacturing scenarios.

## Research Dataset

Dataset record: [10.5281/zenodo.24728291](https://doi.org/10.5281/zenodo.24728291).

The reference dataset comprises 1,000 manufacturing scenarios with:

- 13 input variables;
- 18 ReCiPe 2016 midpoint environmental indicators;
- 198 contributor-resolved environmental outputs;
- 216 environmental response variables in total.

The IELR framework incorporates four interaction terms representing material allocation and electricity supply pathways.

## Machine Learning Models

Five regression models are implemented and evaluated:

- Linear Regression (LR)
- Random Forest (RF)
- Extreme Gradient Boosting (XGBoost)
- Multilayer Perceptron (MLP)
- Interaction-Enhanced Linear Regression (IELR)

## Model Evaluation

The evaluation framework includes:

- 80:20 training–testing partition;
- 70:30 training–testing sensitivity analysis;
- Five-fold cross-validation;
- Group-disjoint holdout validation;
- Five-fold group-aware cross-validation;
- Output-specific and aggregate performance evaluation.

The framework evaluates numerical agreement with the reference LCA model rather than independent industrial environmental measurements.

## Installation

Python 3.12 is recommended.

Create a virtual environment and install the required dependencies:

```bash
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Dataset Preparation

Place the reference dataset in the following directory:

```text
data/final_lca_ml_dataset.csv
```

The SHA-256 checksum of the reference dataset is:

```text
1f930269c94d6ff542d097053f9dbe9e1fab7af138a1fe7b62e1a775e31780c3
```

## Model Training and Evaluation

Execute the training pipeline:

```bash
python train_models.py
```

Generate the evaluation reports and diagnostic results:

```bash
python generate_reports.py
```

Training and evaluation outputs are stored in:

```text
outputs/experiment/
```

The repository also includes model inference utilities and experiment verification scripts. Full experiment verification requires the corresponding model checkpoints and reference workbooks.

## Reproducibility

The implementation includes model configurations, interaction-term construction, training procedures, validation protocols, performance metrics and reproducibility checks supporting the reported research findings.

## Licence

The original software implementation is distributed under the MIT License. See the LICENSE file for details.

The reference research dataset is separate from this software repository; consult the linked data record for access and licensing information. Proprietary ecoinvent background inventories are not included in this repository.

## Citation

Please refer to the CITATION.cff file for citation information when using this software in academic research.

Archived software release v1.0.0: [10.5281/zenodo.24729241](https://doi.org/10.5281/zenodo.24729241).

## Affiliation

Pentecost University, Ghana.

## Keywords

Life cycle assessment · Machine learning · Interaction-enhanced linear regression · Electric vehicle batteries · Laser welding · Surrogate modelling · Sustainable manufacturing · Environmental decision support
