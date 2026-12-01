# IELR-LCA-EV-Battery

Research code for contributor-resolved environmental decision support for laser-welded electric vehicle battery modules. The five-model comparison comprises ordinary linear regression, interaction-enhanced linear regression (IELR), random forest, XGBoost and a multilayer perceptron. The 1,000-scenario reference dataset maps 13 inputs to 18 midpoint totals and 198 signed contributor outputs. The four IELR interactions represent material allocation and electricity pathway switching. This is numerical emulation of a fixed LCA mapping, not independent plant validation.

## Reproduce the experiment

1. Use Python 3.12 and create a virtual environment. Install the recorded dependencies: `python -m pip install -r requirements.txt`. The version pins are from the archived run; their availability and compatibility have not been reverified. The original PyTorch build was CPU-only.
2. Obtain the authorised full dataset separately and place it at `data/final_lca_ml_dataset.csv`. Verify SHA-256: `1f930269c94d6ff542d097053f9dbe9e1fab7af138a1fe7b62e1a775e31780c3`.
3. Run `python train_models.py`. This performs 41 fits across the five models, including random and group-aware evaluation. Outputs are written to `outputs/experiment/`. Training may be computationally intensive. Do not load untrusted model binaries.
4. Run `python generate_reports.py` for diagnostics and report data after training. The report script runs a local loopback API comparison. Do not deploy an environmental prediction service publicly without appropriate rights.
5. `verify_saved_results.py` in the data package independently checks archived numerical results without retraining. `verify_experiment.py` in this repository additionally needs generated model checkpoints and the original workbooks placed in `outputs/experiment/`; it is not a standalone clean-install smoke test.

## Licensing and data

MIT applies only to original software for which the authors hold redistribution rights. Third-party packages retain their own licences. No ecoinvent database, fitted weights, or environmental outputs are included in this software repository. Dataset access and licensing are described in the separate deposit. Neither MIT nor a data licence grants rights to proprietary background inventories. Confirm the copyright holder and contributor list before public release.

## Provenance

The implementation is taken from the archived 19 November 2026 experiment. Packaging-only changes rename the entry points, imports and relative paths; the model equations, split definitions and numerical algorithms are unchanged. This package is a repository preparation, not a new training run. DOI and article links should be added when available.
