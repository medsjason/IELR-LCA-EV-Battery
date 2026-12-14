# Revision numerical core (working branch)

The original v1.0.0 release and dataset remain unchanged. This branch contains a reconstruction of the physical-configuration-disjoint IELR and CP-IELR numerical core, not the exact original application artifact or the complete revision release.

Use the original dataset at https://doi.org/10.5281/zenodo.24728291. The script checks the original CSV SHA-256, reproduces the 796/204 partition, evaluates 13 inventory inputs and four derived interaction features, calculates closure diagnostics, and optionally compares CP-IELR browser CSV exports.

Install NumPy, pandas and scikit-learn in a Python environment. Run `python revision/reproduce_core.py PATH_TO_ORIGINAL_DATASET_ZIP --out core_results`. Optional `--export PATH_TO_BROWSER_CSV` can be supplied repeatedly.

The full release must additionally include the exact Stage 3 fair-comparison and accounting code, Stage 4 and 5 evidence scripts, and Stage 6 application, frozen model/domain manifests, verification and timing records. Reconstructed coefficients are not the original deployment bytes. Do not cite this working branch as a complete versioned release. No proprietary ecoinvent records are included.
