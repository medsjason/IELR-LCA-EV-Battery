# Software v2.0.0 — release manifest

The original v1.0.0 release and original dataset remain unchanged. The release package contains the exact Stage 3–6 computational artefacts and the author's local application verification and timing records.

## Release contents

The `revision_v2/` directory contains the fair model comparison, accounting models, external component benchmarks, fixed-retained-mass scenarios, frozen IELR and CP-IELR application, verification scripts and archived outputs. The original dataset is available separately at https://doi.org/10.5281/zenodo.24728291. The v1.0.0 software record is https://doi.org/10.5281/zenodo.24729241. Software license: MIT. No proprietary ecoinvent inventory records or private reviewer correspondence are included.

## Integrity

- Package: `IELR_v2.0.0.zip` (9,444,099 bytes; 91 files).
- Package SHA-256: `8d0937c0626015880185a416e22a0b0202388e0d6358638f9ca0ffc77eacc105`.
- `revision_v2/MANIFEST_SHA256.csv` SHA-256: `87ca3bca5efb918ca18fba1acbc879627bb70ae8ff41469488646f525e2dfbad`.
- Original dataset CSV SHA-256: `1f930269c94d6ff542d097053f9dbe9e1fab7af138a1fe7b62e1a775e31780c3`.
- Frozen application model SHA-256: `b0d29a9dbf8a9e83457ecb62d15f0f982c830f4c0c66c81a0eb3c00e805c91f1`.
- Frozen domain manifest SHA-256: `e4f775af52400163bfc382a1662744b9e22428fdb5625db3199e9e0a948f9927`.

## Verified numerical evidence

The packaged release was checked against the original dataset and archived predictions: 16 model configurations, 3,456 output-specific metric records, 88,128 application-output comparisons and 648 author-computer export values. All 180 author-computer timing samples were checked against their summary. Eleven Stage 5 output tables were reproduced using the included archived reference-table adapter. Stage 4 includes the 27 paired relative-change comparisons. These are checks of numerical reproducibility and local implementation, not independent full-module environmental validation or public deployment.

## Release gate

Before tagging v2.0.0, ensure either the complete `revision_v2/` directory or the intact `IELR_v2.0.0.zip` archive has been committed to this branch. The compressed archive is a supported distribution format; it contains the entire `revision_v2/` directory, including the file-level SHA-256 manifest. If using the ZIP distribution, download and extract it before following the enclosed reproducibility instructions. Verify the archive SHA-256 above before publishing. The archive is not published merely by committing this manifest. The version DOI will be assigned by Zenodo after publication of the complete release.
