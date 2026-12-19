# PACT-GBM

**Privileged Alignment via Constrained Transport (PACT-GBM)** is a multimodal learning framework for preoperative, MRI-only classification of adult diffuse glioma (**IDH-wildtype glioblastoma** vs. **IDH-mutant astrocytoma and oligodendroglioma**). During training, PACT leverages patient-matched tumor transcriptomes (RNA-seq) as privileged supervision while retaining unmatched MRI scans; at inference, the classifier operates **exclusively on structural MRI**.

---

## Overview

Preoperative multiparametric MRI (`T1`, `T1ce`, `T2`, `FLAIR`) is routinely acquired prior to neurosurgery, whereas transcriptomic profiling requires invasive tissue sampling. In partially paired cohorts, restricting model development to complete image–RNA pairs can severely distort diagnostic prevalence when missingness depends on tumor subtype.

**PACT-GBM** keeps the full imaging cohort intact and transfers molecular supervision without test-time genomic inputs through four components:

1. **Within-Class Pathway Residualization** — Standardized MSigDB Hallmark pathway scores (50 gene sets) are centered by their training-partition class means so auxiliary supervision captures patient-specific biological variation within each diagnosis rather than repeating class labels.
2. **Cross-Fitted Out-of-Fold Reliability** — Inner 3-fold ridge cross-fitting estimates out-of-fold predictability ($R^2_{\text{OOF}}$) for every pathway from MRI descriptors, automatically clipping unpredictive pathways to zero weight ($u_m = [R^2_{\text{OOF}, m}]_+$).
3. **Partial Optimal Transport ($\eta = 0.75$)** — Reliability-weighted molecular distances define a constrained partial transport plan that aligns informative biological profiles while allowing 25% of total mass to remain unmatched, avoiding forced pairings on noisy or outlier cases.
4. **Strictly MRI-Only Inference** — Deployed models take only standardized MRI descriptors as input; no RNA measurements, donor banks, or patient identifiers are accessed at test time.

---

## Data Sources & Privacy

This repository distributes **code, configuration, and synthetic tests only**. Raw datasets, cached patient features, fitted checkpoints, and patient-level predictions are excluded by design and must remain on local storage. No automatic dataset or pretrained-weight downloads are triggered during training or testing.

Experiments are designed around two public de-identified glioma cohorts:

- **Development Cohort (Partially Paired MRI + RNA):**
  - Preoperative structural MRI from the **BraTS–TCGA** collections (`TCGA-GBM` and `TCGA-LGG`).
  - Primary-tumor transcriptomes (`HiSeqV2`) from **UCSC Xena** (`TCGA.GBMLGG`) mapped to the 50 **MSigDB Hallmark** gene sets (`h.all.v2026.2.Hs.symbols.gmt`).
  - Integrated **WHO 2021** diffuse glioma diagnostic labels curated per canonical participant identifier (all aliases of a participant are strictly assigned to the same cross-validation partition).
- **External Cohort (Independent MRI-Only Evaluation):**
  - Preoperative structural MRI from the **UCSF Preoperative Diffuse Glioma MRI (UCSF-PDGM, v5)** collection.

---

## Installation

Requires **Python $\ge$ 3.10** on Linux with a local PyTorch/torchvision environment and a verified local `ResNet-18` (`IMAGENET1K_V1`) checkpoint for slice feature extraction.

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
```

Run an in-memory synthetic verification check (writes no research outputs and requires no patient data):

```bash
.venv/bin/python run.py smoke
```

---

## Reproducing Experiments

### 1. Local Data Audit, Preprocessing & Feature Caching

Place verified raw archives under `datasets/` according to [configs/data.yaml](configs/data.yaml) and [configs/default.yaml](configs/default.yaml), then run:

```bash
.venv/bin/python run.py doctor
.venv/bin/python run.py audit --all
.venv/bin/python run.py prepare
.venv/bin/python run.py split
.venv/bin/python run.py cache
.venv/bin/python run.py cache-spatial
```

Every preprocessing transform, feature standardizer, class mean, reliability weight, and RNA reference bank is fitted strictly inside the training partition of each split after excluding all aliases of held-out patients.

### 2. Internal Evaluation & Ablation Suite

Run the primary 5-fold $\times$ 5-seed (`17, 31, 47, 61, 89`) protocol (200 L-BFGS-B iterations for kernel estimators; 200 epochs for neural multimodal baselines):

```bash
# Dry-run protocol verification
.venv/bin/python run.py evaluate-all --dry-run

# Full internal benchmark, ablations, pairing-fraction sensitivity, and pathway analysis
.venv/bin/python run.py evaluate-all
```

Additional targeted commands:

```bash
# Core PACT vs. matched MRI-only control
.venv/bin/python run.py pact

# Core PACT + component ablations and permutation controls
.venv/bin/python run.py pact --ablation

# Shared-expert routing comparators (Adapted MM-MoE / PACT-Route)
.venv/bin/python run.py routing

# Feature attribution / prediction diagnostics on a completed run
.venv/bin/python run.py explain
```

Completed internal outputs (tables `T01`–`T08`, supplementary tables, and figures) are written locally under `results/pact/<protocol_hash>/publication/`. Re-running an interrupted command verifies cryptographic fold digests and resumes from completed folds.

### 3. External MRI-Only Evaluation (UCSF-PDGM)

Optional helper scripts in [external_data/](external_data/) support checksum-verified UCSF-PDGM preparation and locked MRI-only evaluation without target-domain refitting:

```bash
# Inspect public UCSF-PDGM index without downloading patient scans
.venv/bin/python external_data/download.py --dry-run

# Audit local UCSF-PDGM v5 metadata and run locked external inference
.venv/bin/python run.py external-audit
.venv/bin/python run.py external-evaluate

# Unified two-branch 3D volumetric & cross-site evaluation protocol
.venv/bin/python external_data/unified.py --dry-run
```

---

## Standalone Python API

`PACTClassifier` can also be applied directly to pre-extracted tabular or imaging feature matrices `(X, y)` with optional aligned privileged features `Z` (using `NaN` for samples missing the privileged modality):

```python
from pact_transfer import PACTClassifier

model = PACTClassifier(random_state=17, transport_mass=0.75)
model.fit(X_train, y_train, privileged=Z_train)

# Strictly primary-modality inference (Z is never passed at test time)
prob_gbm = model.predict_proba(X_test)[:, 1]
print("Transfer active:", model.transfer_active_)
```

> **Requirements:** Rows of `X_train` and `Z_train` must correspond to distinct canonical individuals with binary labels `{0, 1}` and at least 6 observed pairs per class when privileged transfer is enabled. Perform patient-level splitting prior to any feature transformation.

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| [run.py](run.py) | Unified CLI entry point for preparation, training, evaluation, and smoke checks |
| [configs/](configs/) | YAML configurations (`pact.yaml`, `default.yaml`, `internal_spatial.yaml`, `smoke.yaml`) |
| [src/pact_transfer/model.py](src/pact_transfer/model.py) | `PACTClassifier` scikit-learn–compatible API, pair subsampling, and MRI-only export |
| [src/pact_transfer/targets.py](src/pact_transfer/targets.py) | Within-class pathway residualization, 3-fold cross-fitted reliability, and Partial OT targets |
| [src/pact_transfer/kernel.py](src/pact_transfer/kernel.py) | Out-of-fold pilot weighting, RKHS RBF logistic classifier, and transported pairwise ranking |
| [src/pact_transfer/baselines.py](src/pact_transfer/baselines.py) | Unimodal classical baselines and neural multimodal comparators (EF, LF, MM-MoE, KD, MKD) |
| [src/pact_transfer/journal.py](src/pact_transfer/journal.py) | Manuscript and supplementary table generation (`T01`–`T08`, `S_*`) |
| [src/pact_gbm/](src/pact_gbm/) | Core NIfTI/RNA preprocessing, archive safety, patient-disjoint splitting, OT solver, and metrics |
| [external_data/](external_data/) | UCSF-PDGM verification, 3D volumetric contrast descriptors, and cross-site evaluation scripts |
| [tests/](tests/) | Synthetic unit tests for patient-split isolation, zero-RNA inference, OT constraints, and reproducibility |

---

## Testing & Linting

All unit tests run offline using synthetic fixtures without accessing patient data:

```bash
.venv/bin/ruff check .
PACT_FULL_SMOKE=1 .venv/bin/python -m pytest -q
```

---

## Disclaimer

This software is provided strictly for academic research on multimodal machine learning and radiogenomics. It has **not** been clinically validated and must not be used for medical diagnosis or patient management.
