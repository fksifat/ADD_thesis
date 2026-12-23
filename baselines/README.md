# Historical separate-model benchmarks

The following sections describe the earlier separate-model comparison. Its checkpoints and scores are independent of the unified run.

The baseline pipeline fits a separate three-view molecular prediction model for every benchmark in `benchmarks.py`. It uses all available labeled molecular records for the final models. Each benchmark has its own labels, weights and target scaling. Files merged from the original benchmarks would duplicate observations and are excluded.

## Find a result

| File | Contents |
|---|---|
| [Data audit](outputs/data_audit.csv) | Raw rows, duplicate repair, eligible counts, geometry availability and scaffold diversity |
| [Label audit](outputs/label_audit.csv) | Missing values and label distributions by endpoint and partition |
| [Benchmark results](outputs/benchmark_results.csv) | Verified held-out results and final refit sizes |
| [Endpoint results](outputs/endpoint_results.csv) | Individual test metrics in the target's units |
| [ESOL experiments](outputs/esol_runs.csv) | Six model configurations and five training seeds |
| [Research report](latex/main.pdf) | Methods, measured results and limitations |
| [Original project audit](../reports/PROJECT_REVIEW.md) | Review of the older implementation at commit c476f08 |

Use **runs/suite/ESOL/full-42/full.pt** for inference on new molecules. Replace ESOL with another dataset name as needed. The full checkpoint has already seen the held-out rows. Use **evaluation.pt** from the same directory to reproduce a reported score. Never report a full checkpoint's performance on its own training rows as a test score.

## Setup

Use Python 3.12 and the original file paths in [the source manifest](outputs/source_manifest.csv). The source datasets, caches, model checkpoints and per-molecule exports are local and excluded from Git. The manifest records SHA-256 digests. Keep a copy of these exact inputs for reproduction. The baseline scripts use local inputs. A clean checkout alone cannot reproduce a run without them.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest -v
```

Run from the repository root. The notebooks can use a Jupyter kernel with pandas and IPython. They call the repository environment for model code. The command-line workflow needs no notebook server.

## Reproduce the earlier separate-model experiments

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python benchmarks.py --jobs 5
.venv/bin/python analyze_data.py
.venv/bin/python plot_labels.py
.venv/bin/python train_and_save_model.py
.venv/bin/python verify.py
.venv/bin/python train_and_save_model.py ESOL --seeds 42 101 202 303 404 --variants full sequence graph geometry uniform no_alignment --evaluation-only --output runs/ablation
.venv/bin/python esol_study.py
.venv/bin/python calibrate_esol.py
.venv/bin/python qm9_sensitivity.py
.venv/bin/python analyze_views.py
.venv/bin/python make_figures.py
.venv/bin/python publish_baselines.py
(cd baselines/latex && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex)
```

The training command defaults to **every benchmark**, without a sample cap. It also builds any missing feature cache. For an independent run use a fresh directory with `--output`. To run only one complete benchmark, pass its name, e.g. `ESOL`. Completed runs are reused only with matching configurations. Cache construction resumes by 256-row block. Interrupted training restarts the unfinished benchmark. If a source or featurizer changes, move its old cache and run directory aside first. Only load locally generated feature caches. Use separate output directories for concurrent jobs.

The held-out model uses validation to select the epoch. A separate model then starts from the same seed and trains on the union of training, validation and test rows for the selected epoch count. Both models have training histories with per-epoch coverage. Regression normalization uses the current training population only. `verify.py` checks split isolation, checkpoint metadata, prediction and embedding replay, original row identifiers, targets and every endpoint metric before publishing the results.

## Model bundle

The final publishing step packages the 16 full-data checkpoints, an inference script, model definitions and a digest manifest into [a local ZIP file](../runs/tribionode-full.zip). Unzip it and use the included INFERENCE.txt. The separate [calibration experiment](outputs/esol_calibration.json) retrains five ESOL models with 58 calibration and 55 epoch-selection records. Its constant interval radius only applies to that experiment. Do not attach those intervals to the full-data checkpoint.

## QM9 sensitivity analysis

The main QM9 checkpoint has poor accuracy on endpoint A. Its training distribution includes values above 600,000 and its test values are all below 12. The [follow-up experiment](outputs/qm9_sensitivity.json) fits A separately after transforming the target with log(1 + A). Both fits have negative held-out R² on A. Avoid using this endpoint for decisions. The sensitivity model is exploratory because the original test results motivated the change. It has a separate full refit in `runs/qm9_sensitivity/full.pt`. The prediction command reverses the transformation automatically.

## Predict

```bash
.venv/bin/python predict.py runs/suite/ESOL/full-42/full.pt CCO 'c1ccccc1'
```

The output retains input order. Invalid SMILES receive an explicit status and blank predictions. Binary outputs are sigmoid scores. Regression outputs use original target units. The readout combines a gated branch and a cross-view Transformer. Gate weights describe only the first branch.

## What changed

The CPU implementation uses all character trigrams, variable-size atom graphs, fragments separated by rotatable bonds, a 1,024-bit Morgan fingerprint, molecular descriptors and a learned 3D atom-to-centroid update. Geometry enters the output through distances recalculated after that update. This design uses a smaller representation than the previous dense pairwise architecture. There is no pretrained sequence model or BRICS claim. Embedding failure, disconnected molecules, single atoms and molecules above 150 atoms disable the spatial view alone. Sequence and graph features still cover the full molecule.

The input registry collapses a repeated block only when it verifies an embedded header and two exactly matching halves. It retains all other repeated measurements. Missing targets are masked separately. Every molecule must have at least one numeric target and a valid nonempty RDKit graph to train. For binary datasets, equally sized scaffolds are shuffled with a fixed seed because some files are ordered by class. The regression ordering preserves the original ESOL partition.

The ESOL study uses the same fixed scaffolds for five training initializations. Variation across seeds measures training variability only. Per-endpoint results should be used for QM8 and QM9 because the target scales differ. Duplicate source column names have pandas suffixes. The manuscript gives no deployment or calibrated safety guarantees.

[Historical material](../archive/legacy/README.md) retains prior drafts, diagrams, predictions and source snapshots. Those drafts contain unsupported values and are excluded from the active build.
