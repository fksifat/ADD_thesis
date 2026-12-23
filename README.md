# TriBioNode unified model

One network learns classification and regression together from the two combined CSVs. It accepts a SMILES string and predicts 47 binary targets, 38 continuous targets and one three-class category. The 86 targets share a sequence encoder, graph encoder, spatial encoder, fusion layers and residual predictor.

**[Full technical report (PDF)](reports/TriBioNode_Unified_Report.pdf)** · [Editable Word report](reports/TriBioNode_Unified_Report.docx) · [Training notebook](03_Unified_TriBioNode.ipynb) · [Implementation guide](unified/README.md) · [Run summary](outputs/unified/README.md)

## Current results

All scores describe the validation-selected epoch 3 snapshot on 53,819 held-out rows. The final pass resumed the same model on all 538,193 eligible rows. The exported model requires a new dataset for independent evaluation.

| Held-out measure | Result | Scope |
|---|---:|---|
| Mean ROC-AUC | 0.6807 | 47 equally weighted binary targets |
| Mean average precision | 0.5912 | Same 47 targets |
| HIV category accuracy | 95.68% | 4,118 rows |
| HIV balanced accuracy | 34.65% | Mean recall over CI, CM and CA |
| ESOL RMSE | 0.9105 | 33 measured logS values |
| FreeSolv experimental RMSE | 2.1307 | 11 SAMPL_expt values |

Accuracy alone hides poor recognition of rare HIV categories. The split keeps molecular frameworks together across all tasks, so the fraction held out varies by source. Use individual endpoints when comparing regression errors.

| Evidence | Contents |
|---|---|
| [Benchmark results](outputs/benchmark_results.csv) | 16 sources with counts, mean scores by task type and view weights |
| [Endpoint results](outputs/endpoint_results.csv) | All 86 target names, label counts, test metrics and duplicate target aliases |
| [Source coverage](outputs/data_audit.csv) and [partition totals](outputs/partition_audit.csv) | Source membership can overlap. Partition totals count each SMILES once |
| [Label audit](outputs/label_audit.csv) | Available and missing labels within each source and partition |
| [HIV confusion matrix](outputs/hiv_confusion.csv) and [ESOL predictions](outputs/esol_predictions.csv) | Errors behind the summary scores |
| [Loss history](outputs/unified/history.csv) and [verification](outputs/unified/verification.json) | Epoch selection, coverage and prediction replay |
| [Input manifest](outputs/source_manifest.csv) and [model manifest](outputs/model_manifest.csv) | File paths and SHA-256 checksums for the two inputs and two stages of one run |

Blank metrics are inapplicable or undefined. Source-level ROC-AUC, average precision and R² average valid targets equally within each task type. Source-level RMSE and MAE appear only when a source has one regression target. FreeSolv, QM8 and QM9 have separate errors in the endpoint table.

## Setup and inference

Run from the repository root with Python 3.12. The datasets, feature caches and model binaries are local assets excluded from Git.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unified.predict CCO 'c1ccccc1' --output predictions.csv
```

Prediction works offline with [the final checkpoint](runs/unified/TriBioNode_unified.pt). The [portable bundle](runs/unified/TriBioNode_unified.zip) includes the model, prediction code and result tables. Use `--draws 30` for uncalibrated dropout spread.

## Reproduction

To train, provide `dataset/classification_combined.csv` and `dataset/regression_combined.csv` with the hashes in the input manifest. Run `.venv/bin/python -m unified.run`. The first preparation downloads the pinned ChemBERTa assets. The workflow reuses completed checkpoints and cached features. A fresh experiment needs a clean run directory in a separate copy.

To check an existing run and rebuild its tables, figures, bundle and documentation, use the following commands. The document build requires python-docx plus latexmk, pdfLaTeX and TeX Gyre Termes.

```bash
.venv/bin/python -m unified.verify
.venv/bin/python -m unified.export
.venv/bin/python -m pip install -r requirements-report.txt
.venv/bin/python publish.py
.venv/bin/python reports/check.py
```

The report builder writes the Word and PDF files in `reports/` and the [LaTeX source](latex/main.tex) with its table files. The final check uses Poppler’s pdftotext to compare both reports against the CSV tables. Review the interpretation after a new experiment, particularly the discussion of class balance, assay rankings and small test sets.

## Historical experiments

The [earlier separate-model study](baselines/README.md), its notebooks 01 and 02, and its tables remain available under their original experimental design. Its scripts write into `baselines/`. Its ablation and uncertainty experiments used different weights and splits. The [original project review](reports/PROJECT_REVIEW.md) describes a still earlier version preserved in [the archive](archive/legacy/README.md).
