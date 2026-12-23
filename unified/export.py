"""Export an offline inference bundle and a compact, evidence-backed training report."""

import hashlib
import json
from zipfile import ZipFile, ZIP_DEFLATED
from pathlib import Path
import pandas as pd
from .data import ROOT, BASE
from .tables import publish_tables
from .figures import plot

OUT = BASE / "outputs" / "unified"


def main():
    summary = json.loads((OUT / "summary.json").read_text())
    schema = summary["schema"]
    verified = json.loads((OUT / "verification.json").read_text())
    model = ROOT / "TriBioNode_unified.pt"
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    if (
        digest != verified["sha256"]
        or verified["training_rows"] != summary["final_training_rows"]
    ):
        raise RuntimeError("Verify this checkpoint first")
    tables = publish_tables(summary, verified)
    plot(tables)
    tasks = pd.read_csv(OUT / "metrics.csv").set_index("target")
    history = pd.read_csv(OUT / "history.csv")
    assert len(tasks) == len(schema["binary"]) + len(schema["regression"]) + 1
    gates = summary["mean_gate"]
    rows = summary["partitions"]
    report = f"""# TriBioNode unified training results

One network processes all tasks using a shared set of encoders and one residual output layer. The frozen ChemBERTa encoder is stored inside the checkpoint. The projection, graph and spatial encoders, fusion layers, gate and predictor have {summary["trainable_parameters"]:,} trainable parameters.

| Input coverage | Records |
|---|---:|
| Classification after repeated block removal | {schema["classification_source"]["rows"]:,} |
| Regression after repeated block removal | {schema["regression_source"]["rows"]:,} |
| Exact SMILES found in both files | {schema["overlap"]:,} |
| Combined SMILES | {schema["rows"]:,} |
| Invalid molecular graphs | {rows.get("invalid", 0):,} |
| **Final training records** | **{summary["final_training_rows"]:,}** |
| Observed target values in the final pass | {summary["observed_labels"]:,} |

## Held-out evaluation

The model used {rows["train"]:,} training, {rows["validation"]:,} validation and {rows["test"]:,} test rows. The training procedure selected epoch {summary["selected_epoch"]} by validation loss. All {verified["checked_test_rows"]:,} test rows were replayed with zero overlap between partition scaffold keys. The table reports the saved state before continuing optimization on all eligible rows.

| Target | Test labels | Measure | Score |
|---|---:|---|---:|
"""
    for name in [
        "BBBP_p_np",
        "BACE_Class",
        "HIV_active",
        "hERG_central",
        "HIV_activity_category",
        "ESOL_measured_logS",
        "SAMPL_expt",
        "Lipo_exp",
        "QM9_A",
    ]:
        row = tasks.loc[name]
        field, title = {
            "binary": ("roc_auc", "ROC-AUC"),
            "multiclass": ("accuracy", "Accuracy"),
            "regression": ("rmse", "RMSE"),
        }[row.kind]
        report += f"| {name} | {int(row.test):,} | {title} | {row[field]:.4f} |\n"
    report += f"""
Mean binary ROC-AUC across the {summary["scored_binary"]} scorable binary targets was {summary["mean_binary_auc"]:.4f}. [Per-target scores](metrics.csv) include all modeled endpoints. Undefined metrics are blank. RMSE is in each target's original units. A negative R² indicates worse squared error than a constant test-mean reference. No averaging across incompatible regression units is used.

The mean view weights on held-out rows were {gates[0]:.1%} sequence, {gates[1]:.1%} graph and {gates[2]:.1%} geometry. These weights follow cross-attention, so they do not measure isolated causal contributions. Geometry status is recorded per molecule. MMFF94 calculations that reached the iteration limit still supplied approximate coordinates.

## Training history

| Phase | Epoch | Rows | Training loss | Validation loss |
|---|---:|---:|---:|---:|
"""
    for row in history.itertuples():
        score = "—" if pd.isna(row.validation_loss) else f"{row.validation_loss:.5f}"
        report += f"| {row.phase} | {row.epoch} | {row.rows:,} | {row.training_loss:.5f} | {score} |\n"
    report += """
The final pass continues from the selected weights on every eligible molecule. The final weights therefore have no independent score on this dataset. The combined evaluation uses a different partition from the earlier separate models. A direct comparison requires retraining the baselines under the same partition.

## Spatial availability

| RDKit status | Records |
|---|---:|
"""
    for key, val in verified["geometry"].items():
        report += f"| {key} | {val:,} |\n"
    conf = tables["hiv_confusion"]
    report += f"""
## Complete result tables

[Source summaries](../benchmark_results.csv) cover all 16 sources. [Endpoint results](../endpoint_results.csv) give scores and counts for all 86 targets. The [HIV confusion matrix](../hiv_confusion.csv) gives a balanced accuracy of {conf.recall.mean():.4f}. Compare each class recall with the aggregate accuracy before interpreting this result.

[Partition totals](../partition_audit.csv) count each eligible molecule once. [Source counts](../data_audit.csv) overlap across datasets. The [label audit](../label_audit.csv) counts missing labels within each source and partition.
"""
    (OUT / "README.md").write_text(report)
    bundle = ROOT / "TriBioNode_unified.zip"
    with ZipFile(bundle.with_suffix(".tmp"), mode="w", compression=ZIP_DEFLATED) as z:
        z.write(model, "runs/unified/" + model.name)
        for filename in (BASE / "unified").glob("*.py"):
            z.write(filename, "unified/" + filename.name)
        z.write(BASE / "requirements.txt", "requirements.txt")
        z.write(BASE / "unified" / "README.md", "unified/README.md")
        for name in [
            "metrics.csv",
            "history.csv",
            "summary.json",
            "verification.json",
            "example_predictions.csv",
            "README.md",
        ]:
            z.write(OUT / name, "outputs/unified/" + name)
        for name in tables:
            z.write(OUT.parent / (name + ".csv"), "outputs/" + name + ".csv")
        z.writestr(
            "README.md",
            """# TriBioNode unified model

From the extracted folder, install requirements.txt in a Python 3.12 environment with CPU PyTorch. Run the following command for offline inference.

```bash
python -m unified.predict 'CCO' 'c1ccccc1' --output predictions.csv
```

Read unified/README.md for the methodology and outputs/unified/README.md for held-out results. The model file contains the frozen DeepChem ChemBERTa-77M-MLM parameters and all learned task weights. Input datasets are not included.
""",
        )
    with ZipFile(bundle.with_suffix(".tmp")) as z:
        assert z.testzip() is None
    bundle.with_suffix(".tmp").replace(bundle)


if __name__ == "__main__":
    main()
