"""Write historical separate-model tables and a self-contained local inference bundle."""

import hashlib
import json
import zipfile
import pandas as pd
import numpy as np
from benchmarks import ROOT, SOURCES, version
from esol_study import VARIANTS

OUT = ROOT / "baselines" / "outputs"
TEX = ROOT / "baselines" / "latex"
SUITE = ROOT / "runs" / "suite"


def manifest():
    data = []
    for n, (file, smiles, binary, targets) in SOURCES.items():
        data.append(
            dict(
                dataset=n,
                file="dataset/" + file,
                sha256=version(n)["source"],
                smiles=smiles,
                label_fields=" | ".join(targets)
                if targets
                else "All fields except smiles and mol_id",
            )
        )
    pd.DataFrame(data).to_csv(OUT / "source_manifest.csv", index=False)


def export_models():
    bundle = ROOT / "runs" / "tribionode-full.zip"
    inventory = []
    with zipfile.ZipFile(
        bundle.with_suffix(".tmp"), "w", compression=zipfile.ZIP_DEFLATED
    ) as z:
        for filename in [
            "benchmarks.py",
            "tribionode.py",
            "predict.py",
            "requirements.txt",
        ]:
            z.write(ROOT / filename, filename)
        z.writestr(
            "INFERENCE.txt",
            "Install the dependencies using Python 3.12 and the CPU build of PyTorch.\nRun python predict.py models/ESOL.pt CCO\nAll checkpoints were fitted on every eligible row. Do not score them on those records. The experiments folder contains a separate exploratory log-scale fit for QM9 endpoint A.\n",
        )
        for name in SOURCES:
            directory = SUITE / name / "full-42"
            report = json.loads((directory / "result.json").read_text())
            model = directory / "full.pt"
            if not report["full_refit"] or report["config"]["source"] != version(name):
                raise ValueError(f"Invalid run {name}")
            entry = f"models/{name}.pt"
            inventory.append(
                dict(
                    dataset=name,
                    rows=report["config"]["eligible"],
                    epoch=report["best_epoch"],
                    file=entry,
                    sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                )
            )
            z.write(model, entry)
        z.write(
            ROOT / "runs" / "qm9_sensitivity" / "full.pt", "experiments/QM9-A-log.pt"
        )
        z.write(OUT / "qm9_sensitivity.json", "experiments/qm9_sensitivity.json")
        pd.DataFrame(inventory).to_csv(OUT / "model_manifest.csv", index=False)
        z.write(OUT / "model_manifest.csv", "model_manifest.csv")
    with zipfile.ZipFile(bundle.with_suffix(".tmp")) as z:
        if z.testzip() is not None:
            raise ValueError("Model bundle failed integrity check")
    bundle.with_suffix(".tmp").replace(bundle)


def table(file, rows):
    content = "".join(" & ".join(map(str, row)) + r" \\" + "\n" for row in rows)
    (TEX / file).write_text(content)


def paper():
    data = pd.read_csv(OUT / "data_audit.csv").set_index("dataset")
    results = pd.read_csv(OUT / "benchmark_results.csv").set_index("dataset")
    endpoints = pd.read_csv(OUT / "endpoint_results.csv")
    ab = pd.read_csv(OUT / "esol_ablation.csv").set_index("variant")
    diag = json.loads((OUT / "esol_diagnostics.json").read_text())
    cal = json.loads((OUT / "esol_calibration.json").read_text())
    assert set(data.index) == set(results.index) == set(SOURCES)
    assert (results.refit == data.eligible).all() and (
        data.eligible == data.train + data.validation + data.test
    ).all()
    assert (data.records == data.eligible + data.invalid + data.unlabeled).all()
    assert len(endpoints) == data.tasks.sum()
    assert len(ab) == len(VARIANTS)
    names = {
        "sequence": "Sequence",
        "graph": "Graph and descriptors",
        "geometry": "Spatial coordinates",
        "uniform": "Equal weighting",
        "no_alignment": "Without alignment",
        "full": "Learned gate and alignment",
    }
    table(
        "esol_rows.tex",
        [
            (names[i], f"{r.rmse:.4f}", f"{r.sd:.4f}", f"{r.mae:.4f}", f"{r.r2:.4f}")
            for i, r in ab.iterrows()
        ],
    )
    order = data.sort_values(["kind", "eligible"]).index
    rows = []
    for name in order:
        r = results.loc[name]
        typ = "AUC" if r.metric == "auc" else "RMSE"
        # A pooled RMSE across unrelated physical units has no single interpretation.
        score = "See endpoints" if name in ("QM8", "QM9") else f"{r.macro:.4f}"
        rows.append(
            (
                name,
                f"{r.scored}/{r.tasks}",
                f"{r.train:,}",
                f"{r.validation:,}",
                f"{r.test:,}",
                f"{r.refit:,}",
                str(r.epoch),
                typ,
                score,
            )
        )
    table("benchmark_rows.tex", rows)
    quantum = endpoints[endpoints.dataset.isin(["QM8", "QM9"])]
    table(
        "quantum_rows.tex",
        [
            (
                r.dataset,
                r.task.replace("_", r"\_"),
                f"{r.n:,}",
                f"{r.rmse:.5g}",
                f"{r.mae:.5g}",
                f"{r.r2:.4f}",
            )
            for r in quantum.itertuples()
        ],
    )
    cka = pd.read_csv(OUT / "esol_cka.csv", index_col=0)
    with np.load(OUT / "esol_representations.npz") as z:
        assert z["Fused"].shape[1] == 96
        n_complete = int(z["geometry_available"].sum())
    sensitivity = json.loads((OUT / "qm9_sensitivity.json").read_text())
    base_a = endpoints[(endpoints.dataset == "QM9") & (endpoints.task == "A")].iloc[0]
    audit = pd.read_csv(OUT / "label_audit.csv")
    limits = audit[(audit.dataset == "QM9") & (audit.task == "A")].set_index(
        "partition"
    )
    numbers = {
        "originalARmse": f"{base_a.rmse:.4f}",
        "maxATrain": f"{limits.loc['train', 'max']:,.1f}",
        "maxATest": f"{limits.loc['test', 'max']:.2f}",
        "logARmse": f"{sensitivity['original_scale']['test']['rmse']:.4f}",
        "completeViews": str(n_complete),
        "graphCKA": f"{cka.loc['Graph', 'Fused']:.3f}",
        "seqCKA": f"{cka.loc['Sequence', 'Fused']:.3f}",
        "spatialCKA": f"{cka.loc['Geometry', 'Fused']:.3f}",
        "rawRows": f"{data.raw.sum():,}",
        "recordCount": f"{data.records.sum():,}",
        "eligibleRows": f"{data.eligible.sum():,}",
        "invalidRows": f"{data.invalid.sum():,}",
        "missingRows": f"{data.unlabeled.sum():,}",
        "testRows": f"{data.test.sum():,}",
        "viewRows": f"{data.geometry.sum():,}",
        "taskCount": str(data.tasks.sum()),
        "testESOL": f"{results.loc['ESOL', 'macro']:.4f}",
        "linearRMSE": f"{diag['linear']['rmse']:.4f}",
        "ensembleRMSE": f"{diag['ensemble']['rmse']:.4f}",
        "correlationSD": f"{diag['error_sd_correlation']:.3f}",
        "rawCoverage": f"{diag['raw_coverage'] * 100:.1f}",
        "rawWidth": f"{diag['raw_mean_width']:.3f}",
        "calibrationCount": str(cal["counts"]["calibration"]),
        "selectionCount": str(cal["counts"]["validation"]),
        "calibrationRank": str(cal["rank"]),
        "calibratedWidth": f"{2 * cal['radius']:.3f}",
        "calibratedCoverage": f"{cal['test_coverage'] * 100:.1f}",
        "gateGraph": f"{results.loc['ESOL', 'graph'] * 100:.2f}",
        "minParams": f"{results.parameters.min():,}",
        "maxParams": f"{results.parameters.max():,}",
        "fullMean": f"{ab.loc['full', 'rmse']:.4f}",
        "equalMean": f"{ab.loc['uniform', 'rmse']:.4f}",
        "graphMean": f"{ab.loc['graph', 'rmse']:.4f}",
        "gateCount": str((results.graph > 0.5).sum()),
    }
    (TEX / "measured.tex").write_text(
        "".join(
            r"\newcommand{" + chr(92) + k + "}{" + v + "}\n" for k, v in numbers.items()
        )
    )


if __name__ == "__main__":
    manifest()
    paper()
    export_models()
