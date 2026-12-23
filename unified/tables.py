"""Publish only the unified evaluation snapshot in the active result tables."""

import hashlib

import numpy as np
import pandas as pd

from .data import BASE, ROOT

OUT = BASE / "outputs"
SPLITS = ("train", "validation", "test")
DISPLAY = {"SAMPL": "FreeSolv", "Lipo": "Lipophilicity"}


def publish_tables(summary, verified):
    from .train import metrics, output_names

    schema = summary["schema"]
    frame = pd.read_csv(ROOT / "rows.csv.gz", keep_default_na=False)
    raw = np.load(ROOT / "labels.npy", mmap_mode="r")
    parts = frame.partition.to_numpy()
    in_split = {s: parts == s for s in SPLITS}
    eligible = parts != "invalid"
    available = frame.geometry.isin(["iteration_limit", "converged"]).to_numpy()
    observed = np.isfinite(raw)
    with np.load(ROOT / "test_predictions.npz") as saved:
        idx = saved["row_id"]
        pred, gates, labels = saved["prediction"], saved["gate"], saved["labels"]
        np.testing.assert_array_equal(saved["names"], output_names(schema))
    np.testing.assert_array_equal(frame.row_id, np.arange(len(raw)))
    np.testing.assert_array_equal(np.sort(idx), np.flatnonzero(parts == "test"))
    np.testing.assert_array_equal(labels, raw[idx])
    np.testing.assert_allclose(gates.sum(1), 1, atol=1e-6)
    np.testing.assert_allclose(gates.mean(0), summary["mean_gate"], atol=1e-5)
    scores = metrics(schema, labels, pred, {s: raw[parts == s] for s in SPLITS[:2]})
    pd.testing.assert_frame_equal(
        scores, pd.read_csv(OUT / "unified/metrics.csv"), check_dtype=False, rtol=1e-10
    )
    np.testing.assert_allclose(scores.roc_auc.mean(), summary["mean_binary_auc"])
    if scores[list(SPLITS)].sum().sum() != summary["observed_labels"]:
        raise ValueError("Mismatch in observed labels")
    scores.insert(0, "dataset", scores.target.str.split("_").str[0].replace(DISPLAY))
    scores["epoch"] = summary["selected_epoch"]
    scores["positives"] = scores.positives.astype("Int64")
    scores["prevalence"] = scores.positives / scores.test
    scores["alias"] = scores.target.map({v: k for k, v in schema["aliases"].items()})
    scores["eligible"] = scores[list(SPLITS)].sum(axis=1)
    audit, overview, detail = [], [], []
    for dataset, group in scores.groupby("dataset"):
        rows = observed[:, group.index].any(1)
        test = rows[idx]
        counts = {s: int((rows & in_split[s]).sum()) for s in SPLITS}
        counts["eligible"] = sum(counts.values())
        audit.append(
            dict(
                dataset=dataset,
                **counts,
                invalid=int((rows & ~eligible).sum()),
                with_geometry=int((rows & available).sum()),
                scaffolds=frame.scaffold[rows & eligible].nunique(),
                labels=group.eligible.sum(),
            )
        )
        weights = gates[test].astype(float).mean(0)
        reg = group[group.kind == "regression"]
        single = reg.iloc[0] if len(reg) == 1 else None
        overview.append(
            dict(
                dataset=dataset,
                **counts,
                epoch=summary["selected_epoch"],
                tasks=len(group),
                test_labels=group.test.sum(),
                binary=(group.kind == "binary").sum(),
                scored_binary=group.roc_auc.count(),
                macro_roc_auc=group.roc_auc.mean(),
                macro_average_precision=group.average_precision.mean(),
                regression=len(reg),
                macro_r2=reg.r2.mean(),
                rmse=single.rmse if single is not None else None,
                mae=single.mae if single is not None else None,
                multiclass=(group.kind == "multiclass").sum(),
                accuracy=group.accuracy.mean(),
                sequence=weights[0],
                graph=weights[1],
                geometry=weights[2],
            )
        )
        for j in group.index:
            for split in SPLITS:
                values = raw[rows & in_split[split], j]
                y = values[np.isfinite(values)]
                detail.append(
                    dict(
                        dataset=dataset,
                        target=scores.target[j],
                        partition=split,
                        observed=len(y),
                        missing=len(values) - len(y),
                        positives=int(y.sum()) if scores.kind[j] == "binary" else None,
                        mean=(
                            y.mean(dtype=float)
                            if len(y) and scores.kind[j] == "regression"
                            else None
                        ),
                    )
                )
    classes = schema["classes"]
    mask = np.isfinite(labels[:, -1])
    truth = labels[mask, -1].astype(int)
    guess = pred[mask, -len(classes) :].argmax(axis=1)
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    np.add.at(matrix, (truth, guess), 1)
    np.testing.assert_allclose(
        matrix.trace() / matrix.sum(), scores.accuracy.dropna().item()
    )
    conf = pd.DataFrame(matrix, columns=["predicted_" + c for c in classes])
    conf.insert(0, "actual", classes)
    conf["support"] = matrix.sum(1)
    conf["recall"] = matrix.diagonal() / matrix.sum(1)
    train_class = raw[(parts == "train") & observed[:, -1], -1].astype(int)
    conf["train"] = np.bincount(train_class, minlength=len(classes))
    split_audit = []
    for tag in SPLITS:
        use = in_split[tag]
        split_audit.append(
            dict(
                partition=tag,
                rows=use.sum(),
                labels=observed[use].sum(),
                scaffolds=frame.scaffold[use].nunique(),
                with_geometry=(use & available).sum(),
            )
        )
    sources = [
        dict(file=f"dataset/{s}_combined.csv", **schema[s + "_source"])
        for s in ("classification", "regression")
    ]
    models = []
    for phase, file, n in (
        ("evaluation", "selected.pt", summary["partitions"]["train"]),
        ("all", "TriBioNode_unified.pt", verified["training_rows"]),
    ):
        digest = hashlib.sha256((ROOT / file).read_bytes()).hexdigest()
        if phase == "all" and digest != verified["sha256"]:
            raise ValueError("Unverified final model")
        models.append(
            dict(
                phase=phase,
                file="runs/unified/" + file,
                rows=n,
                sha256=digest,
                trainable_parameters=summary["trainable_parameters"],
            )
        )
    tables = dict(
        benchmark_results=pd.DataFrame(overview),
        endpoint_results=scores,
        data_audit=pd.DataFrame(audit),
        label_audit=pd.DataFrame(detail),
        partition_audit=pd.DataFrame(split_audit),
        hiv_confusion=conf,
        source_manifest=pd.DataFrame(sources),
        model_manifest=pd.DataFrame(models),
    )
    for name, table in tables.items():
        table.to_csv(OUT / (name + ".csv"), index=False)
    j = scores.index[scores.target == "ESOL_measured_logS"].item()
    m = np.isfinite(labels[:, j])
    esol = frame.iloc[idx[m]][["row_id", "smiles", "geometry"]].copy()
    esol["observed"], esol["prediction"] = labels[m, j], pred[m, j]
    esol["residual"] = esol.prediction - esol.observed
    esol.to_csv(OUT / "esol_predictions.csv", index=False)
    return tables
