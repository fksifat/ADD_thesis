"""Replay held-out predictions, confirm target identity, audit refits and publish tables."""

import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from benchmarks import ROOT, SOURCES, source, version
from training_data import blocks
from train_and_save_model import metrics
from predict import load, infer

OUT = ROOT / "baselines" / "outputs"


def check(name, root):
    folder = root / name / "full-42"
    run = json.loads((folder / "result.json").read_text())
    cfg = run["config"]
    if not run["full_refit"] or cfg["source"] != version(name):
        raise ValueError(f"Incomplete or stale run for {name}")
    frame = pd.read_csv(folder.parent / "rows.csv.gz", keep_default_na=False)
    test = pd.read_csv(folder / "test.csv.gz")
    strings, y = source(name)
    valid = frame.partition.isin(["train", "validation", "test"])
    assert frame.loc[valid].groupby("scaffold").partition.nunique().max() == 1
    assert frame.row_id.tolist() == list(range(len(strings)))
    np.testing.assert_array_equal(frame.smiles, strings)
    ids = test.row_id.to_numpy()
    np.testing.assert_array_equal(
        np.sort(ids), np.flatnonzero(frame.partition == "test")
    )
    np.testing.assert_array_equal(test.smiles, frame.smiles.iloc[ids])
    train = pd.read_csv(folder / "train_history.csv")
    hist = pd.read_csv(folder / "all_history.csv")
    assert (train.rows == cfg["counts"]["train"]).all()
    assert (hist.rows == valid.sum()).all()
    assert (
        len(hist)
        == run["best_epoch"]
        == int(train.iloc[train.validation.argmin()].epoch)
    )
    model, saved = load(folder / "evaluation.pt")
    final, refit = load(folder / "full.pt")
    assert saved["partition"] == "train" and refit["partition"] == "all"
    assert (
        saved["rows"] == cfg["counts"]["train"]
        and refit["rows"] == cfg["eligible"] == valid.sum()
    )
    assert saved["epoch"] == refit["epoch"] == run["best_epoch"]
    assert saved["config"] == cfg == refit["config"]
    assert all(torch.isfinite(x).all() for x in final.parameters())
    with np.load(folder / "embedding.npz") as emb:
        np.testing.assert_array_equal(emb["row_id"], ids)
        fused = emb["fused"]
    expected = test[["pred_" + c for c in y.columns]].values
    gates = test[["gate_1", "gate_2", "gate_3"]].values
    np.testing.assert_allclose(gates.sum(1), 1, atol=1e-6)
    assert (gates[test.geometry != "ok", 2] == 0).all()
    positions = {row: i for i, row in enumerate(ids)}
    errors = []
    for start, rows in blocks(name, len(strings)):
        take = [start + i for i in range(len(rows)) if start + i in positions]
        if not take:
            continue
        batch = [rows[i - start] for i in take]
        s = [strings[i] for i in take]
        p, g, h = infer(model, saved, s, batch)
        if not errors:
            infer(final, refit, s, batch)
        indices = [positions[i] for i in take]
        np.testing.assert_allclose(g, gates[indices], rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose(h, fused[indices], rtol=3e-5, atol=3e-5)
        # Restore physical units only after comparing numerical drift to training scale.
        errors.extend((np.abs(expected[indices] - p) / saved["std"].numpy()).max(1))
    assert len(errors) == len(ids) and max(errors) < 1e-4, (name, max(errors))
    tasks = []
    for j, col in enumerate(y):
        truth = y[col].values[ids].astype(np.float32)
        np.testing.assert_allclose(
            truth, test["true_" + col], equal_nan=True, rtol=1e-6
        )
        m = metrics(truth, expected[:, j].astype(np.float32), cfg["binary"])
        for k, v in m.items():
            if v is None:
                assert run["metrics"][j][k] is None
            else:
                np.testing.assert_allclose(
                    run["metrics"][j][k], v, rtol=1e-5, atol=1e-6
                )
        tasks.append(dict(dataset=name, task=col, **m))
    key = "auc" if cfg["binary"] else "rmse"
    values = [r[key] for r in tasks if r[key] is not None]
    summary = dict(
        dataset=name,
        rows=int(valid.sum()),
        train=saved["rows"],
        validation=cfg["counts"]["validation"],
        test=len(test),
        refit=refit["rows"],
        epoch=run["best_epoch"],
        parameters=run["parameters"],
        metric=key,
        macro=np.mean(values) if values else None,
        scored=len(values),
        tasks=len(tasks),
        sequence=run["gate"][0],
        graph=run["gate"][1],
        geometry=run["gate"][2],
        max_replay_error=max(errors),
    )
    return summary, tasks


def main(root, wait):
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    overview = []
    details = []
    for name in SOURCES:
        if wait:
            while not (root / name / "full-42" / "result.json").exists():
                time.sleep(10)
        summary, tasks = check(name, root)
        print(name, summary, flush=True)
        overview.append(summary)
        details.extend(tasks)
    pd.DataFrame(overview).to_csv(OUT / "benchmark_results.csv", index=False)
    pd.DataFrame(details).to_csv(OUT / "endpoint_results.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--root", type=type(ROOT), default=ROOT / "runs" / "suite")
    args = parser.parse_args()
    main(args.root, args.wait)
