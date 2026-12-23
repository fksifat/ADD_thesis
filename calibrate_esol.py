"""Exploratory split-conformal ESOL intervals on a disjoint calibration partition."""

import json
import math
import numpy as np
import pandas as pd
import torch
from benchmarks import ROOT, version
from training_data import Batches, audit
from train_and_save_model import fit, predict, metrics
from esol_study import SEEDS


def main():
    torch.set_num_threads(1)
    out = ROOT / "baselines" / "outputs"
    folder = ROOT / "runs" / "calibration"
    out.mkdir(exist_ok=True)
    folder.mkdir(exist_ok=True, parents=True)
    frame, labels = audit("ESOL")
    y = torch.tensor(labels.values, dtype=torch.float32)
    # Set aside entire scaffold families before model selection.
    groups = frame.loc[frame.partition == "validation", "scaffold"].unique().copy()
    np.random.default_rng(42).shuffle(groups)
    frame.loc[frame.scaffold.isin(groups[: len(groups) // 2]), "partition"] = (
        "calibration"
    )
    assert frame.groupby("scaffold").partition.nunique().max() == 1
    frame.to_csv(folder / "rows.csv.gz", index=False)
    train = np.flatnonzero(frame.partition == "train")
    config = dict(
        name="ESOL",
        model=dict(tasks=1, variant="full"),
        binary=False,
        tasks=list(labels.columns),
        source=version("ESOL"),
        refit=False,
        counts=frame.partition.value_counts().to_dict(),
        calibration_seed=42,
    )
    # Pack both held-out sets under the inference tag, with row IDs for separation.
    batches = Batches(
        "ESOL",
        frame.assign(partition=frame.partition.replace("calibration", "test")),
        folder,
    )
    export = frame[frame.partition.isin(["calibration", "test"])].copy()
    export["target"] = labels.iloc[export.index, 0]
    columns = []
    for seed in SEEDS:
        path = folder / str(seed)
        path.mkdir(exist_ok=True)
        model, mean, std, _ = fit(batches, y, train, config, "train", 20, seed, path)
        ids, p, _, _ = predict(model, batches, "test", False, mean, std)
        col = f"model_{seed}"
        columns.append(col)
        export[col] = pd.Series(p[:, 0].numpy(), index=ids.numpy())
    assert np.isfinite(export[columns]).all().all()
    export["prediction"] = export[columns].mean(axis=1)
    calibration = export[export.partition == "calibration"]
    scores = (calibration.prediction - calibration.target).abs().values
    rank = math.ceil(0.95 * (len(scores) + 1))
    radius = float(np.sort(scores)[rank - 1])
    export["low"] = export.prediction - radius
    export["high"] = export.prediction + radius
    test = export[export.partition == "test"]
    summary = dict(
        counts=config["counts"],
        nominal=0.95,
        rank=rank,
        radius=radius,
        test_coverage=float(test.target.between(test.low, test.high).mean()),
        test_metrics=metrics(test.target.values, test.prediction.values, False),
    )
    export.to_csv(out / "esol_calibration.csv", index=False)
    (out / "esol_calibration.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )
    print(summary)


if __name__ == "__main__":
    main()
