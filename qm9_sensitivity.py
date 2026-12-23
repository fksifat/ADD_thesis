"""Post-hoc sensitivity check for the extreme right tail of QM9 A."""

import json
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from benchmarks import ROOT, version
from training_data import audit, Batches
from train_and_save_model import fit, predict, metrics


def main():
    torch.set_num_threads(1)
    frame, y = audit("QM9")
    if (y.A < 0).any():
        raise ValueError("Expected a nonnegative target")
    t = torch.tensor(np.log1p(y[["A"]].values), dtype=torch.float32)
    idx = np.flatnonzero(frame.partition == "train")
    all_ids = np.flatnonzero(frame.partition.isin(["train", "validation", "test"]))
    cfg = dict(
        name="QM9-A-log",
        binary=False,
        tasks=["A"],
        target_transform="log1p",
        model=dict(tasks=1, variant="full"),
        source=version("QM9"),
        refit=True,
    )
    path = ROOT / "runs" / "qm9_sensitivity"
    path.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=path) as tmp:
        batches = Batches("QM9", frame, Path(tmp))
        model, mean, std, best = fit(batches, t, idx, cfg, "train", 4, 42, path)
        results = {}
        for split in ["validation", "test"]:
            ids, values, _, _ = predict(model, batches, split, False, mean, std)
            p = values.expm1().numpy().ravel()
            rows = ids.numpy()
            truth = y.A.values[rows]
            results[split] = metrics(truth, p, False)
            pd.DataFrame(dict(row_id=rows, target=truth, prediction=p)).to_csv(
                path / f"{split}.csv.gz", index=False
            )
        fit(batches, t, all_ids, cfg, "all", best, 42, path)
        report = dict(
            exploratory=True,
            train=len(idx),
            refit=len(all_ids),
            epoch=best,
            original_scale=results,
            transform="log1p",
        )
        (ROOT / "baselines" / "outputs" / "qm9_sensitivity.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )
        print(report)


if __name__ == "__main__":
    main()
