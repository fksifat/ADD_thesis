"""Compare independently trained encoders and estimate ESOL ensemble spread."""

import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr
from benchmarks import ROOT, source
from training_data import blocks
from train_and_save_model import metrics

SEEDS = [42, 101, 202, 303, 404]
VARIANTS = {
    "sequence": "Sequence",
    "graph": "Graph and descriptors",
    "geometry": "Geometry",
    "uniform": "Uniform gate",
    "no_alignment": "Without alignment",
    "full": "Full model",
}


def main():
    base = ROOT / "runs" / "ablation" / "ESOL"
    out = ROOT / "baselines" / "outputs"
    out.mkdir(exist_ok=True)
    frame = pd.read_csv(base / "rows.csv.gz", keep_default_na=False)
    strings, labels = source("ESOL")
    assert strings == frame.smiles.tolist()
    y = labels.iloc[:, 0].values
    train = frame.partition == "train"
    test = frame.partition == "test"
    idx = np.flatnonzero(test)
    # Four interpretable descriptors, computed directly from the same molecules.
    x = np.asarray(
        [
            [r[5][1], r[5][0], r[5][7], r[2][:, 4].mean()]
            for _, rows in blocks("ESOL", len(strings))
            for r in rows
        ]
    )
    linear = LinearRegression().fit(x[train], y[train]).predict(x[test])
    results = []
    preds = frame.loc[test, ["row_id", "smiles", "geometry"]].copy()
    preds["target"] = y[test]
    preds["linear"] = linear
    for key in VARIANTS:
        for seed in SEEDS:
            path = base / f"{key}-{seed}"
            run = json.loads((path / "result.json").read_text())
            data = pd.read_csv(path / "test.csv.gz").sort_values("row_id")
            np.testing.assert_array_equal(data.row_id, idx)
            assert data.smiles.tolist() == frame.smiles.iloc[idx].tolist()
            np.testing.assert_allclose(
                data["true_" + labels.columns[0]], y[test], atol=1e-5
            )
            values = data["pred_" + labels.columns[0]].values
            row = dict(
                variant=key,
                seed=seed,
                epoch=run["best_epoch"],
                **metrics(y[test], values, False),
            )
            np.testing.assert_allclose(
                row["rmse"], run["metrics"][0]["rmse"], atol=1e-5
            )
            results.append(row)
            preds[f"{key}_{seed}"] = values
    table = pd.DataFrame(results)
    table.to_csv(out / "esol_runs.csv", index=False)
    summary = table.groupby("variant", sort=False).agg(
        rmse=("rmse", "mean"),
        sd=("rmse", "std"),
        mae=("mae", "mean"),
        r2=("r2", "mean"),
    )
    summary.to_csv(out / "esol_ablation.csv")
    members = preds[[f"full_{seed}" for seed in SEEDS]]
    mean = members.mean(axis=1).values
    sd = members.std(axis=1).values
    error = np.abs(y[test] - mean)
    preds["ensemble"] = mean
    preds["ensemble_sd"] = sd
    preds.to_csv(out / "esol_predictions.csv", index=False)
    diagnostics = dict(
        linear=metrics(y[test], linear, False),
        ensemble=metrics(y[test], mean, False),
        error_sd_correlation=float(pearsonr(sd, error).statistic),
        raw_coverage=float((error <= 1.96 * sd).mean()),
        raw_mean_width=float(np.mean(3.92 * sd)),
        seeds=SEEDS,
    )
    (out / "esol_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, allow_nan=False)
    )
    print(summary)
    print(diagnostics)


if __name__ == "__main__":
    main()
