"""Inspect the selected ESOL model using the complete held-out representations."""

import numpy as np
import pandas as pd
import torch
from benchmarks import ROOT
from training_data import blocks
from predict import load
from tribionode import pack
from make_figures import plt, save, TEAL, NAVY, GOLD


def cka(a, b):
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    denom = np.linalg.norm(a.T @ a) * np.linalg.norm(b.T @ b)
    if denom == 0:
        raise ValueError("Constant representation")
    return np.linalg.norm(a.T @ b) ** 2 / denom


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    path = ROOT / "runs" / "suite" / "ESOL"
    out = ROOT / "baselines" / "outputs"
    frame = pd.read_csv(path / "rows.csv.gz", keep_default_na=False)
    test = pd.read_csv(path / "full-42" / "test.csv.gz")
    ids = test.row_id.values
    mol = [r for _, chunk in blocks("ESOL", len(frame)) for r in chunk]
    rows = [mol[i] for i in ids]
    b = pack(test.smiles.tolist(), rows)
    model, info = load(path / "full-42" / "evaluation.pt")
    _, _, g, v, mask, fused = model(b)
    ok = mask[:, 2].numpy()
    views = {
        "Sequence": v[:, 0].numpy(),
        "Graph": v[:, 1].numpy(),
        "Geometry": v[:, 2].numpy(),
        "Fused": fused.numpy(),
    }
    with np.load(path / "full-42" / "embedding.npz") as expected:
        np.testing.assert_array_equal(expected["row_id"], ids)
        np.testing.assert_allclose(expected["fused"], views["Fused"], atol=1e-5)
    np.savez_compressed(
        out / "esol_representations.npz",
        row_id=ids,
        geometry_available=ok,
        gates=g.numpy(),
        **views,
    )
    matrix = pd.DataFrame(
        [
            [cka(a[ok].astype(float), f[ok].astype(float)) for f in views.values()]
            for a in views.values()
        ],
        columns=views.keys(),
        index=views.keys(),
    )
    matrix.to_csv(out / "esol_cka.csv")
    print("Complete three-view observations", ok.sum())
    print(matrix)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.0), layout="constrained")
    a.set_title("A   Representation similarity")
    a.imshow(matrix, cmap="BuGn", vmin=0, vmax=1)
    a.set_xticks(range(4), labels=matrix.index, fontsize=9)
    a.set_yticks(range(4), labels=matrix.index)
    for i in range(4):
        for j in range(4):
            val = matrix.iloc[i, j]
            a.text(
                j,
                i,
                f"{val:.3f}",
                color="white" if val > 0.66 else NAVY,
                ha="center",
                va="center",
            )
    for sp in a.spines.values():
        sp.set_visible(False)
    b.set_title("B   Gate weight by estimated logP")
    for i, (label, c) in enumerate(
        zip(["Sequence", "Graph", "Geometry"], [GOLD, NAVY, TEAL])
    ):
        b.scatter(
            [r[5][1] for r in rows],
            100 * g[:, i].numpy(),
            color=c,
            s=17,
            alpha=0.65,
            label=label,
        )
    b.legend(ncol=3, loc="center", frameon=False, fontsize=9)
    b.grid(axis="y", alpha=0.2)
    b.set_xlabel("RDKit Crippen logP")
    b.set_ylabel("Weight (%)")
    save(fig, "esol_views")


if __name__ == "__main__":
    main()
