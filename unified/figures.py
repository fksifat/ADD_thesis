"""Small report figures using the current unified evaluation tables."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .data import BASE

NAVY, TEAL, GOLD = "#183957", "#007D79", "#B55622"


def save(fig, name):
    path = BASE / "figures"
    path.mkdir(exist_ok=True)
    fig.savefig(path / (name + ".png"), dpi=240, facecolor="white")
    plt.close(fig)


def axes(width, height):
    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelcolor=NAVY, labelsize=9)
    ax.grid(axis="x", color="#DDE6EC", lw=0.7)
    ax.set_axisbelow(True)
    return fig, ax


def plot(tables):
    s = tables["endpoint_results"]
    b = tables["benchmark_results"]
    fig, ax = axes(6.5, 2.65)
    for i, r in enumerate(
        b.dropna(subset=["macro_roc_auc"]).sort_values("macro_roc_auc").itertuples()
    ):
        y = s.loc[s.dataset == r.dataset, "roc_auc"].dropna()
        ax.plot(
            [y.min(), y.max()], [i, i], lw=3, color="#9CCBCB", solid_capstyle="round"
        )
        ax.scatter(r.macro_roc_auc, i, s=35, color=TEAL, zorder=3)
        ax.text(
            0.32, i, f"{r.dataset}  ({len(y)})", va="center", fontsize=9, color=NAVY
        )
        ax.text(
            1.09,
            i,
            f"{r.macro_roc_auc:.3f}",
            va="center",
            ha="right",
            fontsize=9,
            color=NAVY,
        )
    ax.set(
        yticks=[],
        xticks=np.arange(0.5, 1.01, 0.1),
        xlim=(0.31, 1.1),
        ylim=(-0.6, i + 0.6),
    )
    ax.axvline(0.5, ls="--", color=GOLD, lw=1)
    save(fig, "binary_auc")

    esol = pd.read_csv(BASE / "outputs/esol_predictions.csv")
    fig, (a, c) = plt.subplots(1, 2, figsize=(6.5, 2.55), layout="constrained")
    low = np.floor(esol[["observed", "prediction"]].min().min())
    high = np.ceil(esol[["observed", "prediction"]].max().max())
    a.plot([low, high], [low, high], ls="--", color=GOLD, lw=1)
    a.scatter(esol.observed, esol.prediction, color=TEAL, s=18)
    a.set(xlim=(low, high), ylim=(low, high), ylabel="Predicted logS")
    c.axhline(0, ls="--", color=GOLD, lw=1)
    c.scatter(esol.observed, esol.residual, color=NAVY, s=18)
    c.set(ylabel="Prediction minus observation")
    for ax in (a, c):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.set_xlabel("Observed logS")
    save(fig, "esol")

    fig, ax = axes(6.5, 2.3)
    ax.axis("off")
    ax.set(xlim=(0, 1), ylim=(0, 1))

    def box(x, y, w, h, title, sub, color):
        ax.add_patch(plt.Rectangle((x, y), w, h, color=color, lw=0))
        for frac, label, size, weight in [
            (0.67, title, 9, "bold"),
            (0.3, sub, 8, "normal"),
        ]:
            ax.text(
                x + w / 2,
                y + h * frac,
                label,
                ha="center",
                va="center",
                color="white",
                fontsize=size,
                weight=weight,
            )

    def arrow(p, q):
        ax.annotate(
            "", xy=q, xytext=p, arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.15)
        )

    box(0, 0.36, 0.16, 0.28, "SMILES", "One input", NAVY)
    for y, t, u in [
        (0.73, "Sequence", "ChemBERTa"),
        (0.365, "Graph", "Atoms + motifs"),
        (0, "Geometry", "3D distances"),
    ]:
        box(0.235, y, 0.23, 0.27, t, u, TEAL)
        arrow((0.16, 0.5), (0.235, y + 0.135))
        arrow((0.465, y + 0.135), (0.545, 0.5))
    box(0.545, 0.35, 0.205, 0.30, "Fusion", "Attention + gate", NAVY)
    arrow((0.75, 0.5), (0.80, 0.5))
    box(0.8, 0.35, 0.2, 0.30, "Residual MLP", "88 outputs", GOLD)
    save(fig, "architecture")

    q = s[s.dataset == "QM8"].sort_values("target")
    fig, ax = axes(6.5, 2.28)
    for i, method in enumerate(["CAM", "CC2", "PBE0"]):
        values = q.loc[q.target.str.endswith(method), "r2"]
        ax.barh(
            np.arange(4) - i * 0.22,
            values,
            height=0.19,
            label=method,
            color=[NAVY, TEAL, GOLD][i],
        )
    ax.set(
        yticks=np.arange(4) - 0.22, yticklabels=["E1", "E2", "f1", "f2"], xlim=(0, 1)
    )
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, "qm8_r2")
