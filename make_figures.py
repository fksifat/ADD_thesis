"""Rebuild historical separate-model figures strictly from verified tables."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
OUT = BASE / "baselines" / "outputs"
FIG = BASE / "baselines" / "figures"
NAVY = "#163553"
TEAL = "#007F79"
GOLD = "#CF692E"
GREY = "#52687A"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": NAVY,
        "axes.labelcolor": GREY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#B0C1C9",
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "xtick.color": GREY,
        "ytick.color": GREY,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
    }
)


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / (name + ".png"), dpi=220, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def portfolio():
    data = pd.read_csv(OUT / "data_audit.csv").sort_values("eligible")
    y = np.arange(len(data))
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(10, 5.4), layout="constrained", width_ratios=(1, 1.1)
    )
    a.barh(y, data.eligible, color=NAVY, height=0.6)
    a.set_xscale("log")
    a.set_xlim(300, 1.6e6)
    a.set_yticks(y, labels=data.dataset)
    a.set_title("A   Eligible records")
    a.set_xlabel("Molecules per benchmark (log scale)")
    for i, v in enumerate(data.eligible):
        a.text(v * 1.09, i, f"{v:,}", va="center", size=9)
    b.barh(
        y + 0.17,
        data.scaffolds / data.eligible * 100,
        color=GOLD,
        height=0.32,
        label="Distinct scaffold keys per 100 records",
    )
    b.barh(
        y - 0.17,
        data.geometry / data.eligible * 100,
        color=TEAL,
        height=0.32,
        label="Usable 3D coordinates per 100 records",
    )
    b.set_yticks([])
    b.set_title("B   Scaffold diversity and geometry")
    b.set_xlim(0, 102)
    b.set_xlabel("Share of eligible records (%)")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False, fontsize=9)
    for axis in (a, b):
        axis.set_ylim(-0.7, len(y) - 0.3)
        axis.grid(axis="x", color="#DFE8ED", lw=0.6)
    save(fig, "portfolio")


def esol():
    data = pd.read_csv(OUT / "esol_predictions.csv")
    ab = pd.read_csv(OUT / "esol_ablation.csv").sort_values("rmse", ascending=False)
    runs = pd.read_csv(OUT / "esol_runs.csv")
    names = {
        "sequence": "Sequence",
        "graph": "Graph + descriptors",
        "geometry": "Geometry",
        "uniform": "Uniform gate",
        "no_alignment": "No alignment",
        "full": "Full model",
    }
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    a.set_title("A   Independent training runs")
    for i, r in enumerate(ab.itertuples()):
        x = runs.loc[runs.variant == r.variant, "rmse"]
        c = TEAL if r.variant == "full" else NAVY
        a.scatter(x, i + np.linspace(-0.12, 0.12, len(x)), s=19, color=c, alpha=0.52)
        a.scatter(r.rmse, i, s=65, marker="D", color=c, edgecolor="white")
    a.set_yticks(range(len(ab)), labels=[names[x] for x in ab.variant])
    a.set_xlabel("Test RMSE in log solubility units")
    a.grid(axis="x", color="#DFE8ED")
    a.set_ylim(-0.6, len(ab) - 0.4)
    b.set_title("B   Five-model ensemble")
    lo = min(data.target.min(), data.ensemble.min()) - 0.15
    hi = max(data.target.max(), data.ensemble.max()) + 0.15
    b.plot([lo, hi], [lo, hi], ls="--", color=GREY, lw=1)
    b.errorbar(
        data.target,
        data.ensemble,
        yerr=1.96 * data.ensemble_sd,
        fmt="o",
        ms=3.5,
        ecolor="#92C4C0",
        color=TEAL,
        lw=0.7,
        alpha=0.85,
    )
    b.set(
        xlim=(lo, hi),
        ylim=(lo, hi),
        xlabel="Measured log solubility",
        ylabel="Predicted log solubility",
    )
    save(fig, "esol")


def gates():
    data = pd.read_csv(OUT / "benchmark_results.csv").sort_values("graph")
    fig, a = plt.subplots(figsize=(9, 4.4), layout="constrained")
    y = np.arange(len(data))
    left = np.zeros(len(data))
    for key, title, c in [
        ("sequence", "Sequence", GOLD),
        ("graph", "Graph and descriptors", NAVY),
        ("geometry", "Geometry", TEAL),
    ]:
        a.barh(y, 100 * data[key], left=left, label=title, color=c, height=0.68)
        left += 100 * data[key].values
    np.testing.assert_allclose(left, 100, atol=0.001)
    a.set_yticks(y, labels=data.dataset)
    a.set_xlim(0, 100)
    a.set_ylim(-0.6, len(data) - 0.4)
    a.set_xlabel("Mean weight in the gated branch (%)")
    a.legend(ncols=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1))
    save(fig, "gates")


if __name__ == "__main__":
    portfolio()
    esol()
    gates()
