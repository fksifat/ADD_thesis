"""Show observed label distributions without a row cap."""

import numpy as np
import pandas as pd
from make_figures import OUT, plt, save, NAVY, TEAL, GOLD
from benchmarks import SOURCES
from training_data import audit


def main():
    labels = pd.read_csv(OUT / "label_audit.csv")
    catalog = pd.read_csv(OUT / "data_audit.csv")
    binary = catalog.loc[catalog.kind == "binary", "dataset"]
    scores = labels[labels.dataset.isin(binary) & (labels.partition == "train")]
    fig, a = plt.subplots(figsize=(9, 4), layout="constrained")
    for j, name in enumerate(binary):
        sub = scores[scores.dataset == name]
        a.scatter(
            sub["mean"] * 100,
            j + np.linspace(-0.2, 0.2, len(sub)) if len(sub) > 1 else [j],
            s=30,
            color=TEAL,
            alpha=0.75,
        )
    a.set_yticks(range(len(binary)), labels=binary)
    a.set_xlim(-1, 101)
    a.set_xlabel("Positive labels among observed training labels (%)")
    a.set_title("Class balance for each binary endpoint")
    a.grid(axis="x", alpha=0.2)
    save(fig, "class_balance")
    names = [
        name for name, (_, _, binary, tasks) in SOURCES.items() if not binary and tasks
    ]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.1), layout="constrained")
    for name, a in zip(names, axes.flat):
        frame, y = audit(name)
        target = y.iloc[:, 0]
        for part, c in zip(["train", "validation", "test"], [NAVY, GOLD, TEAL]):
            vals = target[frame.partition == part].dropna()
            a.hist(
                vals,
                bins=25,
                range=(target.min(), target.max()),
                density=True,
                label=part,
                color=c,
                histtype="step",
                linewidth=1.55,
            )
        a.set_title(name)
        a.set_xlabel("Target in source units")
        a.set_ylabel("Density")
    axes.flat[-1].axis("off")
    handles, names = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, names, loc="center", frameon=False)
    save(fig, "regression_distributions")


if __name__ == "__main__":
    main()
