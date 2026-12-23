"""Full-dataset exploration. Every statistic uses actual records from local caches."""

import argparse
import time
import numpy as np
import pandas as pd
from benchmarks import ROOT, CACHE, SOURCES
from training_data import audit, blocks

OUT = ROOT / "baselines" / "outputs"


def describe(name):
    frame, labels = audit(name)
    good = frame.partition.isin(["train", "validation", "test"])
    eligible = frame[good]
    # Aggregate without loading every graph into memory at once.
    passing = geometry = measured = 0
    flags = good.to_numpy()
    for lo, rows in blocks(name, len(frame)):
        desc = np.asarray([r[5] for i, r in enumerate(rows, lo) if flags[i]])
        if len(desc):
            # Exact molecular mass, Crippen logP, acceptors, donors.
            passing += int(
                (
                    (desc[:, 0] <= 500)
                    & (desc[:, 1] <= 5)
                    & (desc[:, 4] <= 10)
                    & (desc[:, 5] <= 5)
                ).sum()
            )
            measured += len(desc)
    if measured != len(eligible):
        raise RuntimeError("Incorrect descriptor coverage")
    geometry = int((eligible.geometry == "ok").sum())
    counts = frame.partition.value_counts()
    info = dict(
        dataset=name,
        kind="binary" if SOURCES[name][2] else "regression",
        raw=labels.attrs["raw_rows"],
        records=len(frame),
        eligible=len(eligible),
        invalid=int(counts.get("invalid", 0)),
        unlabeled=int(counts.get("unlabeled", 0)),
        train=counts.train,
        validation=counts.validation,
        test=counts.test,
        tasks=labels.shape[1],
        scaffolds=eligible.scaffold.nunique(),
        geometry=geometry,
        all_four_cutoffs=passing,
        median_smiles=eligible.smiles.str.len().median(),
        max_smiles=eligible.smiles.str.len().max(),
    )
    detail = []
    for task in labels:
        for part, group in eligible.groupby("partition"):
            vals = labels.loc[group.index, task].dropna()
            detail.append(
                dict(
                    dataset=name,
                    task=task,
                    partition=part,
                    observed=len(vals),
                    missing=len(group) - len(vals),
                    mean=vals.mean(),
                    std=vals.std(),
                    min=vals.min(),
                    max=vals.max(),
                )
            )
    return info, detail


def main(wait=False):
    OUT.mkdir(exist_ok=True)
    result = []
    details = []
    for name in SOURCES:
        if wait:
            while not (CACHE / name / "ready").exists():
                time.sleep(10)
        info, rows = describe(name)
        print(name, info["eligible"], info["geometry"], flush=True)
        result.append(info)
        details.extend(rows)
    pd.DataFrame(result).to_csv(OUT / "data_audit.csv", index=False)
    pd.DataFrame(details).to_csv(OUT / "label_audit.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wait", action="store_true")
    main(p.parse_args().wait)
