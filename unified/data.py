"""Verified loading and exact-SMILES outer join of the two combined CSVs."""

import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / "runs" / "unified"
SIZE = 256
CATEGORIES = ["CI", "CM", "CA"]
CATEGORY = "HIV_activity_category"


def load_table(path):
    # Work in binary mode to verify the repeated block byte for byte.
    with path.open("rb") as f:
        header = f.readline()
        first = hashlib.sha256()
        count = 0
        for row in f:
            if row == header:
                second = hashlib.sha256()
                for other in f:
                    second.update(other)
                if first.digest() != second.digest():
                    raise ValueError(f"Different data after embedded header in {path}")
                repeated = True
                break
            first.update(row)
            count += 1
        else:
            repeated = False
    df = pd.read_csv(path, nrows=count, low_memory=False)
    if len(df) != count or not df.smiles.is_unique or df.smiles.isna().any():
        raise ValueError(
            "Unexpected row shape or duplicate molecule within combined table"
        )
    return df.set_index("smiles").iloc[:, 24:], dict(
        rows=len(df),
        repeated=repeated,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def prepare():
    ROOT.mkdir(exist_ok=True, parents=True)
    c, cm = load_table(BASE / "dataset/classification_combined.csv")
    r, rm = load_table(BASE / "dataset/regression_combined.csv")
    aliases = {
        k: k[:-2]
        for k in r
        if k.startswith("QM8_") and k.endswith("_2") and r[k].equals(r[k[:-2]])
    }
    binary = [k for k in c if k not in ("BACE_pIC50", CATEGORY)]
    regression = ["BACE_pIC50"] + [k for k in r if k not in aliases]
    if set(c[CATEGORY].dropna()) != set(CATEGORIES):
        raise ValueError("Unexpected category code")
    c[CATEGORY] = c[CATEGORY].map(dict(zip(CATEGORIES, range(3))))
    joined = c.join(r, how="outer", validate="one_to_one")
    both = len(c) + len(r) - len(joined)
    columns = binary + regression + [CATEGORY]
    y = joined[columns].to_numpy(np.float32)
    if (
        not np.isin(y[:, : len(binary)][np.isfinite(y[:, : len(binary)])], [0, 1]).all()
        or np.isinf(y).any()
    ):
        raise ValueError("Malformed targets")
    meta = dict(
        classification_source=cm,
        regression_source=rm,
        overlap=both,
        rows=len(y),
        binary=binary,
        regression=regression,
        category=CATEGORY,
        classes=CATEGORIES,
        aliases=aliases,
    )
    path = ROOT / "schema.json"
    if path.exists() and json.loads(path.read_text()) != meta:
        raise RuntimeError("Data changed. Move runs/unified aside before rebuilding.")
    order = np.random.default_rng(42).permutation(len(joined))
    np.save(ROOT / "labels.npy", y[order])
    pd.Series(joined.index[order], name="smiles").to_csv(
        ROOT / "molecules.csv", index=False
    )
    path.write_text(json.dumps(meta, indent=2))
    print(
        "Rows",
        len(y),
        "overlap",
        both,
        "targets",
        len(columns),
        "no labels",
        (~np.isfinite(y).any(1)).sum(),
    )


if __name__ == "__main__":
    prepare()
