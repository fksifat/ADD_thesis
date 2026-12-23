"""Disjoint scaffold splits and bounded-memory batch preparation."""

from collections import defaultdict
import json
import pickle
import numpy as np
import pandas as pd
import torch
from benchmarks import CACHE, SOURCES, source, version
from tribionode import pack


def split(keys, tie_seed=None):
    groups = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)
    parts = [[], [], []]
    ordered = list(groups.values())
    # Classification sources can be ordered by label. Break size ties
    # independently of the source order while keeping scaffold families intact.
    if tie_seed is not None:
        np.random.default_rng(tie_seed).shuffle(ordered)
    for group in sorted(ordered, key=len, reverse=True):
        if len(parts[0]) + len(group) <= 0.8 * len(keys):
            parts[0].extend(group)
        elif len(parts[0]) + len(parts[1]) + len(group) <= 0.9 * len(keys):
            parts[1].extend(group)
        else:
            parts[2].extend(group)
    if not all(parts):
        raise ValueError("Too few independent scaffold groups for an evaluation")
    return [np.array(sorted(p)) for p in parts]


def blocks(name, count):
    # Only read locally produced feature caches.
    for lo in range(0, count, 256):
        with (CACHE / name / f"{lo:07}.pkl").open("rb") as f:
            rows = pickle.load(f)
        if len(rows) != min(256, count - lo):
            raise ValueError("Incomplete feature cache")
        yield lo, rows


def audit(name):
    strings, labels = source(name)
    path = CACHE / name
    if (path / "ready").read_text() != str(len(strings)) or json.loads(
        (path / "source.json").read_text()
    ) != version(name):
        raise ValueError(f"{name} requires fresh features")
    frame = pd.DataFrame(dict(row_id=np.arange(len(strings)), smiles=strings))
    keys = []
    status = []
    for _, rows in blocks(name, len(strings)):
        for r in rows:
            keys.append(None if r is None else r[0])
            status.append("invalid_smiles" if r is None else r[6])
    frame["scaffold"] = keys
    frame["geometry"] = status
    frame["observed"] = np.isfinite(labels.to_numpy()).sum(axis=1)
    frame["partition"] = np.where(frame.observed == 0, "unlabeled", "invalid")
    valid = np.flatnonzero(frame.scaffold.notna() & frame.observed.gt(0))
    for tag, ids in zip(
        ("train", "validation", "test"),
        split(frame.scaffold.iloc[valid].tolist(), 42 if SOURCES[name][2] else None),
    ):
        frame.loc[valid[ids], "partition"] = tag
    return frame, labels


class Batches:
    """Hold small benchmarks in RAM and stream large packed batches from disk."""

    def __init__(self, name, frame, path):
        self.data = defaultdict(list)
        self.disk = len(frame) > 60000
        self.path = path
        self.path.mkdir(exist_ok=True, parents=True)
        part = frame.partition.to_numpy()
        strings = frame.smiles.to_numpy()
        size = 64 if len(frame) < 5000 else 256
        pending = defaultdict(list)
        rng = np.random.default_rng(42)

        def flush(key, final):
            buf = pending[key]
            rng.shuffle(buf)
            while len(buf) >= size or (final and buf):
                batch = buf[-size:]
                del buf[-size:]
                idx, rows = zip(*batch)
                b = pack(strings[list(idx)], rows)
                b["id"] = torch.tensor(idx)
                if self.disk:
                    file = path / f"{key}-{len(self.data[key])}.pt"
                    torch.save(b, file)
                    self.data[key].append(file)
                else:
                    self.data[key].append(b)

        for lo, rows in blocks(name, len(frame)):
            for i, r in enumerate(rows, lo):
                if part[i] in ("train", "validation", "test"):
                    pending[part[i]].append((i, r))
            for key in pending:
                if len(pending[key]) >= 8192:
                    flush(key, False)
        for key in pending:
            flush(key, True)
        for tag in ("train", "validation", "test"):
            ids = np.concatenate([x["id"].numpy() for x in self.iterate(tag)])
            if not np.array_equal(np.sort(ids), np.flatnonzero(part == tag)):
                raise ValueError("Incomplete batch coverage")

    def iterate(self, tag, rng=None):
        items = list(self.data[tag]) if tag != "all" else sum(self.data.values(), [])
        if rng is not None:
            rng.shuffle(items)
        for x in items:
            yield torch.load(x, weights_only=True) if self.disk else x
