"""Ragged batch representation shared by training and single-model inference."""

import json
import os
import numpy as np
import pandas as pd
import torch
from .data import ROOT, SIZE
from .graph import pack

K = 5


def starts(counts):
    return counts.cumsum() - counts


def nearest(xyz, counts):
    """Five closest other atoms per atom, excluding padding and missing views."""
    edges = []
    off = starts(counts)
    for n in np.unique(counts):
        if n < 2:
            continue
        ids = off[counts == n, None] + np.arange(n)
        pos = xyz[ids]
        d = ((pos[:, :, None, :] - pos[:, None, :, :]) ** 2).sum(-1)
        d[:, np.arange(n), np.arange(n)] = np.inf
        k = min(K, n - 1)
        j = d.argpartition(k - 1, axis=-1)[:, :, :k]
        i = np.broadcast_to(np.arange(n)[None, :, None], j.shape)
        edges.append(
            np.stack([i + ids[:, :1, None], j + ids[:, :1, None]], -1).reshape(-1, 2)
        )
    return (
        np.concatenate(edges).astype(np.int64) if edges else np.empty((0, 2), np.int64)
    )


def expand(counts):
    return np.repeat(np.arange(len(counts)), counts)


def select(counts, idx):
    length = counts[idx]
    return np.arange(length.sum()) + np.repeat(
        starts(counts)[idx] - starts(length), length
    )


def assemble(g, geo, z, idx, neighbors=None):
    """Local indices refer to valid graph rows. Never combine atoms of different molecules."""
    na, ng, ne = g["na"], g["ng"], g["ne"]
    atom_idx = select(na, idx)
    edge_idx = select(ne, idx)
    owner = expand(na[idx])
    motif_owner = expand(ng[idx])
    group = g["group"][atom_idx] + np.repeat(starts(ng[idx]), na[idx])
    edge = g["bonds"][edge_idx].astype(np.int64)
    edge[:, :2] += np.repeat(starts(na[idx]), ne[idx])[:, None]
    nc = geo["lengths"]
    if not np.all((nc == 0) | (na == nc)):
        raise ValueError("Geometry does not match the graph")
    xyz = geo["xyz"][select(nc, idx)]
    geo_idx = select(na[idx], np.flatnonzero(nc[idx]))
    if neighbors is None:
        spatial = nearest(xyz, nc[idx])
    else:
        remap = np.full(len(geo["xyz"]), -1, np.int64)
        remap[select(nc, idx)] = np.arange(len(xyz))
        spatial = remap[neighbors]
        spatial = spatial[spatial[:, 0] >= 0]
    batch = dict(
        atom=g["atoms"][atom_idx],
        owner=owner,
        bonds=edge,
        group=group,
        motif_owner=motif_owner,
        slot=np.arange(len(motif_owner)) - starts(ng[idx])[motif_owner],
        xyz=xyz,
        geo_idx=geo_idx,
        spatial=spatial,
        available=nc[idx] > 0,
        language=z[idx].astype(np.float32),
    )
    return {k: torch.from_numpy(v) for k, v in batch.items()}


def for_inference(rows, coords, z):
    return assemble(
        pack(rows),
        dict(xyz=np.concatenate(coords), lengths=np.array([len(x) for x in coords])),
        z,
        np.arange(len(z)),
    )


def load_block(k):
    with np.load(ROOT / "graph" / f"{k}.npz") as f:
        valid = f["valid"]
        g = {name: f[name] for name in ("atoms", "na", "ne", "ng", "group", "bonds")}
    with np.load(ROOT / "coordinates" / f"{k}.npz") as f:
        if not np.array_equal(valid, np.flatnonzero(f["state"] != b"invalid")):
            raise ValueError("Graph/geometry validity mismatch")
        geo = dict(lengths=f["lengths"][valid], xyz=f["xyz"])
    offset = k % (12 * SIZE)
    z = np.load(ROOT / "language" / f"{k - offset}.npy", mmap_mode="r")[offset + valid]
    cache = ROOT / "neighbors"
    cache.mkdir(exist_ok=True)
    path = cache / f"{k}.npy"
    if not path.exists():
        nb = nearest(geo["xyz"], geo["lengths"]).astype(np.int32)
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npy")
        np.save(tmp, nb)
        tmp.replace(path)
    else:
        nb = np.load(path)
    return valid + k, g, geo, z, nb


def batches(parts, tag, rng=None):
    ids = np.arange(0, len(parts), SIZE)
    if rng is not None:
        rng.shuffle(ids)
    for k in ids:
        rows, g, geo, z, nb = load_block(k)
        idx = (
            np.flatnonzero(parts[rows] == tag) if tag != "all" else np.arange(len(rows))
        )
        if len(idx):
            yield rows[idx], assemble(g, geo, z, idx, nb)


def split(keys):
    """Assign whole global frameworks, including any shared across the two input files."""
    from collections import defaultdict

    groups = defaultdict(list)
    for i, s in enumerate(keys):
        if s is not None:
            groups[s].append(i)
    parts = np.full(len(keys), "invalid", dtype="U10")
    n = sum(map(len, groups.values()))
    # Large framework families stay in train. Randomize smaller families independently
    # of source-file and label order. Give each held-out partition a 10 percent budget.
    candidates = [rows for rows in groups.values() if len(rows) <= n * 0.005]
    np.random.default_rng(42).shuffle(candidates)
    for group in groups.values():
        parts[group] = "train"
    remaining = [round(n * 0.10)] * 2
    for group in candidates:
        j = 0 if remaining[0] >= remaining[1] else 1
        if len(group) <= remaining[j]:
            parts[group] = ("validation", "test")[j]
            remaining[j] -= len(group)
    if any(remaining):
        raise ValueError("Not enough independent scaffolds")
    return parts


def prepare_split():
    df = pd.read_csv(ROOT / "molecules.csv", keep_default_na=False)
    keys = []
    status = []
    for k in range(0, len(df), SIZE):
        with np.load(ROOT / "graph" / f"{k}.npz") as f:
            keys.extend(json.loads(f["scaffolds"].item()))
        with np.load(ROOT / "coordinates" / f"{k}.npz") as f:
            status.extend(f["state"].astype(str))
    parts = split(keys)
    df["scaffold"] = keys
    df["geometry"] = status
    df["partition"] = parts
    assert df.groupby("scaffold").partition.nunique().max() == 1
    assert ((df.geometry == "invalid") == (df.partition == "invalid")).all()
    df.to_csv(
        ROOT / "rows.csv.gz",
        index_label="row_id",
        compression={"method": "gzip", "compresslevel": 1},
    )
    np.save(ROOT / "partition.npy", parts)
    print(df.partition.value_counts(), df.geometry.value_counts(), flush=True)
    return parts


if __name__ == "__main__":
    prepare_split()
