"""Full-size RDKit atom and BRICS motif graphs, packed in bounded batches."""

import json, time
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from .data import ROOT, SIZE

ELEMENTS = [
    6,
    7,
    8,
    16,
    9,
    15,
    17,
    35,
    53,
    5,
    14,
    1,
    11,
    19,
    12,
    20,
    26,
    30,
    29,
    34,
    33,
    13,
    3,
    50,
    80,
    82,
    27,
    28,
    25,
    24,
    47,
    46,
    78,
    79,
    22,
    42,
]
ATOM = {z: i for i, z in enumerate(ELEMENTS)}
DIMS = (37, 7, 7, 7, 5, 4)
HYB = {
    int(h): i
    for i, h in enumerate(
        (
            Chem.HybridizationType.S,
            Chem.HybridizationType.SP,
            Chem.HybridizationType.SP2,
            Chem.HybridizationType.SP3,
            Chem.HybridizationType.SP3D,
            Chem.HybridizationType.SP3D2,
        )
    )
}


def graph(m):
    n = m.GetNumAtoms()
    broken = Chem.FragmentOnBRICSBonds(m)
    parts = Chem.GetMolFrags(broken)
    membership = np.empty(n, np.int32)
    for g, part in enumerate(parts):
        for a in part:
            if a < n:
                membership[a] = g
    joint = np.zeros((n, 8), np.uint8)
    # BRICS attachment, ring substitution, five/six-membered ring, ortho/meta/para, fused site.
    for i in range(n, broken.GetNumAtoms()):
        joint[broken.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx(), 0] = 1
    visited = set()
    for ring in m.GetRingInfo().AtomRings():
        members = set(ring)
        sites = []
        for i, a in enumerate(ring):
            if a in visited:
                joint[a, 7] = 1
            visited.add(a)
            if len(ring) in (5, 6):
                joint[a, len(ring) - 3] = 1
            if any(
                v.GetIdx() not in members for v in m.GetAtomWithIdx(a).GetNeighbors()
            ):
                joint[a, 1] = 1
                sites.append(i)
        if len(ring) == 6 and all(m.GetAtomWithIdx(a).GetIsAromatic() for a in ring):
            for i in sites:
                for j in sites:
                    if i != j:
                        joint[ring[i], 3 + min(abs(i - j), 6 - abs(i - j))] = 1
    atoms = np.array(
        [
            [
                ATOM.get(a.GetAtomicNum(), 36),
                min(a.GetDegree(), 6),
                min(6, max(0, a.GetFormalCharge() + 3)),
                HYB.get(int(a.GetHybridization()), 6),
                min(a.GetTotalNumHs(), 4),
                min(int(a.GetChiralTag()), 3),
                a.GetIsAromatic(),
                a.IsInRing(),
                a.GetAtomicNum(),
                min(a.GetTotalValence(), 255),
            ]
            for a in m.GetAtoms()
        ],
        np.uint8,
    )
    bonds = np.array(
        [
            (b.GetBeginAtomIdx(), b.GetEndAtomIdx(), round(2 * b.GetBondTypeAsDouble()))
            for b in m.GetBonds()
        ],
        dtype=np.int32,
    ).reshape(-1, 3)
    return np.column_stack([atoms, joint]), bonds, membership, len(parts)


def pack(rows):
    atoms, edges, groups, counts = zip(*rows)
    return dict(
        atoms=np.concatenate(atoms),
        bonds=np.concatenate(edges),
        group=np.concatenate(groups),
        na=np.array(list(map(len, atoms)), np.int32),
        ne=np.array(list(map(len, edges)), np.int32),
        ng=np.array(counts, np.int32),
    )


def main():
    RDLogger.DisableLog("rdApp.*")
    folder = ROOT / "graph"
    folder.mkdir(exist_ok=True)
    smiles = pd.read_csv(ROOT / "molecules.csv", keep_default_na=False).smiles.tolist()
    start = time.monotonic()
    for k in range(0, len(smiles), SIZE):
        file = folder / f"{k}.npz"
        if file.exists():
            continue
        rows = []
        keys = []
        valid = []
        for s in smiles[k : k + SIZE]:
            m = Chem.MolFromSmiles(s)
            if m is None or not m.GetNumAtoms():
                keys.append(None)
                continue
            valid.append(len(keys))
            keys.append(
                MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
            )
            rows.append(graph(m))
        tmp = file.with_suffix(".tmp.npz")
        np.savez(tmp, **pack(rows), scaffolds=json.dumps(keys), valid=np.array(valid))
        tmp.replace(file)
        if k % (20 * SIZE) == 0 or k + SIZE >= len(smiles):
            print(
                len(keys) + k,
                len(smiles),
                round(time.monotonic() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    main()
