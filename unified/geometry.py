"""ETKDGv3 and MMFF94. Keep unsuccessful embeddings as explicit unavailable views."""

import argparse
import time
from multiprocessing import Pool
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from .data import ROOT, SIZE


def conformer(mol):
    n = mol.GetNumAtoms()
    missing = np.empty((0, 3), dtype=np.float32)
    if n < 2 or len(Chem.GetMolFrags(mol)) != 1:
        return "single_or_disconnected", missing
    if n > 150:
        return "oversize", missing
    if not AllChem.MMFFHasAllMoleculeParams(mol):
        return "no_mmff_params", missing
    p = AllChem.ETKDGv3()
    p.randomSeed = 42
    p.maxIterations = 3
    p.optimizerForceTol = 0.01
    p.timeout = 5
    try:
        if AllChem.EmbedMolecule(mol, p) < 0:
            return "embedding_failure", missing
        status = AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94", maxIters=50)
        xyz = mol.GetConformer().GetPositions().astype(np.float32)
        if status < 0 or not np.isfinite(xyz).all():
            return "optimization_failure", missing
        return ("converged" if status == 0 else "iteration_limit"), xyz
    except (ValueError, RuntimeError):
        return "rdkit_error", missing


def compute(item):
    start, strings = item
    path = ROOT / "coordinates" / f"{start}.npz"
    if not path.exists():
        states = []
        coords = []
        for s in strings:
            mol = Chem.MolFromSmiles(s)
            if not mol or not mol.GetNumAtoms():
                state, x = "invalid", np.empty((0, 3), np.float32)
            else:
                state, x = conformer(mol)
            states.append(state)
            coords.append(x)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            state=np.array(states, dtype="S28"),
            xyz=np.concatenate(coords),
            lengths=np.array([len(x) for x in coords], np.int32),
        )
        tmp.replace(path)
    return len(strings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    smiles = pd.read_csv(ROOT / "molecules.csv", keep_default_na=False).smiles.tolist()
    (ROOT / "coordinates").mkdir(exist_ok=True)
    t = time.monotonic()
    count = 0
    with Pool(args.jobs) as pool:
        for i, n in enumerate(
            pool.imap_unordered(
                compute,
                ((j, smiles[j : j + SIZE]) for j in range(0, len(smiles), SIZE)),
            )
        ):
            count += n
            if i % 10 == 0 or count == len(smiles):
                print(count, len(smiles), round(time.monotonic() - t, 1), flush=True)
