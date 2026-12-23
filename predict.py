"""Load a trained checkpoint and preserve source row IDs during inference."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from benchmarks import features
from tribionode import TriBioNode, pack


def load(path):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    model = TriBioNode(**saved["config"]["model"])
    model.load_state_dict(saved["state"])
    return model.eval(), saved


@torch.inference_mode()
def infer(model, saved, strings, rows):
    cfg = saved["config"]
    p, _, gates, _, _, h = model(pack(strings, rows))
    p = p.sigmoid() if cfg["binary"] else p * saved["std"] + saved["mean"]
    if cfg.get("target_transform") == "log1p":
        p = p.expm1()
    if not torch.isfinite(p).all():
        raise ValueError("Nonfinite prediction")
    return p.numpy(), gates.numpy(), h.numpy()


def predict(checkpoint, strings):
    model, saved = load(checkpoint)
    columns = ["pred_" + x for x in saved["config"]["tasks"]] + [
        "gate_1",
        "gate_2",
        "gate_3",
    ]
    scores = np.full((len(strings), len(columns)), np.nan)
    status = []
    for start in range(0, len(strings), 128):
        valid = []
        rows = []
        for i, s in enumerate(strings[start : start + 128], start):
            row = features(s)
            status.append("invalid_smiles" if row is None else row[6])
            if row is not None:
                rows.append(row)
                valid.append(i)
        if valid:
            p, g, _ = infer(model, saved, [strings[i] for i in valid], rows)
            scores[valid] = np.concatenate([p, g], axis=1)
    result = pd.DataFrame(
        dict(row_id=np.arange(len(strings)), smiles=strings, geometry=status)
    )
    return pd.concat([result, pd.DataFrame(scores, columns=columns)], axis=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("smiles", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(predict(args.checkpoint, args.smiles).to_csv(index=False), end="")
