"""Use the single joint checkpoint for simultaneous classification and regression."""

import argparse
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from .data import ROOT
from .language import encode
from .graph import graph
from .geometry import conformer
from .batches import for_inference
from .model import UnifiedTriBioNode
from .objective import decode


def restore(path):
    from transformers import RobertaConfig, RobertaModel

    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    encoder = RobertaModel(
        RobertaConfig.from_dict(checkpoint["encoder_config"]), add_pooling_layer=False
    )
    weights = {
        k: v
        for k, v in checkpoint["encoder"].items()
        if k not in ("embeddings.position_ids", "embeddings.token_type_ids")
    }
    encoder.load_state_dict(weights, strict=True)
    network = UnifiedTriBioNode(**checkpoint["model_config"])
    network.load_state_dict(checkpoint["network"])
    return (
        network.eval(),
        (encoder.eval().requires_grad_(False), checkpoint["vocab"]),
        checkpoint,
    )


@torch.inference_mode()
def predict(strings, assets, draws=1):
    if draws < 1:
        raise ValueError("Use at least one pass")
    model, encoder, ck = assets
    schema = ck["schema"]
    names = schema["binary"] + schema["regression"]
    names = names + [schema["category"] + "_" + s for s in schema["classes"]]
    pred = np.full((len(strings), len(names)), np.nan)
    spread = pred.copy()
    gates = np.full((len(strings), 3), np.nan)
    states = []
    # Only the residual predictor uses dropout during uncertainty estimation.
    model.eval()
    model.residual.train(draws > 1)
    for start in range(0, len(strings), 64):
        rows = []
        coords = []
        idx = []
        for i, s in enumerate(strings[start : start + 64], start):
            m = Chem.MolFromSmiles(s)
            if m is None or not m.GetNumAtoms():
                states.append("invalid")
                continue
            rows.append(graph(m))
            state, xyz = conformer(m)
            coords.append(xyz)
            idx.append(i)
            states.append(state)
        if idx:
            z = encode([strings[i] for i in idx], encoder)
            b = for_inference(rows, coords, z)
            samples = []
            for _ in range(draws):
                logits, w = model(b)
                samples.append(decode(logits, ck["stats"]))
            p = torch.stack(samples)
            if not torch.isfinite(p).all():
                raise ValueError("Nonfinite prediction")
            pred[idx] = p.mean(0).numpy()
            if draws > 1:
                spread[idx] = p.std(0).numpy()
            gates[idx] = w.numpy()
    model.eval()
    values = dict(smiles=strings, geometry=states)
    for j, k in enumerate(names):
        values[k] = pred[:, j]
        if draws > 1:
            values[k + "_sd"] = spread[:, j]
    for alias, k in schema["aliases"].items():
        values[alias] = values[k]
        if draws > 1:
            values[alias + "_sd"] = values[k + "_sd"]
    labels = np.array(schema["classes"], dtype=object)[pred[:, -3:].argmax(1)]
    labels[~np.isfinite(pred[:, 0])] = None
    values[schema["category"]] = labels
    for j, k in enumerate(["sequence", "graph", "geometry"]):
        values["gate_" + k] = gates[:, j]
    return pd.DataFrame(values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("smiles", nargs="+")
    parser.add_argument("--checkpoint", default=ROOT / "TriBioNode_unified.pt")
    parser.add_argument("--draws", type=int, default=1)
    parser.add_argument("--output")
    args = parser.parse_args()
    torch.set_num_threads(1)
    df = predict(args.smiles, restore(args.checkpoint), args.draws)
    if args.output:
        df.to_csv(args.output, index=False)
    else:
        print(df.to_csv(index=False), end="")
