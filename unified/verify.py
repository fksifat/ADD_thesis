"""Check the pre-refit test snapshot, all-row coverage and the portable final checkpoint."""

import json, hashlib
import numpy as np
import pandas as pd
import torch
from .data import ROOT, BASE, SIZE
from .batches import load_block, assemble
from .train import state, evaluate, OUT, metrics, output_names
from .objective import targets, decode
from .model import UnifiedTriBioNode
from .predict import restore, predict
from .language import encode


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    selected = state(ROOT / "selected.pt")
    report = json.loads((OUT / "summary.json").read_text())
    schema = selected["schema"]
    for name in ("classification", "regression"):
        file = BASE / "dataset" / f"{name}_combined.csv"
        with file.open("rb") as f:
            assert (
                hashlib.file_digest(f, "sha256").hexdigest()
                == schema[name + "_source"]["sha256"]
            )
    raw = np.load(ROOT / "labels.npy")
    parts = np.load(ROOT / "partition.npy")
    frame = pd.read_csv(ROOT / "rows.csv.gz", keep_default_na=False)
    assert frame.smiles.is_unique and len(frame) == schema["rows"] == len(raw)
    assert np.array_equal(frame.row_id, np.arange(len(frame)))
    assert np.array_equal(frame.partition, parts)
    eligible = frame.partition != "invalid"
    assert frame[eligible].groupby("scaffold").partition.nunique().max() == 1
    assert np.isfinite(raw[eligible]).any(1).all()
    hist = pd.read_csv(OUT / "history.csv")
    assert (
        hist.loc[hist.phase == "training", "rows"] == (parts == "train").sum()
    ).all()
    assert hist.iloc[-1].phase == "all" and hist.iloc[-1].rows == eligible.sum()
    assert selected["epoch"] == int(hist.loc[hist.validation_loss.idxmin(), "epoch"])
    model = UnifiedTriBioNode(**selected["model_config"])
    model.load_state_dict(selected["network"])
    test, (idx, pred, g) = evaluate(
        model, targets(raw, schema), selected["stats"], parts, "test"
    )
    np.testing.assert_allclose(test, report["test_loss"], rtol=1e-5)
    with np.load(ROOT / "test_predictions.npz") as saved:
        np.testing.assert_array_equal(idx, saved["row_id"])
        np.testing.assert_array_equal(saved["names"], output_names(schema))
        np.testing.assert_allclose(saved["labels"], raw[idx], equal_nan=True)
        np.testing.assert_allclose(saved["prediction"], pred, rtol=1e-4, atol=2e-5)
        np.testing.assert_allclose(saved["gate"], g, rtol=1e-4, atol=2e-5)
    no_geom = ~frame.geometry.iloc[idx].isin(["iteration_limit", "converged"])
    assert np.all(g[no_geom.values, 2] == 0)
    calc = metrics(
        schema, raw[idx], pred, {t: raw[parts == t] for t in ("train", "validation")}
    )
    pd.testing.assert_frame_equal(
        calc, pd.read_csv(OUT / "metrics.csv"), check_dtype=False, rtol=1e-4, atol=2e-5
    )
    print("Verified held-out rows", len(idx), flush=True)
    file = ROOT / "TriBioNode_unified.pt"
    final, encoder, ck = restore(file)
    assert (
        ck["rows"] == eligible.sum()
        and ck["schema"] == schema
        and ck["all_data_passes"] == 1
    )
    assert all(torch.isfinite(p).all() for p in final.parameters())
    rows, graphs, geo, z, nb = load_block(0)
    ids = np.arange(8)
    sample = frame.smiles.iloc[rows[ids]].tolist()
    np.testing.assert_allclose(encode(sample, encoder), z[ids], rtol=0.003, atol=0.001)
    direct = decode(final(assemble(graphs, geo, z, ids, nb))[0], ck["stats"]).numpy()
    fresh = predict(sample, (final, encoder, ck))
    np.testing.assert_allclose(
        fresh[output_names(schema)].values, direct, rtol=0.003, atol=0.01
    )
    uncertainty = predict(sample, (final, encoder, ck), draws=5)
    assert (uncertainty.filter(regex="_sd$").to_numpy() > 0).any()
    for alias, name in schema["aliases"].items():
        np.testing.assert_array_equal(fresh[alias], fresh[name])
    fresh.to_csv(OUT / "example_predictions.csv", index=False)
    audit = dict(
        checked_test_rows=len(idx),
        training_rows=int(eligible.sum()),
        shared_scaffolds=0,
        sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        geometry=frame.geometry.value_counts().to_dict(),
        fresh_inference_rows=len(sample),
    )
    (OUT / "verification.json").write_text(json.dumps(audit, indent=2))
    print(audit)


if __name__ == "__main__":
    main()
