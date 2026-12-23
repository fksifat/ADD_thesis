"""A single joint optimization across all observed labels and molecular views."""

import argparse, json, time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, r2_score
from .data import ROOT, BASE, SIZE
from .batches import batches, prepare_split
from .model import UnifiedTriBioNode
from .objective import targets, fit_statistics, objective, decode

OUT = BASE / "outputs" / "unified"


def atomic_save(obj, file):
    temp = file.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(file)


def state(file):
    return torch.load(file, weights_only=True, map_location="cpu")


def coverage(seen, parts, tag):
    expected = parts != "invalid" if tag == "all" else parts == tag
    if not np.array_equal(seen, expected.astype(int)):
        raise ValueError(f"Omissions or duplicate rows in {tag}")
    return int(expected.sum())


def train_epoch(model, opt, y, stats, parts, tag, epoch):
    model.train()
    rng = np.random.default_rng(42 + epoch)
    seen = np.zeros(len(parts), np.int32)
    total = 0.0
    start = time.monotonic()
    for i, (idx, batch) in enumerate(batches(parts, tag, rng)):
        np.add.at(seen, idx, 1)
        opt.zero_grad(set_to_none=True)
        raw, _ = model(batch)
        v = objective(raw, y[idx], stats)
        v.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        total += v.item() * len(idx)
        if i % 200 == 0:
            print(
                tag,
                epoch,
                "step",
                i,
                "rows",
                int(seen.sum()),
                "seconds",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    count = coverage(seen, parts, tag)
    return total / count, count


@torch.inference_mode()
def evaluate(model, y, stats, parts, tag):
    model.eval()
    seen = np.zeros(len(parts), np.int32)
    total = 0.0
    results = []
    for idx, b in batches(parts, tag):
        np.add.at(seen, idx, 1)
        logits, g = model(b)
        pred = decode(logits, stats)
        if not torch.isfinite(pred).all() or not torch.isfinite(g).all():
            raise ValueError("Nonfinite output")
        total += objective(logits, y[idx], stats).item() * len(idx)
        results.append((idx, pred.numpy(), g.numpy()))
    n = coverage(seen, parts, tag)
    return total / n, tuple(np.concatenate(z) for z in zip(*results))


def output_names(schema):
    return (
        schema["binary"]
        + schema["regression"]
        + [schema["category"] + "_" + c for c in schema["classes"]]
    )


def metrics(schema, y, pred, parts):
    cols = schema["binary"] + schema["regression"] + [schema["category"]]
    rows = []
    for j, col in enumerate(cols):
        mask = np.isfinite(y[:, j])
        t = y[mask, j].astype(float)
        x = pred[mask, j].astype(float)
        summary = dict(target=col, test=len(t))
        for group in ("train", "validation"):
            summary[group] = int(np.isfinite(parts[group][:, j]).sum())
        if col in schema["binary"]:
            summary.update(kind="binary", positives=int(t.sum()))
            if len(np.unique(t)) == 2:
                summary.update(
                    roc_auc=roc_auc_score(t, x),
                    average_precision=average_precision_score(t, x),
                )
        elif col == schema["category"]:
            summary.update(
                kind="multiclass",
                accuracy=(pred[mask, j:].argmax(1) == t).mean() if len(t) else None,
            )
        else:
            summary.update(kind="regression")
            if len(t):
                summary.update(
                    rmse=np.sqrt(np.mean((t - x) ** 2)),
                    mae=np.mean(abs(t - x)),
                    r2=r2_score(t, x) if np.ptp(t) > 0 else None,
                )
        rows.append(summary)
    return pd.DataFrame(rows)


def save_evaluation(schema, parts, raw, results):
    idx, pred, g = results
    details = metrics(
        schema, raw[idx], pred, {k: raw[parts == k] for k in ("train", "validation")}
    )
    details.to_csv(OUT / "metrics.csv", index=False)
    np.savez_compressed(
        ROOT / "test_predictions.npz",
        row_id=idx,
        prediction=pred,
        gate=g,
        labels=raw[idx],
        names=output_names(schema),
    )
    if not np.isfinite(pred).all() or not np.allclose(g.sum(1), 1, atol=1e-5):
        raise ValueError("Invalid prediction")
    return dict(
        test_rows=len(idx),
        mean_gate=g.mean(0).tolist(),
        mean_binary_auc=details.roc_auc.mean(),
        scored_binary=int(details.roc_auc.count()),
    )


def frozen_assets():
    folder = ROOT / "chemberta"
    # Keep a single portable checkpoint including the frozen language weights.
    weights = state(folder / "pytorch_model.bin")
    encoder = {
        k.removeprefix("roberta."): v
        for k, v in weights.items()
        if k.startswith("roberta.")
    }
    return dict(
        encoder=encoder,
        encoder_config=json.loads((folder / "config.json").read_text()),
        vocab=json.loads((folder / "tokenizer.json").read_text())["model"]["vocab"],
    )


def main(epochs=3):
    if epochs < 1:
        raise ValueError("Positive epoch budget required")
    OUT.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    schema = json.loads((ROOT / "schema.json").read_text())
    raw = np.load(ROOT / "labels.npy")
    if len(raw) != schema["rows"]:
        raise ValueError("Wrong input length")
    parts = prepare_split()
    y = targets(raw, schema)
    stats = fit_statistics(y[parts == "train"], schema)
    config = dict(outputs=len(output_names(schema)), width=48)
    model = UnifiedTriBioNode(**config)
    with torch.no_grad():
        model.output.bias.copy_(stats["bias"])
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    metadata = dict(
        schema=schema, model_config=config, stats=stats, epochs=epochs, seed=42
    )
    best = float("inf")
    history = []
    best_epoch = 0
    resume = ROOT / "resume.pt"
    if resume.exists():
        prev = state(resume)
        if prev["schema"] != schema or prev["epochs"] != epochs:
            raise ValueError("Different run in this directory")
        model.load_state_dict(prev["network"])
        opt.load_state_dict(prev["optimizer"])
        torch.set_rng_state(prev["rng"])
        history = prev["history"]
        best = prev["best"]
        best_epoch = prev["best_epoch"]
    for epoch in range(len(history) + 1, epochs + 1):
        opt.param_groups[0]["lr"] = 0.001 * (0.75 ** (epoch - 1))
        loss, count = train_epoch(model, opt, y, stats, parts, "train", epoch)
        val, _ = evaluate(model, y, stats, parts, "validation")
        if not np.isfinite(val):
            raise ValueError("Invalid validation loss")
        history.append(
            dict(
                epoch=epoch,
                phase="training",
                training_loss=loss,
                rows=count,
                validation_loss=val,
            )
        )
        print(history[-1], flush=True)
        if val < best:
            best = val
            best_epoch = epoch
            atomic_save(
                dict(
                    **metadata,
                    network=model.state_dict(),
                    validation=best,
                    epoch=epoch,
                    optimizer=opt.state_dict(),
                    rng=torch.get_rng_state(),
                ),
                ROOT / "selected.pt",
            )
        atomic_save(
            dict(
                **metadata,
                network=model.state_dict(),
                optimizer=opt.state_dict(),
                rng=torch.get_rng_state(),
                history=history,
                best=best,
                best_epoch=best_epoch,
            ),
            resume,
        )
    snap = state(ROOT / "selected.pt")
    model.load_state_dict(snap["network"])
    opt.load_state_dict(snap["optimizer"])
    torch.set_rng_state(snap["rng"])
    val, _ = evaluate(model, y, stats, parts, "validation")
    if not np.isclose(val, best, atol=1e-6):
        raise ValueError("Validation checkpoint mismatch")
    test, results = evaluate(model, y, stats, parts, "test")
    summary = save_evaluation(schema, parts, raw, results)
    print("Before final pass", summary, flush=True)
    # Continue the SAME model, at a reduced learning rate, using all eligible rows.
    opt.param_groups[0]["lr"] = 0.00025
    loss, count = train_epoch(model, opt, y, stats, parts, "all", epochs + 1)
    history.append(
        dict(
            epoch=epochs + 1,
            phase="all",
            training_loss=loss,
            rows=count,
            validation_loss=None,
        )
    )
    pd.DataFrame(history).to_csv(OUT / "history.csv", index=False)
    atomic_save(
        dict(
            **metadata,
            **frozen_assets(),
            network=model.state_dict(),
            rows=count,
            selected_epoch=best_epoch,
            all_data_passes=1,
        ),
        ROOT / "TriBioNode_unified.pt",
    )
    summary.update(
        schema=schema,
        selected_epoch=best_epoch,
        validation_loss=best,
        test_loss=test,
        partitions=pd.Series(parts).value_counts().to_dict(),
        final_training_rows=count,
        observed_labels=int(np.isfinite(raw[parts != "invalid"]).sum()),
        trainable_parameters=sum(p.numel() for p in model.parameters()),
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print("Complete", count, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    main(args.epochs)
