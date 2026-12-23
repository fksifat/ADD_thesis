"""Full benchmark training, held-out evaluation, and separate all-row refitting."""

import argparse
import copy
import hashlib
import json
import tempfile
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, r2_score
from benchmarks import ROOT, CACHE, SOURCES, version, prepare
from training_data import audit, Batches
from tribionode import TriBioNode, loss


def metrics(y, p, binary):
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite prediction")
    ok = np.isfinite(y)
    y, p = y[ok], p[ok]
    out = dict(n=len(y))
    if binary:
        both = len(np.unique(y)) == 2
        out.update(
            auc=roc_auc_score(y, p) if both else None,
            ap=average_precision_score(y, p) if both else None,
        )
    else:
        out.update(
            rmse=np.sqrt(np.mean((y - p) ** 2)) if len(y) else None,
            mae=np.mean(abs(y - p)) if len(y) else None,
            r2=r2_score(y, p) if len(y) > 1 and np.ptp(y) > 0 else None,
        )
    return out


def scale(y, binary):
    if binary:
        return torch.zeros(y.shape[1]), torch.ones(y.shape[1])
    if not torch.isfinite(y).any(0).all():
        raise ValueError("Training split has an entirely missing endpoint")
    mean = y.nanmean(0)
    std = (y - mean).square().nanmean(0).sqrt()
    return mean, torch.where(std > 1e-8, std, 1.0)


@torch.inference_mode()
def predict(model, batches, tag, binary, mean, std):
    model.eval()
    output = []
    for batch in batches.iterate(tag):
        p, _, g, _, _, h = model(batch)
        pred = p.sigmoid() if binary else p * std + mean
        output.append((batch["id"], pred, g, h))
    return tuple(torch.cat(values) for values in zip(*output))


def validation(model, batches, binary, y, mean, std):
    ids, p, _, _ = predict(model, batches, "validation", binary, mean, std)
    truth = y[ids]
    if not torch.isfinite(p).all():
        raise ValueError("Nonfinite validation output")
    valid = torch.isfinite(truth)
    if binary:
        return torch.nn.functional.binary_cross_entropy(p[valid], truth[valid]).item()
    return (((p - truth) / std).square().nanmean(0).sqrt().nanmean()).item()


def fit(batches, y, idx, config, tag, epochs, seed, folder):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    binary = config["binary"]
    model = TriBioNode(**config["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
    mean, std = scale(y[idx], binary)
    target = (y - mean) / std
    history = []
    best = float("inf")
    saved = None
    for epoch in range(1, epochs + 1):
        model.train()
        total = seen = 0
        for b in batches.iterate(tag, rng):
            optimizer.zero_grad(set_to_none=True)
            value = loss(model(b), target[b["id"]], binary, model.variant)
            value.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 2, error_if_nonfinite=True
            )
            optimizer.step()
            total += value.item() * len(b["id"])
            seen += len(b["id"])
        if seen != len(idx):
            raise ValueError("Row coverage mismatch")
        score = (
            validation(model, batches, binary, y, mean, std) if tag == "train" else None
        )
        history.append(
            dict(epoch=epoch, loss=total / seen, validation=score, rows=seen)
        )
        print(
            config["name"],
            model.variant,
            seed,
            tag,
            epoch,
            seen,
            round(total / seen, 5),
            score,
            flush=True,
        )
        if score is None or score < best:
            best = score
            saved = dict(
                config=config,
                epoch=epoch,
                state=copy.deepcopy(model.state_dict()),
                seed=seed,
                mean=mean,
                std=std,
                partition=tag,
                rows=seen,
                validation=score,
            )
        if score is not None and epoch - saved["epoch"] >= 5:
            break
    file = folder / ("evaluation.pt" if tag == "train" else "full.pt")
    torch.save(saved, file)
    check = torch.load(file, map_location="cpu", weights_only=True)
    model.load_state_dict(check["state"])
    if tag == "train" and not np.isclose(
        validation(model, batches, binary, y, mean, std), best, atol=1e-6
    ):
        raise ValueError("Checkpoint validation mismatch")
    pd.DataFrame(history).to_csv(folder / f"{tag}_history.csv", index=False)
    return model, mean, std, saved["epoch"]


def run(name, args):
    while not (CACHE / name / "ready").exists():
        if not args.wait:
            raise ValueError(f"Prepare {name} first")
        time.sleep(5)
    binary = SOURCES[name][2]
    frame, labels = audit(name)
    y = torch.tensor(labels.to_numpy(dtype=np.float32))
    train = np.flatnonzero(frame.partition == "train")
    eligible = np.flatnonzero(frame.partition.isin(["train", "validation", "test"]))
    root = args.output / name
    root.mkdir(exist_ok=True, parents=True)
    frame.to_csv(root / "rows.csv.gz", index=False)
    base = dict(
        name=name,
        binary=binary,
        tasks=list(labels.columns),
        source=version(name),
        python_code={
            p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
            for p in ("training_data.py", "tribionode.py", "train_and_save_model.py")
        },
        torch=str(torch.__version__),
        raw_rows=labels.attrs["raw_rows"],
        records=len(frame),
        eligible=len(eligible),
        scaffolds=frame.scaffold.iloc[eligible].nunique(),
        counts=frame.partition.value_counts().to_dict(),
        geometry=frame.geometry.value_counts().to_dict(),
    )
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        batches = Batches(name, frame, Path(tmp))
        for variant in args.variants:
            for seed in args.seeds:
                folder = root / f"{variant}-{seed}"
                folder.mkdir(exist_ok=True)
                epochs = args.epochs or (
                    20
                    if len(frame) < 5000
                    else 10
                    if len(frame) < 20000
                    else 6
                    if len(frame) < 60000
                    else 4
                )
                config = dict(
                    **base,
                    refit=variant == "full" and not args.evaluation_only,
                    split_tie_seed=42 if binary else None,
                    model=dict(tasks=len(labels.columns), variant=variant),
                    max_epochs=epochs,
                )
                done = folder / "result.json"
                if done.exists():
                    if json.loads(done.read_text())["config"] != config:
                        raise ValueError(
                            f"Configuration changed. Choose a new output folder for {name}."
                        )
                    continue
                model, mean, std, best = fit(
                    batches, y, train, config, "train", epochs, seed, folder
                )
                ids, p, g, h = predict(model, batches, "test", binary, mean, std)
                idx = ids.numpy()
                export = frame.iloc[idx][["row_id", "smiles", "geometry"]].copy()
                result = []
                for j, col in enumerate(labels.columns):
                    t = y[idx, j].numpy()
                    pred = p[:, j].numpy()
                    export["true_" + col] = t
                    export["pred_" + col] = pred
                    result.append(dict(task=col, **metrics(t, pred, binary)))
                for j in range(3):
                    export[f"gate_{j + 1}"] = g[:, j].numpy()
                export.to_csv(folder / "test.csv.gz", index=False)
                np.savez_compressed(
                    folder / "embedding.npz", row_id=idx, fused=h.numpy()
                )
                refit = config["refit"]
                if refit:
                    fit(batches, y, eligible, config, "all", best, seed, folder)
                report = dict(
                    config=config,
                    seed=seed,
                    best_epoch=best,
                    full_refit=refit,
                    parameters=sum(p.numel() for p in model.parameters()),
                    gate=g.mean(0).tolist(),
                    metrics=result,
                )
                stage = done.with_suffix(".tmp")
                stage.write_text(
                    json.dumps(report, indent=2, allow_nan=False, default=float)
                )
                stage.replace(done)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", default=list(SOURCES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--epochs", type=int)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=["full", "graph", "sequence", "geometry", "uniform", "no_alignment"],
        default=["full"],
    )
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "suite")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--evaluation-only", action="store_true")
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Wait for a separately running cache builder",
    )
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.epochs is not None and args.epochs < 1:
        parser.error("Epochs must be positive")
    if not args.wait:
        missing = [n for n in args.names if not (CACHE / n / "ready").exists()]
        if missing:
            prepare(missing, 5)
    for name in args.names:
        run(name, args)


if __name__ == "__main__":
    main()
