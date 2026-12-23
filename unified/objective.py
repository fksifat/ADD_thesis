"""Masked mixed-task objective. Normalize using only the development training partition."""

from collections import Counter
import torch
import torch.nn.functional as F


def targets(raw, schema):
    y = torch.as_tensor(raw, dtype=torch.float32).clone()
    j = len(schema["binary"]) + schema["regression"].index("QM9_A")
    # The original QM9 A field has extreme values. Invert this transform at prediction time.
    y[:, j] = y[:, j].log1p()
    return y


def fit_statistics(y, schema):
    binary, regression = schema["binary"], schema["regression"]
    p = len(binary)
    q = p + len(regression)
    counts = torch.isfinite(y).sum(0)
    if (counts == 0).any():
        raise ValueError("Training partition is missing entire targets")
    reg = y[:, p:q]
    mu = reg.nanmean(0)
    sigma = (reg - mu).square().nanmean(0).sqrt().clamp_min(1e-8)
    prior = torch.logit(y[:, :p].nanmean(0).clamp(1e-4, 1 - 1e-4))
    categories = y[:, -1]
    frequencies = torch.bincount(
        categories[torch.isfinite(categories)].long(), minlength=3
    )
    class_bias = (frequencies.float() / frequencies.sum()).clamp_min(1e-4).log()
    # Within a source share the loss budget across its endpoints. Give each
    # source equal total weight over an epoch despite different row counts.
    groups = [t.split("_", 1)[0] for t in binary + regression + [schema["category"]]]
    sizes = Counter(groups)
    weight = torch.tensor([len(y) / (len(sizes) * sizes[g]) for g in groups]) / counts
    return dict(
        mu=mu,
        sigma=sigma,
        weight=weight,
        counts=counts,
        bias=torch.cat([prior, torch.zeros(len(mu)), class_bias]),
        p=p,
        q=q,
        log_index=regression.index("QM9_A"),
    )


def objective(logits, y, stats):
    p, q = stats["p"], stats["q"]
    mask = torch.isfinite(y)
    safe = y.nan_to_num()
    binary = F.binary_cross_entropy_with_logits(
        logits[:, :p], safe[:, :p], reduction="none"
    )
    z = (safe[:, p:q] - stats["mu"]) / stats["sigma"]
    regression = F.smooth_l1_loss(logits[:, p:q], z, reduction="none")
    category = F.cross_entropy(logits[:, q:], safe[:, q].long(), reduction="none")
    values = torch.cat([binary, regression, category[:, None]], 1)
    return (values * stats["weight"] * mask).sum() / len(y)


def decode(logits, stats):
    p, q = stats["p"], stats["q"]
    reg = logits[:, p:q] * stats["sigma"] + stats["mu"]
    j = stats["log_index"]
    reg[:, j] = reg[:, j].expm1()
    return torch.cat([logits[:, :p].sigmoid(), reg, logits[:, q:].softmax(1)], 1)
