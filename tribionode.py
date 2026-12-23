"""Ragged three-view network. All rows retain their original IDs."""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def pack(strings, rows):
    """Pack complete molecules without padding, atom limits or a dense pair tensor."""
    _, fps, atoms, bonds, groups, desc, status, xyz = zip(*rows)
    n = np.array([len(a) for a in atoms])
    ng = np.array([g.max() + 1 for g in groups])
    starts = n.cumsum() - n
    nb = [len(b) for b in bonds]
    edges = np.concatenate(bonds).astype(np.int64)
    edges[:, :2] += np.repeat(starts, nb)[:, None]
    group = np.concatenate(groups) + np.repeat(ng.cumsum() - ng, n)
    a = np.concatenate(atoms).astype(np.float32)
    # Full sequence with boundary tokens. Hash each ordered character triple.
    seq = [b"^" + s.encode() + b"$" for s in strings]
    chars = np.frombuffer(b"".join(seq), np.uint8).astype(np.int64)
    lens = np.array([len(s) for s in seq])
    idx = np.arange(len(chars))
    ends = lens.cumsum()
    keep = np.ones(len(chars), bool)
    keep[ends - 1] = False
    keep[ends - lens] = False
    i = idx[keep]
    tok = (chars[i - 1] * 65537 + chars[i] * 257 + chars[i + 1]) % 4096
    obj = dict(
        tokens=tok,
        offsets=np.cumsum(lens - 2) - (lens - 2),
        atom=a,
        edge=edges,
        motif=group,
        motif_owner=np.repeat(np.arange(len(n)), ng),
        owner=np.repeat(np.arange(len(n)), n),
        desc=np.stack(desc),
        fp=np.stack(fps),
        xyz=np.concatenate(xyz),
        geom=np.array([s == "ok" for s in status]),
    )
    return {k: torch.from_numpy(v) for k, v in obj.items()}


def pool(x, owner, size):
    totals = x.new_zeros(size, x.shape[1]).index_add_(0, owner, x)
    return totals / torch.bincount(owner, minlength=size).clamp_min(1)[:, None]


class Spatial(nn.Module):
    """Equivariant atom-to-centroid displacement, followed by invariant readout."""

    def __init__(self):
        super().__init__()
        self.shift = nn.Sequential(
            nn.Linear(17, 16), nn.SiLU(), nn.Linear(16, 1), nn.Tanh()
        )
        self.read = nn.Sequential(nn.Linear(24, 24), nn.SiLU(), nn.Linear(24, 24))
        self.register_buffer("centers", torch.arange(8).float())

    def forward(self, h, x, owner, size):
        x = x - pool(x, owner, size)[owner]
        distance = x.norm(dim=1, keepdim=True)
        weight = self.shift(torch.cat((h, distance), 1))
        x = x + 0.3 * weight * x
        x = x - pool(x, owner, size)[owner]
        radial = torch.exp(-0.5 * (x.norm(dim=1, keepdim=True) - self.centers).square())
        return pool(self.read(torch.cat((h, radial), 1)), owner, size)


class TriBioNode(nn.Module):
    def __init__(self, tasks, width=48, variant="full"):
        super().__init__()
        self.variant = variant
        self.seq = nn.EmbeddingBag(4096, width, mode="mean")
        self.atom = nn.Embedding(119, 9)
        self.message = nn.Linear(16, 16)
        self.motif = nn.Linear(16, 16)
        self.graph = nn.Linear(16 + 16 + 1024 + 10, width)
        self.spatial = Spatial()
        self.spatial_out = nn.Linear(24, width)
        self.norm = nn.ModuleList([nn.LayerNorm(width) for _ in range(3)])
        self.gate = nn.Linear(width * 3, 3)
        self.cross = nn.TransformerEncoderLayer(
            width, 4, width * 2, dropout=0.1, activation="gelu", batch_first=True
        )
        self.heads = nn.ModuleList([nn.Linear(width, tasks) for _ in range(3)])
        self.readout = nn.Sequential(
            nn.Linear(2 * width, width),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(width, tasks),
        )
        self.register_buffer("bits", torch.arange(7, -1, -1))
        self.register_buffer(
            "scale", torch.tensor([500, 5, 100, 100, 10, 5, 5, 10, 30, 10])
        )
        self.register_buffer("atom_scale", torch.tensor([4, 2, 4, 1, 1, 4, 3]))

    def forward(self, b):
        a, owner, g = b["atom"], b["owner"], b["motif"]
        size = len(b["desc"])
        h = torch.cat([self.atom(a[:, 0].long()), a[:, 1:] / self.atom_scale], 1)
        i, j, order = b["edge"].T
        src, dst = torch.cat((i, j)), torch.cat((j, i))
        agg = pool(h[src] * (order.repeat(2)[:, None] / 2), dst, len(h))
        nodes = F.silu(h + self.message(agg))
        motifs = F.silu(self.motif(pool(nodes, g, len(b["motif_owner"]))))
        fp = ((b["fp"].unsqueeze(-1) >> self.bits) & 1).flatten(1).float()
        graph = self.graph(
            torch.cat(
                [
                    pool(nodes, owner, size),
                    pool(motifs, b["motif_owner"], size),
                    fp,
                    b["desc"] / self.scale,
                ],
                1,
            )
        )
        seq = self.seq(b["tokens"], b["offsets"])
        spatial = self.spatial_out(self.spatial(h, b["xyz"], owner, size))
        mask = torch.stack(
            [torch.ones_like(b["geom"]), torch.ones_like(b["geom"]), b["geom"]], 1
        )
        views = torch.stack(
            [layer(v) for layer, v in zip(self.norm, (seq, graph, spatial))], 1
        )
        views = views * mask.unsqueeze(-1)
        aux = torch.stack([head(views[:, i]) for i, head in enumerate(self.heads)], 1)
        if self.variant in ("sequence", "graph", "geometry"):
            k = ("sequence", "graph", "geometry").index(self.variant)
            gates = torch.zeros_like(mask, dtype=views.dtype)
            gates[:, k] = 1
            return aux[:, k], aux, gates, views, mask, views[:, k]
        logits = (
            self.gate(views.flatten(1))
            if self.variant != "uniform"
            else views.new_zeros(size, 3)
        )
        gates = logits.masked_fill(~mask, -torch.inf).softmax(1)
        attended = self.cross(views, src_key_padding_mask=~mask)
        fused = torch.cat(
            [
                (views * gates[:, :, None]).sum(1),
                (attended * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True),
            ],
            1,
        )
        return self.readout(fused), aux, gates, views, mask, fused


def loss(out, y, binary, variant):
    pred, aux, _, views, mask, _ = out

    def task(p, t):
        valid = torch.isfinite(t)
        if not valid.any():
            return p.sum() * 0
        fn = F.binary_cross_entropy_with_logits if binary else F.smooth_l1_loss
        return fn(p[valid], t[valid])

    main = task(pred, y)
    if variant in ("sequence", "geometry", "graph"):
        return main
    aux_loss = task(
        aux, y[:, None, :].expand_as(aux).masked_fill(~mask[:, :, None], float("nan"))
    )
    result = main + 0.2 * aux_loss
    if variant == "no_alignment":
        return result
    z = F.normalize(views, dim=-1)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        idx = mask[:, a] & mask[:, b]
        if idx.sum() > 1:
            scores = z[idx, a] @ z[idx, b].T / 0.1
            target = torch.arange(len(scores), device=y.device)
            result = result + 0.05 / 6 * (
                F.cross_entropy(scores, target) + F.cross_entropy(scores.T, target)
            )
    return result
