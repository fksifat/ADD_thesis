"""TriBioNode unified sequence, BRICS hierarchy, and E(3) model."""

import torch
from torch import nn
import torch.nn.functional as F
from .graph import DIMS


def mean(x, ids, n):
    sums = x.new_zeros((n, x.size(1))).index_add_(0, ids, x)
    return sums / torch.bincount(ids, minlength=n).clamp_min(1)[:, None]


def atom_features(raw):
    onehot = [F.one_hot(raw[:, i].long(), dim) for i, dim in enumerate(DIMS)]
    numeric = raw[:, 6:10].float() / raw.new_tensor([1, 1, 118, 8], dtype=torch.float32)
    return torch.cat([*onehot, numeric, raw[:, 10:].float()], dim=1)


def motif_features(raw, x, group, n):
    # 16 composition, 4 physical, 8 joint, 3 local neighborhood summaries and size.
    atom = torch.cat(
        [
            x[:, :15],
            1 - x[:, :15].sum(1, keepdim=True),
            x[:, 67:],
            (raw[:, [1, 2, 4]].float() - x.new_tensor([0, 3, 0])) / 4,
        ],
        1,
    )
    count = torch.bincount(group, minlength=n).float()
    return torch.cat([mean(atom, group, n), count.log1p()[:, None]], dim=1)


class Hierarchy(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.atom = nn.Linear(79, 24)
        self.messages = nn.ModuleList([nn.Linear(48, 24) for _ in range(2)])
        self.motif = nn.Linear(24 + 32, width)
        self.transformer = nn.TransformerEncoderLayer(
            width, 4, width * 2, dropout=0.1, activation="gelu", batch_first=True
        )
        self.read = nn.Linear(24 + width, width)

    def forward(self, b, x):
        n = len(b["language"])
        h = F.silu(self.atom(x))
        i, j, order = b["bonds"].T
        src, dst = torch.cat([i, j]), torch.cat([j, i])
        w = order.float().repeat(2)[:, None] / 2
        for update in self.messages:
            message = mean(h[src] * w, dst, len(h))
            h = h + F.silu(update(torch.cat([h, message], -1)))
        group, owner, slot = b["group"], b["motif_owner"], b["slot"]
        attrs = motif_features(b["atom"], x, group, len(owner))
        motifs = self.motif(torch.cat([mean(h, group, len(owner)), attrs], 1))
        padded = h.new_zeros(n, int(slot.max()) + 1, motifs.shape[1])
        mask = torch.ones(padded.shape[:2], device=x.device, dtype=torch.bool)
        padded[owner, slot] = motifs
        mask[owner, slot] = False
        transformed = self.transformer(padded, src_key_padding_mask=mask)[owner, slot]
        return self.read(
            torch.cat([mean(h, b["owner"], n), mean(transformed, owner, n)], 1)
        )


class Spatial(nn.Module):
    """E(3)-equivariant coordinate update on sparse spatial edges, invariant readout."""

    def __init__(self, width):
        super().__init__()
        self.atom = nn.Linear(79, 12)
        self.register_buffer("centers", torch.linspace(0.0, 8.0, 16))
        self.coordinate = nn.Sequential(
            nn.Linear(40, 12), nn.SiLU(), nn.Linear(12, 1), nn.Tanh()
        )
        self.message = nn.Sequential(nn.Linear(28, 16), nn.SiLU())
        self.node = nn.Sequential(nn.Linear(28, 24), nn.SiLU())
        self.read = nn.Linear(24, width)

    def radial(self, delta):
        return torch.exp(
            -((delta.norm(dim=1, keepdim=True) - self.centers) / 0.55).square()
        )

    def forward(self, b, x):
        n = len(b["language"])
        idx = b["geo_idx"]
        if not len(idx):
            return x.new_zeros(n, self.read.out_features)
        owner = b["owner"][idx]
        h = F.silu(self.atom(x[idx]))
        i, j = b["spatial"].long().T
        xyz = b["xyz"]
        delta = xyz[i] - xyz[j]
        weights = self.coordinate(torch.cat([h[i], h[j], self.radial(delta)], 1))
        refined = xyz + 0.25 * mean(delta * weights, i, len(xyz))
        distances = self.radial(refined[i] - refined[j])
        messages = self.message(torch.cat([h[j], distances], 1))
        node = self.node(torch.cat([h, mean(messages, i, len(h))], 1))
        return self.read(mean(node, owner, n))


class Fusion(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, 4, dropout=0.1, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(width * 2, width),
        )
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.gate = nn.Sequential(
            nn.Linear(width * 3, width), nn.GELU(), nn.Linear(width, 3)
        )
        self.register_buffer("diagonal", torch.eye(3, dtype=torch.bool))

    def forward(self, z, mask):
        # Each query can attend only to other available modalities.
        a, _ = self.attention(
            z, z, z, attn_mask=self.diagonal, key_padding_mask=~mask, need_weights=False
        )
        z = self.norm1(z + a)
        z = self.norm2(z + self.ff(z)) * mask[:, :, None]
        weight = self.gate(z.flatten(1)).masked_fill(~mask, -torch.inf).softmax(1)
        return (z * weight[:, :, None]).sum(1), weight


class UnifiedTriBioNode(nn.Module):
    """One shared representation and one residual output network for all endpoints."""

    def __init__(self, outputs, width=48):
        super().__init__()
        self.language = nn.Linear(384, width)
        self.graph = Hierarchy(width)
        self.spatial = Spatial(width)
        self.norm = nn.ModuleList(nn.LayerNorm(width) for _ in range(3))
        self.fusion = Fusion(width)
        self.residual = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(2 * width, width),
        )
        self.output = nn.Linear(width, outputs)

    def forward(self, b):
        x = atom_features(b["atom"])
        views = (self.language(b["language"]), self.graph(b, x), self.spatial(b, x))
        z = torch.stack([norm(v) for norm, v in zip(self.norm, views)], 1)
        mask = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device)
        mask[:, 2] = b["available"]
        h, w = self.fusion(z * mask[:, :, None], mask)
        return self.output(h + self.residual(h)), w
