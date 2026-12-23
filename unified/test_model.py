import unittest
import torch
import numpy as np
from rdkit import Chem
from .data import ROOT
from .graph import graph
from .geometry import conformer
from .batches import for_inference, load_block, assemble
from .objective import objective, fit_statistics
from .model import UnifiedTriBioNode, atom_features, motif_features


class UnifiedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        cls.s = ["CCCO", "CCOC(=O)c1ccccc1", "Oc1ccc(O)cc1", "O", "Cl.C"]
        mol = [Chem.MolFromSmiles(s) for s in cls.s]
        cls.rows = [graph(m) for m in mol]
        cls.xyz = [conformer(m)[1] for m in mol]
        cls.z = np.random.default_rng(42).normal(size=(5, 384)).astype(np.float32)
        cls.batch = for_inference(cls.rows, cls.xyz, cls.z)
        cls.net = UnifiedTriBioNode(5).eval()
        cls.y = torch.tensor(
            [
                [1.0, float("nan"), 0],
                [0.0, 3.0, 1],
                [1.0, 2.0, 2],
                [0.0, 1.0, 1],
                [float("nan"), 2.0, 0],
            ]
        )
        cls.stats = fit_statistics(
            cls.y, dict(binary=["b"], regression=["QM9_A"], category="c")
        )

    def test_hierarchy(self):
        b = self.batch
        x = atom_features(b["atom"])
        self.assertEqual(x.shape[1], 79)
        self.assertEqual(
            motif_features(b["atom"], x, b["group"], len(b["slot"])).shape[1], 32
        )
        self.assertGreater(self.rows[1][-1], 1)
        for col, s in enumerate(["Oc1ccccc1O", "Oc1cccc(O)c1", "Oc1ccc(O)cc1"]):
            raw = graph(Chem.MolFromSmiles(s))[0]
            self.assertEqual(raw[:, 14 + col].sum(), 2)

    def test_rigid_motion(self):
        first, w = self.net(self.batch)
        self.assertTrue(torch.isfinite(first).all())
        self.assertTrue((w[-2:, 2] == 0).all())
        torch.testing.assert_close(w.sum(1), torch.ones(5))
        moved = dict(self.batch, xyz=self.batch["xyz"][:, [1, 0, 2]] + 3)
        torch.testing.assert_close(self.net(moved)[0], first, rtol=2e-5, atol=1e-5)
        changed = dict(self.batch, xyz=self.batch["xyz"] * 1.5)
        self.assertGreater(
            float((self.net(changed)[0] - first).abs().max().detach()), 1e-6
        )

    def test_shared_gradients(self):
        for col in (0, 1, 2):
            y = torch.full_like(self.y, float("nan"))
            y[:, col] = self.y[:, col]
            self.net.zero_grad(set_to_none=True)
            logits, _ = self.net(self.batch)
            logits.retain_grad()
            objective(logits, y, self.stats).backward()
            missing = ~torch.isfinite(y[:, col])
            self.assertTrue((logits.grad[missing] == 0).all())
            for layer in (
                self.net.language,
                self.net.graph.atom,
                self.net.spatial.coordinate[0],
                self.net.fusion.gate[0],
            ):
                self.assertGreater(layer.weight.grad.abs().max().item(), 0)

    def test_order(self):
        with torch.inference_mode():
            expected = self.net(self.batch)[0]
            for j in range(len(self.s)):
                sample = for_inference([self.rows[j]], [self.xyz[j]], self.z[j : j + 1])
                torch.testing.assert_close(
                    expected[j : j + 1], self.net(sample)[0], atol=1e-5, rtol=2e-5
                )

    @unittest.skipUnless(
        (ROOT / "language/0.npy").exists(), "Requires locally prepared block"
    )
    def test_cache(self):
        idx, g, geo, z, nb = load_block(0)
        take = np.arange(3, len(idx), 5)
        a = assemble(g, geo, z, take, nb)
        b = assemble(g, geo, z, take)
        torch.testing.assert_close(self.net(a)[0], self.net(b)[0], atol=1e-5, rtol=2e-5)
        self.assertTrue(
            (a["owner"][a["bonds"][:, 0]] == a["owner"][a["bonds"][:, 1]]).all()
        )
        own = a["owner"][a["geo_idx"]]
        self.assertTrue((own[a["spatial"][:, 0]] == own[a["spatial"][:, 1]]).all())


if __name__ == "__main__":
    unittest.main()
