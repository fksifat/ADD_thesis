import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from benchmarks import features, source
from training_data import split
from tribionode import TriBioNode, pack, loss
from train_and_save_model import metrics, scale


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(4)
        torch.set_num_threads(1)
        cls.strings = ["CCCO", "c1ccccc1O", "C[C@H](O)F", "Cl.C", "O"]
        cls.rows = [features(s) for s in cls.strings]
        cls.b = pack(cls.strings, cls.rows)

    def test_dedup(self):
        d = pd.DataFrame(
            {
                "smiles": ["CC", "CO", "smiles", "CC", "CO"],
                "expt": ["0", "1", "expt", "0", "1"],
            }
        )
        with patch("benchmarks.pd.read_csv", return_value=d):
            self.assertEqual(source("FreeSolv")[0], ["CC", "CO"])
            d.loc[4, "expt"] = "4"
            with self.assertRaises(ValueError):
                source("FreeSolv")

    def test_split(self):
        keys = ["a"] * 5 + ["b"] * 3 + ["c", "d"]
        tr, va, te = split(keys)
        np.testing.assert_array_equal(
            np.sort(np.concatenate([tr, va, te])), np.arange(len(keys))
        )
        self.assertEqual(sum(len({keys[i] for i in ids}) for ids in (tr, va, te)), 4)

    def test_geometry_and_gradients(self):
        model = TriBioNode(2).eval()
        out = model(self.b)
        self.assertTrue(torch.isfinite(out[0]).all())
        torch.testing.assert_close(out[2].sum(1), torch.ones(len(self.rows)))
        self.assertTrue((out[2][-2:, 2] == 0).all())
        rotated = dict(self.b, xyz=self.b["xyz"][:, [1, 2, 0]] + 1.5)
        torch.testing.assert_close(out[0], model(rotated)[0], atol=1e-5, rtol=1e-5)
        changed = dict(self.b, xyz=self.b["xyz"] * 2)
        self.assertGreater((out[0] - model(changed)[0]).abs().max().item(), 1e-6)
        labels = torch.tensor(
            [[1.0, float("nan")], [0.0, 1.0], [0.0, 0.0], [1.0, 1.0], [1.0, 0.0]]
        )
        loss(out, labels, True, "full").backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        self.assertGreater(model.spatial.shift[0].weight.grad.abs().max(), 0)

    def test_complete_inputs(self):
        long = "C" * 151
        batch = pack([long], [features(long)])
        self.assertEqual(len(batch["tokens"]), 151)
        self.assertEqual(len(batch["atom"]), 151)
        self.assertFalse(batch["geom"][0])
        self.assertTrue(torch.isfinite(TriBioNode(1)(batch)[0]).all())

    def test_batched_prediction(self):
        model = TriBioNode(1).eval()
        with torch.no_grad():
            first = model(self.b)[0]
            single = torch.cat(
                [model(pack([s], [r]))[0] for s, r in zip(self.strings, self.rows)]
            )
            torch.testing.assert_close(first, single, atol=1e-5, rtol=1e-5)

    def test_masks(self):
        y = torch.tensor([[float("nan"), 4.0], [1.0, 6.0]])
        mu, std = scale(y, False)
        torch.testing.assert_close(mu, torch.tensor([1.0, 5.0]))
        torch.testing.assert_close(std, torch.ones(2))
        self.assertIsNone(
            metrics(np.array([1.0, 1.0]), np.array([0.5, 0.8]), True)["auc"]
        )
        with self.assertRaises(ValueError):
            metrics(np.array([1.0]), np.array([np.nan]), False)


class CheckpointTests(unittest.TestCase):
    def test_best_epoch_and_all_row_refit(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from train_and_save_model import fit
        from training_data import Batches

        torch.set_num_threads(1)
        molecules = ["CC", "CCO", "CNC", "COC"]
        batch = pack(molecules, [features(s) for s in molecules])
        batch["id"] = torch.arange(4)
        batches = Batches.__new__(Batches)
        batches.data = {"train": [batch]}
        batches.disk = False
        y = torch.tensor([[1.0], [2.0], [4.0], [3.0]])
        config = {"name": "fixture", "binary": False, "model": {"tasks": 1}}
        idx = np.arange(4)
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            # Force an earlier optimum, then compare it with a one-epoch run.
            with patch("train_and_save_model.validation", side_effect=[0.2, 0.5, 0.2]):
                selected, _, _, best = fit(
                    batches, y, idx, config, "train", 2, 42, folder
                )
            final, _, _, _ = fit(batches, y, idx, config, "all", 1, 42, folder)
            self.assertEqual(best, 1)
            for p, q in zip(selected.parameters(), final.parameters()):
                torch.testing.assert_close(p, q)
            self.assertEqual(
                torch.load(folder / "full.pt", weights_only=True)["rows"], 4
            )

    def test_tie_shuffle(self):
        labels = np.r_[np.zeros(50), np.ones(50)]
        for part in split(list(range(100)), 42):
            self.assertEqual(len(np.unique(labels[part])), 2)


if __name__ == "__main__":
    unittest.main()
