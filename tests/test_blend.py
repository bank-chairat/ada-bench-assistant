"""Test for tools/blend.py. Run:  python -m unittest -v"""
import unittest


class TestBlend(unittest.TestCase):
    def test_mix_of_old_and_mean_of_new(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        from tools.blend import blend
        old = {"w": torch.tensor([0.0]), "n": torch.tensor(7)}
        new = [{"w": torch.tensor([2.0]), "n": torch.tensor(9)}, {"w": torch.tensor([4.0]), "n": torch.tensor(9)}]
        out = blend(old, new, 0.5)
        self.assertAlmostEqual(out["w"].item(), 1.5)
        self.assertEqual(out["n"].item(), 7)
