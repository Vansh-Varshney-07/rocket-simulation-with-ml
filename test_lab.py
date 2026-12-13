import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from gymnasium.utils.env_checker import check_env
import torch
import bench


class Dummy(torch.nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(7))

    def forward(self, x):
        return self.bias[:6].expand(len(x),6), self.bias[6].expand(len(x))


class Tests(unittest.TestCase):
    def test_env(self):
        check_env(bench.Lander(), skip_render_check=True)
        env = bench.Lander(True)
        state = bench.initial(env, 8, 11)
        self.assertFalse(state[:-1].any())
        self.assertFalse(state[-1,[2,3,5]].any())
        env.x = env.v = env.w = env.angle = 0
        env.y = .0001
        self.assertTrue(env.step(0)[4]["success"])

    @patch("models.build", Dummy)
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"run"
            bench.run(SimpleNamespace(out=str(p),demo=False,models=["MLP","LSTM"],
                seeds=[1,2],device="cpu",history=4,width=8,lr=.001,partial=True,
                updates=1,rollout=80,interval=1,epochs=1,episodes=2))
            with (p/"episodes.csv").open() as fp:
                rows = list(csv.DictReader(fp))
            self.assertEqual(len(rows),32)
            self.assertTrue(torch.load(p/"MLP-1-80.pt")["model"]["bias"].abs().sum()>0)
            self.assertIn("Validation", (p/"index.html").read_text(encoding="utf8"))
            self.assertTrue((p/"summary.csv").exists())
