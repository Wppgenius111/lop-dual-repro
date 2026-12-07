"""Diagnostic only: can the network learn task 1 under the PLAN defaults?

Nothing here is adopted as a setting. Each row trains one fresh network on task 1.
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lop.core import MLP, ftle_a_svd, init_gaussian
from lop.toy_run import STAGES, accuracy, make_task, task_seed, train_task

OUT = ROOT / "runs" / "s0_diagnose_task1"
OUT.mkdir(parents=True, exist_ok=True)


def xavier_tanh(model):
    for layer in list(model.hidden):
        torch.nn.init.xavier_normal_(layer.weight, gain=5 / 3)
        torch.nn.init.zeros_(layer.bias)


CONDS = {
    "default_depth12": (12, None),
    "default_depth2_sanity": (2, None),
    "gaussian_sigma1_depth12": (12, lambda m: init_gaussian(m, 1.0)),
    "xavier_tanh_depth12": (12, xavier_tanh),
}
rows = []
for stage in ("s1", "s2"):
    cfg = STAGES[stage]
    for name, (depth, init) in CONDS.items():
        for seed in range(3):
            tr, te, _ = make_task(stage, seed, 1, "cuda")
            torch.manual_seed(task_seed(stage, seed, 1) + 300_000_000)
            model = MLP(cfg["d"], cfg["width"], depth).cuda()
            if init is not None:
                with torch.no_grad():
                    init(model)
            import copy
            probe = copy.deepcopy(model).double().requires_grad_(False)
            pre = ftle_a_svd(probe, te[0].double()).mean().item()
            train_task(model, tr[0], tr[1])
            rows.append({"stage": stage, "cond": name, "seed": seed, "pre_ftleA": pre,
                         "train_acc": accuracy(model, tr[0], tr[1]), "test_acc": accuracy(model, te[0], te[1])})
            print(rows[-1], flush=True)
(OUT / "summary.json").write_text(json.dumps(rows, indent=2))
