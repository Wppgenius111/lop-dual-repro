"""Task-1 calibration following docs/calibration_rule.md."""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lop.core import MLP, hyperplane_task, sample_hyperplane, sample_xor
from lop.toy_run import DEPTH, N_TEST, STAGES, accuracy, task_seed, train_task

GAINS = [1.0, 1.3, 5 / 3, 2.0]
NS = [2000, 5000, 10000, 20000]
SEEDS = [100, 101, 102]
OUT = ROOT / "runs" / "s0_calibration"


def data(stage, seed, n):
    base = task_seed(stage, seed, 1)
    gen = torch.Generator(device="cuda").manual_seed(base)
    if stage == "s1":
        theta = float(torch.rand(1, generator=torch.Generator().manual_seed(base))) * math.pi / 2
        te = sample_xor(N_TEST, theta, "cuda", gen=gen)
        tr = sample_xor(n, theta, "cuda", gen=gen)
    else:
        normal, th = hyperplane_task(STAGES[stage]["d"], "cuda", gen)
        te = sample_hyperplane(N_TEST, normal, th, "cuda", gen=gen)
        tr = sample_hyperplane(n, normal, th, "cuda", gen=gen)
    return tr, te


def run(stage, gain_idx):
    cfg, gain, rows = STAGES[stage], GAINS[gain_idx], []
    for n in NS:
        for seed in SEEDS:
            tr, te = data(stage, seed, n)
            torch.manual_seed(task_seed(stage, seed, 1) + 400_000_000)
            model = MLP(cfg["d"], cfg["width"], DEPTH).cuda()
            for layer in model.hidden:
                torch.nn.init.xavier_normal_(layer.weight, gain=gain)
                torch.nn.init.zeros_(layer.bias)
            train_task(model, tr[0], tr[1])
            rows.append({"stage": stage, "gain": gain, "n_train": n, "seed": seed,
                         "train_acc": accuracy(model, tr[0], tr[1]), "test_acc": accuracy(model, te[0], te[1])})
            print(rows[-1], flush=True)
            (OUT / f"{stage}_gain{gain_idx}.json").write_text(json.dumps(rows, indent=2))


def select():
    import pandas as pd
    rows = []
    for stage in STAGES:
        for i in range(len(GAINS)):
            rows += json.loads((OUT / f"{stage}_gain{i}.json").read_text())
    df = pd.DataFrame(rows)
    assert len(df) == len(STAGES) * len(GAINS) * len(NS) * len(SEEDS), "incomplete calibration"
    df.to_csv(OUT / "all_results.csv", index=False)
    table = df.groupby(["stage", "n_train", "gain"]).agg(train_min=("train_acc", "min"), test_min=("test_acc", "min"),
                                                          train_mean=("train_acc", "mean"), test_mean=("test_acc", "mean")).reset_index()
    table["passed"] = (table.train_min >= 0.95) & (table.test_min >= 0.95)
    table.to_csv(OUT / "table.csv", index=False)
    chosen = {}
    for stage in STAGES:
        ok = table[(table.stage == stage) & table.passed].copy()
        if ok.empty:
            chosen[stage] = None
            continue
        ok["gain_dist"] = (ok.gain - 5 / 3).abs()
        best = ok.sort_values(["n_train", "gain_dist"]).iloc[0]
        chosen[stage] = {"gain": float(best.gain), "n_train": int(best.n_train), "train_min": float(best.train_min), "test_min": float(best.test_min)}
    (OUT / "selected.json").write_text(json.dumps(chosen, indent=2))
    print(table.round(3).to_string(index=False))
    print(json.dumps(chosen, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=list(STAGES))
    ap.add_argument("--gain-idx", type=int)
    ap.add_argument("--select", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    select() if a.select else run(a.stage, a.gain_idx)
