"""Upgraded Task-1 calibration for Stage 2 (D16): only uses Task 1, seeds 100/101/102."""
import argparse, json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lop.core import MLP, hyperplane_task, sample_hyperplane
from lop.toy_run import DEPTH, N_TEST, STAGES, accuracy, task_seed, train_task

OPTS = [
    {"opt_id": "sgd_m09_lr001_e100", "optimizer": "sgd", "lr": 0.01, "momentum": 0.9, "epochs": 100},
    {"opt_id": "sgd_m09_lr005_e100", "optimizer": "sgd", "lr": 0.05, "momentum": 0.9, "epochs": 100},
    {"opt_id": "sgd_m09_lr001_e200", "optimizer": "sgd", "lr": 0.01, "momentum": 0.9, "epochs": 200},
    {"opt_id": "adam_lr1e3_e100",   "optimizer": "adam", "lr": 1e-3, "momentum": 0.0, "epochs": 100},
]
GAINS = [1.0, 1.3, 5 / 3]
NS = [2000, 5000, 10000]
SEEDS = [100, 101, 102]
OUT = ROOT / "runs" / "s2_calibration_v2"

def data(seed, n):
    base = task_seed("s2", seed, 1)
    gen = torch.Generator(device="cuda").manual_seed(base)
    normal, th = hyperplane_task(STAGES["s2"]["d"], "cuda", gen)
    te = sample_hyperplane(N_TEST, normal, th, "cuda", gen=gen)
    tr = sample_hyperplane(n, normal, th, "cuda", gen=gen)
    return tr, te

def run_worker(opt_idx):
    oc = OPTS[opt_idx]
    cfg = STAGES["s2"]
    rows = []
    for gain in GAINS:
        for n in NS:
            for seed in SEEDS:
                tr, te = data(seed, n)
                torch.manual_seed(task_seed("s2", seed, 1) + 400_000_000)
                model = MLP(cfg["d"], cfg["width"], DEPTH).cuda()
                for layer in model.hidden:
                    torch.nn.init.xavier_normal_(layer.weight, gain=gain)
                    torch.nn.init.zeros_(layer.bias)
                train_task(model, tr[0], tr[1], optimizer=oc["optimizer"], lr=oc["lr"],
                           momentum=oc["momentum"], epochs=oc["epochs"])
                rows.append({
                    **oc, "gain": gain, "n_train": n, "seed": seed,
                    "train_acc": accuracy(model, tr[0], tr[1]),
                    "test_acc": accuracy(model, te[0], te[1]),
                })
                (OUT / f"opt{opt_idx}.json").write_text(json.dumps(rows, indent=2))
    print(f"Worker opt{opt_idx} ({oc['opt_id']}) done: {len(rows)} runs", flush=True)

def select():
    import pandas as pd
    rows = []
    for i in range(len(OPTS)):
        rows += json.loads((OUT / f"opt{i}.json").read_text())
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "all_results.csv", index=False)
    table = df.groupby(["opt_id", "optimizer", "lr", "momentum", "epochs", "n_train", "gain"]).agg(
        train_min=("train_acc", "min"), test_min=("test_acc", "min"),
        train_mean=("train_acc", "mean"), test_mean=("test_acc", "mean"),
    ).reset_index()
    table["passed"] = (table.train_min >= 0.95) & (table.test_min >= 0.95)
    table.to_csv(OUT / "table.csv", index=False)
    ok = table[table.passed].copy()
    if ok.empty:
        best_near = table.sort_values("test_min", ascending=False).iloc[0].to_dict()
        chosen = {"passed": False, "closest": best_near}
    else:
        ok["is_adam"] = (ok.optimizer == "adam").astype(int)
        ok["gain_dist"] = (ok.gain - 5 / 3).abs()
        best = ok.sort_values(["n_train", "is_adam", "epochs", "gain_dist"]).iloc[0].to_dict()
        chosen = {"passed": True, "selected": best, "n_passed": int(len(ok))}
    (OUT / "selected.json").write_text(json.dumps(chosen, indent=2))
    print("=== PASSING CANDIDATES ===")
    print(ok.sort_values(["n_train", "test_min"], ascending=[True, False]).round(4).to_string(index=False) if not ok.empty else "NONE")
    print("=== SELECTED ===")
    print(json.dumps(chosen, indent=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--opt-idx", type=int)
    ap.add_argument("--select", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    select() if a.select else run_worker(a.opt_idx)
