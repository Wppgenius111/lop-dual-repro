"""Stage 0 item 4: per-task cost and throughput with P parallel runs on one GPU.

worker: trains the real toy loop for a fixed window, reports SGD steps/s.
A task = 100 epochs x 20 batches = 2000 SGD steps (PLAN D2/D3).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lop.core import MLP, ftle_a_svd, ftle_b, ftle_c, group_masks, hyperplane_task, layer_metrics, sample_hyperplane, sample_xor

CFG = {"s1": (2, 10), "s2": (30, 300)}
STEPS_PER_TASK = 2000


def make_task(name, n, gen):
    if name == "s1":
        theta = float(torch.rand(1, generator=gen.cpu_gen)) * torch.pi / 2
        return sample_xor(n, theta, "cuda", gen=gen.gpu)
    normal, th = hyperplane_task(30, "cuda", gen.gpu)
    return sample_hyperplane(n, normal, th, "cuda", gen=gen.gpu)


class Gens:
    def __init__(self, seed):
        self.gpu = torch.Generator(device="cuda").manual_seed(seed)
        self.cpu_gen = torch.Generator().manual_seed(seed)


def worker(a):
    torch.manual_seed(a.seed)
    gens = Gens(a.seed)
    d, w = CFG[a.task]
    model = MLP(d, w, 12).cuda()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    x, y, _ = make_task(a.task, 2000, gens)
    t = torch.nn.functional.one_hot(y, 2).float()
    while time.time() < a.start:
        time.sleep(0.01)
    steps, t0 = 0, time.time()
    while time.time() - t0 < a.window:
        perm = torch.randperm(len(x), device="cuda")
        for idx in perm.split(100):
            loss = ((model(x[idx]) - t[idx]) ** 2).sum(1).mean() / 2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            steps += 1
    torch.cuda.synchronize()
    print(json.dumps({"steps": steps, "sec": time.time() - t0}), flush=True)


def eval_cost(task):
    gens = Gens(0)
    d, w = CFG[task]
    model = MLP(d, w, 12).cuda()
    x, y, dist = make_task(task, 1000, gens)
    torch.cuda.synchronize()
    t0 = time.time()
    a = ftle_a_svd(model, x)
    ftle_b(model, x)
    ftle_c(model, x, y)
    group_masks(dist)
    layer_metrics(model, x)
    torch.cuda.synchronize()
    return time.time() - t0


def main():
    out = ROOT / "runs" / "s0_timing"
    out.mkdir(parents=True, exist_ok=True)
    result = {"eval_once_sec": {t: eval_cost(t) for t in CFG}, "throughput": []}
    torch.cuda.empty_cache()
    for task in CFG:
        for p in (1, 4, 8, 16):
            start = time.time() + 12 + p * 0.5
            env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
            procs = [subprocess.Popen(["taskset", "-c", "32-63", sys.executable, __file__, "--worker", "--task", task,
                                       "--seed", str(i), "--start", str(start), "--window", "40"],
                                      stdout=subprocess.PIPE, text=True, env=env) for i in range(p)]
            time.sleep(max(0, start - time.time()) + 20)
            util = subprocess.run(["nvidia-smi", "-i", os.environ["PHYS_GPU"], "--query-gpu=utilization.gpu,memory.used",
                                   "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
            rows = [json.loads(q.communicate()[0].strip().splitlines()[-1]) for q in procs]
            rate = sum(r["steps"] / r["sec"] for r in rows)
            rec = {"task": task, "parallel": p, "total_steps_per_sec": rate, "total_tasks_per_sec": rate / STEPS_PER_TASK,
                   "sec_per_task_per_run": p * STEPS_PER_TASK / rate, "gpu_util_mem_mid": util}
            result["throughput"].append(rec)
            print(rec, flush=True)
            (out / "timing.json").write_text(json.dumps(result, indent=2))
    (out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--task", default="s1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--window", type=float, default=40)
    args = ap.parse_args()
    worker(args) if args.worker else main()
