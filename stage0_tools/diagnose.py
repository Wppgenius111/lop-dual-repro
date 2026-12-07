"""Stage 0 diagnostics: why the UFM cosine check fails; warm FTLE evaluation cost.

Does not change any pass criterion. Results go to runs/s0_diagnose/.
"""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lop.core import MLP, ftle_a_svd, ftle_b, ftle_c, group_masks, hyperplane_task, layer_metrics, sample_hyperplane, sample_xor

OUT = ROOT / "runs" / "s0_diagnose"
OUT.mkdir(parents=True, exist_ok=True)
D, N, LW, LH = 16, 50, 1e-2, 1e-2
dev, dt = "cuda", torch.float64
labels = torch.cat([torch.zeros(N), torch.ones(N)]).long().to(dev)
Y = torch.nn.functional.one_hot(labels, 2).T.to(dt)


def objective_and_grad(W, H, target):
    R = W @ H - target
    f = 0.5 * (R ** 2).sum() + LW / 2 * (W ** 2).sum() + LH / (2 * N) * (H ** 2).sum()
    gW = R @ H.T + LW * W
    gH = W.T @ R + LH / N * H
    return f.item(), max(gW.norm().item(), gH.norm().item())


def constructed(kind):
    """Closed-form candidates with H0_perp = 0 and c = sqrt(lW/lH) = 1."""
    c = (LW / LH) ** 0.5
    e1, e2 = torch.eye(D, device=dev, dtype=dt)[:2]
    if kind == "antipodal":
        a = ((1 - LH * c / N) / (2 * c)) ** 0.5
        wA, wB = a * e1, -a * e1
    else:
        a = (1 / c - LH / N) ** 0.5
        wA, wB = a * e1, a * e2
    W = torch.stack([wA, wB])
    H = torch.cat([c * wA[:, None].repeat(1, N), c * wB[:, None].repeat(1, N)], 1)
    return W, H


def perp(W, H0):
    _, s, vh = torch.linalg.svd(W, full_matrices=False)
    basis = vh[s > 1e-3 * s[0]]
    return H0 - basis.T @ (basis @ H0)


def gd(seed, target, steps=100000, lr=2e-3, beta=0.9):
    torch.manual_seed(seed)
    H0 = torch.randn(D, 2 * N, device=dev, dtype=dt) / D ** 0.5
    W = torch.randn(2, D, device=dev, dtype=dt) / D ** 0.5
    H = H0.clone()
    vW, vH = torch.zeros_like(W), torch.zeros_like(H)
    for _ in range(steps):
        P = perp(W, H0)
        R = W @ H - target
        vW = beta * vW - lr * (R @ H.T + LW * W)
        vH = beta * vH - lr * (W.T @ R + LH / N * (H - P))
        W, H = W + vW, H + vH
    return (torch.dot(W[0], W[1]) / (W[0].norm() * W[1].norm())).item()


result = {"constructed_one_hot": {}}
for kind in ("antipodal", "orthogonal"):
    W, H = constructed(kind)
    f, g = objective_and_grad(W, H, Y)
    result["constructed_one_hot"][kind] = {"objective": f, "grad_norm": g}
result["gd_cos_one_hot_targets"] = [gd(s, Y) for s in range(3)]
result["gd_cos_centred_targets"] = [gd(s, Y - 0.5) for s in range(3)]

result["eval_warm_sec"] = {}
for task, (d, w) in {"s1": (2, 10), "s2": (30, 300)}.items():
    gen = torch.Generator(device=dev).manual_seed(0)
    model = MLP(d, w, 12).cuda()
    if task == "s1":
        x, y, dist = sample_xor(1000, 0.3, dev, gen=gen)
    else:
        normal, th = hyperplane_task(30, dev, gen)
        x, y, dist = sample_hyperplane(1000, normal, th, dev, gen=gen)
    times = []
    for i in range(6):
        torch.cuda.synchronize()
        t0 = time.time()
        ftle_a_svd(model, x)
        ftle_b(model, x)
        ftle_c(model, x, y)
        group_masks(dist)
        layer_metrics(model, x)
        torch.cuda.synchronize()
        times.append(time.time() - t0)
    result["eval_warm_sec"][task] = {"first": times[0], "median_rest": sorted(times[1:])[2]}

(OUT / "summary.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
