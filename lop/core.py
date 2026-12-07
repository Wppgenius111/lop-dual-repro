"""Shared definitions for lop-dual-repro (PLAN section 1)."""
import math

import torch
import torch.nn as nn
from torch.func import jacrev, jvp, vjp, vmap

ACTS = {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU}


class MLP(nn.Module):
    def __init__(self, d_in, width, depth, d_out=2, act="tanh"):
        super().__init__()
        sizes = [d_in] + [width] * depth
        self.hidden = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes, sizes[1:]))
        self.act = ACTS[act]()
        self.head = nn.Linear(width, d_out)

    def features(self, x):
        for layer in self.hidden:
            x = self.act(layer(x))
        return x

    def activations(self, x):
        out = []
        for layer in self.hidden:
            x = self.act(layer(x))
            out.append(x)
        return out

    def forward(self, x):
        return self.head(self.features(x))


@torch.no_grad()
def init_gaussian(model, sigma_w):
    """Stage 0: all hidden weights ~ N(0, sigma_w^2 / N), N = hidden width; biases 0."""
    n = model.hidden[-1].out_features
    for layer in model.hidden:
        layer.weight.normal_(0.0, sigma_w / math.sqrt(n))
        layer.bias.zero_()


# ---------- FTLE (PLAN 1.1) ----------
def ftle_a_svd(model, x, chunk=256, return_v=False):
    f = lambda z: model.features(z[None])[0]
    lam, vs = [], []
    for xb in x.split(chunk):
        J = vmap(jacrev(f))(xb)
        _, s, vh = torch.linalg.svd(J, full_matrices=False)
        lam.append(torch.log(s[:, 0]))
        vs.append(vh[:, 0, :])
    lam = torch.cat(lam)
    return (lam, torch.cat(vs)) if return_v else lam


def _unit(v):
    return v / v.flatten(1).norm(dim=1).view(-1, *[1] * (v.dim() - 1))


def ftle_a_power(model, x, steps=20, seed=0):
    gen = torch.Generator(device=x.device).manual_seed(seed)
    v = _unit(torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype))
    for _ in range(steps):
        h, jv = jvp(model.features, (x,), (v,))
        _, pull = vjp(model.features, x)
        v = _unit(pull(jv)[0])
    _, jv = jvp(model.features, (x,), (v,))
    return torch.log(jv.flatten(1).norm(dim=1))


def ftle_b(model, x, n_dirs=10, seed=0):
    gen = torch.Generator(device=x.device).manual_seed(seed)
    vals = []
    for _ in range(n_dirs):
        u = _unit(torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype))
        _, ju = jvp(model.features, (x,), (u,))
        vals.append(torch.log(ju.flatten(1).norm(dim=1)))
    return torch.stack(vals).mean(0)


@torch.no_grad()
def ftle_c(model, x, labels=None):
    """Nearest-neighbour pairwise log stretch. With labels: (same-class, diff-class)."""
    h = model.features(x)
    d = torch.cdist(x.flatten(1), x.flatten(1))
    d.fill_diagonal_(float("inf"))

    def stretch(dist):
        j = dist.argmin(1)
        i = torch.arange(len(x), device=x.device)
        return torch.log((h[i] - h[j]).norm(dim=1) / dist[i, j])

    if labels is None:
        return stretch(d)
    same = labels[:, None] == labels[None, :]
    return stretch(d.masked_fill(~same, float("inf"))), stretch(d.masked_fill(same, float("inf")))


def group_masks(distance):
    """within = farthest 50% from the boundary; boundary = nearest 20%."""
    lo, hi = torch.quantile(distance, torch.tensor([0.2, 0.5], device=distance.device, dtype=distance.dtype))
    return distance >= hi, distance <= lo


# ---------- other metrics (PLAN 1.2) ----------
@torch.no_grad()
def layer_metrics(model, x, act="tanh"):
    acts = torch.cat([a.flatten() for a in model.activations(x)]) if act == "tanh" else None
    sat = (acts.abs() > 0.99).float().mean().item() if act == "tanh" else float("nan")
    dead = float("nan")
    if act in ("relu", "elu"):
        flags = [(a > 0).any(0) for a in model.activations(x)]
        dead = 1.0 - torch.cat(flags).float().mean().item()
    s = torch.linalg.svdvals(model.features(x))
    p = s / s.sum().clamp_min(1e-300)
    p = p[p > 0]
    rank = torch.exp(-(p * p.log()).sum()).item()
    norm = torch.sqrt(sum((q ** 2).sum() for q in model.parameters())).item()
    return {"sat_frac": sat, "dead_frac": dead, "eff_rank": rank, "weight_norm": norm}


# ---------- toy tasks ----------
def sample_xor(n, theta, device, dtype=torch.float32, gen=None):
    x = 2 * torch.rand(n, 2, device=device, dtype=dtype, generator=gen) - 1
    c, s = math.cos(theta), math.sin(theta)
    u, v = c * x[:, 0] + s * x[:, 1], -s * x[:, 0] + c * x[:, 1]
    return x, (u * v > 0).long(), torch.minimum(u.abs(), v.abs())


def hyperplane_task(d, device, gen, dtype=torch.float32, n_q=200000):
    normal = torch.randn(d, device=device, dtype=dtype, generator=gen)
    normal = normal / normal.norm()
    probe = 2 * torch.rand(n_q, d, device=device, dtype=dtype, generator=gen) - 1
    q = torch.tensor([0.25, 0.5, 0.75], device=device, dtype=dtype)
    return normal, torch.quantile((probe @ normal)[:100000], q)


def sample_hyperplane(n, normal, thresholds, device, dtype=torch.float32, gen=None):
    x = 2 * torch.rand(n, len(normal), device=device, dtype=dtype, generator=gen) - 1
    s = x @ normal
    region = torch.bucketize(s, thresholds)
    return x, (region % 2).long(), (s[:, None] - thresholds[None, :]).abs().min(1).values


# ---------- G-Mixup (PLAN 1.3) ----------
def gmixup_batch(x, y, n_classes, M=0.2, alpha=1.0, within_only=False, standard=False):
    """Returns mixed inputs and soft targets. standard=True gives plain Mixup targets."""
    b = len(x)
    perm = torch.randperm(b, device=x.device)
    if within_only:
        for c in y.unique():
            idx = (y == c).nonzero().flatten()
            perm[idx] = idx[torch.randperm(len(idx), device=x.device)]
    m = torch.distributions.Beta(alpha, alpha).sample((b,)).to(x.device).to(x.dtype)
    mx = m.view(-1, *[1] * (x.dim() - 1))
    x_mix = mx * x + (1 - mx) * x[perm]
    eps = 0.0 if standard else M
    soft = torch.full((b, n_classes), eps / max(n_classes - 1, 1), device=x.device, dtype=x.dtype)
    soft[torch.arange(b), y] = 1 - eps
    target = m[:, None] * soft + (1 - m[:, None]) * soft[perm]
    if not standard:
        same = y == y[perm]
        primary = 1 - M + M / 2 - M * (0.5 - m).abs()
        within = ((1 - primary) / max(n_classes - 1, 1))[:, None].repeat(1, n_classes)
        within[torch.arange(b), y] = primary
        target = torch.where(same[:, None], within, target)
    return x_mix, target
