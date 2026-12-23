"""Leave-one-pattern-out: can a model flag a wafer defect it has never seen?

Protocol and decision rules: docs/PREREG.md.

    python -m src.run --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score

from src.load import CLASSES

ROOT = Path(__file__).resolve().parents[1]
K = 10
NONE_CAP = 20_000          # defect-free training wafers; patterns are all kept
EPOCHS = 15
DUTY = float(os.environ.get("GPU_DUTY", 1))   # 0.4 = compute 40% of the time, to save power


def lot_split(lot: np.ndarray, seed: int) -> np.ndarray:
    """0 train, 1 validation, 2 test. Every lot falls on exactly one side."""
    u = np.random.default_rng(seed).random(lot.max() + 1)
    return np.digitize(u, [0.6, 0.8])[lot]


class Block(nn.Module):
    def __init__(self, i, o, s):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                               nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o))
        self.skip = (nn.Sequential(nn.Conv2d(i, o, 1, s, bias=False), nn.BatchNorm2d(o))
                     if s != 1 or i != o else nn.Identity())

    def forward(self, x):
        return F.relu(self.f(x) + self.skip(x))


class Net(nn.Module):
    def __init__(self, n):
        super().__init__()
        w = [3, 32, 64, 128, 256]
        self.body = nn.Sequential(*[Block(w[i], w[i + 1], 2) for i in range(4)],
                                  Block(256, 256, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(256, n)

    def forward(self, x):
        z = self.body(x)
        return self.head(z), z


def onehot(x: torch.Tensor) -> torch.Tensor:
    return F.one_hot(x.long(), 3).permute(0, 3, 1, 2).float()


def balanced_batches(y: torch.Tensor, bs: int, steps: int, g: torch.Generator):
    w = 1.0 / torch.bincount(y).clamp(min=1).float()[y]
    for _ in range(steps):
        yield torch.multinomial(w, bs, replacement=True, generator=g)


def train_cnn(x, y, n, seed, steps=None):
    torch.manual_seed(seed)
    g = torch.Generator(device="cuda").manual_seed(seed)
    net = Net(n).cuda().to(memory_format=torch.channels_last)
    bs, steps = 256, steps or EPOCHS * len(y) // 256
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    t = time.perf_counter()
    for i, b in enumerate(balanced_batches(y, bs, steps, g)):
        if DUTY < 1 and i % 5 == 4:
            torch.cuda.synchronize()
            time.sleep((time.perf_counter() - t) * (1 / DUTY - 1))
            t = time.perf_counter()
        xb = torch.rot90(x[b], i % 4, (1, 2))
        if i % 8 >= 4:
            xb = xb.flip(2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(net(onehot(xb))[0], y[b])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
    return net.eval()


@torch.inference_mode()
def infer(net, x):
    parts = [net(onehot(x[i:i + 2048])) for i in range(0, len(x), 2048)]
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])


def linear_probe(z, y, n, seed):
    torch.manual_seed(seed)
    g = torch.Generator(device="cuda").manual_seed(seed)
    head = nn.Linear(z.shape[1], n).cuda()
    opt = torch.optim.AdamW(head.parameters(), 1e-3, weight_decay=1e-4)
    for b in balanced_batches(y, 1024, 3000, g):
        loss = F.cross_entropy(head(z[b]), y[b])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return head.eval()


@torch.inference_mode()
def knn(q, ref):
    """Cosine distance to the k-th nearest training wafer."""
    q, ref = F.normalize(q.float(), dim=1), F.normalize(ref.float(), dim=1)
    return torch.cat([1 - (q[i:i + 2048] @ ref.T).topk(K, 1).values[:, -1]
                      for i in range(0, len(q), 2048)])


def fuse(*pairs):
    """Add distances after scaling each by its mean and spread on known validation wafers."""
    z = [((t - v.mean()) / v.std(), (v - v.mean()) / v.std()) for t, v in pairs]
    return sum(a for a, _ in z), sum(b for _, b in z)


def delay(flag_novel: np.ndarray, rng) -> float:
    """Median number of new-defect wafers seen until one is sent for review."""
    if not flag_novel.any():
        return float("inf")
    return float(np.median([np.argmax(rng.permutation(flag_novel)) + 1 for _ in range(1000)]))


def evaluate(score, val_score, y_test, novel, rng) -> dict:
    s, is_new = score.float().cpu().numpy(), y_test == novel
    pat, none = (y_test > 0) & ~is_new, y_test == 0
    auc = lambda neg: roc_auc_score(np.r_[np.ones(is_new.sum()), np.zeros(neg.sum())],  # noqa: E731
                                    np.r_[s[is_new], s[neg]])
    top = np.argsort(-s)[: max(1, len(s) // 100)]
    thr = np.quantile(val_score.float().cpu().numpy(), 0.99)
    return {"auroc_vs_patterns": auc(pat), "auroc_vs_none": auc(none),
            "recall_at_1pct": is_new[top].sum() / is_new.sum(),
            "flag_rate_novel": (s[is_new] > thr).mean(), "flag_rate_known": (s[~is_new] > thr).mean(),
            "delay": delay(s[is_new] > thr, rng), "n_novel": int(is_new.sum()), "n_test": len(s)}


def one(data, novel: int, seed: int) -> list[dict]:
    x, y, lot, dino, hand = data
    rng = np.random.default_rng(1000 * seed + novel)
    side = lot_split(lot, seed)
    known = [c for c in range(len(CLASSES)) if c != novel]
    remap = torch.full((len(CLASSES),), -1, device="cuda")
    remap[known] = torch.arange(len(known), device="cuda")

    tr = np.flatnonzero((side == 0) & (y != novel))
    nones = tr[y[tr] == 0]
    tr = np.r_[tr[y[tr] > 0], rng.choice(nones, min(NONE_CAP, len(nones)), replace=False)]
    va, te = np.flatnonzero((side == 1) & (y != novel)), np.flatnonzero(side == 2)
    assert not set(lot[tr]) & set(lot[te]) and not set(lot[va]) & set(lot[te])
    ref = hand[torch.from_numpy(tr).cuda()]      # scale with training wafers only
    hand = (hand - ref.mean(0)) / (ref.std(0) + 1e-6)
    ty = remap[torch.from_numpy(y[tr].astype(int)).cuda()]
    idx = lambda i: torch.from_numpy(i).cuda()  # noqa: E731

    net = train_cnn(x[idx(tr)], ty, len(known), seed)
    (_, ztr), (lva, zva), (lte, zte) = (infer(net, x[idx(i)]) for i in (tr, va, te))
    probe = linear_probe(dino[idx(tr)].float(), ty, len(known), seed)
    with torch.inference_mode():
        pva, pte = probe(dino[idx(va)].float()), probe(dino[idx(te)].float())
    msp = lambda l: 1 - l.float().softmax(1).amax(1)  # noqa: E731,E741
    energy = lambda l: -l.float().logsumexp(1)  # noqa: E731,E741
    scores = {
        "CNN-MSP": (msp(lte), msp(lva)), "CNN-Energy": (energy(lte), energy(lva)),
        "CNN-kNN": (knn(zte, ztr), knn(zva, ztr)), "FM-MSP": (msp(pte), msp(pva)),
        "FM-kNN": (knn(dino[idx(te)], dino[idx(tr)]), knn(dino[idx(va)], dino[idx(tr)])),
        "Hand-kNN": (knn(hand[idx(te)], hand[idx(tr)]), knn(hand[idx(va)], hand[idx(tr)])),
    }
    scores["Fusion-kNN"] = fuse(scores["CNN-kNN"], scores["FM-kNN"])
    yk, mask = remap.cpu().numpy()[y[te]], y[te] != novel
    f1 = {k: f1_score(yk[mask], l.argmax(1).cpu().numpy()[mask], average="macro")
          for k, l in (("CNN", lte), ("FM", pte))}
    return [{"novel": CLASSES[novel], "seed": seed, "method": m,
             "known_macro_f1": f1.get(m.split("-")[0], ""),
             **evaluate(s, v, y[te], novel, np.random.default_rng(seed))} for m, (s, v) in scores.items()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--novel", nargs="+", default=CLASSES[1:])
    ap.add_argument("--out", default="novelty.csv")
    a = ap.parse_args()
    d = np.load(ROOT / "data" / "wafers.npz")
    hand = np.load(ROOT / "data" / "hand.npy")
    data = (torch.from_numpy(d["x"]).cuda(), d["y"].astype(int), d["lot"],
            torch.from_numpy(np.load(ROOT / "data" / "dino.npy")).cuda(), torch.from_numpy(hand).cuda())
    out, rows = ROOT / "results" / a.out, []
    for seed in a.seeds:
        for c in a.novel:
            t = time.time()
            rows += one(data, CLASSES.index(c), seed)
            with out.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            print(seed, c, f"{time.time() - t:.0f}s",
                  {r["method"]: round(r["auroc_vs_patterns"], 3) for r in rows[-7:]}, flush=True)


if __name__ == "__main__":
    main()
