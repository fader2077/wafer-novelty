"""Second dataset, MixedWM38: does feature distance still beat confidence on unseen defects?

Protocol and decision rules: docs/PREREG.md, addendum 2.

    python -m src.mixed          # train and write results/mixed.csv
    python -m src.mixed report   # apply the rules, write results/MIXED.md

Set GPU_DUTY=0.4 to let the GPU rest 60% of the training time.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score

from src.analyze import cluster_mean_ci
from src.load import ROOT, resize
from src.run import infer, knn, train_cnn

RAW, OUT = ROOT / "data" / "raw" / "MixedWM38.npz", ROOT / "results" / "mixed.csv"
NAMES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Scratch", "Random"]  # label columns
SEEDS, STEPS = range(5), 2000


def dedupe(x: np.ndarray, code: np.ndarray) -> np.ndarray:
    """Indices to keep: one wafer per distinct map, and none where equal maps carry different labels."""
    _, first, inv = np.unique(x.reshape(len(x), -1), axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    lo, hi = np.full(len(first), 1 << 30), np.full(len(first), -1)
    np.minimum.at(lo, inv, code)
    np.maximum.at(hi, inv, code)
    return np.sort(first[lo == hi])


def load() -> tuple[np.ndarray, np.ndarray]:
    """Maps at 64 x 64, and a bit mask of the patterns on each wafer (0 = normal)."""
    d = np.load(RAW, allow_pickle=False)
    x = np.minimum(d["arr_0"], 2).astype(np.uint8)
    code = (d["arr_1"].astype(np.int64) << np.arange(8)).sum(1)
    keep = dedupe(x, code)
    print(f"{len(x)} wafers, {len(keep)} kept after removing repeated maps")
    return np.stack([resize(m) for m in x[keep]]), code[keep]


def name(code: int) -> str:
    return "+".join(n for i, n in enumerate(NAMES) if code >> i & 1) or "none"


def run(x: torch.Tensor, code: np.ndarray, novel: list[int], seed: int, study: str) -> list[dict]:
    """Train on every single-pattern class outside ``novel``; score ``novel`` against known test wafers."""
    known = [c for c in [0, *(1 << i for i in range(8))] if c not in novel]
    side = np.digitize(np.random.default_rng(seed).random(len(code)), [0.6, 0.8])
    is_known = np.isin(code, known)
    tr, va, te = (np.flatnonzero(is_known & (side == s)) for s in range(3))
    new = np.flatnonzero(np.isin(code, novel) & (side == 2))
    y = np.searchsorted(known, code)
    cut = lambda i: x[torch.from_numpy(i).cuda()]  # noqa: E731
    net = train_cnn(cut(tr), torch.from_numpy(y[tr]).cuda(), len(known), seed, STEPS)
    (_, ztr), *rest = (infer(net, cut(i)) for i in (tr, va, te, new))
    f1 = f1_score(y[te], rest[1][0].argmax(1).cpu().numpy(), average="macro")
    methods = {"CNN-MSP": lambda l, z: 1 - l.float().softmax(1).amax(1),  # noqa: E741
               "CNN-Energy": lambda l, z: -l.float().logsumexp(1),  # noqa: E741
               "CNN-kNN": lambda l, z: knn(z, ztr)}  # noqa: E741
    rows = []
    for m, score in methods.items():
        sv, st, sn = (score(*r).float().cpu().numpy() for r in rest)
        thr = np.quantile(sv, 0.99)
        for c in novel:
            s = sn[code[new] == c]
            rows.append({"study": study, "novel": name(c), "seed": seed, "method": m, "known_macro_f1": f1,
                         "auroc": roc_auc_score(np.r_[np.ones(len(s)), np.zeros(len(st))], np.r_[s, st]),
                         "flag_rate_novel": (s > thr).mean(), "flag_rate_known": (st > thr).mean(), "n_novel": len(s)})
    return rows


def main() -> None:
    x, code = load()
    x = torch.from_numpy(x).cuda()
    mixed = [int(c) for c in np.unique(code) if c.bit_count() > 1]
    assert len(mixed) == 29, len(mixed)
    rows = []
    for seed in SEEDS:
        for study, novel in [*(("single", [1 << i]) for i in range(8)), ("mixed", mixed)]:
            t = time.time()
            rows += run(x, code, novel, seed, study)
            pd.DataFrame(rows).to_csv(OUT, index=False)
            print(seed, study, name(novel[0]) if study == "single" else "29 types", f"{time.time() - t:.0f}s", flush=True)


def verdict(d: pd.DataFrame, need: int, rng) -> tuple[pd.DataFrame, str]:
    cell = d.pivot_table(index=["novel", "seed"], columns="method", values="flag_rate_novel")
    diff = (cell["CNN-kNN"] - cell["CNN-MSP"]).unstack()
    mean = diff.mean(axis=1)
    lo, hi = cluster_mean_ci(diff, rng)
    ok = (mean > 0).sum() >= need and lo > 0
    worse = "、".join(f"{k} {v:+.1%}" for k, v in mean.items() if v <= 0) or "無"
    return cell.groupby("novel").mean(), (
        f"{(mean > 0).sum()}/{len(mean)} 種更高，平均差 {mean.mean():+.1%}，95% 區間 [{lo:+.1%}, {hi:+.1%}]。"
        f"**{'成立' if ok else '不成立'}**。沒有更高的圖樣：{worse}。")


def report() -> None:
    d = pd.read_csv(OUT)
    assert len(d) == 5 * 3 * (8 + 29), len(d)
    rng, cols = np.random.default_rng(0), ["CNN-MSP", "CNN-Energy", "CNN-kNN"]
    out = ["# 第二份資料：MixedWM38", "",
           "由 `python -m src.mixed report` 產生，規則見 [`docs/PREREG.md`](../docs/PREREG.md) 追加二。5 個種子。", ""]
    for study, need, title in (("single", 6, "H4：沒見過的單一圖樣"), ("mixed", 22, "H5：沒見過的混合圖樣")):
        g = d[d.study == study]
        t, text = verdict(g, need, rng)
        n, known = g.groupby("novel").n_novel.sum() // 3, g.groupby("method").flag_rate_known.mean()
        auc = g.pivot_table(index="novel", columns="method", values="auroc")
        out += [f"## {title}", "", f"CNN-kNN 對 CNN-MSP 的送檢率：{text}", "",
                f"已知類別 macro-F1 {g.known_macro_f1.mean():.3f}。已知晶圓的誤送檢率："
                + "、".join(f"{m} {known[m]:.2%}" for m in cols) + "。", "",
                "| 新圖樣 | 張數（5 個種子合計） | " + " | ".join(f"{m} 送檢率" for m in cols) + " | "
                + " | ".join(f"{m} AUROC" for m in cols) + " |", "| --- |" + " ---: |" * 7]
        out += [f"| {k} | {n[k]} | " + " | ".join(f"{t.loc[k, m]:.1%}" for m in cols) + " | "
                + " | ".join(f"{auc.loc[k, m]:.3f}" for m in cols) + " |" for k in t.index]
        out += ["| **平均** | | " + " | ".join(f"**{t[m].mean():.1%}**" for m in cols) + " | "
                + " | ".join(f"**{auc[m].mean():.3f}**" for m in cols) + " |", ""]
    out += ["## 同一指標在 WM-811K 上", "", "從既有結果檔重算，沒有重跑。", "",
            "| 種子 | " + " | ".join(cols) + " | CNN-kNN 較高的圖樣數 |", "| --- |" + " ---: |" * 4]
    for f, label in (("novelty.csv", "0 到 2"), ("fusion.csv", "3 到 7")):
        p = pd.read_csv(ROOT / "results" / f).pivot_table(index="novel", columns="method", values="flag_rate_novel")
        out.append(f"| {label} | " + " | ".join(f"{p[m].mean():.1%}" for m in cols)
                   + f" | {(p['CNN-kNN'] > p['CNN-MSP']).sum()}/8 |")
    (ROOT / "results" / "MIXED.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    report() if sys.argv[1:] == ["report"] else main()
