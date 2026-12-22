"""Apply the rules in docs/PREREG.md to results/novelty.csv and write results/SUMMARY.md.

    python -m src.analyze
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["CNN-MSP", "CNN-Energy", "CNN-kNN", "FM-MSP", "FM-kNN", "Hand-kNN"]
CNN = METHODS[:3]
B = 5000


def ci(values) -> tuple[float, float]:
    return tuple(np.nanpercentile(values, [2.5, 97.5]))


def cluster_mean_ci(diff: pd.DataFrame, rng) -> tuple[float, float]:
    """Resample patterns, not cells: three seeds of one pattern are not independent evidence."""
    m = diff.mean(axis=1).to_numpy()
    return ci([rng.choice(m, len(m)).mean() for _ in range(B)])


def spearman_ci(a, b, groups, rng, by_group: bool) -> tuple[float, float]:
    out = []
    names = np.unique(groups)
    for _ in range(B):
        i = (np.concatenate([np.flatnonzero(groups == g) for g in rng.choice(names, len(names))])
             if by_group else rng.integers(0, len(a), len(a)))
        out.append(spearmanr(a[i], b[i])[0])
    return ci(out)


def table(d: pd.DataFrame, col: str, fmt: str, agg: str = "mean") -> list[str]:
    p = d.pivot_table(index="novel", columns="method", values=col, aggfunc=agg)[METHODS]
    rows = ["| 新缺陷 | " + " | ".join(METHODS) + " |", "| --- |" + " ---: |" * len(METHODS)]
    show = lambda v: "從未" if np.isinf(v) else format(v, fmt)  # noqa: E731
    rows += [f"| {k} | " + " | ".join(show(v) for v in r) + " |" for k, r in zip(p.index, p.to_numpy())]
    if agg == "mean":
        rows.append("| **平均** | " + " | ".join(f"**{show(v)}**" for v in p.mean()) + " |")
    return rows


def main() -> None:
    d = pd.read_csv(ROOT / "results" / "novelty.csv")
    assert len(d) == 8 * 3 * len(METHODS), len(d)
    rng = np.random.default_rng(0)
    cell = d.pivot_table(index=["novel", "seed"], columns="method", values="auroc_vs_patterns")

    msp = d[d.method == "CNN-MSP"]
    f1, au, g = msp.known_macro_f1.to_numpy(), msp.auroc_vs_patterns.to_numpy(), msp.novel.to_numpy()
    rho = spearmanr(f1, au)[0]
    r_cell, r_group = spearman_ci(f1, au, g, rng, False), spearman_ci(f1, au, g, rng, True)

    def compare(ref: pd.Series) -> tuple[int, float, tuple[float, float]]:
        diff = (cell["FM-kNN"] - ref).unstack()
        return int((diff.mean(axis=1) > 0).sum()), float(diff.to_numpy().mean()), cluster_mean_ci(diff, rng)

    single = cell[CNN].mean().idxmax()
    strict, loose = compare(cell[CNN].max(axis=1)), compare(cell[single])
    ok1 = r_cell[0] <= 0
    ok2 = strict[0] >= 6 and strict[2][0] > 0
    known = {m: d[d.method == m].known_macro_f1.astype(float).mean() for m in ("CNN-MSP", "FM-MSP")}

    out = ["# 結果：沒見過的晶圓缺陷", "",
           "由 `python -m src.analyze` 產生，規則見 [`docs/PREREG.md`](../docs/PREREG.md)。"
           "8 種圖樣各當一次新缺陷，各 3 個種子；同一批晶圓不跨訓練與測試。", "",
           "## 預先登記的主張", "",
           "| 主張 | 結果 | 判定 |", "| --- | --- | --- |",
           f"| 分類分數不能代表發現新缺陷的能力 | Spearman {rho:.2f}，95% 區間 [{r_cell[0]:.2f}, {r_cell[1]:.2f}]"
           f"；按圖樣重抽 [{r_group[0]:.2f}, {r_group[1]:.2f}] | {'成立' if ok1 else '不成立'} |",
           f"| 凍結特徵較能發現新缺陷 | 對每組最好的 CNN 分數：{strict[0]}/8 種更高，平均差 {strict[1]:+.3f}，"
           f"95% 區間 [{strict[2][0]:+.3f}, {strict[2][1]:+.3f}] | {'成立' if ok2 else '不成立'} |", "",
           f"第二項採較嚴的讀法：每一組都跟當組最好的 CNN 分數比。改跟整體最好的單一方法 {single} 比："
           f"{loose[0]}/8 種更高，平均差 {loose[1]:+.3f}，95% 區間 [{loose[2][0]:+.3f}, {loose[2][1]:+.3f}]。", "",
           f"已知類別 macro-F1：CNN {known['CNN-MSP']:.3f}，凍結特徵加線性分類器 {known['FM-MSP']:.3f}。", "",
           "## AUROC：新缺陷對已知缺陷（主要指標）", "", *table(d, "auroc_vs_patterns", ".3f"), "",
           "## AUROC：新缺陷對正常晶圓", "", *table(d, "auroc_vs_none", ".3f"), "",
           "## 只複檢分數最高的 1%，抓到多少新缺陷", "", *table(d, "recall_at_1pct", ".1%"), "",
           "## 新缺陷出現第幾片後第一次送檢（三個種子的中位數）", "",
           *table(d, "delay", ".0f", "median"), "",
           "## 誤送檢率：不是新缺陷卻送檢", "", *table(d, "flag_rate_known", ".2%"), ""]
    (ROOT / "results" / "SUMMARY.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
