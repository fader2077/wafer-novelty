"""Does unseen-defect detection survive INT8 and a small reference set?

Protocol and decision rules: docs/PREREG.md, addendum 3.

    python -m src.deploy          # train, quantize, score; writes results/deploy.csv
    python -m src.deploy speed    # single-thread CPU timing; writes results/deploy_speed.json
    python -m src.deploy report   # apply the rules; writes results/DEPLOY.md
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from sklearn.metrics import f1_score

from src.analyze import cluster_mean_ci
from src.load import CLASSES
from src.run import K, NONE_CAP, ROOT, infer, knn, lot_split, onehot, train_cnn

OUT, SPEED = ROOT / "results" / "deploy.csv", ROOT / "results" / "deploy_speed.json"
KEEP = ROOT / "data" / "deploy"          # the last model pair, for timing
SEEDS, GALLERY, THREADS = (8, 9, 10), 1000, 6
SETTINGS = ["FP32", "INT8", "FP32-1000", "INT8-1000"]


def to_numpy(x: torch.Tensor) -> np.ndarray:
    return onehot(x).cpu().numpy()


class Reader(CalibrationDataReader):
    def __init__(self, x: np.ndarray):
        self.batches = iter([{"wafer": x[i:i + 64]} for i in range(0, len(x), 64)])

    def get_next(self):
        return next(self.batches, None)


def export(net, calibration: torch.Tensor, folder: Path) -> tuple[Path, Path]:
    """Write the network as FP32 and as statically quantized INT8 ONNX files."""
    folder.mkdir(parents=True, exist_ok=True)
    fp32, ready, int8 = (folder / f"{n}.onnx" for n in ("fp32", "ready", "int8"))
    cpu = net.cpu().to(memory_format=torch.contiguous_format)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(cpu, torch.zeros(1, 3, 64, 64), str(fp32), input_names=["wafer"],
                          output_names=["logits", "feature"], opset_version=17, dynamo=False,
                          dynamic_axes={k: {0: "n"} for k in ("wafer", "logits", "feature")})
    quant_pre_process(str(fp32), str(ready))
    quantize_static(str(ready), str(int8), Reader(to_numpy(calibration)), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    ready.unlink()
    net.cuda()
    return fp32, int8


def session(path: Path, threads: int = THREADS) -> ort.InferenceSession:
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    o.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def infer_onnx(path: Path, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    s = session(path)
    parts = [s.run(None, {"wafer": to_numpy(x[i:i + 256])}) for i in range(0, len(x), 256)]
    return tuple(torch.from_numpy(np.concatenate([p[j] for p in parts])).cuda() for j in (0, 1))


def small_gallery(y: np.ndarray, rng, size: int = GALLERY) -> np.ndarray:
    """The same number of wafers per class; a class with fewer gives all it has."""
    each = size // len(np.unique(y))
    return np.concatenate([rng.permutation(np.flatnonzero(y == c))[:each] for c in np.unique(y)])


def one(x, y, lot, novel: int, seed: int) -> list[dict]:
    rng, side = np.random.default_rng(1000 * seed + novel), lot_split(lot, seed)
    known = [c for c in range(len(CLASSES)) if c != novel]
    tr = np.flatnonzero((side == 0) & (y != novel))
    nones = tr[y[tr] == 0]
    tr = np.r_[tr[y[tr] > 0], rng.choice(nones, min(NONE_CAP, len(nones)), replace=False)]
    va, te = np.flatnonzero((side == 1) & (y != novel)), np.flatnonzero(side == 2)
    assert not set(lot[tr]) & set(lot[te]) and not set(lot[va]) & set(lot[te])
    yk = np.searchsorted(known, y)
    cut = lambda i: x[torch.from_numpy(i).cuda()]  # noqa: E731

    net = train_cnn(cut(tr), torch.from_numpy(yk[tr]).cuda(), len(known), seed)
    outputs = {"FP32": [infer(net, cut(i)) for i in (tr, va, te)]}
    _, int8 = export(net, cut(rng.choice(tr, 512, replace=False)), KEEP)
    outputs["INT8"] = [infer_onnx(int8, cut(i)) for i in (tr, va, te)]
    pick = torch.from_numpy(small_gallery(yk[tr], rng)).cuda()

    rows, new = [], y[te] == novel
    for kind, ((_, ztr), (_, zva), (lte, zte)) in outputs.items():
        f1 = f1_score(yk[te][~new], lte.argmax(1).cpu().numpy()[~new], average="macro")
        for suffix, ref in (("", ztr), (f"-{GALLERY}", ztr[pick])):
            sv, st = knn(zva, ref).cpu().numpy(), knn(zte, ref).cpu().numpy()
            thr, top = np.quantile(sv, 0.99), np.argsort(-st)[: len(st) // 100]
            rows.append({"novel": CLASSES[novel], "seed": seed, "setting": kind + suffix, "known_macro_f1": f1,
                         "flag_rate_novel": (st[new] > thr).mean(), "flag_rate_known": (st[~new] > thr).mean(),
                         "recall_at_1pct": new[top].sum() / new.sum(), "n_gallery": len(ref)})
    np.save(KEEP / "gallery.npy", outputs["INT8"][0][1].cpu().numpy())
    np.save(KEEP / "gallery_small.npy", outputs["INT8"][0][1][pick].cpu().numpy())
    return rows


def main() -> None:
    d = np.load(ROOT / "data" / "wafers.npz")
    x, y, rows = torch.from_numpy(d["x"]).cuda(), d["y"].astype(int), []
    for seed in SEEDS:
        for novel in range(1, len(CLASSES)):
            t = time.time()
            rows += one(x, y, d["lot"], novel, seed)
            pd.DataFrame(rows).to_csv(OUT, index=False)
            print(seed, CLASSES[novel], f"{time.time() - t:.0f}s",
                  {r["setting"]: round(float(r["flag_rate_novel"]), 3) for r in rows[-4:]}, flush=True)


def speed() -> None:
    """Median time for one wafer on one CPU thread: network, then distance to the reference set."""
    x = to_numpy(torch.from_numpy(np.load(ROOT / "data" / "wafers.npz")["x"][:300]))
    res = {}
    for kind in ("fp32", "int8"):
        s, t = session(KEEP / f"{kind}.onnx", 1), []
        for w in x:
            a = time.perf_counter()
            z = s.run(["feature"], {"wafer": w[None]})[0]
            t.append(time.perf_counter() - a)
        res[kind] = {"ms": float(np.median(t[50:]) * 1e3), "file_mb": (KEEP / f"{kind}.onnx").stat().st_size / 1e6}
    torch.set_num_threads(1)
    for kind in ("gallery", "gallery_small"):
        ref, t = torch.nn.functional.normalize(torch.from_numpy(np.load(KEEP / f"{kind}.npy")), dim=1), []
        q = torch.nn.functional.normalize(torch.from_numpy(z), dim=1)
        for _ in range(300):
            a = time.perf_counter()
            (q @ ref.T).topk(K, 1)
            t.append(time.perf_counter() - a)
        res[kind] = {"ms": float(np.median(t[50:]) * 1e3), "wafers": len(ref), "file_mb": ref.numel() * 4 / 1e6}
    SPEED.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


def report() -> None:
    d = pd.read_csv(OUT)
    assert len(d) == 3 * 8 * 4, len(d)
    rng, sp = np.random.default_rng(0), json.loads(SPEED.read_text(encoding="utf-8"))
    cell = d.pivot_table(index=["novel", "seed"], columns="setting", values="flag_rate_novel")
    f1 = d.groupby("setting").known_macro_f1.mean()
    drop = f1["FP32"] - f1["INT8"]

    def compare(name: str) -> tuple[str, float]:
        diff = (cell[name] - cell["FP32"]).unstack()
        lo, hi = cluster_mean_ci(diff, rng)
        worst = diff.mean(axis=1)
        return (f"{diff.to_numpy().mean():+.1%}，95% 區間 [{lo:+.1%}, {hi:+.1%}]；"
                f"最差的圖樣 {worst.idxmin()} {worst.min():+.1%}"), lo

    (t6, lo6), (t7, lo7) = compare("INT8"), compare("INT8-1000")
    ok6, ok7 = lo6 > -0.03 and drop < 0.01, lo7 > -0.03
    out = ["# 上線可行性：INT8 與精簡參考集", "",
           "由 `python -m src.deploy report` 產生，規則見 [`docs/PREREG.md`](../docs/PREREG.md) 追加三。3 個新種子，每種圖樣輪流留出。", "",
           "| 主張 | 送檢率差距（對 FP32 加完整參考集） | 判定 |", "| --- | --- | --- |",
           f"| H6：INT8 不影響發現新缺陷 | {t6}；macro-F1 {f1['FP32']:.3f} 變成 {f1['INT8']:.3f} | {'成立' if ok6 else '不成立'} |",
           f"| H7：INT8 加 1,000 片參考集仍可用 | {t7} | {'成立' if ok7 else '不成立'} |", "",
           "## 新缺陷送檢率", "", "| 新缺陷 | " + " | ".join(SETTINGS) + " |", "| --- |" + " ---: |" * 4]
    p = d.pivot_table(index="novel", columns="setting", values="flag_rate_novel")[SETTINGS]
    out += [f"| {k} | " + " | ".join(f"{v:.1%}" for v in r) + " |" for k, r in zip(p.index, p.to_numpy())]
    out.append("| **平均** | " + " | ".join(f"**{v:.1%}**" for v in p.mean()) + " |")
    m = d.groupby("setting")[["flag_rate_known", "recall_at_1pct"]].mean()
    out += ["", "| 其他指標（平均） | " + " | ".join(SETTINGS) + " |", "| --- |" + " ---: |" * 4,
            "| 已知晶圓誤送檢率 | " + " | ".join(f"{m.flag_rate_known[s]:.2%}" for s in SETTINGS) + " |",
            "| 前 1% 複檢召回率 | " + " | ".join(f"{m.recall_at_1pct[s]:.1%}" for s in SETTINGS) + " |", "",
            "## 單執行緒 CPU 每片耗時（Intel i7-13700，中位數）", "",
            "| 步驟 | 耗時 | 大小 |", "| --- | ---: | ---: |",
            f"| 模型 FP32 | {sp['fp32']['ms']:.2f} ms | {sp['fp32']['file_mb']:.1f} MB |",
            f"| 模型 INT8 | {sp['int8']['ms']:.2f} ms | {sp['int8']['file_mb']:.1f} MB |",
            f"| 比對完整參考集（{sp['gallery']['wafers']:,} 片） | {sp['gallery']['ms']:.2f} ms | {sp['gallery']['file_mb']:.1f} MB |",
            f"| 比對精簡參考集（{sp['gallery_small']['wafers']:,} 片） | {sp['gallery_small']['ms']:.3f} ms | {sp['gallery_small']['file_mb']:.1f} MB |"]
    (ROOT / "results" / "DEPLOY.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    {"speed": speed, "report": report}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)()
