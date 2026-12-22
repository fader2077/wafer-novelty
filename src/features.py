"""Frozen DINOv3 features and hand-made density features for every labelled wafer.

    python -m src.features
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import timm
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
MODEL = "vit_base_patch16_dinov3.lvd1689m"


def hand_features(x: np.ndarray, rings: int = 8, sectors: int = 8) -> np.ndarray:
    """Share of failing dies per ring, per sector, and overall.

    Sectors are sorted, because where a wafer notch points should not matter.
    """
    n = x.shape[1]
    yy, xx = np.mgrid[:n, :n] - (n - 1) / 2
    r = np.hypot(yy, xx) / (n / 2)
    ring = np.minimum((r * rings).astype(int), rings - 1)
    sector = ((np.arctan2(yy, xx) + np.pi) / (2 * np.pi) * sectors).astype(int) % sectors
    bad, die = (x == 2).reshape(len(x), -1), (x > 0).reshape(len(x), -1)

    def share(groups: np.ndarray, k: int) -> np.ndarray:
        onehot = np.eye(k, dtype=np.float32)[groups.ravel()]
        return (bad.astype(np.float32) @ onehot) / np.maximum(die.astype(np.float32) @ onehot, 1)

    total = bad.sum(1, keepdims=True) / np.maximum(die.sum(1, keepdims=True), 1)
    return np.hstack([share(ring, rings), np.sort(share(sector, sectors), 1), total]).astype(np.float32)


@torch.inference_mode()
def dino_features(x: np.ndarray, batch: int = 256) -> np.ndarray:
    net = timm.create_model(MODEL, pretrained=True, num_classes=0).cuda().eval()
    cfg = timm.data.resolve_data_config({}, model=net)
    mean = torch.tensor(cfg["mean"], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device="cuda").view(1, 3, 1, 1)
    out = []
    for i in range(0, len(x), batch):
        t = torch.from_numpy(x[i:i + batch]).cuda().float().div(2)[:, None]
        t = F.interpolate(t, size=224, mode="nearest").expand(-1, 3, -1, -1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(net((t - mean) / std).float().half().cpu())
    return torch.cat(out).numpy()


if __name__ == "__main__":
    x = np.load(ROOT / "data" / "wafers.npz")["x"]
    np.save(ROOT / "data" / "hand.npy", np.concatenate(
        [hand_features(x[i:i + 5000]) for i in range(0, len(x), 5000)]))
    f = dino_features(x)
    np.save(ROOT / "data" / "dino.npy", f)
    print("features", f.shape)
