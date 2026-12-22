"""Read LSWMD.pkl without trusting it, and save the labelled wafers as plain arrays.

The file is a third-party pickle, and unpickling can run arbitrary code. ``Safe`` only
resolves the few pandas and numpy names the file needs, and refuses everything else.

    python -m src.load
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.compat import pickle_compat

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "LSWMD.pkl"
OUT = ROOT / "data" / "wafers.npz"
SIZE = 64
CLASSES = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]

ALLOWED = {
    ("copy_reg", "_reconstructor"), ("copyreg", "_reconstructor"),
    ("__builtin__", "object"), ("builtins", "object"),
    ("__builtin__", "slice"), ("builtins", "slice"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
    ("pandas.core.frame", "DataFrame"),
    ("pandas.core.internals", "BlockManager"),
    ("pandas.core.internals.managers", "BlockManager"),
    ("pandas.indexes.base", "_new_Index"), ("pandas.indexes.base", "Index"),
    ("pandas.indexes.range", "RangeIndex"),
    ("pandas.core.indexes.base", "_new_Index"), ("pandas.core.indexes.base", "Index"),
    ("pandas.core.indexes.range", "RangeIndex"),
}


class Safe(pickle_compat.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise RuntimeError(f"refused to load {module}.{name}")
        return super().find_class(module, name)


def first(x) -> str:
    """Labels are nested arrays such as [['none']]; unlabelled wafers hold an empty one."""
    a = np.asarray(x).ravel()
    return str(a[0]) if a.size else ""


def resize(m: np.ndarray) -> np.ndarray:
    """Nearest neighbour, so the three states (off wafer, good die, bad die) stay intact."""
    r = (np.arange(SIZE) + 0.5) * m.shape[0] / SIZE
    c = (np.arange(SIZE) + 0.5) * m.shape[1] / SIZE
    return m[r.astype(int)][:, c.astype(int)].astype(np.uint8)


def main() -> None:
    with RAW.open("rb") as fh:
        up = Safe(fh, encoding="latin1")
        df: pd.DataFrame = up.load()
    print("rows", len(df), list(df.columns))
    lab = df["failureType"].map(first)
    keep = lab.isin(CLASSES).to_numpy()
    split_col = next(c for c in df.columns if c.lower().startswith("tri") or c.lower().startswith("train"))
    d = df[keep]
    y = lab[keep].map(CLASSES.index).to_numpy(np.int8)
    lots = d["lotName"].astype(str).to_numpy()
    x = np.stack([resize(np.asarray(m)) for m in d["waferMap"]])
    assert set(np.unique(x)) <= {0, 1, 2}
    np.savez_compressed(OUT, x=x, y=y, lot=np.unique(lots, return_inverse=True)[1].astype(np.int32),
                        original=d[split_col].map(first).to_numpy(str))
    print("labelled", len(y), "lots", len(set(lots)))
    for i, c in enumerate(CLASSES):
        print(f"  {c:<10}{(y == i).sum():>8}")


if __name__ == "__main__":
    sys.exit(main())
