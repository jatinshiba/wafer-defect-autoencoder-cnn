"""WM-811K loading, cleaning, storage and leakage-safe splitting.

LSWMD.pkl was written by Python 2 with a very old pandas. Two problems follow:
  1. current pandas cannot open it (the modules it names no longer exist);
  2. a pickle can run arbitrary code when loaded, and this one is usually
     downloaded from a third party.
`read_lswmd` solves both: it maps the ten harmless names the file needs to small
stand-ins and refuses anything else.
"""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np

DEFECTS = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]
NONE = "none"
UNLABELLED = -1
NONE_ID = len(DEFECTS)  # 8

# Published label counts, used to check that a download is the real file.
PUBLISHED = {"Center": 4294, "Donut": 555, "Edge-Loc": 5189, "Edge-Ring": 9680, "Loc": 3593,
             "Near-full": 149, "Random": 866, "Scratch": 1193, "none": 147431}


# --------------------------------------------------------------------------- reading
class _Bag:
    """Inert stand-in for the pandas containers stored in the pickle."""

    def __init__(self, *args, **kwargs):
        self.args = args

    def __setstate__(self, state):
        self.state = state


def _new_index(cls, d):
    return d


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        core = getattr(np, "_core", None) or np.core
        allowed = {
            ("pandas.core.frame", "DataFrame"): _Bag,
            ("pandas.core.internals", "BlockManager"): _Bag,
            ("pandas.indexes.base", "_new_Index"): _new_index,
            ("pandas.indexes.base", "Index"): _Bag,
            ("pandas.indexes.range", "RangeIndex"): _Bag,
            ("numpy.core.multiarray", "_reconstruct"): core.multiarray._reconstruct,
            ("numpy.core.multiarray", "scalar"): core.multiarray.scalar,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("__builtin__", "slice"): slice,
            ("builtins", "slice"): slice,
        }
        try:
            return allowed[(module, name)]
        except KeyError:
            raise pickle.UnpicklingError(f"refused to import {module}.{name}") from None


def _names(axis) -> list:
    if isinstance(axis, dict) and "data" in axis:
        return [str(v) for v in axis["data"]]
    return []


def read_lswmd(path) -> dict:
    """Return {column: numpy array} for LSWMD.pkl without using pandas."""
    with open(path, "rb") as f:
        frame = _SafeUnpickler(f, encoding="latin1").load()
    manager = frame.state["_data"]
    axes, blocks, block_items = manager.state[0], manager.state[1], manager.state[2]
    columns = {}
    for values, items in zip(blocks, block_items):
        for row, name in enumerate(_names(items)):
            columns[name] = values[row]
    missing = {"waferMap", "lotName", "failureType"} - set(columns)
    if missing:
        raise ValueError(f"columns not found: {missing}; got {sorted(columns)}, axes {axes!r:.200}")
    return columns


def clean_label(v) -> str:
    """Labels are nested arrays such as [['Edge-Ring']]; unlabelled wafers hold []."""
    a = np.asarray(v, dtype=object).ravel()
    return "" if a.size == 0 else str(a[0])


# --------------------------------------------------------------------------- storage
class WaferStore:
    """Variable-size wafer maps in one flat uint8 buffer (codes 0 no die, 1 good, 2 failed)."""

    def __init__(self, flat, offset, shape, label, lot, official):
        self.flat, self.offset, self.shape = flat, offset, shape
        self.label, self.lot, self.official = label, lot, official

    @classmethod
    def from_maps(cls, maps, label, lot, official):
        shape = np.array([m.shape for m in maps], dtype=np.int32).reshape(-1, 2)
        size = shape.prod(1).astype(np.int64)
        offset = np.concatenate([[0], np.cumsum(size)])
        flat = np.empty(offset[-1], np.uint8)
        for i, m in enumerate(maps):
            flat[offset[i]:offset[i + 1]] = np.asarray(m, np.uint8).ravel()
        return cls(flat, offset, shape, np.asarray(label, np.int16), np.asarray(lot, np.int32),
                   np.asarray(official, np.int8))

    def __len__(self):
        return len(self.shape)

    def __getitem__(self, i) -> np.ndarray:
        h, w = self.shape[i]
        return self.flat[self.offset[i]:self.offset[i + 1]].reshape(h, w)

    def save(self, path):
        np.savez_compressed(path, flat=self.flat, offset=self.offset, shape=self.shape,
                            label=self.label, lot=self.lot, official=self.official)

    @classmethod
    def load(cls, path):
        z = np.load(path)  # allow_pickle stays False
        return cls(*(z[k] for k in ("flat", "offset", "shape", "label", "lot", "official")))

    def digest(self, i) -> str:
        h, w = self.shape[i]
        return hashlib.md5(f"{h}x{w}".encode() + self[i].tobytes()).hexdigest()


# --------------------------------------------------------------------------- splitting
def leakage_groups(store: WaferStore) -> np.ndarray:
    """Group wafers that must stay on one side of a split: same lot, or identical map."""
    n = len(store)
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    seen = {}
    for i in range(n):
        for key in (("lot", int(store.lot[i])), ("map", store.digest(i))):
            j = seen.setdefault(key, i)
            ra, rb = find(i), find(j)
            if ra != rb:
                parent[ra] = rb
    return np.array([find(i) for i in range(n)])


def grouped_split(label, groups, seed=0, folds=20, n_val=3, n_test=3):
    """70/15/15 split, stratified by class, with whole groups kept together. 0/1/2 = train/val/test."""
    from sklearn.model_selection import StratifiedGroupKFold
    fold = np.empty(len(label), int)
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for k, (_, te) in enumerate(cv.split(np.zeros(len(label)), label, groups)):
        fold[te] = k
    split = np.zeros(len(label), np.int8)
    split[fold < n_test] = 2
    split[(fold >= n_test) & (fold < n_test + n_val)] = 1
    return split


def random_split(label, seed=0, val=0.15, test=0.15):
    """Plain stratified split that ignores lots. Kept only to show how much it flatters a model."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(label))
    rest, te = train_test_split(idx, test_size=test, stratify=label, random_state=seed)
    tr, va = train_test_split(rest, test_size=val / (1 - test), stratify=label[rest], random_state=seed)
    split = np.zeros(len(label), np.int8)
    split[va], split[te] = 1, 2
    return split


def ensure_dir(p) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p
