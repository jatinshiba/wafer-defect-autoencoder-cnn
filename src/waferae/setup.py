"""Shared start-up code for the scripts: arguments, configuration and data pools."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from .data import WaferStore, ensure_dir
from .engine import Pool

ROOT = Path(__file__).resolve().parents[2]


def parser(doc):
    ap = argparse.ArgumentParser(description=doc)
    ap.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    ap.add_argument("--data", default=str(ROOT / "data/processed"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--size", type=int, help="override the input size")
    return ap


def load_config(args) -> dict:
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.size:
        cfg["size"] = args.size
    ensure_dir(args.out)
    ensure_dir(args.models)
    return cfg


def flat(cfg, block, **over) -> dict:
    """Merge shared settings with one block, so training code gets a single flat dict."""
    base = {k: cfg[k] for k in ("seed", "size", "width", "latent", "kernel")}
    return {**base, "augment": dict(cfg["augment"]), **cfg[block], **over}


def with_tuned(cfg, out) -> dict:
    """Apply the tuned values from step 3, if that step has been run."""
    p = Path(out) / "best_params.json"
    if p.exists():
        best = json.loads(p.read_text())["params"]
        for k, v in best.items():
            if k == "noise_max":
                cfg["augment"]["noise_max"] = v
            else:
                cfg["classifier"][k] = v
    return cfg


def defect_pools(data, split="grouped"):
    store = WaferStore.load(Path(data) / "defects.npz")
    s = np.load(Path(data) / "defects_split.npz")[split]
    return tuple(Pool([(store, np.flatnonzero(s == k))]) for k in range(3))


def nine_class_pools(data, split="grouped", seed=0):
    """Eight defects plus every 'none' wafer, in the proportions a fab would see (about 85% 'none')."""
    d = WaferStore.load(Path(data) / "defects.npz")
    n = WaferStore.load(Path(data) / "none.npz")
    ds = np.load(Path(data) / "defects_split.npz")[split]
    if split == "grouped":
        ns = np.load(Path(data) / "none_split.npz")["grouped"]
    else:
        ns = np.random.default_rng(seed).choice(3, size=len(n), p=[0.70, 0.15, 0.15])
    return tuple(Pool([(d, np.flatnonzero(ds == k)), (n, np.flatnonzero(ns == k))]) for k in range(3))
