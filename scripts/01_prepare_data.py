"""Read LSWMD.pkl, check it against the published counts, and write compact files.

    python scripts/01_prepare_data.py --raw data/raw/LSWMD.pkl --out data/processed
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from waferae.data import (DEFECTS, NONE_ID, PUBLISHED, UNLABELLED, WaferStore, clean_label, ensure_dir,  # noqa: E402
                          grouped_split, leakage_groups, random_split, read_lswmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/LSWMD.pkl")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--unlabelled", type=int, default=30000, help="unlabelled wafers kept for the autoencoder")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = ensure_dir(a.out)

    col = read_lswmd(a.raw)
    maps = col["waferMap"]
    names = np.array([clean_label(v) for v in col["failureType"]])
    official = np.array([{"Training": 0, "Test": 1}.get(clean_label(v), -1) for v in col["trianTestLabel"]], np.int8)
    lot_names, lot = np.unique(col["lotName"].astype(str), return_inverse=True)
    code = {n: i for i, n in enumerate(DEFECTS)} | {"none": NONE_ID, "": UNLABELLED}
    label = np.array([code[n] for n in names], np.int16)

    counts = collections.Counter(names[names != ""].tolist())
    defect = (label >= 0) & (label < NONE_ID)
    shapes = np.array([m.shape for m in maps])
    # 1-pixel-wide strips and similar are corrupt records, not wafers
    tiny = shapes.min(1) < 5
    audit = {
        "wafers": int(len(maps)), "lots": int(len(lot_names)), "labelled": int((label >= 0).sum()),
        "defective": int(defect.sum()), "defective_share_of_all": float(defect.mean()),
        "defective_share_of_labelled": float(defect.sum() / (label >= 0).sum()),
        "distinct_shapes": int(len(np.unique(shapes, axis=0))),
        "defect_map_side_px": {q: float(np.percentile(shapes[defect].max(1), p)) for q, p in
                               (("min", 0), ("median", 50), ("p95", 95), ("max", 100))},
        "unusably_small_maps": int(tiny.sum()), "unusably_small_defect_maps": int((tiny & defect).sum()),
        "counts": {k: counts[k] for k in PUBLISHED},
        "matches_published_counts": all(counts[k] == v for k, v in PUBLISHED.items()),
    }

    # --- eight defect classes: the main task
    keep = np.flatnonzero(defect & ~tiny)
    d = WaferStore.from_maps([maps[i] for i in keep], label[keep], lot[keep], official[keep])
    groups = leakage_groups(d)
    split = grouped_split(d.label, groups, a.seed)
    rnd = random_split(d.label, a.seed)
    digest = np.array([d.digest(i) for i in range(len(d))])
    test_lots = np.isin(d.lot[rnd == 2], d.lot[rnd == 0])
    audit["defect_split"] = {
        "sizes": {n: int((split == k).sum()) for k, n in enumerate(("train", "val", "test"))},
        "per_class": {c: [int(((d.label == k) & (split == s)).sum()) for s in range(3)] for k, c in enumerate(DEFECTS)},
        "lots_shared_train_test": int(len(np.intersect1d(d.lot[split == 0], d.lot[split == 2]))),
        "maps_shared_train_test": int(len(np.intersect1d(digest[split == 0], digest[split == 2]))),
        "random_split_share_of_test_with_lotmate_in_train": float(test_lots.mean()),
        "duplicate_defect_maps": int(len(digest) - len(np.unique(digest))),
    }
    d.save(out / "defects.npz")
    np.savez_compressed(out / "defects_split.npz", grouped=split, random=rnd)

    held_out = np.unique(d.lot[split != 0])  # lots the autoencoder must never see

    # --- 'none' wafers for the nine-class run: every lot goes where its defects went, others at random
    rng = np.random.default_rng(a.seed)
    none = np.flatnonzero((label == NONE_ID) & ~tiny)
    side = rng.choice(3, size=len(lot_names), p=[0.70, 0.15, 0.15]).astype(np.int8)
    side[d.lot] = split
    none_split = side[lot[none]]
    n = WaferStore.from_maps([maps[i] for i in none], label[none], lot[none], official[none])
    n.save(out / "none.npz")
    np.savez_compressed(out / "none_split.npz", grouped=none_split)
    audit["none_split"] = {k: int((none_split == s).sum()) for s, k in enumerate(("train", "val", "test"))}

    # --- unlabelled wafers for the autoencoder, never from a validation or test lot
    held_out = np.union1d(held_out, np.flatnonzero(side != 0))
    pool = np.flatnonzero((label == UNLABELLED) & ~tiny & ~np.isin(lot, held_out))
    take = np.sort(rng.choice(pool, size=min(a.unlabelled, len(pool)), replace=False))
    u = WaferStore.from_maps([maps[i] for i in take], label[take], lot[take], official[take])
    u.save(out / "unlabelled.npz")
    audit["unlabelled_pool"], audit["unlabelled_kept"] = int(len(pool)), int(len(take))

    (out / "audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
