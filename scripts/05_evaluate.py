"""Everything reported besides the training runs themselves.

1. Latent test : a plain logistic regression on the frozen autoencoder latent. It never saw the network's
                 layers train on a label, so its score measures what the unsupervised code preserved.
2. Baseline    : random forest on 26 hand-made features.
3. Robustness  : test accuracy when a share of the dies is flipped, and when wafers are rotated.
4. Summary     : one table over all runs.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from waferae import engine as E  # noqa: E402
from waferae.augment import AugmentConfig, make_batch  # noqa: E402
from waferae.baseline import features  # noqa: E402
from waferae.models import AutoEncoder, WaferClassifier  # noqa: E402
from waferae.setup import defect_pools, load_config, parser  # noqa: E402

NOISE = [0.0, 0.01, 0.02, 0.05, 0.10, 0.15]


def load_classifier(path):
    ck = torch.load(path, weights_only=True)
    c = ck["config"]
    m = WaferClassifier(len(ck["classes"]), c["size"], c["width"], c["latent"], c["kernel"])
    m.load_state_dict(ck["state"])
    return m.to(E.device(), memory_format=torch.channels_last).eval(), ck


class _LatentOnly(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder


def pack(te, pred):
    m = E.metrics(te.label, pred, 8)
    m["ci95"] = E.lot_bootstrap(te.label, pred, te.lot, 8)
    m["confusion"] = E.confusion(te.label, pred, 8).tolist()
    return m


def main():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    a = parser(__doc__).parse_args()
    load_config(a)
    out, models = Path(a.out), Path(a.models)
    tr, va, te = defect_pools(a.data)

    ck = torch.load(models / "autoencoder.pt", weights_only=True)
    c = ck["config"]
    ae = AutoEncoder(c["size"], c["width"], c["latent"], c["kernel"])
    ae.load_state_dict(ck["state"])
    ae.to(E.device(), memory_format=torch.channels_last).eval()

    # 1. latent test
    lat = {n: E.predict(_LatentOnly(ae.encoder), p, c["size"], what="latent") for n, p in (("tr", tr), ("va", va), ("te", te))}
    best = None
    for reg in (0.01, 0.1, 1.0, 10.0):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=reg, max_iter=3000, class_weight="balanced")).fit(lat["tr"], tr.label)
        s = E.metrics(va.label, clf.predict(lat["va"]), 8)["macro_f1"]
        if best is None or s > best[0]:
            best = (s, reg, clf)
    probe = pack(te, best[2].predict(lat["te"])) | {"C": best[1]}
    print(f"latent + logistic regression : accuracy {probe['accuracy']:.4f}  macro-F1 {probe['macro_f1']:.4f}", flush=True)
    np.savez_compressed(out / "latent_test.npz", z=lat["te"].astype(np.float32), y=te.label)

    # how much of the added noise survives the autoencoder: compare its output for a noisy and a clean copy
    pick = np.random.default_rng(0).choice(len(te), 2000, replace=False)
    clean, noisy = make_batch(te, pick, c["size"]), make_batch(te, pick, c["size"], rng=np.random.default_rng(1), noise=0.05)
    o1, o2 = (np.concatenate([ae.clean(torch.from_numpy(x[s:s + 256])).numpy() for s in range(0, len(x), 256)]) for x in (clean, noisy))
    die = 1 - clean[:, 0]
    drift = {"noise": 0.05, "input_mse": float((((noisy[:, 2] - clean[:, 2]) ** 2) * die).sum() / die.sum()),
             "output_mse": float((((o2[:, 2] - o1[:, 2]) ** 2) * die).sum() / die.sum())}
    drift["share_of_noise_removed"] = 1 - drift["output_mse"] / drift["input_mse"]
    print("autoencoder noise suppression:", drift, flush=True)

    # 2. classical baseline
    X = {n: np.array([features(p[i]) for i in range(len(p))]) for n, p in (("tr", tr), ("te", te))}
    rf = RandomForestClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=-1, random_state=0).fit(X["tr"], tr.label)
    forest = pack(te, rf.predict(X["te"])) | {"n_features": int(X["tr"].shape[1])}
    print(f"random forest                : accuracy {forest['accuracy']:.4f}  macro-F1 {forest['macro_f1']:.4f}", flush=True)
    E.save_json(out / "baselines.json", {"latent_logistic_regression": probe, "random_forest": forest, "autoencoder_noise": drift})

    # 3. robustness
    rob = {"noise": NOISE, "runs": {}}
    turn = AugmentConfig(flip=True, rotate_deg=180, translate=0.0, shear_deg=0.0, noise_max=0.0)
    for path in sorted(glob.glob(str(models / "main_s*.pt")) + glob.glob(str(models / "no_noise_s*.pt"))):
        model, info = load_classifier(path)
        name, rows = Path(path).stem, []
        for p in NOISE:
            m = E.metrics(te.label, E.predict(model, te, info["config"]["size"], noise=p, seed=1).argmax(1), 8)
            rows.append({k: m[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")})
        m = E.metrics(te.label, E.predict(model, te, info["config"]["size"], augment=turn, seed=1).argmax(1), 8)
        rob["runs"][name] = {"by_noise": rows, "rotated": {k: m[k] for k in ("accuracy", "macro_f1")}}
        print(f"{name:12s} accuracy by noise " + " ".join(f"{r['accuracy']:.3f}" for r in rows) + f"  rotated {m['accuracy']:.3f}", flush=True)
    E.save_json(out / "robustness.json", rob)

    # 4. summary over runs
    keys = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_precision")
    by_run = {}
    for f in sorted(glob.glob(str(out / "run_*.json"))):
        r = json.loads(Path(f).read_text())
        by_run.setdefault(r["run"], []).append(r["test"])
    table = {k: {"seeds": len(v), **{m: {"mean": float(np.mean([t[m] for t in v])), "sd": float(np.std([t[m] for t in v], ddof=1)) if len(v) > 1 else None}
                                    for m in keys}} for k, v in by_run.items()}
    for n, m in (("latent_logistic_regression", probe), ("random_forest", forest)):
        table[n] = {"seeds": 1, **{k: {"mean": m[k], "sd": None} for k in keys}}
    E.save_json(out / "summary.json", table)
    print(f"\n{'run':28s}{'seeds':>6s}" + "".join(f"{k:>20s}" for k in keys))
    for n, r in table.items():
        print(f"{n:28s}{r['seeds']:6d}" + "".join(f"{r[k]['mean']:20.4f}" for k in keys))


if __name__ == "__main__":
    main()
