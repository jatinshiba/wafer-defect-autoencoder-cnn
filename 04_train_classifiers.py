"""Supervised step: train the AutoEncoder-CNN and the versions it is compared with.

    python scripts/04_train_classifiers.py --runs main scratch no_noise cleaned random_split nine_class

main          encoder pretrained as an autoencoder, then fine-tuned with labels   (the project's model)
scratch       identical network and settings, random starting weights             (does pretraining help?)
no_noise      as main, trained without die-flip noise                            (does noise augmentation help?)
cleaned       CNN trained on the autoencoder's cleaned maps                      ("clean first, then classify")
random_split  as main, but wafers of one lot may fall on both sides              (how much does leakage flatter?)
nine_class    as main, with every defect-free wafer added as class 'none', in real proportions and with
              no class weights                                                   (the real fab setting)
nine_class_random  the same on an ordinary random split                          (how most published scores are made)
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from waferae import engine as E  # noqa: E402
from waferae.data import DEFECTS  # noqa: E402
from waferae.models import AutoEncoder, n_params  # noqa: E402
from waferae.setup import defect_pools, flat, load_config, nine_class_pools, parser, with_tuned  # noqa: E402


def load_autoencoder(models):
    ck = torch.load(Path(models) / "autoencoder.pt", weights_only=True)
    c = ck["config"]
    ae = AutoEncoder(c["size"], c["width"], c["latent"], c["kernel"])
    ae.load_state_dict(ck["state"])
    return ae.to(E.device(), memory_format=torch.channels_last).eval()


def main():
    ap = parser(__doc__)
    ap.add_argument("--runs", nargs="+", default=["main"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--labels", type=float, default=1.0, help="share of the training labels to use, e.g. 0.1")
    a = ap.parse_args()
    cfg = with_tuned(load_config(a), a.out)
    ae = load_autoencoder(a.models)
    enc = {k: v.cpu() for k, v in ae.encoder.state_dict().items()}

    for run in a.runs:
        for seed in a.seeds:
            c = flat(cfg, "classifier", seed=seed)
            if a.epochs:
                c["epochs"] = a.epochs
            classes, transform, start = list(DEFECTS), None, enc
            pools = defect_pools(a.data, "random" if run == "random_split" else "grouped")
            if run == "scratch":
                start = None
            elif run == "no_noise":
                c["augment"]["noise_max"] = 0.0
            elif run == "cleaned":
                transform, start = ae.clean, None
            elif run in ("nine_class", "nine_class_random"):
                pools = nine_class_pools(a.data, "random" if run.endswith("random") else "grouped")
                classes = classes + ["none"]
                c["epochs"] = a.epochs or 14
                c["class_weight_power"] = 0.0           # keep the real proportions, so 'none' stays the default answer
            elif run not in ("main", "random_split"):
                raise SystemExit(f"unknown run {run}")
            tr, va, te = pools
            label = run
            if a.labels < 1:  # fewer wafers per epoch, so more epochs; validation is scored 12 times in all
                tr = tr.fraction(a.labels, seed)
                label = f"{run}_f{round(100 * a.labels)}"
                c["epochs"] = a.epochs or round(c["epochs"] * min(8, 0.3 / a.labels))
                c["batch"], c["eval_every"] = 64, max(1, c["epochs"] // 12)
            name = f"{label}_s{seed}"
            print(f"[{name}] train {len(tr)}  val {len(va)}  test {len(te)}  epochs {c['epochs']}", flush=True)
            t = time.time()
            model, hist = E.train_classifier(tr, va, c, start, len(classes), transform, log=lambda s: print(s, flush=True))
            minutes = (time.time() - t) / 60
            # the test split is opened once, after the best epoch has been chosen on validation
            prob = E.predict(model, te, c["size"], transform=transform)
            m = E.metrics(te.label, prob.argmax(1), len(classes))
            m["ci95"] = E.lot_bootstrap(te.label, prob.argmax(1), te.lot, len(classes), reps=1000)
            vm = E.metrics(va.label, E.predict(model, va, c["size"], transform=transform).argmax(1), len(classes))
            torch.save({"config": c, "classes": classes, "run": label,
                        "state": {k: v.cpu() for k, v in model.state_dict().items()}}, Path(a.models) / f"{name}.pt")
            np.savez_compressed(Path(a.out) / f"pred_{name}.npz", y=te.label, prob=prob.astype(np.float32), lot=te.lot)
            E.save_json(Path(a.out) / f"run_{name}.json", {
                "run": label, "seed": seed, "training_wafers": len(tr), "classes": classes, "config": c, "parameters": n_params(model),
                "minutes": minutes, "history": hist, "val": vm, "test": m,
                "confusion": E.confusion(te.label, prob.argmax(1), len(classes)).tolist()})
            print(f"[{name}] TEST accuracy {m['accuracy']:.4f}  macro precision {m['macro_precision']:.4f}  "
                  f"recall {m['macro_recall']:.4f}  F1 {m['macro_f1']:.4f}  weighted precision {m['weighted_precision']:.4f}  "
                  f"({minutes:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
