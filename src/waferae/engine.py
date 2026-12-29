"""Training loops, inference and metrics."""
from __future__ import annotations

import contextlib
import json
import time

import numpy as np
import torch
from torch import nn

from .augment import AugmentConfig, NO_AUGMENT, make_batch, prefetch
from .models import AutoEncoder, WaferClassifier, masked_bce


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _fast_bf16():
    """True on CPUs with hardware bfloat16 (about twice as fast here; elsewhere it would be slower)."""
    return any(getattr(torch.cpu, f, lambda: False)() for f in ("_is_amx_tile_supported", "_is_avx512_bf16_supported"))


def autocast():
    if torch.cuda.is_available():
        return torch.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32)
    return torch.autocast("cpu", dtype=torch.bfloat16) if _fast_bf16() else contextlib.nullcontext()


def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def _to(x):
    return torch.from_numpy(x).to(device(), memory_format=torch.channels_last if x.ndim == 4 else torch.contiguous_format)


# --------------------------------------------------------------------------- sampling
class Pool:
    """Several stores seen as one list of (store, index, class)."""

    def __init__(self, parts):
        self.stores = [s for s, _ in parts]
        self.which = np.concatenate([np.full(len(i), k) for k, (_, i) in enumerate(parts)])
        self.index = np.concatenate([i for _, i in parts]).astype(int)
        self.label = np.concatenate([s.label[i] for s, i in parts]).astype(int)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        return self.stores[self.which[k]][self.index[k]]

    @property
    def lot(self):
        return np.array([self.stores[w].lot[i] for w, i in zip(self.which, self.index)])

    def fraction(self, f, seed=0, least=4):
        """A class-stratified share of the wafers, as if only these had been labelled."""
        rng = np.random.default_rng(1000 + seed)
        keep = [rng.permutation(np.flatnonzero(self.label == k)) for k in np.unique(self.label)]
        keep = np.sort(np.concatenate([i[:max(least, round(f * len(i)))] for i in keep]))
        new = object.__new__(Pool)
        new.stores, new.which, new.index, new.label = self.stores, self.which[keep], self.index[keep], self.label[keep]
        return new


# --------------------------------------------------------------------------- autoencoder
def train_autoencoder(pool, cfg, log=print):
    seed_all(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    model = AutoEncoder(cfg["size"], cfg["width"], cfg["latent"], cfg["kernel"]).to(device(), memory_format=torch.channels_last)
    aug = AugmentConfig(**cfg["augment"])
    steps = len(pool) // cfg["batch"]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=steps * cfg["epochs"], pct_start=0.2)
    history = []
    for ep in range(cfg["epochs"]):
        order = rng.permutation(len(pool))
        gen = (make_batch(pool, order[s * cfg["batch"]:(s + 1) * cfg["batch"]], cfg["size"], aug, rng, with_clean=True)
               for s in range(steps))
        model.train()
        t, tot = time.time(), 0.0
        for noisy, clean in prefetch(gen):
            noisy, clean = _to(noisy), _to(clean)
            with autocast():
                logit, _ = model(noisy)
            loss = masked_bce(logit, clean, cfg["fail_weight"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        history.append({"epoch": ep + 1, "loss": tot / steps, "seconds": time.time() - t})
        log(f"  autoencoder epoch {ep + 1:2d}  loss {tot / steps:.4f}  {time.time() - t:.0f}s")
    return model, history


# --------------------------------------------------------------------------- classifier
def class_weights(label, n, power):
    """Inverse-frequency weights raised to `power` (0 = none, 1 = full), averaged to 1 per sample."""
    count = np.bincount(label, minlength=n).clip(1)
    w = (count.sum() / (n * count)) ** power
    return torch.tensor(w / (w[label].mean()), dtype=torch.float32)


def train_classifier(pool_tr, pool_va, cfg, encoder_state=None, n_classes=8, transform=None, log=print, on_epoch=None):
    """Train and keep the weights of the epoch with the best validation macro-F1.

    transform: optional function applied to every input batch (used by the denoise-then-classify variant).
    """
    seed_all(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    model = WaferClassifier(n_classes, cfg["size"], cfg["width"], cfg["latent"], cfg["kernel"],
                            cfg["spatial_dropout"], cfg["head_dropout"])
    if encoder_state is not None:
        model.load_encoder(encoder_state)
    model.to(device(), memory_format=torch.channels_last)
    aug = AugmentConfig(**cfg["augment"])
    steps = len(pool_tr) // cfg["batch"]
    # a pretrained encoder moves more slowly than the new head
    groups = [{"params": model.encoder.parameters(), "lr": cfg["lr"] * (cfg["encoder_lr_scale"] if encoder_state else 1.0)},
              {"params": model.head.parameters(), "lr": cfg["lr"]}]
    opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups], total_steps=steps * cfg["epochs"], pct_start=0.25)
    crit = nn.CrossEntropyLoss(weight=class_weights(pool_tr.label, n_classes, cfg["class_weight_power"]).to(device()),
                               label_smoothing=cfg["label_smoothing"])
    best, best_state, history = -1.0, None, []
    for ep in range(cfg["epochs"]):
        order = rng.permutation(len(pool_tr))
        batches = [order[s * cfg["batch"]:(s + 1) * cfg["batch"]] for s in range(steps)]
        gen = ((make_batch(pool_tr, b, cfg["size"], aug, rng), pool_tr.label[b]) for b in batches)
        model.train()
        t, tot = time.time(), 0.0
        for x, y in prefetch(gen):
            x, y = _to(x), torch.from_numpy(y).to(device())
            if transform is not None:
                x = transform(x)
            with autocast():
                logit = model(x)
            loss = crit(logit.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += loss.item()
        if (ep + 1) % cfg.get("eval_every", 1) and ep + 1 < cfg["epochs"]:
            continue
        prob = predict(model, pool_va, cfg["size"], transform=transform)
        m = metrics(pool_va.label, prob.argmax(1), n_classes)
        history.append({"epoch": ep + 1, "loss": tot / steps, "val_accuracy": m["accuracy"], "val_macro_f1": m["macro_f1"],
                        "seconds": time.time() - t})
        log(f"  epoch {ep + 1:2d}  loss {tot / steps:.4f}  val acc {m['accuracy']:.4f}  val macro-F1 {m['macro_f1']:.4f}  {time.time() - t:.0f}s")
        if m["macro_f1"] > best:
            best = m["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if on_epoch is not None:
            on_epoch(ep, best)
    model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict(model, pool, size, batch=512, noise=None, augment=NO_AUGMENT, seed=0, transform=None, what="prob"):
    model.eval()
    rng = np.random.default_rng(seed)
    gen = (make_batch(pool, np.arange(s, min(s + batch, len(pool))), size, augment, rng, noise)
           for s in range(0, len(pool), batch))
    out = []
    for x in prefetch(gen):
        x = _to(x)
        if transform is not None:
            x = transform(x)
        with autocast():
            y = model.encoder(x) if what == "latent" else model(x)
        y = y.float()
        out.append((y if what == "latent" else y.softmax(1)).cpu().numpy())
    return np.concatenate(out)


# --------------------------------------------------------------------------- metrics
def confusion(y, p, n):
    return np.bincount(np.asarray(y) * n + np.asarray(p), minlength=n * n).reshape(n, n)


def metrics(y, p, n) -> dict:
    """Macro scores count every class equally; weighted scores count every wafer equally."""
    c = confusion(y, p, n).astype(float)
    tp, true, pred = np.diag(c), c.sum(1), c.sum(0)
    prec = np.divide(tp, pred, out=np.zeros(n), where=pred > 0)
    rec = np.divide(tp, true, out=np.zeros(n), where=true > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(n), where=(prec + rec) > 0)
    w = true / true.sum()
    return {"n": int(true.sum()), "accuracy": float(tp.sum() / true.sum()),
            "macro_precision": float(prec.mean()), "macro_recall": float(rec.mean()), "macro_f1": float(f1.mean()),
            "weighted_precision": float((w * prec).sum()), "weighted_f1": float((w * f1).sum()),
            "per_class": {"precision": prec.tolist(), "recall": rec.tolist(), "f1": f1.tolist(), "n": true.astype(int).tolist()}}


def lot_bootstrap(y, p, lot, n, reps=1000, seed=0):
    """95% intervals that resample whole lots, because wafers in one lot are not independent."""
    rng = np.random.default_rng(seed)
    lots, inv = np.unique(lot, return_inverse=True)
    per = np.zeros((len(lots), n * n), np.int64)
    np.add.at(per, (inv, np.asarray(y) * n + np.asarray(p)), 1)
    keys = ("accuracy", "macro_precision", "macro_recall", "macro_f1")
    draws = {k: [] for k in keys}
    for _ in range(reps):
        c = per[rng.integers(len(lots), size=len(lots))].sum(0).reshape(n, n)
        yy = np.repeat(np.arange(n * n), c.ravel())
        m = metrics(yy // n, yy % n, n)
        for k in keys:
            draws[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items()}


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
