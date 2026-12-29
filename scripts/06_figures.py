"""Draw the report's figures from the saved results. Nothing is computed here that is not also on disk.

    python scripts/06_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from waferae import engine as E  # noqa: E402
from waferae.augment import flip_dies, make_batch, to_image, as_three_channels  # noqa: E402
from waferae.data import DEFECTS  # noqa: E402
from waferae.models import AutoEncoder, WaferClassifier  # noqa: E402
from waferae.setup import ROOT, defect_pools, parser  # noqa: E402

BLUE, ORANGE, GREY = "#1F5FA8", "#D9730D", "#6B6B6B"
WAFER = ListedColormap(["#FFFFFF", "#D5DAE1", "#C2410C"])   # no die, good, failed
NAMES = {"main": "AutoEncoder-CNN (ours)", "scratch": "Same CNN, no pretraining", "no_noise": "AutoEncoder-CNN, no noise augmentation",
         "cleaned": "CNN on autoencoder-cleaned maps", "random_forest": "Random forest, 26 hand-made features",
         "latent_logistic_regression": "Logistic regression on frozen latent"}


def style():
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 11, "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "legend.fontsize": 10, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white"})


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def load(out, name):
    return json.loads((Path(out) / name).read_text())


def seeds(out, run):
    return [json.loads(p.read_text()) for p in sorted(Path(out).glob(f"run_{run}_s*.json"))]


def gallery(te, rows=3, seed=3):
    """Real test wafers, one column per defect class."""
    rng = np.random.default_rng(seed)
    fig, axs = plt.subplots(rows, 8, figsize=(10, 4.1), layout="constrained")
    for k, c in enumerate(DEFECTS):
        for j, i in enumerate(rng.choice(np.flatnonzero(te.label == k), rows, replace=False)):
            axs[j, k].imshow(te[i], cmap=WAFER, vmin=0, vmax=2, interpolation="nearest", aspect="auto")
            axs[j, k].set_box_aspect(1)
            bare(axs[j, k])
        axs[0, k].set_title(c, loc="center")
    return fig


def denoising(te, ae, size, noise=0.05, seed=5):
    """What the autoencoder keeps and what it drops."""
    rng = np.random.default_rng(seed)
    pick = [int(rng.choice(np.flatnonzero(te.label == DEFECTS.index(c)))) for c in ("Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Scratch")]
    fig, axs = plt.subplots(3, len(pick), figsize=(9, 5.0), layout="constrained")
    for k, i in enumerate(pick):
        clean = te[i]
        noisy = flip_dies(clean, noise, rng)
        x = torch.from_numpy(as_three_channels(to_image(noisy, size)[None]))
        p = ae.clean(x)[0].numpy()
        for j, m in enumerate((clean, noisy)):
            axs[j, k].imshow(m, cmap=WAFER, vmin=0, vmax=2, interpolation="nearest", aspect="auto")
        img = np.ma.masked_where(p[0] > 0.5, p[2])
        h = axs[2, k].imshow(img, cmap="Oranges", vmin=0, vmax=1, interpolation="nearest", aspect="auto")
        for j in range(3):
            axs[j, k].set_box_aspect(1)
            bare(axs[j, k])
        axs[0, k].set_title(DEFECTS[te.label[i]], loc="center")
    for j, t in enumerate(("Original", f"{noise:.0%} of dies\nflipped", "Autoencoder\noutput")):
        axs[j, 0].set_ylabel(t)
    fig.colorbar(h, ax=axs[2, :], label="Failure\nprobability", shrink=0.9, ticks=[0, 0.5, 1])
    return fig


def confusion(out):
    """Row-normalised confusion matrix, averaged over seeds."""
    runs = seeds(out, "main")
    c = np.mean([np.array(r["confusion"], float) for r in runs], 0)
    n = np.array(runs[0]["test"]["per_class"]["n"])
    pct = 100 * c / c.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.6, 5.6), layout="constrained")
    h = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(8):
        for j in range(8):
            v = pct[i, j]
            if v >= 0.05:
                ax.text(j, i, f"{v:.0f}" if v >= 9.95 else f"{v:.1f}", ha="center", va="center", color="white" if v > 55 else "black", fontsize=9)
    ax.set_xticks(range(8), DEFECTS, rotation=40, ha="right")
    ax.set_yticks(range(8), [f"{d} (n = {k})" for d, k in zip(DEFECTS, n)])
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    fig.colorbar(h, label="Share of the true class (%)", shrink=0.8)
    return fig


def comparison(out):
    """Test macro-F1 of every approach; bars are 95% intervals from resampling lots."""
    base = load(out, "baselines.json")
    order = ["latent_logistic_regression", "random_forest", "cleaned", "scratch", "no_noise", "main"]
    fig, ax = plt.subplots(figsize=(7.6, 3.4), layout="constrained")
    ticks = []
    for y, k in enumerate(order):
        rs = [base[k]] if k in base else [r["test"] for r in seeds(out, k)]
        if not rs:
            continue
        v = [r["macro_f1"] for r in rs]
        lo, hi = np.mean([r["ci95"]["macro_f1"][0] for r in rs]), np.mean([r["ci95"]["macro_f1"][1] for r in rs])
        col = BLUE if k == "main" else GREY
        ax.plot([lo, hi], [y, y], color=col, lw=2, zorder=1)
        ax.scatter(v, [y] * len(v), s=26, facecolor="white", edgecolor=col, zorder=2, lw=1.2)
        ax.scatter([np.mean(v)], [y], s=60, color=col, zorder=3, marker="|", lw=2.5)
        ticks.append((y, NAMES[k] + (f" ({len(v)} seeds)" if len(v) > 1 else "")))
    ax.set_yticks(*zip(*ticks))
    ax.set_xlabel("Test macro-F1 (average over the 8 classes)")
    ax.grid(axis="x", color="#E5E5E5", lw=0.8)
    ax.set_axisbelow(True)
    ax.margins(0.05)
    return fig


def robustness(out):
    """Accuracy as more dies are flipped, trained with and without noise augmentation."""
    r = load(out, "robustness.json")
    x = 100 * np.array(r["noise"])
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.5), layout="constrained")
    for ax, key, lab in zip(axs, ("accuracy", "macro_f1"), ("Test accuracy", "Test macro-F1")):
        for run, col, mk, ls, name in (("main", BLUE, "o", "-", "Trained with die-flip noise"), ("no_noise", ORANGE, "s", "--", "Trained without")):
            ys = np.array([[q[key] for q in v["by_noise"]] for k, v in r["runs"].items() if k.startswith(run + "_s")])
            for y in ys:
                ax.plot(x, y, color=col, lw=0.7, alpha=0.45, ls=ls)
            ax.plot(x, ys.mean(0), color=col, marker=mk, ms=5, lw=2, ls=ls, label=name)
        ax.set_xlabel("Dies flipped at test time (%)")
        ax.set_ylabel(lab)
        ax.set_xticks(x, [f"{v:g}" for v in x])
        ax.margins(0.05)
        ax.grid(axis="y", color="#E5E5E5", lw=0.8)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return fig


def few_labels(out):
    """Test macro-F1 against the number of labelled wafers, with and without autoencoder pretraining."""
    fig, ax = plt.subplots(figsize=(6.2, 3.9), layout="constrained")
    ticks = {}
    for run, col, mk, ls, name in (("main", BLUE, "o", "-", "With autoencoder pretraining"), ("scratch", ORANGE, "s", "--", "Without")):
        xs, mean = [], []
        for tag, share in (("_f2", "2%"), ("_f10", "10%"), ("", "all")):
            rs = seeds(out, run + tag)
            if not rs:
                continue
            n, v = rs[0].get("training_wafers", 17863), [r["test"]["macro_f1"] for r in rs]
            ax.scatter([n] * len(v), v, s=22, facecolor="white", edgecolor=col, marker=mk, lw=1.1, zorder=3)
            ticks[n] = f"{n:,}\n({share})"
            xs.append(n)
            mean.append(np.mean(v))
        ax.plot(xs, mean, color=col, ls=ls, lw=2, marker=mk, ms=4, label=name, zorder=2)
    ax.set_xscale("log")
    ax.set_xticks(list(ticks), list(ticks.values()))
    ax.minorticks_off()
    ax.set_xlabel("Labelled wafers used for training")
    ax.set_ylabel("Test macro-F1")
    ax.grid(axis="y", color="#E5E5E5", lw=0.8)
    ax.margins(0.08)
    ax.legend(loc="lower right")
    return fig


def latent_map(out):
    """t-SNE of the frozen autoencoder latent for the test wafers. Labels are used only for the colours."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    z = np.load(Path(out) / "latent_test.npz")
    v = (z["z"] - z["z"].mean(0)) / (z["z"].std(0) + 1e-6)
    xy = TSNE(2, perplexity=40, init="pca", random_state=0).fit_transform(PCA(30, random_state=0).fit_transform(v))
    col = ["#1F5FA8", "#7B3FA0", "#D9730D", "#2A9D8F", "#B5179E", "#111111", "#8A8D91", "#C1121F"]
    mk = ["o", "D", "s", "^", "P", "*", "X", "v"]
    fig, ax = plt.subplots(figsize=(6.6, 5.4), layout="constrained")
    for k in np.argsort(-np.bincount(z["y"], minlength=8)):
        s = z["y"] == k
        ax.scatter(*xy[s].T, s=9 if s.sum() > 300 else 20, color=col[k], marker=mk[k], lw=0, alpha=0.75, label=f"{DEFECTS[k]} ({s.sum()})")
    bare(ax)
    ax.set_xlabel("t-SNE 1", loc="left")
    ax.set_ylabel("t-SNE 2", loc="bottom")
    fig.legend(loc="outside right center", markerscale=1.8)
    return fig


def tuning(out):
    """Bayesian search: score of each trial, and which settings mattered."""
    r = load(out, "best_params.json")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    done = [(h["trial"], h["value"]) for h in r["history"] if h["state"] == "COMPLETE"]
    cut = [(h["trial"], h["value"]) for h in r["history"] if h["state"] == "PRUNED"]
    axs[0].scatter(*zip(*done), s=28, color=BLUE, label="Completed trial")
    if cut:
        axs[0].scatter(*zip(*cut), s=28, facecolor="white", edgecolor=GREY, marker="s", label="Stopped early")
    b = np.maximum.accumulate([v for _, v in done])
    axs[0].step([t for t, _ in done], b, where="post", color=ORANGE, lw=1.6, label="Best so far")
    axs[0].set_xlabel("Trial")
    axs[0].set_ylabel("Validation macro-F1")
    axs[0].margins(0.05)
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3, columnspacing=1.0, handletextpad=0.4)
    name = {"lr": "Learning rate", "encoder_lr_scale": "Encoder learning-rate scale", "weight_decay": "Weight decay", "spatial_dropout": "Spatial dropout",
            "head_dropout": "Head dropout", "label_smoothing": "Label smoothing", "class_weight_power": "Class weighting", "noise_max": "Die-flip noise"}
    imp = sorted(r["importance"].items(), key=lambda t: t[1])
    axs[1].barh([name[k] for k, _ in imp], [v for _, v in imp], color=BLUE)
    axs[1].set_xlabel("Importance (share of explained variation)")
    return fig


def evidence(te, model, size, seed=2):
    """Which area speaks for the predicted class: HiResCAM on the third block, one wafer of six classes.

    Plain Grad-CAM averages the gradient over the image. That is wrong here, because the layer after the
    encoder is position-aware (it has a separate weight for each place), so we keep the gradient per place.
    """
    rng = np.random.default_rng(seed)
    pick = [int(rng.choice(np.flatnonzero(te.label == DEFECTS.index(c)))) for c in ("Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Scratch")]
    x = torch.from_numpy(make_batch(te, pick, size))
    keep = {}

    def hook(_, __, o):
        o.retain_grad()
        keep["a"] = o
    h = model.encoder.blocks[2].register_forward_hook(hook)
    model.eval()
    logit = model(x)
    h.remove()
    pred = logit.argmax(1)
    logit.gather(1, pred[:, None]).sum().backward()
    a, g = keep["a"].detach(), keep["a"].grad
    cam = torch.relu((a * g).sum(1, keepdim=True))
    cam = torch.nn.functional.interpolate(cam, size=(size, size), mode="bilinear")[:, 0].numpy()
    fig, axs = plt.subplots(2, len(pick), figsize=(9, 3.6), layout="constrained")
    for k, i in enumerate(pick):
        axs[0, k].imshow(te[i], cmap=WAFER, vmin=0, vmax=2, interpolation="nearest", aspect="auto")
        im = np.ma.masked_where(x[k, 0].numpy() > 0.5, cam[k] / (cam[k].max() + 1e-9))
        m = axs[1, k].imshow(im, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        axs[0, k].set_title(f"{DEFECTS[te.label[i]]}", loc="center")
        axs[1, k].set_xlabel(f"predicted\n{DEFECTS[int(pred[k])]}")
        for j in range(2):
            axs[j, k].set_box_aspect(1)
            bare(axs[j, k])
    axs[0, 0].set_ylabel("Wafer")
    axs[1, 0].set_ylabel("Evidence")
    fig.colorbar(m, ax=axs[1, :], ticks=[0, 0.5, 1], label="Relative", shrink=0.9)
    return fig


def context(a):
    _, _, te = defect_pools(a.data)
    ck = torch.load(Path(a.models) / "autoencoder.pt", weights_only=True)
    c = ck["config"]
    ae = AutoEncoder(c["size"], c["width"], c["latent"], c["kernel"])
    ae.load_state_dict(ck["state"])
    ck = torch.load(Path(a.models) / "main_s0.pt", weights_only=True)
    m = WaferClassifier(8, c["size"], c["width"], c["latent"], c["kernel"])
    m.load_state_dict(ck["state"])
    return te, ae.eval(), m.eval(), c["size"]


def draw_all(a):
    te, ae, m, size = context(a)
    return {"defect_classes": gallery(te), "autoencoder_denoising": denoising(te, ae, size), "tuning": tuning(a.out),
            "comparison": comparison(a.out), "confusion_matrix": confusion(a.out), "robustness": robustness(a.out),
            "few_labels": few_labels(a.out), "latent_map": latent_map(a.out), "evidence": evidence(te, m, size)}


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    style()
    figs = Path(args.out) / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    for name, f in draw_all(args).items():
        f.savefig(figs / f"{name}.png")
        plt.close(f)
        print("saved", name)
