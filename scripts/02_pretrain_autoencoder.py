"""Unsupervised step: train the denoising autoencoder. No defect label is read here.

Input  = wafer with random die flips added.   Target = the same wafer without them.
Because every wafer must pass through 128 numbers, the network keeps structure
(rings, clusters, scratches) and cannot keep isolated random failures.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from waferae import engine as E  # noqa: E402
from waferae.augment import make_batch  # noqa: E402
from waferae.data import WaferStore  # noqa: E402
from waferae.models import n_params  # noqa: E402
from waferae.setup import defect_pools, flat, load_config, parser  # noqa: E402


@torch.no_grad()
def reconstruction_report(model, pool, size, noise=0.05, n=2000):
    """How well does the output match the clean wafer, on wafers never used for training?"""
    model.eval()
    idx = np.random.default_rng(0).choice(len(pool), min(n, len(pool)), replace=False)
    clean = make_batch(pool, idx, size)
    noisy = make_batch(pool, idx, size, rng=np.random.default_rng(1), noise=noise)
    out = []
    for s in range(0, len(idx), 256):
        x = torch.from_numpy(noisy[s:s + 256]).to(E.device(), memory_format=torch.channels_last)
        out.append(model.clean(x).cpu().numpy())
    out = np.concatenate(out)
    die = 1 - clean[:, 0]

    def mse(a):
        return float((((a[:, 2] - clean[:, 2]) ** 2) * die).sum() / die.sum())
    return {"noise": noise, "wafers": int(len(idx)), "mse_noisy_input": mse(noisy), "mse_autoencoder_output": mse(out)}


def main():
    ap = parser(__doc__)
    a = ap.parse_args()
    cfg = load_config(a)
    c = flat(cfg, "autoencoder")
    tr, va, _ = defect_pools(a.data)
    unl = WaferStore.load(Path(a.data) / "unlabelled.npz")
    pool = E.Pool([(tr.stores[0], tr.index), (unl, np.arange(len(unl)))])
    print(f"autoencoder: {len(pool)} wafers ({len(tr)} training-split defects with labels ignored + {len(unl)} unlabelled)")
    t = time.time()
    model, hist = E.train_autoencoder(pool, c)
    rep = reconstruction_report(model, va, c["size"])
    torch.save({"config": c, "state": {k: v.cpu() for k, v in model.state_dict().items()}}, Path(a.models) / "autoencoder.pt")
    E.save_json(Path(a.out) / "autoencoder.json", {
        "wafers": len(pool), "parameters": n_params(model), "encoder_parameters": n_params(model.encoder),
        "compression": 3 * c["size"] ** 2 / c["latent"], "history": hist, "validation": rep,
        "minutes": (time.time() - t) / 60})
    print(rep)


if __name__ == "__main__":
    main()
