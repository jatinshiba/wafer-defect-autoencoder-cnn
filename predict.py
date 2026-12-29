"""Classify wafer maps with a trained model.

    python scripts/predict.py wafer.csv another.npy

Each file holds one 2-D grid of codes: 0 = no die, 1 = good die, 2 = failed die.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from waferae.augment import as_three_channels, to_image  # noqa: E402
from waferae.models import WaferClassifier  # noqa: E402


def read(path):
    m = np.load(path) if str(path).endswith(".npy") else np.loadtxt(path, delimiter=",")
    if m.ndim != 2 or not np.isin(m, (0, 1, 2)).all():
        raise SystemExit(f"{path}: expected a 2-D grid holding only 0, 1 and 2")
    return m.astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--model", default=str(ROOT / "models/main_s0.pt"))
    a = ap.parse_args()
    ck = torch.load(a.model, weights_only=True)
    c = ck["config"]
    model = WaferClassifier(len(ck["classes"]), c["size"], c["width"], c["latent"], c["kernel"])
    model.load_state_dict(ck["state"])
    model.eval()
    for f in a.files:
        m = read(f)
        with torch.no_grad():
            p = model(torch.from_numpy(as_three_channels(to_image(m, c["size"])[None]))).softmax(1)[0].numpy()
        top = p.argsort()[::-1][:3]
        print(f"{f}: {ck['classes'][top[0]]} ({p[top[0]]:.1%})   next: " + ", ".join(f"{ck['classes'][k]} {p[k]:.1%}" for k in top[1:])
              + f"   yield {(m == 1).sum() / (m > 0).sum():.1%}")


if __name__ == "__main__":
    main()
