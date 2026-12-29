"""Turn variable-size wafer maps into fixed-size tensors, with optional augmentation.

Every output has 3 channels in [0, 1]: no-die, good-die, failed-die. They sum to 1.
The usual library for this (imgaug) no longer works with NumPy 2, so the same
operations are written here with OpenCV.
"""
from __future__ import annotations

import queue
import threading
from dataclasses import dataclass

import cv2
import numpy as np

cv2.setNumThreads(1)


@dataclass
class AugmentConfig:
    flip: bool = True
    rotate_deg: float = 180.0     # uniform in [-x, x]
    translate: float = 0.05       # fraction of the side
    shear_deg: float = 5.0
    noise_max: float = 0.05       # each die flips good<->failed with p ~ U(0, noise_max)


NO_AUGMENT = AugmentConfig(flip=False, rotate_deg=0, translate=0, shear_deg=0, noise_max=0)


def flip_dies(m: np.ndarray, p: float, rng) -> np.ndarray:
    """Test-error noise: every real die flips between good (1) and failed (2) with probability p."""
    if p <= 0:
        return m
    hit = (rng.random(m.shape) < p) & (m > 0)
    out = m.copy()
    out[hit] = 3 - out[hit]
    return out


def to_image(m: np.ndarray, size: int) -> np.ndarray:
    """(H, W) codes -> (size, size, 2) uint8: die coverage and failed-die density.

    Area interpolation keeps the failed fraction right when a large map shrinks,
    so one-die-wide scratches fade instead of vanishing.
    """
    two = np.empty(m.shape + (2,), np.uint8)
    two[..., 0] = np.where(m > 0, 255, 0)
    two[..., 1] = np.where(m == 2, 255, 0)
    return cv2.resize(two, (size, size), interpolation=cv2.INTER_AREA)


def geometric(img: np.ndarray, cfg: AugmentConfig, rng) -> np.ndarray:
    if cfg.flip:
        if rng.random() < 0.5:
            img = img[:, ::-1]
        if rng.random() < 0.5:
            img = img[::-1]
    if cfg.rotate_deg or cfg.translate or cfg.shear_deg:
        s = img.shape[0]
        c = (s - 1) / 2
        t = np.deg2rad(rng.uniform(-cfg.rotate_deg, cfg.rotate_deg))
        k = np.tan(np.deg2rad(rng.uniform(-cfg.shear_deg, cfg.shear_deg)))
        a = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ np.array([[1, k], [0, 1]])
        shift = rng.uniform(-cfg.translate, cfg.translate, 2) * s
        b = np.array([c, c]) - a @ np.array([c, c]) + shift
        img = cv2.warpAffine(np.ascontiguousarray(img), np.c_[a, b].astype(np.float32), (s, s),
                             flags=cv2.INTER_LINEAR, borderValue=(0, 0))
    return img


def as_three_channels(two: np.ndarray) -> np.ndarray:
    """(N, S, S, 2) uint8 -> (N, 3, S, S) float32: no-die, good, failed."""
    x = np.moveaxis(two, -1, 1).astype(np.float32) / 255.0
    die, fail = x[:, 0], np.minimum(x[:, 1], x[:, 0])
    return np.stack([1 - die, die - fail, fail], 1)


def make_batch(store, idx, size, cfg=NO_AUGMENT, rng=None, noise=None, with_clean=False):
    """Build one batch. `noise` fixes the die-flip rate (robustness tests); else it is drawn per wafer."""
    rng = rng or np.random.default_rng(0)
    noisy = np.empty((len(idx), size, size, 2), np.uint8)
    clean = np.empty_like(noisy) if with_clean else None
    for j, i in enumerate(idx):
        m = store[i]
        p = noise if noise is not None else (rng.uniform(0, cfg.noise_max) if cfg.noise_max else 0.0)
        img = to_image(flip_dies(m, p, rng), size)
        if with_clean:
            both = np.concatenate([img, to_image(m, size)], -1)      # same geometry for input and target
            both = geometric(both, cfg, rng)
            noisy[j], clean[j] = both[..., :2], both[..., 2:]
        else:
            noisy[j] = geometric(img, cfg, rng)
    if with_clean:
        return as_three_channels(noisy), as_three_channels(clean)
    return as_three_channels(noisy)


def prefetch(gen, depth=6):
    """Run a batch generator in a background thread so augmentation overlaps with training."""
    q, end = queue.Queue(depth), object()

    def work():
        try:
            for item in gen:
                q.put(item)
            q.put(end)
        except BaseException as e:  # hand the error to the consumer instead of hanging
            q.put(e)

    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not end:
        if isinstance(item, BaseException):
            raise item
        yield item
