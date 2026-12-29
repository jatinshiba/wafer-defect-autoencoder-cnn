"""Hand-made features for the classical baseline (random forest)."""
import cv2
import numpy as np

RINGS, SECTORS = 10, 8


def features(m: np.ndarray) -> np.ndarray:
    """Failure rate by ring and by sector, plus the shape of the largest failed cluster."""
    h, w = m.shape
    y, x = np.mgrid[:h, :w]
    v, u = (y - (h - 1) / 2) / (h / 2), (x - (w - 1) / 2) / (w / 2)
    r, t = np.hypot(u, v), np.arctan2(v, u)
    die, fail = m > 0, m == 2
    ring = np.minimum((r * RINGS).astype(int), RINGS - 1)[die]
    sect = (((t + np.pi) / (2 * np.pi) * SECTORS).astype(int) % SECTORS)[die]
    f = fail[die].astype(float)
    by_ring = np.bincount(ring, f, RINGS) / np.maximum(np.bincount(ring, minlength=RINGS), 1)
    by_sect = np.bincount(sect, f, SECTORS) / np.maximum(np.bincount(sect, minlength=SECTORS), 1)
    n, lab, stats, cen = cv2.connectedComponentsWithStats(fail.astype(np.uint8), connectivity=8)
    shape = np.zeros(7)
    if n > 1:
        k = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
        yy, xx = np.nonzero(lab == k)
        area = len(yy)
        ev = np.linalg.eigvalsh(np.cov(np.c_[yy / h, xx / w].T)) if area > 2 else np.zeros(2)
        ev = np.clip(ev, 0, None)
        box = stats[k, cv2.CC_STAT_WIDTH] * stats[k, cv2.CC_STAT_HEIGHT]
        shape = np.array([area / die.sum(), np.sqrt(ev[1]), np.sqrt(ev[0]), np.sqrt(ev[0] / ev[1]) if ev[1] > 0 else 0,
                          area / box, np.hypot((cen[k][1] - (h - 1) / 2) / (h / 2), (cen[k][0] - (w - 1) / 2) / (w / 2)),
                          (n - 1) / die.sum()])
    return np.concatenate([by_ring, np.sort(by_sect), shape, [f.mean()]])
