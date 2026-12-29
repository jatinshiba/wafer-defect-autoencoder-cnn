"""Fast checks on synthetic wafers; no download needed.   pytest -q"""
import io
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from waferae import engine as E  # noqa: E402
from waferae.augment import NO_AUGMENT, AugmentConfig, flip_dies, make_batch, to_image  # noqa: E402
from waferae.data import WaferStore, _SafeUnpickler, clean_label, grouped_split, leakage_groups  # noqa: E402
from waferae.models import AutoEncoder, WaferClassifier, masked_bce  # noqa: E402


def wafer(side, kind, rng):
    y, x = np.mgrid[:side, :side]
    r = np.hypot(y - (side - 1) / 2, x - (side - 1) / 2) / (side / 2)
    m = np.where(r <= 1, 1, 0).astype(np.uint8)
    m[(r <= 1) & (rng.random(m.shape) < 0.03)] = 2
    m[(r <= 1) & ((r < 0.3) if kind == 0 else (r > 0.85))] = 2
    return m


@pytest.fixture(scope="module")
def store():
    rng = np.random.default_rng(0)
    label = np.arange(160) % 2
    maps = [wafer(int(rng.integers(26, 60)), k, rng) for k in label]
    return WaferStore.from_maps(maps, label, np.arange(160) // 4, np.zeros(160))


def test_store_roundtrip(store, tmp_path):
    store.save(tmp_path / "s.npz")
    s2 = WaferStore.load(tmp_path / "s.npz")
    assert len(s2) == 160 and all((s2[i] == store[i]).all() for i in range(160))


def test_unpickler_refuses_code():
    class Evil:
        def __reduce__(self):
            return (print, ("ran",))
    with pytest.raises(pickle.UnpicklingError):
        _SafeUnpickler(io.BytesIO(pickle.dumps(Evil()))).load()


def test_clean_label():
    assert clean_label(np.array([["Edge-Ring"]])) == "Edge-Ring"
    assert clean_label(np.array([])) == ""


def test_split_keeps_lots_and_duplicates_together(store):
    g = leakage_groups(store)
    s = grouped_split(store.label, g)
    for lot in np.unique(store.lot):
        assert len(set(s[store.lot == lot])) == 1
    assert set(s) == {0, 1, 2}


def test_noise_touches_only_dies():
    rng = np.random.default_rng(0)
    m = wafer(50, 0, rng)
    out = flip_dies(m, 0.2, rng)
    assert ((out == 0) == (m == 0)).all()
    rate = (out != m)[m > 0].mean()
    assert 0.15 < rate < 0.25


def test_image_keeps_failed_fraction():
    m = wafer(200, 1, np.random.default_rng(0))
    img = to_image(m, 64).astype(float) / 255
    assert abs(img[..., 1].mean() - (m == 2).mean()) < 0.003


def test_channels_sum_to_one(store):
    x = make_batch(store, np.arange(8), 64, AugmentConfig(), np.random.default_rng(0))
    assert x.shape == (8, 3, 64, 64) and np.allclose(x.sum(1), 1, atol=1e-5) and x.min() >= 0


def test_no_augmentation_is_deterministic(store):
    a, b = (make_batch(store, np.arange(8), 64, NO_AUGMENT) for _ in range(2))
    assert (a == b).all()


@pytest.mark.parametrize("size", [64, 224])
def test_model_shapes(size):
    x = torch.rand(2, 3, size, size)
    ae = AutoEncoder(size, 8, 32).eval()
    logit, z = ae(x)
    assert logit.shape == (2, 1, size, size) and z.shape == (2, 32)
    clf = WaferClassifier(8, size, 8, 32).eval()
    clf.load_encoder(ae.encoder.state_dict())
    assert clf(x).shape == (2, 8)


def test_loss_ignores_area_without_dies():
    clean = torch.zeros(1, 3, 16, 16)
    clean[:, 0] = 1
    clean[:, 0, 4:12, 4:12], clean[:, 1, 4:12, 4:12] = 0, 1
    a, b = torch.zeros(1, 1, 16, 16), torch.zeros(1, 1, 16, 16)
    b[..., :4, :] = 50
    assert torch.isclose(masked_bce(a, clean), masked_bce(b, clean))


def test_metrics_match_sklearn():
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 500)
    p = np.where(rng.random(500) < 0.7, y, rng.integers(0, 5, 500))
    m = E.metrics(y, p, 5)
    assert np.isclose(m["accuracy"], accuracy_score(y, p))
    assert np.isclose(m["macro_precision"], precision_score(y, p, average="macro"))
    assert np.isclose(m["macro_recall"], recall_score(y, p, average="macro"))
    assert np.isclose(m["macro_f1"], f1_score(y, p, average="macro"))
    assert np.isclose(m["weighted_precision"], precision_score(y, p, average="weighted"))


def test_classifier_learns_an_easy_problem(store):
    cfg = dict(seed=0, size=32, width=8, latent=16, kernel=3, epochs=6, batch=16, lr=3e-3, encoder_lr_scale=1.0,
               weight_decay=1e-3, spatial_dropout=0.0, head_dropout=0.0, label_smoothing=0.0, class_weight_power=0.0,
               augment=dict(flip=True, rotate_deg=180, translate=0, shear_deg=0, noise_max=0.02))
    tr, va = E.Pool([(store, np.arange(120))]), E.Pool([(store, np.arange(120, 160))])
    _, hist = E.train_classifier(tr, va, cfg, n_classes=2, log=lambda *_: None)
    assert max(h["val_accuracy"] for h in hist) > 0.95


def test_label_fraction_is_stratified(store):
    p = E.Pool([(store, np.arange(160))]).fraction(0.1)
    assert len(p) == 16 and (np.bincount(p.label) == 8).all() and (p.lot == store.lot[p.index]).all()
