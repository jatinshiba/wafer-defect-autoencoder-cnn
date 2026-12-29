"""Bayesian hyperparameter optimisation (Optuna, TPE sampler) with early stopping of weak trials.

Each trial trains the AutoEncoder-CNN briefly on part of the training split and is scored by
macro-F1 on the validation split. The test split is never opened here.
"""
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from waferae import engine as E  # noqa: E402
from waferae.setup import defect_pools, flat, load_config, parser  # noqa: E402


def main():
    ap = parser(__doc__)
    ap.add_argument("--trials", type=int)
    a = ap.parse_args()
    cfg = load_config(a)
    tune = cfg["tuning"]
    trials = a.trials or tune["trials"]
    tr, va, _ = defect_pools(a.data)

    # a class-stratified part of the training wafers keeps each trial short
    rng = np.random.default_rng(cfg["seed"])
    keep = np.concatenate([rng.permutation(np.flatnonzero(tr.label == k))[:max(40, int(tune["train_fraction"] * (tr.label == k).sum()))]
                           for k in range(8)])
    small = E.Pool([(tr.stores[0], tr.index[keep])])
    ck = torch.load(Path(a.models) / "autoencoder.pt", weights_only=True)
    enc = {k[len("encoder."):]: v for k, v in ck["state"].items() if k.startswith("encoder.")}
    print(f"{trials} trials, {len(small)} training wafers, {len(va)} validation wafers, {tune['epochs']} epochs each")

    def objective(trial):
        noise = trial.suggest_float("noise_max", 0.0, 0.10)
        c = flat(cfg, "classifier", epochs=tune["epochs"],
                 lr=trial.suggest_float("lr", 3e-4, 1e-2, log=True),
                 encoder_lr_scale=trial.suggest_float("encoder_lr_scale", 0.1, 1.0, log=True),
                 weight_decay=trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True),
                 spatial_dropout=trial.suggest_float("spatial_dropout", 0.0, 0.3),
                 head_dropout=trial.suggest_float("head_dropout", 0.0, 0.6),
                 label_smoothing=trial.suggest_float("label_smoothing", 0.0, 0.1),
                 class_weight_power=trial.suggest_float("class_weight_power", 0.0, 1.0))
        c["augment"]["noise_max"] = noise

        def report(ep, best):
            trial.report(best, ep)
            if trial.should_prune():
                raise optuna.TrialPruned()
        _, hist = E.train_classifier(small, va, c, enc, log=lambda *_: None, on_epoch=report)
        return max(h["val_macro_f1"] for h in hist)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg["seed"], n_startup_trials=8, multivariate=True),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=6, n_warmup_steps=1))
    # the hand-picked defaults go first, so tuning is always compared with a sensible guess
    d = cfg["classifier"]
    study.enqueue_trial({"noise_max": cfg["augment"]["noise_max"], **{k: d[k] for k in (
        "lr", "encoder_lr_scale", "weight_decay", "spatial_dropout", "head_dropout", "label_smoothing", "class_weight_power")}})
    t = time.time()

    def show(study, tr_):
        v = "pruned" if tr_.value is None or tr_.state.name == "PRUNED" else f"{tr_.value:.4f}"
        print(f"  trial {tr_.number:2d}  {v}  best {study.best_value:.4f}  {(time.time() - t) / 60:.1f} min", flush=True)
    study.optimize(objective, n_trials=trials, callbacks=[show])

    try:
        importance = optuna.importance.get_param_importances(study)
    except Exception:
        importance = {}
    done = [x for x in study.trials if x.state.name == "COMPLETE"]
    E.save_json(Path(a.out) / "best_params.json", {
        "params": study.best_params, "val_macro_f1": study.best_value, "default_val_macro_f1": study.trials[0].value,
        "trials": len(study.trials), "completed": len(done), "pruned": len(study.trials) - len(done),
        "training_wafers_per_trial": len(small), "epochs_per_trial": tune["epochs"], "minutes": (time.time() - t) / 60,
        "importance": importance,
        "history": [{"trial": x.number, "state": x.state.name, "value": x.value, "params": x.params} for x in study.trials]})
    print("best", study.best_value, study.best_params)


if __name__ == "__main__":
    main()
