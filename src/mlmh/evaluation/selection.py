"""Model-selection optimism: nested CV, leaky tuning, and the winner's curse of reporting the best.

Three arms, all scored on the *same* subject-wise outer folds so that differences are paired:

``nested``          inner subject-wise CV chooses the hyper-parameters; the honest, tuned ceiling that
                    answers the objection "your fixed models were simply untuned".
``leaky_inner``     inner record-wise CV chooses them (the outer test is still honest).  Isolates the
                    damage done by tuning on leaky folds: it favours memorising configurations.
``best_of_grid``    every configuration is scored on the outer folds and the maximum is reported, which
                    is what a paper that tries many settings and reports the best one does.  The gap to
                    ``nested`` is the selection (winner's-curse) optimism.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterGrid

from ..data.schema import WindowedDataset
from ..models.pipelines import make_pipeline
from .splitters import make_splitter

DEFAULT_GRIDS = {
    "logreg": {"clf__C": [0.01, 0.1, 1.0, 10.0]},
    "rf": {"clf__min_samples_leaf": [1, 5, 20], "clf__max_features": ["sqrt", 0.5], "clf__n_estimators": [300]},
    "xgboost": {"clf__max_depth": [2, 4, 6], "clf__learning_rate": [0.03, 0.1], "clf__n_estimators": [100, 300]},
    "svm_rbf": {"clf__C": [0.1, 1.0, 10.0], "clf__gamma": ["scale", 0.01]},
    "knn": {"clf__n_neighbors": [1, 5, 15, 31]},
}


def _auc(y, p) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan


def _inner_score(ds: WindowedDataset, tr: np.ndarray, pipe, inner: str, n_inner: int, seed: int) -> float:
    Xtr, ytr, gtr = ds.X[tr], ds.y[tr], ds.subject_id[tr]
    splitter = make_splitter(inner, n_splits=n_inner, random_state=seed)
    ys, ps = [], []
    for itr, ite in splitter.split(Xtr, ytr, gtr):
        if len(np.unique(ytr[itr])) < 2:
            continue
        est = clone(pipe).fit(Xtr[itr], ytr[itr])
        ys.append(ytr[ite]); ps.append(est.predict_proba(Xtr[ite])[:, 1])
    return _auc(np.concatenate(ys), np.concatenate(ps)) if ys else np.nan


def selection_arms(ds: WindowedDataset, model: str, seeds: list[int], grid: dict | None = None, n_outer: int = 5, n_inner: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (predictions, choices).

    predictions: seed, fold, arm, config, window_id, subject_id, y, p  (arm in nested/leaky_inner/grid)
    choices: seed, fold, arm, chosen config, inner score
    """
    grid = grid or DEFAULT_GRIDS.get(model, {})
    configs = list(ParameterGrid(grid)) or [{}]
    pred_rows, choice_rows = [], []
    for seed in seeds:
        outer = make_splitter("subject_wise", n_splits=n_outer, random_state=seed)
        for fold, (tr, te) in enumerate(outer.split(ds.X, ds.y, ds.subject_id)):
            assert not set(ds.subject_id[tr]) & set(ds.subject_id[te])
            fitted = {}
            for ci, cfg in enumerate(configs):
                pipe = make_pipeline(model, seed=seed).set_params(**cfg)
                est = clone(pipe).fit(ds.X[tr], ds.y[tr])
                fitted[ci] = est.predict_proba(ds.X[te])[:, 1]
                pred_rows.append(pd.DataFrame({"seed": seed, "fold": fold, "arm": "grid", "config": ci, "window_id": ds.window_id[te],
                                               "subject_id": ds.subject_id[te], "y": ds.y[te], "p": fitted[ci]}))
            for arm, inner in (("nested", "subject_wise"), ("leaky_inner", "record_wise")):
                scores = [_inner_score(ds, tr, make_pipeline(model, seed=seed).set_params(**cfg), inner, n_inner, seed) for cfg in configs]
                best = int(np.nanargmax(scores)) if np.isfinite(scores).any() else 0
                choice_rows.append({"seed": seed, "fold": fold, "arm": arm, "config": best, "params": str(configs[best]), "inner_auroc": scores[best]})
                pred_rows.append(pd.DataFrame({"seed": seed, "fold": fold, "arm": arm, "config": best, "window_id": ds.window_id[te],
                                               "subject_id": ds.subject_id[te], "y": ds.y[te], "p": fitted[best]}))
    return pd.concat(pred_rows, ignore_index=True), pd.DataFrame(choice_rows)


def summarise_selection(pred: pd.DataFrame, level: str = "window") -> pd.DataFrame:
    """Seed-averaged AUROC per arm; ``best_of_grid`` is the max over configurations of their outer AUROC."""
    from .metrics import subject_level

    def score(frame):
        f = subject_level(frame) if level == "subject" else frame
        return _auc(f["y"].to_numpy(), f["p"].to_numpy())

    rows = []
    for seed, g in pred.groupby("seed"):
        for arm in ("nested", "leaky_inner"):
            rows.append({"seed": seed, "arm": arm, "auroc": score(g[g["arm"] == arm])})
        grid_scores = {c: score(gg) for c, gg in g[g["arm"] == "grid"].groupby("config")}
        rows.append({"seed": seed, "arm": "best_of_grid", "auroc": max(grid_scores.values())})
        rows.append({"seed": seed, "arm": "median_of_grid", "auroc": float(np.median(list(grid_scores.values())))})
    return pd.DataFrame(rows)
