"""How many *participants* would these tasks need?  Riley criteria and participant-level learning curves.

Riley et al. (BMJ 2020; Stat Med 2019) give the minimum development sample size for a binary-outcome
prediction model as the largest n meeting: (1) expected uniform shrinkage >= 0.9; (2) optimism in
Nagelkerke R^2 <= 0.05; (3) the overall risk estimated within +/- 0.05.  They need the anticipated
Cox-Snell R^2, which we derive from the honest AUROC (Riley et al. 2021, Stat Med, via simulation of a
binormal linear predictor).  The learning curve then asks the empirical version of the same question:
how does honest AUROC grow with the number of *training participants*, and where does an inverse
power law fitted to it extrapolate?
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from ..data.schema import WindowedDataset
from ..models.pipelines import make_pipeline
from .splitters import make_splitter


def max_r2cs(prev: float) -> float:
    return 1 - (prev ** prev * (1 - prev) ** (1 - prev)) ** 2


def r2cs_from_auc(auc: float, prev: float, n_sim: int = 200_000, seed: int = 0) -> float:
    """Cox-Snell R^2 of a logistic model whose linear predictor is binormal with equal variances and C = auc."""
    rng = np.random.default_rng(seed)
    auc = float(np.clip(auc, 0.5001, 0.999))
    mu = np.sqrt(2) * stats.norm.ppf(auc)
    y = (rng.random(n_sim) < prev).astype(int)
    lp = rng.normal(mu * y, 1.0)
    lr = LogisticRegression(C=1e8, max_iter=1000).fit(lp.reshape(-1, 1), y)
    p = np.clip(lr.predict_proba(lp.reshape(-1, 1))[:, 1], 1e-12, 1 - 1e-12)
    ll_m = np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    ll_0 = np.sum(y * np.log(prev) + (1 - y) * np.log(1 - prev))
    lr_stat = 2 * (ll_m - ll_0)
    return float(1 - np.exp(-lr_stat / n_sim))


def riley_binary(n_predictors: int, prev: float, auc: float | None = None, r2cs: float | None = None,
                 shrinkage: float = 0.9, delta: float = 0.05, margin: float = 0.05) -> dict:
    """Minimum n (participants) for a binary-outcome model, criteria 1-3 of Riley et al."""
    if r2cs is None:
        if auc is None:
            raise ValueError("give auc or r2cs")
        r2cs = r2cs_from_auc(auc, prev)
    p = n_predictors
    n1 = p / ((shrinkage - 1) * np.log(1 - r2cs / shrinkage))
    mx = max_r2cs(prev)
    s_vh = r2cs / (r2cs + delta * mx)
    n2 = p / ((s_vh - 1) * np.log(1 - r2cs / s_vh))
    n3 = (1.96 / margin) ** 2 * prev * (1 - prev)
    n = int(np.ceil(max(n1, n2, n3)))
    return {"r2cs": r2cs, "max_r2cs": mx, "n_crit1_shrinkage": float(np.ceil(n1)), "n_crit2_optimism": float(np.ceil(n2)),
            "n_crit3_intercept": float(np.ceil(n3)), "n_required": n, "events_required": float(np.ceil(n * prev)),
            "epp_required": float(n * prev / p)}


def learning_curve(ds: WindowedDataset, model: str, train_sizes: list[int], seeds: list[int], n_splits: int = 5) -> pd.DataFrame:
    """Honest (subject-wise) participant-level AUROC as a function of the number of training participants.

    For each seed and outer fold, training participants are subsampled (stratified by label) to each size;
    the held-out fold is unchanged, so every size is scored on the same participants.
    """
    from .metrics import subject_level

    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        preds = {m: [] for m in train_sizes}
        for tr, te in make_splitter("subject_wise", n_splits=n_splits, random_state=seed).split(ds.X, ds.y, ds.subject_id):
            subj = pd.Series(ds.y[tr], index=ds.subject_id[tr]).groupby(level=0).first()
            for m in train_sizes:
                if m > len(subj):
                    continue
                pos, neg = subj[subj == 1].index.to_numpy(), subj[subj == 0].index.to_numpy()
                k_pos = max(1, int(round(m * len(pos) / len(subj))))
                pick = np.concatenate([rng.choice(pos, min(k_pos, len(pos)), replace=False), rng.choice(neg, min(m - k_pos, len(neg)), replace=False)])
                mask = np.isin(ds.subject_id[tr], pick)
                est = clone(make_pipeline(model, seed=seed)).fit(ds.X[tr][mask], ds.y[tr][mask])
                preds[m].append(pd.DataFrame({"subject_id": ds.subject_id[te], "y": ds.y[te], "p": est.predict_proba(ds.X[te])[:, 1]}))
        for m, parts in preds.items():
            if not parts:
                continue
            s = subject_level(pd.concat(parts, ignore_index=True))
            if s["y"].nunique() == 2:
                rows.append({"seed": seed, "n_train_subjects": m, "subject_auroc": roc_auc_score(s["y"], s["p"])})
    return pd.DataFrame(rows)


def fit_inverse_power_law(curve: pd.DataFrame, target: float | None = None) -> dict:
    """AUROC(n) = a - b * n^(-c); returns parameters, the asymptote a, and n needed for ``target``."""
    g = curve.groupby("n_train_subjects")["subject_auroc"].mean()
    n, y = g.index.to_numpy(dtype=float), g.to_numpy(dtype=float)
    f = lambda x, a, b, c: a - b * np.power(x, -c)  # noqa: E731
    try:
        (a, b, c), _ = curve_fit(f, n, y, p0=[min(0.99, y.max() + 0.05), 1.0, 0.5], bounds=([0.4, 0, 0.01], [1.0, 50, 3]), maxfev=20000)
    except (RuntimeError, ValueError):
        return {"a": np.nan, "b": np.nan, "c": np.nan, "n_for_target": np.nan}
    out = {"a": float(a), "b": float(b), "c": float(c)}
    if target is not None:
        out["n_for_target"] = float((b / (a - target)) ** (1 / c)) if a > target else np.inf
    return out
