"""Identity leakage: why record-wise splitting inflates, and by how much, measured *without labels*.

The revision's central methodological claim is that record-wise optimism is not an unpredictable
nuisance but a quantity that can be *forecast* from two label-free properties of a repeated-measures
dataset, and a label-dependent honest baseline:

1. ``icc1``: the one-way random-effects intra-class correlation of each feature (how much of a
   feature's variance is between participants rather than between windows of one participant).
2. ``reidentification_probe``: how often a model of the same family, trained on the *same record-wise
   folds* that E1 uses, can name the participant a held-out window came from (top-1 accuracy ``pi``).
   This needs participant identifiers only, never diagnostic labels, so a reviewer or an editor can
   compute it on any dataset before any outcome model is fitted.

The identity-mixture model then says: a window whose owner is re-identified inherits the owner's label
(a correct prediction); every other window receives the honest prediction.  With identification
probability ``pi`` independent of the label,

    accuracy_leaky  = pi + (1 - pi) * accuracy_honest              -> inflation_acc  = pi * (1 - acc_h)
    AUROC_leaky     = 1 - (1 - pi)^2 * (1 - AUROC_honest)          -> inflation_auc  = (1 - auc_h) * pi * (2 - pi)

(for AUROC: a case/control pair is ordered correctly whenever either member is identified, because an
identified case is scored at the top and an identified control at the bottom).  These are upper bounds
for hard identification; ``fit_mixture_efficiency`` estimates a single shrinkage ``lambda`` in
``pi_eff = lambda * pi`` on a development set (synthetic grid + actigraphy) so that the law can be
tested *prospectively* on a new modality (DAIC-WOZ speech, text, face) whose record-wise arm has not
yet been run.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .splitters import RecordWiseSplit


# ----------------------------------------------------------------------------- ICC
def icc1(X: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """One-way random-effects ICC(1) per feature, unbalanced design (n0 correction).

    ICC(1) = (MSB - MSW) / (MSB + (n0 - 1) * MSW), with n0 = (N - sum n_i^2 / N) / (k - 1).
    Missing values are median-imputed per feature first; constant features return NaN.
    """
    X = np.asarray(X, dtype=float)
    groups = np.asarray(groups)
    X = np.where(np.isfinite(X), X, np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0))
    uniq, inv = np.unique(groups, return_inverse=True)
    k, N = len(uniq), len(groups)
    if k < 2 or N <= k:
        return np.full(X.shape[1], np.nan)
    n_i = np.bincount(inv).astype(float)
    sums = np.zeros((k, X.shape[1]))
    np.add.at(sums, inv, X)
    means = sums / n_i[:, None]
    grand = X.mean(axis=0)
    ssb = (n_i[:, None] * (means - grand) ** 2).sum(axis=0)
    ssw = ((X - means[inv]) ** 2).sum(axis=0)
    msb, msw = ssb / (k - 1), ssw / (N - k)
    n0 = (N - (n_i ** 2).sum() / N) / (k - 1)
    den = msb + (n0 - 1) * msw
    with np.errstate(divide="ignore", invalid="ignore"):
        icc = np.where(den > 0, (msb - msw) / den, np.nan)
    return icc


def icc_summary(X: np.ndarray, groups: np.ndarray, feature_names: list[str] | None = None) -> dict:
    v = icc1(X, groups)
    out = {"icc_median": float(np.nanmedian(v)), "icc_mean": float(np.nanmean(v)), "icc_max": float(np.nanmax(v)),
           "icc_q75": float(np.nanpercentile(v, 75)), "n_features": int(np.isfinite(v).sum())}
    if feature_names is not None:
        out["per_feature"] = dict(zip(feature_names, map(float, v)))
    return out


# ------------------------------------------------------------ re-identification probe
PROBE_MODELS = ("knn1", "logreg", "rf", "xgboost")


def _probe_estimator(name: str, seed: int):
    if name == "knn1":
        clf = KNeighborsClassifier(n_neighbors=1)
    elif name == "logreg":
        clf = LogisticRegression(C=1.0, max_iter=5000)
    elif name == "rf":
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=1, n_jobs=-1, random_state=seed)
    elif name == "xgboost":
        # Multiclass XGBoost over dozens of participants is slow; a forest is the closest cheap proxy
        # for a tree-ensemble's memorisation capacity and is what the probe uses for "xgboost".
        clf = RandomForestClassifier(n_estimators=300, max_depth=None, n_jobs=-1, random_state=seed)
    else:
        raise KeyError(f"unknown probe model {name!r}; choose from {PROBE_MODELS}")
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("clf", clf)])


@dataclass
class ProbeResult:
    pi: float                 # top-1 re-identification accuracy on held-out windows (record-wise folds)
    chance: float             # accuracy of guessing proportional to subject frequency
    idi: float                # identity-decodability index = (pi - chance) / (1 - chance)
    per_window: pd.DataFrame  # window_id, subject_id, fold, seed, correct, p_true (prob. of the true owner)

    def as_dict(self) -> dict:
        return {"pi": self.pi, "chance": self.chance, "idi": self.idi}


def reidentification_probe(X, groups, y, model: str = "knn1", seeds=(0,), n_splits: int = 5, window_id=None) -> ProbeResult:
    """Train a participant classifier on the *same* record-wise folds as E1 and score held-out windows.

    ``y`` (the diagnostic label) is used only to reproduce E1's label-stratified record-wise folds; the
    probe itself predicts participant identity and never sees ``y`` as a target.  Pass ``y=None`` to
    stratify by nothing (pure label-free audit).
    """
    X = np.asarray(X, dtype=float)
    groups = np.asarray(groups).astype(str)
    window_id = np.asarray(window_id if window_id is not None else np.arange(len(groups)).astype(str))
    strat = np.asarray(y) if y is not None else np.zeros(len(groups), dtype=int)
    rows = []
    for seed in seeds:
        splitter = RecordWiseSplit(n_splits=n_splits, random_state=seed)
        for fold, (tr, te) in enumerate(splitter.split(X, strat, groups)):
            est = clone(_probe_estimator(model, seed)).fit(X[tr], groups[tr])
            classes = est.classes_
            P = est.predict_proba(X[te])
            pred = classes[P.argmax(1)]
            col = {c: i for i, c in enumerate(classes)}
            p_true = np.array([P[j, col[g]] if g in col else 0.0 for j, g in enumerate(groups[te])])
            rows.append(pd.DataFrame({"seed": seed, "fold": fold, "window_id": window_id[te], "subject_id": groups[te],
                                      "correct": (pred == groups[te]).astype(int), "p_true": p_true}))
    per_window = pd.concat(rows, ignore_index=True)
    pi = float(per_window["correct"].mean())
    freq = pd.Series(groups).value_counts(normalize=True).to_numpy()
    chance = float((freq ** 2).sum())
    idi = (pi - chance) / (1 - chance) if chance < 1 else np.nan
    return ProbeResult(pi=pi, chance=chance, idi=float(idi), per_window=per_window)


# --------------------------------------------------------------- mixture law
def predicted_inflation(honest: float, pi: float, metric: str = "auroc", efficiency: float = 1.0) -> float:
    """Identity-mixture forecast of record-wise minus subject-wise performance.

    ``honest`` is the subject-wise estimate (AUROC or accuracy), ``pi`` the probe's re-identification
    accuracy, ``efficiency`` the fitted shrinkage lambda (1 = parameter-free upper bound).
    """
    p = float(np.clip(efficiency * pi, 0.0, 1.0))
    if metric == "auroc":
        # below-chance honest AUROC cannot be "repaired" past the leaky mixture of chance and identity
        return (1.0 - honest) * p * (2.0 - p)
    if metric == "accuracy":
        return p * (1.0 - honest)
    raise KeyError(metric)


def fit_mixture_efficiency(df: pd.DataFrame, metric: str = "auroc") -> dict:
    """Least-squares lambda in [0, 1.5] such that predicted_inflation(honest, pi, lambda) ~ observed.

    ``df`` columns: honest, pi, observed.  Returns lambda, RMSE, Pearson r and the calibration slope of
    observed on predicted, which is what the prospective test on a new modality reports.
    """
    from scipy.optimize import minimize_scalar

    h, pi, obs = (df[c].to_numpy(dtype=float) for c in ("honest", "pi", "observed"))

    def loss(lam):
        pred = np.array([predicted_inflation(a, b, metric, lam) for a, b in zip(h, pi)])
        return float(np.mean((pred - obs) ** 2))

    res = minimize_scalar(loss, bounds=(0.0, 1.5), method="bounded")
    lam = float(res.x)
    return {"lambda": lam, **agreement(df.assign(predicted=[predicted_inflation(a, b, metric, lam) for a, b in zip(h, pi)]))}


def agreement(df: pd.DataFrame) -> dict:
    """RMSE, MAE, Pearson r, and calibration slope/intercept of observed ~ predicted inflation."""
    p, o = df["predicted"].to_numpy(dtype=float), df["observed"].to_numpy(dtype=float)
    out = {"rmse": float(np.sqrt(np.mean((p - o) ** 2))), "mae": float(np.mean(np.abs(p - o))), "n": int(len(p))}
    if len(p) > 2 and np.std(p) > 0 and np.std(o) > 0:
        out["pearson_r"] = float(np.corrcoef(p, o)[0, 1])
        slope, intercept = np.polyfit(p, o, 1)
        out["slope"], out["intercept"] = float(slope), float(intercept)
    return out


# ------------------------------------------------------------ synthetic law grid
def simulate_repeated_measures(n_subjects: int = 60, windows_per_subject: int = 12, n_features: int = 20, icc: float = 0.6,
                               signal: float = 0.5, prevalence: float = 0.42, seed: int = 0):
    """Gaussian repeated-measures data with controlled feature ICC and between-subject label signal.

    Each feature = subject effect (variance icc) + window noise (variance 1 - icc).  The label shifts the
    subject effect of the first quarter of the features by ``signal`` (in subject-effect SD units), so
    honest discrimination depends on ``signal`` and identity decodability on ``icc`` and
    ``windows_per_subject``.  Returns X, y, groups.
    """
    rng = np.random.default_rng(seed)
    y_s = (rng.random(n_subjects) < prevalence).astype(int)
    if y_s.min() == y_s.max():
        y_s[0] = 1 - y_s[0]
    b = rng.normal(0, np.sqrt(icc), size=(n_subjects, n_features))
    k = max(1, n_features // 4)
    b[:, :k] += signal * np.sqrt(icc) * y_s[:, None]
    groups = np.repeat(np.arange(n_subjects), windows_per_subject)
    X = b[groups] + rng.normal(0, np.sqrt(1 - icc), size=(len(groups), n_features))
    return X, y_s[groups], np.array([f"s{g:03d}" for g in groups])
