"""Clinical utility at the participant level: decision curves under a realistic prevalence.

The public cohorts are case-control samples (DEPRESJON 42 % cases, DAIC-WOZ ~29 % PHQ-8 >= 10).  A
screening model meets a population with a different prevalence (depression in primary care is of the
order of 5-15 %).  Discrimination is prevalence-free; calibration, PPV and net benefit are not.  We
therefore report net benefit (Vickers & Elkin 2006) twice: in the sample as observed, and at a target
prevalence, using the participant-level sensitivity and specificity at each threshold after a Bayes
prior-shift of the predicted probabilities (logit p' = logit p + logit(pi_target) - logit(pi_sample)),
which is the correct transport of a case-control model to a population of known prevalence when the
class-conditional score distributions are unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

EPS = 1e-6


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def prior_shift(p, sample_prev: float, target_prev: float) -> np.ndarray:
    z = _logit(p) + _logit(target_prev) - _logit(sample_prev)
    return 1 / (1 + np.exp(-z))


def net_benefit(y, p, thresholds) -> np.ndarray:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    n = len(y)
    out = []
    for t in thresholds:
        pos = p >= t
        tp, fp = np.sum(pos & (y == 1)), np.sum(pos & (y == 0))
        out.append(tp / n - fp / n * t / (1 - t))
    return np.asarray(out)


def decision_curve(y, p, thresholds=None, target_prev: float | None = None) -> pd.DataFrame:
    """Net benefit of the model, treat-all and treat-none.

    With ``target_prev`` the curve is evaluated in the population of that prevalence: probabilities are
    prior-shifted, and NB(t) = sens(t) * prev - (1 - spec(t)) * (1 - prev) * t / (1 - t), where sens and
    spec are estimated in the sample at the shifted threshold (they do not depend on prevalence).
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    thresholds = np.asarray(thresholds if thresholds is not None else np.round(np.arange(0.02, 0.61, 0.01), 2))
    prev_s = float(y.mean())
    prev = prev_s if target_prev is None else float(target_prev)
    q = p if target_prev is None else prior_shift(p, prev_s, prev)
    rows = []
    for t in thresholds:
        pos = q >= t
        sens = np.sum(pos & (y == 1)) / max(np.sum(y == 1), 1)
        spec = np.sum(~pos & (y == 0)) / max(np.sum(y == 0), 1)
        odds = t / (1 - t)
        nb = sens * prev - (1 - spec) * (1 - prev) * odds
        all_ = prev - (1 - prev) * odds
        rows.append({"threshold": float(t), "net_benefit": float(nb), "treat_all": float(all_), "treat_none": 0.0,
                     "sensitivity": float(sens), "specificity": float(spec), "prevalence": prev})
    df = pd.DataFrame(rows)
    df["standardized_net_benefit"] = df["net_benefit"] / prev
    df["useful"] = df["net_benefit"] > np.maximum(df["treat_all"], 0.0)
    return df


def useful_range(dc: pd.DataFrame) -> tuple[float, float] | None:
    """Smallest and largest threshold at which the model beats both default strategies."""
    u = dc[dc["useful"]]
    return (float(u["threshold"].min()), float(u["threshold"].max())) if len(u) else None


def sens_at_spec(y, p, spec: float = 0.9) -> float:
    fpr, tpr, _ = roc_curve(np.asarray(y).astype(int), np.asarray(p, dtype=float))
    ok = (1 - fpr) >= spec
    return float(tpr[ok].max()) if ok.any() else 0.0


def ppv_npv(sens: float, spec: float, prev: float) -> tuple[float, float]:
    ppv = sens * prev / (sens * prev + (1 - spec) * (1 - prev)) if sens + spec > 0 else np.nan
    npv = spec * (1 - prev) / (spec * (1 - prev) + (1 - sens) * prev) if sens + spec > 0 else np.nan
    return float(ppv), float(npv)


def screening_table(y, p, spec_targets=(0.8, 0.9, 0.95), prevalences=(0.05, 0.10, 0.20)) -> pd.DataFrame:
    """Sensitivity at fixed specificity, and the PPV/NPV that sensitivity buys at realistic prevalence."""
    rows = []
    for s in spec_targets:
        se = sens_at_spec(y, p, s)
        for prev in prevalences:
            ppv, npv = ppv_npv(se, s, prev)
            rows.append({"specificity": s, "sensitivity": se, "prevalence": prev, "ppv": ppv, "npv": npv,
                         "number_needed_to_screen_per_true_case": (1 / ppv) if ppv and ppv > 0 else np.nan})
    return pd.DataFrame(rows)
