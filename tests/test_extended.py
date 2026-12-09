"""Tests for the revision's extended experiments (identity law, clinical utility, selection, sample size, DAIC-WOZ)."""
import numpy as np
import pandas as pd
import pytest

from mlmh.data.schema import WindowedDataset
from mlmh.evaluation.clinical import decision_curve, ppv_npv, prior_shift, sens_at_spec
from mlmh.evaluation.identity import icc1, predicted_inflation, reidentification_probe, simulate_repeated_measures
from mlmh.evaluation.samplesize import max_r2cs, riley_binary
from mlmh.evaluation.selection import selection_arms, summarise_selection


def _ds(icc=0.6, w=6, signal=0.8, n=30, seed=0):
    X, y, g = simulate_repeated_measures(n_subjects=n, windows_per_subject=w, n_features=8, icc=icc, signal=signal, seed=seed)
    return WindowedDataset(X=X, y=y, subject_id=g, cohort=np.array(["s"] * len(y)), window_id=np.arange(len(y)).astype(str), feature_names=[f"f{i}" for i in range(8)])


def test_icc_recovers_simulated_value():
    X, _, g = simulate_repeated_measures(n_subjects=200, windows_per_subject=10, n_features=6, icc=0.7, signal=0.0, seed=1)
    assert abs(np.median(icc1(X, g)) - 0.7) < 0.07


def test_icc_zero_for_iid_windows():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1000, 4)); g = np.repeat(np.arange(100), 10)
    assert abs(np.median(icc1(X, g))) < 0.05


def test_probe_never_uses_labels_and_tracks_icc():
    lo, hi = _ds(icc=0.1), _ds(icc=0.9)
    p_lo = reidentification_probe(lo.X, lo.subject_id, None, model="knn1").pi
    p_hi = reidentification_probe(hi.X, hi.subject_id, None, model="knn1").pi
    assert p_hi > p_lo + 0.3


def test_mixture_law_bounds():
    assert predicted_inflation(0.7, 0.0) == 0.0
    assert predicted_inflation(0.7, 1.0) == pytest.approx(0.3)
    assert predicted_inflation(0.7, 1.0, metric="accuracy") == pytest.approx(0.3)
    assert 0 < predicted_inflation(0.7, 0.5) < 0.3


def test_decision_curve_basics():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400); p = np.clip(0.5 * y + rng.normal(0.25, 0.15, 400), 0.01, 0.99)
    dc = decision_curve(y, p)
    assert (dc["treat_none"] == 0).all()
    assert dc.loc[dc["threshold"] == 0.3, "net_benefit"].iloc[0] > dc.loc[dc["threshold"] == 0.3, "treat_all"].iloc[0]
    dc5 = decision_curve(y, p, target_prev=0.05)
    assert (dc5["prevalence"] == 0.05).all()
    assert prior_shift(np.array([0.5]), 0.5, 0.1)[0] == pytest.approx(0.1)


def test_screening_quantities():
    assert ppv_npv(0.8, 0.9, 0.1)[0] == pytest.approx(0.08 / (0.08 + 0.09))
    y = np.r_[np.zeros(50), np.ones(50)]; p = np.r_[np.linspace(0, 0.4, 50), np.linspace(0.6, 1, 50)]
    assert sens_at_spec(y, p, 0.9) == 1.0


def test_riley_criteria_monotone_in_predictors():
    a, b = riley_binary(5, 0.3, r2cs=0.15), riley_binary(30, 0.3, r2cs=0.15)
    assert b["n_required"] > a["n_required"]
    assert 0 < max_r2cs(0.3) < 1


def test_selection_arms_are_paired_and_honest():
    ds = _ds(n=24, w=4)
    pred, choices = selection_arms(ds, "logreg", [0], grid={"clf__C": [0.1, 1.0]}, n_outer=3, n_inner=3)
    s = summarise_selection(pred)
    assert set(s["arm"]) == {"nested", "leaky_inner", "best_of_grid", "median_of_grid"}
    best = s.loc[s["arm"] == "best_of_grid", "auroc"].iloc[0]
    assert best >= s.loc[s["arm"] == "median_of_grid", "auroc"].iloc[0]
    for (seed, fold), g in pred.groupby(["seed", "fold"]):
        assert g["window_id"].nunique() == len(g[(g["arm"] == "nested")])


def test_daic_loader_on_fixture(tmp_path):
    from mlmh.data.daicwoz import load_labels, prepare_daic
    from mlmh.data.synthetic_daic import generate_daic

    raw = generate_daic(tmp_path / "raw", n_sessions=12, first_id=600)
    lab = load_labels(raw)
    assert set(lab["split"]) == {"train", "dev", "test"} and lab["participant_id"].nunique() == 12
    summary = prepare_daic(raw, tmp_path / "proc", corpus="daicwoz")
    assert {"daicwoz_text", "daicwoz_audio", "daicwoz_visual", "daicwoz_interviewer"} <= set(summary)
    df = pd.read_csv(tmp_path / "proc" / "daicwoz_fused.engineered.csv")
    assert df.groupby("subject_id")["label"].nunique().max() == 1  # labels are participant-level
    subj = pd.read_csv(tmp_path / "proc" / "daicwoz_text.subjects.csv")
    assert {"split", "series_hash", "phq8_score"} <= set(subj.columns)


def test_daic_known_issue_sessions_excluded(tmp_path):
    from mlmh.data.daicwoz import prepare_daic
    from mlmh.data.synthetic_daic import generate_daic

    raw = generate_daic(tmp_path / "raw", n_sessions=20, first_id=310)  # covers 318, 321
    prepare_daic(raw, tmp_path / "proc", corpus="daicwoz")
    ids = set(pd.read_csv(tmp_path / "proc" / "daicwoz_text.subjects.csv")["subject_id"])
    assert 318 not in ids and 321 not in ids
