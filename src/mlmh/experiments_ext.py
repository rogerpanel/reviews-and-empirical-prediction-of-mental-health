"""Extended experiments for the revision (E7-E12).  See docs/revision/02_extended_experiments.md.

E7   Identity-leakage law: label-free forecast of record-wise optimism, fitted on a development set
     (synthetic grid + actigraphy), frozen with a hash, then tested prospectively on DAIC-WOZ views.
E8   Multiverse / specification curve over analytic choices, with variance decomposition and the
     "report-the-best" optimism.
E9   DAIC-WOZ protocol audit: official split, dev-reuse selection optimism, interviewer and metadata
     shortcuts, DAIC-WOZ -> E-DAIC transport with and without the overlapping participants.
E10  Clinical utility: participant-level decision curves at the sample and at realistic prevalence;
     sensitivity at fixed specificity and the PPV it buys.
E11  Selection optimism: nested subject-wise tuning (honest tuned ceiling) vs leaky inner tuning vs
     best-of-grid.
E12  Sample size: Riley minimum n from the honest AUROC, and participant-level learning curves.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .data.schema import WindowedDataset
from .evaluation.bootstrap import subject_bootstrap_ci
from .evaluation.clinical import decision_curve, screening_table, useful_range
from .evaluation.cv import oof_predictions, seed_averaged
from .evaluation.identity import (agreement, fit_mixture_efficiency, icc_summary, predicted_inflation, reidentification_probe,
                                  simulate_repeated_measures)
from .evaluation.metrics import binary_metrics, subject_level
from .evaluation.samplesize import fit_inverse_power_law, learning_curve, riley_binary
from .evaluation.selection import selection_arms, summarise_selection
from .experiments import ROOT, load_processed, processed_dir, results_dir
from .models.pipelines import make_pipeline
from .models.registry import MODEL_LABELS
from .reporting.manifest import git_sha, write_manifest
from .reporting.tables import fmt_ci, write_latex_table

PROBE_FOR = {"logreg": "logreg", "rf": "rf", "xgboost": "xgboost", "knn": "knn1", "svm_rbf": "logreg", "mlp": "logreg"}


def _auc(frame: pd.DataFrame) -> float:
    return float(roc_auc_score(frame["y"], frame["p"])) if frame["y"].nunique() == 2 else np.nan


def _tables_dir(cfg):
    return ROOT / cfg.get("tables_dir", "paper/empirical/tables")


def _figures_dir(cfg):
    d = ROOT / cfg.get("figures_dir", "paper/empirical/figures")
    d.mkdir(parents=True, exist_ok=True)
    return d


# =========================================================================== E7
def _e7_row(ds: WindowedDataset, cohort: str, model: str, cfg: dict, run_leaky: bool) -> dict:
    seeds = list(cfg.get("seeds", [0, 1, 2]))
    icc = icc_summary(ds.X, ds.subject_id)
    probe = reidentification_probe(ds.X, ds.subject_id, ds.y, model=PROBE_FOR.get(model, "logreg"), seeds=seeds[:1], n_splits=cfg.get("n_splits", 5))
    sw = seed_averaged(oof_predictions(ds, model, "subject_wise", seeds, n_splits=cfg.get("n_splits", 5)))
    row = {"cohort": cohort, "model": model, "n_subjects": ds.n_subjects, "n_windows": ds.n_windows,
           "windows_per_subject": ds.n_windows / ds.n_subjects, "icc_median": icc["icc_median"], "icc_q75": icc["icc_q75"],
           **{f"probe_{k}": v for k, v in probe.as_dict().items()}, "honest": _auc(sw)}
    if run_leaky:
        rw = seed_averaged(oof_predictions(ds, model, "record_wise", seeds, n_splits=cfg.get("n_splits", 5)))
        row["leaky"] = _auc(rw)
        row["observed"] = row["leaky"] - row["honest"]
    return row


def run_e7(cfg: dict) -> pd.DataFrame:
    """Stages: ``fit`` (synthetic grid + development cohorts -> frozen law), ``forecast`` (prospective cohorts:
    probe + honest only, forecasts written and hashed), ``verify`` (run the leaky arm, compare to the frozen
    forecast).  ``all`` runs the three in order, which is only a dry run: the claim of prospectiveness rests
    on committing ``law_frozen.json`` and ``forecasts.csv`` *before* ``verify`` is run on real data."""
    out = results_dir(cfg, "E7")
    stage = cfg.get("stage", "all")
    models = cfg.get("models", ["logreg", "rf", "xgboost"])
    if stage in ("fit", "all"):
        rows = []
        grid = cfg.get("synthetic_grid", {"icc": [0.2, 0.5, 0.8], "windows_per_subject": [4, 12, 24], "signal": [0.0, 0.6, 1.2]})
        for icc, w, sig in itertools.product(grid["icc"], grid["windows_per_subject"], grid["signal"]):
            X, y, g = simulate_repeated_measures(n_subjects=cfg.get("synthetic_subjects", 50), windows_per_subject=w, icc=icc, signal=sig, seed=0)
            ds = WindowedDataset(X=X, y=y, subject_id=g, cohort=np.array(["sim"] * len(y)), window_id=np.arange(len(y)).astype(str), feature_names=[f"f{i}" for i in range(X.shape[1])])
            for model in models:
                r = _e7_row(ds, f"sim_icc{icc}_w{w}_s{sig}", model, cfg, run_leaky=True)
                r["set"] = "synthetic"; rows.append(r)
                print(f"[E7 fit] {r['cohort']:>22} {model:>8} pi={r['probe_pi']:.2f} honest={r['honest']:.3f} observed={r['observed']:+.3f}")
        for cohort in cfg.get("development_cohorts", []):
            try:
                ds = load_processed(cfg, cohort)
            except FileNotFoundError as e:
                print(f"[E7 fit] skip {cohort}: {e}"); continue
            for model in models:
                r = _e7_row(ds, cohort, model, cfg, run_leaky=True)
                r["set"] = "development"; rows.append(r)
                print(f"[E7 fit] {cohort:>22} {model:>8} pi={r['probe_pi']:.2f} honest={r['honest']:.3f} observed={r['observed']:+.3f}")
        dev = pd.DataFrame(rows)
        dev["predicted_bound"] = [predicted_inflation(h, p) for h, p in zip(dev["honest"], dev["probe_pi"])]
        law = {m: fit_mixture_efficiency(g.rename(columns={"probe_pi": "pi"})) for m, g in dev.groupby("model")}
        law["_all"] = fit_mixture_efficiency(dev.rename(columns={"probe_pi": "pi"}))
        # comparator: an ICC-only linear forecast (what the 2026 simulation literature implies)
        A = np.c_[np.ones(len(dev)), dev["icc_median"], np.log(dev["windows_per_subject"]), 1 - dev["honest"]]
        beta = np.linalg.lstsq(A, dev["observed"], rcond=None)[0]
        law["_icc_linear_beta"] = beta.tolist()
        dev.to_csv(out / "e7_development.csv", index=False)
        frozen = {"created_utc": datetime.now(timezone.utc).isoformat(), "git_sha": git_sha(), "law": law,
                  "development_csv_sha256": hashlib.sha256((out / "e7_development.csv").read_bytes()).hexdigest()}
        (out / "law_frozen.json").write_text(json.dumps(frozen, indent=1, default=float))
        print(f"[E7 fit] lambda(all)={law['_all']['lambda']:.3f}  rmse={law['_all']['rmse']:.3f}  r={law['_all'].get('pearson_r', np.nan):.2f}")
    if stage in ("forecast", "all"):
        law = json.loads((out / "law_frozen.json").read_text())["law"]
        rows = []
        for cohort in cfg.get("prospective_cohorts", []):
            try:
                ds = load_processed(cfg, cohort)
            except FileNotFoundError as e:
                print(f"[E7 forecast] skip {cohort}: {e}"); continue
            for model in models:
                r = _e7_row(ds, cohort, model, cfg, run_leaky=False)
                lam = law.get(model, law["_all"])["lambda"]
                b = law["_icc_linear_beta"]
                r.update({"lambda": lam, "forecast": predicted_inflation(r["honest"], r["probe_pi"], efficiency=lam),
                          "forecast_bound": predicted_inflation(r["honest"], r["probe_pi"]),
                          "forecast_icc_linear": b[0] + b[1] * r["icc_median"] + b[2] * np.log(r["windows_per_subject"]) + b[3] * (1 - r["honest"])})
                rows.append(r)
                print(f"[E7 forecast] {cohort:>22} {model:>8} pi={r['probe_pi']:.2f} honest={r['honest']:.3f} forecast={r['forecast']:+.3f}")
        fc = pd.DataFrame(rows)
        fc.to_csv(out / "forecasts.csv", index=False)
        (out / "forecasts.sha256").write_text(hashlib.sha256((out / "forecasts.csv").read_bytes()).hexdigest())
    if stage in ("verify", "all"):
        fc = pd.read_csv(out / "forecasts.csv")
        obs = []
        for (cohort, model), _ in fc.groupby(["cohort", "model"], sort=False):
            ds = load_processed(cfg, cohort)
            rw = seed_averaged(oof_predictions(ds, model, "record_wise", list(cfg.get("seeds", [0, 1, 2])), n_splits=cfg.get("n_splits", 5)))
            obs.append({"cohort": cohort, "model": model, "leaky": _auc(rw)})
        v = fc.merge(pd.DataFrame(obs), on=["cohort", "model"])
        v["observed"] = v["leaky"] - v["honest"]
        summary = {name: agreement(v.assign(predicted=v[col])) for name, col in (("identity_mixture", "forecast"), ("bound", "forecast_bound"), ("icc_linear", "forecast_icc_linear"))}
        v.to_csv(out / "e7_prospective.csv", index=False)
        (out / "e7_prospective_summary.json").write_text(json.dumps(summary, indent=1))
        print(f"[E7 verify] {summary}")
        _e7_figure(out, cfg)
    write_manifest(out, cfg, extra={"experiment": "E7", "stage": stage}, checksums_path=processed_dir(cfg) / "checksums.json")
    return pd.DataFrame()


def _e7_figure(out, cfg):
    import matplotlib.pyplot as plt

    dev = pd.read_csv(out / "e7_development.csv")
    law = json.loads((out / "law_frozen.json").read_text())["law"]
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    lam = law["_all"]["lambda"]
    dev["pred"] = [predicted_inflation(h, p, efficiency=lam) for h, p in zip(dev["honest"], dev["probe_pi"])]
    for s, mk in (("synthetic", "."), ("development", "o")):
        g = dev[dev["set"] == s]
        ax.scatter(g["pred"], g["observed"], s=12 if s == "synthetic" else 24, marker=mk, alpha=0.6, label=f"{s} (fit)")
    p = out / "e7_prospective.csv"
    if p.exists():
        v = pd.read_csv(p)
        ax.scatter(v["forecast"], v["observed"], s=36, marker="*", c="crimson", label="prospective (frozen law)")
    lim = [min(-0.02, ax.get_xlim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lim, lim, ls="--", c="grey", lw=0.8)
    ax.set_xlabel("Forecast inflation (label-free probe)"); ax.set_ylabel("Observed AUROC inflation")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout(); fig.savefig(_figures_dir(cfg) / "e7_identity_law.pdf"); plt.close(fig)


# =========================================================================== E8
def run_e8(cfg: dict) -> pd.DataFrame:
    """Specification curve.  Fitting factors are crossed; evaluation factors (level, metric, threshold) are
    derived from the stored predictions without refitting."""
    from sklearn.metrics import accuracy_score, f1_score

    out = results_dir(cfg, "E8")
    f = cfg["factors"]
    rows = []
    for cohort in cfg["cohorts"]:
        try:
            ds0 = load_processed(cfg, cohort)
        except FileNotFoundError as e:
            print(f"[E8] skip {cohort}: {e}"); continue
        fsets = cfg.get("feature_sets", {}).get(cohort, {"all": ds0.feature_names})
        for split, model, fs, resample, k, seed in itertools.product(f["split"], f["model"], list(fsets), f["resample"], f["n_splits"], f["seed"]):
            cols = [c for c in fsets[fs] if c in ds0.feature_names] or ds0.feature_names
            idx = [ds0.feature_names.index(c) for c in cols]
            ds = WindowedDataset(X=ds0.X[:, idx], y=ds0.y, subject_id=ds0.subject_id, cohort=ds0.cohort, window_id=ds0.window_id, feature_names=cols, subjects=ds0.subjects)
            pred = oof_predictions(ds, model, split, [seed], n_splits=k, resample=None if resample == "none" else resample)
            for level in ("window", "subject"):
                fr = subject_level(pred) if level == "subject" else pred
                y, p = fr["y"].to_numpy(), fr["p"].to_numpy()
                prev = float(ds.y.mean())
                for thr_name, thr in (("0.5", 0.5), ("prevalence", prev)):
                    yhat = (p >= thr).astype(int)
                    base = {"cohort": cohort, "split": split, "model": model, "features": fs, "resample": resample, "n_splits": k, "seed": seed, "level": level, "threshold": thr_name}
                    rows.append({**base, "metric": "accuracy", "value": accuracy_score(y, yhat)})
                    rows.append({**base, "metric": "macro_f1", "value": f1_score(y, yhat, average="macro")})
                    if thr_name == "0.5":
                        rows.append({**base, "threshold": "none", "metric": "auroc", "value": roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan})
            print(f"[E8] {cohort} {split} {model} {fs} {resample} k={k} seed={seed}")
    mv = pd.DataFrame(rows)
    mv.to_csv(out / "e8_multiverse.csv", index=False)
    vd = variance_decomposition(mv)
    vd.to_csv(out / "e8_variance_decomposition.csv", index=False)
    summ = (mv.groupby(["cohort", "metric", "split"])["value"].agg(["median", "max", "min", lambda s: (s > 0.5).mean()]).reset_index()
            .rename(columns={"<lambda_0>": "share_above_0.5"}))
    summ.to_csv(out / "e8_summary.csv", index=False)
    _e8_figure(mv, cfg)
    write_manifest(out, cfg, extra={"experiment": "E8", "n_specs": len(mv)}, checksums_path=processed_dir(cfg) / "checksums.json")
    return mv


def variance_decomposition(mv: pd.DataFrame, factors=("split", "model", "features", "resample", "n_splits", "seed", "level", "threshold", "metric")) -> pd.DataFrame:
    """Share of variance in reported performance explained by each analytic factor (drop-one R^2 loss of a
    main-effects OLS), per cohort."""
    rows = []
    for cohort, g in mv.dropna(subset=["value"]).groupby("cohort"):
        fs = [f for f in factors if g[f].nunique() > 1]

        def r2(cols):
            X = pd.get_dummies(g[cols].astype(str), drop_first=True).to_numpy(dtype=float) if cols else np.zeros((len(g), 0))
            X = np.c_[np.ones(len(g)), X]
            beta = np.linalg.lstsq(X, g["value"].to_numpy(), rcond=None)[0]
            res = g["value"].to_numpy() - X @ beta
            return 1 - res.var() / g["value"].var()

        full = r2(fs)
        for f in fs:
            rows.append({"cohort": cohort, "factor": f, "delta_r2": full - r2([x for x in fs if x != f]), "full_r2": full})
    return pd.DataFrame(rows).sort_values(["cohort", "delta_r2"], ascending=[True, False])


def _e8_figure(mv: pd.DataFrame, cfg: dict):
    import matplotlib.pyplot as plt

    for cohort, g in mv[mv["metric"] == "accuracy"].groupby("cohort"):
        g = g.sort_values("value").reset_index(drop=True)
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.5, 4.2), sharex=True, gridspec_kw={"height_ratios": [2, 1.4]})
        col = np.where(g["split"] == "record_wise", "crimson", "black")
        a1.scatter(np.arange(len(g)), g["value"], s=3, c=col)
        a1.axhline(0.5, ls=":", c="grey", lw=0.7); a1.set_ylabel("Accuracy"); a1.set_title(f"{cohort}: specification curve (red = record-wise)")
        facs = ["split", "model", "features", "level", "threshold", "resample"]
        ylab = []
        for i, fac in enumerate(facs):
            for j, lev in enumerate(sorted(g[fac].astype(str).unique())):
                m = g[fac].astype(str) == lev
                a2.scatter(np.where(m)[0], np.full(m.sum(), len(ylab)), s=1, c="k")
                ylab.append(f"{fac}={lev}")
        a2.set_yticks(range(len(ylab))); a2.set_yticklabels(ylab, fontsize=4); a2.set_xlabel("Specification (sorted)")
        fig.tight_layout(); fig.savefig(_figures_dir(cfg) / f"e8_speccurve_{cohort}.pdf"); plt.close(fig)


# =========================================================================== E9
def _fit_predict(train: WindowedDataset, test: WindowedDataset, model: str, seeds, check_disjoint: bool = True) -> pd.DataFrame:
    from .evaluation.external import assert_cohorts_disjoint

    if check_disjoint:
        assert_cohorts_disjoint(train, test)
    rows = []
    for seed in seeds:
        est = make_pipeline(model, seed=seed).fit(train.X, train.y)
        rows.append(pd.DataFrame({"seed": seed, "window_id": test.window_id, "subject_id": test.subject_id, "y": test.y, "p": est.predict_proba(test.X)[:, 1]}))
    return pd.concat(rows, ignore_index=True)


def _by_split(ds: WindowedDataset, split: str | list) -> WindowedDataset:
    splits = [split] if isinstance(split, str) else split
    keep = set(ds.subjects.loc[ds.subjects["split"].isin(splits), "subject_id"].astype(str))
    return ds.subset(np.isin(ds.subject_id, list(keep)))


def _metrics_row(pred: pd.DataFrame, n_boot: int) -> dict:
    avg = seed_averaged(pred.assign(cohort="x")) if "seed" in pred else pred
    s = subject_level(avg)
    m = binary_metrics(s["y"], s["p"])
    est, lo, hi = subject_bootstrap_ci(avg, lambda f: _auc(subject_level(f)), n_boot=n_boot)
    return {"subject_auroc": est, "subject_auroc_lo": lo, "subject_auroc_hi": hi, "subject_f1": m["macro_f1"], "subject_brier": m["brier"],
            "subject_slope": m["calibration_slope"], "subject_intercept": m["calibration_intercept"], "n_subjects": int(len(s)), "n_cases": int(s["y"].sum())}


def run_e9(cfg: dict) -> pd.DataFrame:
    out = results_dir(cfg, "E9")
    (out / "predictions").mkdir(exist_ok=True)
    seeds, nb = list(cfg.get("seeds", [0, 1, 2])), int(cfg.get("n_boot", 500))
    rows = []
    views = cfg.get("views", ["daicwoz_text", "daicwoz_audio", "daicwoz_visual", "daicwoz_fused", "daicwoz_interviewer", "daicwoz_meta"])
    models = cfg.get("models", ["logreg", "rf", "xgboost"])
    # (a) official protocol: train->dev, train+dev->test; and (b) dev reuse: pick best (view, model) on dev
    for view in views:
        try:
            ds = load_processed(cfg, view)
        except FileNotFoundError as e:
            print(f"[E9] skip {view}: {e}"); continue
        tr, dev, te, trdev = _by_split(ds, "train"), _by_split(ds, "dev"), _by_split(ds, "test"), _by_split(ds, ["train", "dev"])
        for model in models:
            for arm, a, b in (("train->dev", tr, dev), ("train+dev->test", trdev, te)):
                if b.n_windows == 0 or len(np.unique(a.y)) < 2:
                    continue
                pred = _fit_predict(a, b, model, seeds)
                pred.to_csv(out / "predictions" / f"{view}.{model}.{arm.replace('->', '_to_').replace('+', '_')}.csv", index=False)
                rows.append({"view": view, "model": model, "arm": arm, **_metrics_row(pred, nb)})
                print(f"[E9] {view:>20} {model:>8} {arm:>16} AUROC={rows[-1]['subject_auroc']:.3f}")
    table = pd.DataFrame(rows)
    if len(table):
        piv = table.pivot_table(index=["view", "model"], columns="arm", values="subject_auroc").dropna().reset_index()
        if {"train->dev", "train+dev->test"} <= set(piv.columns):
            ks = range(1, len(piv) + 1)
            rng = np.random.default_rng(0)
            sel = []
            for k in ks:  # expected winner's curse when the best of k candidate pipelines is chosen on dev
                gaps = []
                for _ in range(200):
                    sub = piv.sample(k, random_state=int(rng.integers(1e9)))
                    w = sub.loc[sub["train->dev"].idxmax()]
                    gaps.append(w["train->dev"] - w["train+dev->test"])
                sel.append({"k_candidates": k, "dev_minus_test_mean": float(np.mean(gaps)), "dev_minus_test_q05": float(np.quantile(gaps, 0.05)), "dev_minus_test_q95": float(np.quantile(gaps, 0.95))})
            pd.DataFrame(sel).to_csv(out / "e9_dev_reuse_optimism.csv", index=False)
    # (c) transport DAIC-WOZ -> E-DAIC (common chunked text view), contaminated vs clean
    for pair in cfg.get("transport_pairs", []):
        try:
            a, b = load_processed(cfg, pair["train"]), load_processed(cfg, pair["test"])
        except FileNotFoundError as e:
            print(f"[E9] skip transport {pair}: {e}"); continue
        common = [c for c in a.feature_names if c in b.feature_names]
        ia, ib = [a.feature_names.index(c) for c in common], [b.feature_names.index(c) for c in common]
        a = WindowedDataset(X=a.X[:, ia], y=a.y, subject_id=a.subject_id, cohort=a.cohort, window_id=a.window_id, feature_names=common, subjects=a.subjects)
        b = WindowedDataset(X=b.X[:, ib], y=b.y, subject_id=b.subject_id, cohort=b.cohort, window_id=b.window_id, feature_names=common, subjects=b.subjects)
        shared = sorted(set(a.subject_id) & set(b.subject_id), key=int)
        pd.DataFrame({"participant_id": shared}).to_csv(out / f"overlap_{pair['train']}_{pair['test']}.csv", index=False)
        ts = pair.get("test_split", "test")
        b_test = b if ts == "all" or "split" not in b.subjects else _by_split(b, ts)
        for model in models:
            arms = {"clean (overlap dropped from test)": (a, b_test.drop_subjects(shared), True),
                    "contaminated (overlap kept; measurement only)": (a, b_test, False)}
            for arm, (x, y_, chk) in arms.items():
                if y_.n_windows == 0:
                    continue
                pred = _fit_predict(x, y_, model, seeds, check_disjoint=chk)
                pred.to_csv(out / "predictions" / f"transport.{pair['train']}_to_{pair['test']}_{ts}.{model}.{arm.split()[0]}.csv", index=False)
                rows.append({"view": f"{pair['train']}->{pair['test']} ({ts})", "model": model, "arm": arm, "n_overlap": len(shared), **_metrics_row(pred, nb)})
                print(f"[E9] transport {model:>8} {arm:>44} AUROC={rows[-1]['subject_auroc']:.3f} slope={rows[-1]['subject_slope']:.2f}")
    table = pd.DataFrame(rows)
    table.to_csv(out / "e9_daic_audit.csv", index=False)
    if len(table):
        show = pd.DataFrame({"View / pair": table["view"].str.replace("_", " "), "Model": table["model"].map(lambda m: MODEL_LABELS.get(m, m)), "Arm": table["arm"],
                             "Participants (cases)": [f"{a} ({b})" for a, b in zip(table["n_subjects"], table["n_cases"])],
                             "AUROC [95\\% CI]": [fmt_ci(a, b, c) for a, b, c in zip(table["subject_auroc"], table["subject_auroc_lo"], table["subject_auroc_hi"])],
                             "Brier": table["subject_brier"].map(lambda v: f"{v:.3f}"), "Cal. slope": table["subject_slope"].map(lambda v: f"{v:.2f}")})
        write_latex_table(show, _tables_dir(cfg) / "e9_daic_audit.tex", "E9: DAIC-WOZ protocol audit at participant level. Official train$\\rightarrow$dev and train+dev$\\rightarrow$test arms per view (text, audio, visual, fused; interviewer-only and session-metadata-only shortcut probes), and DAIC-WOZ$\\rightarrow$E-DAIC transport with the overlapping participants dropped from or kept in the test set.", "tab:e9", synthetic=bool(cfg.get("synthetic")))
    write_manifest(out, cfg, extra={"experiment": "E9", "n_rows": len(table)}, checksums_path=processed_dir(cfg) / "checksums.json")
    return table


# ========================================================================== E10
def run_e10(cfg: dict) -> pd.DataFrame:
    """Decision curves from any stored prediction files listed (glob patterns relative to results/<real|synthetic>)."""
    import matplotlib.pyplot as plt

    out = results_dir(cfg, "E10")
    base = out.parent
    rows, scr = [], []
    for pat in cfg["prediction_globs"]:
        for path in sorted(base.glob(pat)):
            if ".majority." in path.name:
                continue
            pred = pd.read_csv(path)
            avg = seed_averaged(pred.assign(cohort=pred.get("cohort", "x"))) if "seed" in pred else pred
            s = subject_level(avg)
            if s["y"].nunique() < 2:
                continue
            name = f"{path.parent.parent.name}/{path.stem}"
            fig, ax = plt.subplots(figsize=(3.4, 3.0))
            for prev in [None] + list(cfg.get("target_prevalences", [0.05, 0.10])):
                dc = decision_curve(s["y"], s["p"], target_prev=prev)
                ur = useful_range(dc)
                rows.append({"run": name, "prevalence": "sample" if prev is None else prev, "sample_prevalence": float(s["y"].mean()),
                             "useful_from": ur[0] if ur else np.nan, "useful_to": ur[1] if ur else np.nan,
                             "max_nb_gain_vs_default": float((dc["net_benefit"] - np.maximum(dc["treat_all"], 0)).max())})
                ax.plot(dc["threshold"], dc["standardized_net_benefit"], lw=1, label=f"model, prev={'sample' if prev is None else prev}")
                ax.plot(dc["threshold"], dc["treat_all"] / dc["prevalence"], lw=0.7, ls=":", label=f"treat all, prev={'sample' if prev is None else prev}")
            ax.axhline(0, c="grey", lw=0.6); ax.set_ylim(-0.3, 1.0); ax.set_xlabel("Threshold probability"); ax.set_ylabel("Standardised net benefit")
            ax.legend(frameon=False, fontsize=5); ax.set_title(name, fontsize=6); fig.tight_layout()
            fig.savefig(_figures_dir(cfg) / f"e10_dca_{name.replace('/', '_')}.pdf"); plt.close(fig)
            scr.append(screening_table(s["y"], s["p"]).assign(run=name))
            print(f"[E10] {name}: useful range at sample prevalence {rows[-1 - len(cfg.get('target_prevalences', [0.05, 0.10]))]}")
    table = pd.DataFrame(rows)
    table.to_csv(out / "e10_decision_curves.csv", index=False)
    if scr:
        pd.concat(scr).to_csv(out / "e10_screening.csv", index=False)
    write_manifest(out, cfg, extra={"experiment": "E10", "n_rows": len(table)}, checksums_path=processed_dir(cfg) / "checksums.json")
    return table


# ========================================================================== E11
def run_e11(cfg: dict) -> pd.DataFrame:
    out = results_dir(cfg, "E11")
    rows = []
    for cohort in cfg["cohorts"]:
        try:
            ds = load_processed(cfg, cohort)
        except FileNotFoundError as e:
            print(f"[E11] skip {cohort}: {e}"); continue
        for model in cfg["models"]:
            pred, choices = selection_arms(ds, model, list(cfg["seeds"]), grid=cfg.get("grids", {}).get(model), n_outer=cfg.get("n_splits", 5), n_inner=cfg.get("n_inner", 4))
            choices.assign(cohort=cohort, model=model).to_csv(out / f"choices.{cohort}.{model}.csv", index=False)
            for level in ("window", "subject"):
                s = summarise_selection(pred, level=level).groupby("arm")["auroc"].agg(["mean", "std"]).reset_index()
                for _, r in s.iterrows():
                    rows.append({"cohort": cohort, "model": model, "level": level, "arm": r["arm"], "auroc_mean": r["mean"], "auroc_sd": r["std"]})
            print(f"[E11] {cohort} {model}: " + ", ".join(f"{r['arm']}={r['auroc_mean']:.3f}" for r in rows[-4:]))
    table = pd.DataFrame(rows)
    table.to_csv(out / "e11_selection.csv", index=False)
    piv = table[table["level"] == "subject"].pivot_table(index=["cohort", "model"], columns="arm", values="auroc_mean").reset_index()
    if len(piv):
        piv["selection_optimism"] = piv.get("best_of_grid") - piv.get("nested")
        show = piv.rename(columns={"cohort": "Cohort", "model": "Model"}).round(3)
        show["Model"] = show["Model"].map(lambda m: MODEL_LABELS.get(m, m))
        write_latex_table(show, _tables_dir(cfg) / "e11_selection.tex", "E11: participant-level AUROC of honestly tuned models (nested subject-wise CV), of models tuned on leaky inner folds, and of the best configuration in the grid scored on the outer folds; selection optimism = best-of-grid minus nested.", "tab:e11", synthetic=bool(cfg.get("synthetic")))
    write_manifest(out, cfg, extra={"experiment": "E11", "n_rows": len(table)}, checksums_path=processed_dir(cfg) / "checksums.json")
    return table


# ========================================================================== E12
def run_e12(cfg: dict) -> pd.DataFrame:
    out = results_dir(cfg, "E12")
    rows, curves = [], []
    for cohort in cfg["cohorts"]:
        try:
            ds = load_processed(cfg, cohort)
        except FileNotFoundError as e:
            print(f"[E12] skip {cohort}: {e}"); continue
        lab = ds.subject_labels()
        prev, n_pred = float(lab.mean()), ds.X.shape[1]
        for model in cfg["models"]:
            n_sub = ds.n_subjects
            sizes = sorted({int(x) for x in np.linspace(max(8, n_sub // 6), int(n_sub * (1 - 1 / cfg.get("n_splits", 5))) - 1, cfg.get("n_sizes", 6))})
            lc = learning_curve(ds, model, sizes, list(cfg["seeds"]), n_splits=cfg.get("n_splits", 5)).assign(cohort=cohort, model=model)
            curves.append(lc)
            honest = float(lc[lc["n_train_subjects"] == lc["n_train_subjects"].max()]["subject_auroc"].mean())
            ipl = fit_inverse_power_law(lc, target=cfg.get("target_auroc", 0.8))
            ri = riley_binary(n_pred, prev, auc=max(honest, 0.55))
            rows.append({"cohort": cohort, "model": model, "n_subjects": n_sub, "prevalence": prev, "n_predictors": n_pred, "honest_auroc_max_n": honest,
                         **{f"ipl_{k}": v for k, v in ipl.items()}, **{f"riley_{k}": v for k, v in ri.items()}})
            print(f"[E12] {cohort} {model}: honest={honest:.3f} asymptote={ipl['a']:.3f} n_for_target={ipl.get('n_for_target', np.nan):.0f} riley_n={ri['n_required']}")
    table = pd.DataFrame(rows)
    table.to_csv(out / "e12_sample_size.csv", index=False)
    if curves:
        pd.concat(curves).to_csv(out / "e12_learning_curves.csv", index=False)
    write_manifest(out, cfg, extra={"experiment": "E12", "n_rows": len(table)}, checksums_path=processed_dir(cfg) / "checksums.json")
    return table
