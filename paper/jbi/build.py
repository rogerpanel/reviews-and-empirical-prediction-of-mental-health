"""Build every figure, table and in-text number of the JBI manuscript from results/real/.

    python paper/jbi/build.py

Nothing in the manuscript is typed by hand: tables are written to paper/jbi/tables/*.tex, figures to
paper/jbi/figures/*.pdf, and scalar results to paper/jbi/numbers.tex as \\newcommand macros.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "real"
OUT = Path(__file__).resolve().parent
FIG, TAB = OUT / "figures", OUT / "tables"
FIG.mkdir(exist_ok=True); TAB.mkdir(exist_ok=True)

# Okabe-Ito palette (colour-blind safe)
C = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9", "grey": "#7F7F7F", "black": "#222222"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False, "pdf.fonttype": 42,
                     "font.family": "DejaVu Sans", "axes.titlesize": 8.5, "axes.labelsize": 8})

MODEL = {"logreg": "LR", "rf": "RF", "xgboost": "XGB", "cnn1d": "1D-CNN", "majority": "Majority"}
DATA = {"depresjon": "DEPRESJON", "psykose": "PSYKOSE", "hyperaktiv": "HYPERAKTIV", "obf_psychiatric": "OBF-Psychiatric",
        "daicwoz_text": "Lexical text", "daicwoz_embed": "Sentence embeddings", "daicwoz_audio": "Audio", "daicwoz_visual": "Visual",
        "daicwoz_fused": "Fused (text+audio+visual)", "daicwoz_interviewer": "Interviewer prompts only", "daicwoz_meta": "Session metadata only"}
ACTI = ["depresjon", "psykose", "hyperaktiv", "obf_psychiatric"]
VIEWS = ["daicwoz_interviewer", "daicwoz_embed", "daicwoz_text", "daicwoz_audio", "daicwoz_visual", "daicwoz_fused"]
NUM: dict[str, str] = {}


def num(name: str, value, fmt: str = "{:.3f}") -> None:
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value


def rg(x, d=2) -> str:
    a, b = f"{min(x):.{d}f}", f"{max(x):.{d}f}"
    return a if a == b else f"{a}--{b}"


def f3(x) -> str:
    return f"{x:.3f}"


def ci(e, lo, hi, d=2) -> str:
    return f"{e:.{d}f} ({lo:.{d}f} to {hi:.{d}f})"


def write_table(name: str, body: list[str], colspec: str, header: str, caption: str, label: str, size: str = "\\footnotesize", notes: str = "", star: bool = False) -> None:
    env = "table*" if star else "table"
    tex = [f"\\begin{{{env}}}[!t]", "\\centering", f"\\caption{{{caption}}}\\label{{{label}}}", size,
           "\\begin{adjustbox}{max width=\\linewidth}", f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header + " \\\\", "\\midrule", *body, "\\bottomrule", "\\end{tabular}", "\\end{adjustbox}"]
    if notes:
        tex.append(f"\\par\\vspace{{2pt}}\\parbox{{\\linewidth}}{{\\scriptsize {notes}}}")
    tex.append(f"\\end{{{env}}}")
    (TAB / f"{name}.tex").write_text("\n".join(tex) + "\n")


# ----------------------------------------------------------------------------- load
dev = pd.read_csv(RES / "E7" / "e7_development.csv")
pro = pd.read_csv(RES / "E7" / "e7_prospective.csv")
law = json.loads((RES / "E7" / "law_frozen.json").read_text())
summ = json.loads((RES / "E7" / "e7_prospective_summary.json").read_text())
e1 = pd.concat([pd.read_csv(RES / "E1" / "e1_results.csv"), pd.read_csv(RES / "E1_daic" / "e1_results.csv")], ignore_index=True)
e9 = pd.read_csv(RES / "E9" / "e9_daic_audit.csv")
reuse = pd.read_csv(RES / "E9" / "e9_dev_reuse_optimism.csv")
mv = pd.read_csv(RES / "E8" / "e8_multiverse.csv")
vd = pd.read_csv(RES / "E8" / "e8_variance_decomposition.csv")
e11 = pd.read_csv(RES / "E11" / "e11_selection.csv")
e12 = pd.read_csv(RES / "E12" / "e12_sample_size.csv")
lc = pd.read_csv(RES / "E12" / "e12_learning_curves.csv")
scr = pd.read_csv(RES / "E10" / "e10_screening.csv")
dca = pd.read_csv(RES / "E10" / "e10_decision_curves.csv")
prep = json.loads((RES / "_colab_run" / "daicwoz_prepare_report.json").read_text())
acti = json.loads((RES / "_colab_run" / "prepare_summary.json").read_text())

dev["src"] = np.where(dev["cohort"].str.startswith("sim_"), "synthetic", "actigraphy")
lam = {m: law["law"][m]["lambda"] for m in ("logreg", "rf", "xgboost")}
dev["forecast"] = [(1 - h) * (lam[m] * p) * (2 - lam[m] * p) for h, p, m in zip(dev["honest"], dev["probe_pi"], dev["model"])]
pro["err"] = pro["forecast"] - pro["observed"]


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


# ------------------------------------------------------------------ in-text numbers
for m in lam:
    num(f"lam{m}", lam[m], "{:.2f}")
num("lamall", law["law"]["_all"]["lambda"], "{:.2f}")
a = dev[dev.src == "actigraphy"]; s = dev[dev.src == "synthetic"]
num("devn", len(dev), "{:d}"); num("devnsyn", len(s), "{:d}"); num("devnact", len(a), "{:d}")
num("devrmse", rmse(dev.forecast, dev.observed)); num("devr", np.corrcoef(dev.forecast, dev.observed)[0, 1], "{:.2f}")
num("devrmseact", rmse(a.forecast, a.observed)); num("devract", np.corrcoef(a.forecast, a.observed)[0, 1], "{:.2f}")
num("devrmsesyn", rmse(s.forecast, s.observed)); num("devrsyn", np.corrcoef(s.forecast, s.observed)[0, 1], "{:.2f}")
num("actpimin", a.probe_pi.min(), "{:.2f}"); num("actpimax", a.probe_pi.max(), "{:.2f}")
num("actinfmin", a.observed.min()); num("actinfmax", a.observed.max())
im, bd, il = summ["identity_mixture"], summ["bound"], summ["icc_linear"]
num("prorows", im["n"], "{:d}")
num("prormse", im["rmse"]); num("promae", im["mae"]); num("pror", im["pearson_r"], "{:.2f}"); num("proslope", im["slope"], "{:.2f}"); num("prointercept", im["intercept"])
num("bndrmse", bd["rmse"]); num("bndr", bd["pearson_r"], "{:.2f}")
num("iccrmse", il["rmse"]); num("iccr", il["pearson_r"], "{:.2f}"); num("iccslope", il["slope"], "{:.2f}")
num("nullrmse", rmse(np.full(len(pro), a.observed.mean()), pro.observed)); num("actinfmean", a.observed.mean())
num("prospearman", spearmanr(pro.forecast, pro.observed)[0], "{:.2f}")
num("promaxerr", pro.err.abs().max()); num("proobsmin", pro.observed.min()); num("proobsmax", pro.observed.max())
num("profcmin", pro.forecast.min()); num("profcmax", pro.forecast.max())
for m in lam:
    g = pro[pro.model == m]
    num(f"prormse{m}", rmse(g.forecast, g.observed)); num(f"probias{m}", g.err.mean(), "{:+.3f}")
num("propimin", pro.probe_pi.min(), "{:.2f}"); num("propimax", pro.probe_pi.max(), "{:.2f}")
num("prochance", pro.probe_chance.iloc[0])
hi = pro[pro.cohort.isin(["daicwoz_audio", "daicwoz_visual", "daicwoz_fused"])]; lo = pro[~pro.cohort.isin(hi.cohort.unique())]
num("hipimin", hi.probe_pi.min(), "{:.2f}"); num("hipimax", hi.probe_pi.max(), "{:.2f}"); num("hiobsmin", hi.observed.min(), "{:.2f}"); num("hiobsmax", hi.observed.max(), "{:.2f}")
num("hileakmin", hi.leaky.min(), "{:.2f}"); num("hileakmax", hi.leaky.max(), "{:.2f}"); num("hihonmin", hi.honest.min(), "{:.2f}"); num("hihonmax", hi.honest.max(), "{:.2f}")
num("lopimin", lo.probe_pi.min(), "{:.2f}"); num("lopimax", lo.probe_pi.max(), "{:.2f}"); num("loobsmin", lo.observed.min(), "{:.3f}"); num("loobsmax", lo.observed.max(), "{:.3f}")
num("daicn", prep["summary"]["daicwoz_text"]["n_subjects"], "{:d}"); num("daiccases", prep["summary"]["daicwoz_text"]["n_cases"], "{:d}")
num("daicwin", prep["summary"]["daicwoz_text"]["n_windows"], "{:,d}"); num("daicwinmed", prep["summary"]["daicwoz_text"]["windows_per_subject_median"], "{:.0f}")
num("daicexcl", len(prep["excluded"]), "{:d}")


def e1row(cohort, model, split, level="subject"):
    r = e1[(e1.cohort == cohort) & (e1.model == model) & (e1.splitter == split)].iloc[0]
    return r[f"{level}_auroc_est"], r[f"{level}_auroc_ci_lo"], r[f"{level}_auroc_ci_hi"]


def e1inf(cohort, model, level="subject"):
    g = e1[(e1.cohort == cohort) & (e1.model == model) & (e1.splitter == "inflation") & e1[f"{level}_auroc_mean"].notna()].iloc[0]
    return g[f"{level}_auroc_mean"], g[f"{level}_auroc_ci_lo"], g[f"{level}_auroc_ci_hi"]


# ------------------------------------------------------------ Table 1: datasets
rows = []
for c in ACTI:
    g = dev[dev.cohort == c]
    rows.append(f"{DATA[c]} & {acti[c]['n_subjects']} ({acti[c]['n_cases']}) & {acti[c]['n_windows']:,} & {acti[c]['windows_per_subject_median']:.0f} & 28 & "
                f"{g.icc_median.iloc[0]:.2f} & {rg(g.probe_pi)} & {g.probe_chance.iloc[0]:.3f} \\\\")
rows.append("\\midrule")
for v in VIEWS:
    g = pro[pro.cohort == v]
    nfeat = prep["summary"].get(v, {}).get("n_features", 384)
    rows.append(f"DAIC-WOZ: {DATA[v].lower()} & {int(g.n_subjects.iloc[0])} ({prep['summary']['daicwoz_text']['n_cases']}) & {int(g.n_windows.iloc[0]):,} & "
                f"{prep['summary']['daicwoz_text']['windows_per_subject_median']:.0f} & {nfeat} & {abs(g.icc_median.iloc[0]):.2f} & {rg(g.probe_pi)} & {g.probe_chance.iloc[0]:.3f} \\\\")
write_table("tab_datasets", rows, "lrrrrrrr",
            "Dataset / view & $n$ (cases) & Windows & Per part.$^{a}$ & Features & ICC & $\\pi$ & Chance",
            "Datasets, repeated-measures structure and label-free identity statistics. Development cohorts (actigraphy; one window = one valid day) were used to fit the law; DAIC-WOZ views (one window = one interviewer question with the participant's answer) were used only for the prospective test.",
            "tab:data", notes="$n$: participants. $^{a}$Median windows per participant. ICC: one-way random-effects intraclass correlation ICC(1), median over features. $\\pi$: top-1 re-identification accuracy of the probe on held-out windows under record-wise folds (range over probe families); Chance: expected accuracy of guessing in proportion to participant frequency. HYPERAKTIV and the DEPRESJON/PSYKOSE participants are subsets of OBF-Psychiatric.", star=True)

# ---------------------------------------------- Table 2: prospective forecast (headline)
rows = []
for v in VIEWS:
    for m in ("logreg", "rf", "xgboost"):
        r = pro[(pro.cohort == v) & (pro.model == m)].iloc[0]
        first = f"\\multirow{{3}}{{*}}{{{DATA[v]}}}" if m == "logreg" else ""
        rows.append(f"{first} & {MODEL[m]} & {r.probe_pi:.3f} & {r.honest:.3f} & {r.forecast:+.3f} & {r.observed:+.3f} & {r.err:+.3f} & {r.leaky:.3f} \\\\")
    rows.append("\\addlinespace[2pt]")
rows = rows[:-1]
write_table("tab_prospective", rows, "llrrrrrr",
            "DAIC-WOZ view & Model & $\\pi$ & Honest & Forecast & Observed & Error & Record-wise",
            "Prospective test of the frozen identity-leakage law on DAIC-WOZ. Forecasts were computed from the re-identification rate $\\pi$ and the honest (participant-wise) AUROC alone and registered before any record-wise model was fitted; observed inflation is the record-wise minus participant-wise window-level AUROC measured afterwards.",
            "tab:prospective", notes="Honest and Record-wise: window-level AUROC under participant-wise and record-wise cross-validation. Forecast and Observed: inflation (record-wise minus honest). LR: logistic regression; RF: random forest; XGB: XGBoost. Error = forecast $-$ observed. Views ordered by $\\pi$.", star=True)

# ------------------------------------- Table 3: participant-level honest vs leaky
rows = []
for c in ["depresjon", "psykose", "hyperaktiv"] + VIEWS:
    hs = [e1row(c, m, "subject_wise") for m in ("logreg", "rf", "xgboost")]
    ls = [e1row(c, m, "record_wise") for m in ("logreg", "rf", "xgboost")]
    infs = [e1inf(c, m) for m in ("logreg", "rf", "xgboost")]
    best = int(np.argmax([h[0] for h in hs])); bm = ("logreg", "rf", "xgboost")[best]
    name = DATA[c] if c in ACTI else f"DAIC-WOZ: {DATA[c].lower()}"
    rows.append(f"{name} & {MODEL[bm]} & {ci(*hs[best])} & {ci(*ls[best])} & {ci(*infs[best])} & {min(h[0] for h in hs):.2f}--{max(h[0] for h in hs):.2f} & {min(l[0] for l in ls):.2f}--{max(l[0] for l in ls):.2f} \\\\")
    if c == "hyperaktiv":
        rows.append("\\midrule")
write_table("tab_honest", rows, "llccccc",
            "Dataset / view & Model$^{a}$ & Participant-wise & Record-wise & Inflation & Honest$^{b}$ & Leaky$^{b}$",
            "Participant-level discrimination under participant-wise (honest) and record-wise (leaky) five-fold cross-validation on identical data. Estimates on seed-averaged out-of-fold predictions with participant-level BCa 95\\% bootstrap intervals.",
            "tab:honest", notes="$^{a}$The model with the highest participant-wise AUROC. $^{b}$Range of point estimates over logistic regression, random forest and XGBoost. All 30 dataset-by-model rows, window-level results and the 1D-CNN are in Supplementary Section S4.", star=True)
for c in ["depresjon", "psykose", "hyperaktiv"] + VIEWS:
    key = c.replace("daicwoz_", "d").replace("_", "")
    hs = [e1row(c, m, "subject_wise")[0] for m in ("logreg", "rf", "xgboost")]; ls = [e1row(c, m, "record_wise")[0] for m in ("logreg", "rf", "xgboost")]
    num(f"hon{key}min", min(hs), "{:.2f}"); num(f"hon{key}max", max(hs), "{:.2f}"); num(f"leak{key}min", min(ls), "{:.2f}"); num(f"leak{key}max", max(ls), "{:.2f}")

# -------------------------------------------- Table 4: DAIC-WOZ official protocol
rows = []
for v in ["daicwoz_embed", "daicwoz_text", "daicwoz_audio", "daicwoz_visual", "daicwoz_fused", "daicwoz_interviewer", "daicwoz_meta"]:
    g = e9[e9["view"] == v]
    d, t = g[g.arm == "train->dev"], g[g.arm == "train+dev->test"]
    bt = t.loc[t.subject_auroc.idxmax()]
    cv = "--" if v == "daicwoz_meta" else f"{min(e1row(v, m, 'subject_wise')[0] for m in ('logreg', 'rf', 'xgboost')):.2f}--{max(e1row(v, m, 'subject_wise')[0] for m in ('logreg', 'rf', 'xgboost')):.2f}"
    rows.append(f"{DATA[v]} & {cv} & {d.subject_auroc.min():.2f}--{d.subject_auroc.max():.2f} & {t.subject_auroc.min():.2f}--{t.subject_auroc.max():.2f} & "
                f"{MODEL[bt.model]}: {ci(bt.subject_auroc, bt.subject_auroc_lo, bt.subject_auroc_hi)} & {bt.subject_slope:.1f} \\\\")
    if v == "daicwoz_fused":
        rows.append("\\midrule")
nd, nt = e9[e9.arm == "train->dev"].iloc[0], e9[e9.arm == "train+dev->test"].iloc[0]
write_table("tab_daic", rows, "lccccc",
            "View & 5-fold CV$^{a}$ & Train$\\rightarrow$dev & Train+dev$\\rightarrow$test & Best on test (95\\% CI) & Slope",
            f"DAIC-WOZ audit at participant level (AUROC; range over logistic regression, random forest and XGBoost). Official partitions after exclusions: development {int(nd.n_subjects)} participants ({int(nd.n_cases)} cases), test {int(nt.n_subjects)} ({int(nt.n_cases)}). The last two rows are shortcut probes that contain no participant speech, audio or video.",
            "tab:daic", notes="$^{a}$Participant-wise five-fold cross-validation on all participants. Slope: calibration slope of the best test model (1 is ideal; values far above 1 indicate participant-level probabilities compressed towards the prevalence).", star=True)
iv = e9[e9["view"] == "daicwoz_interviewer"]; tx = e9[e9["view"] == "daicwoz_text"]; em = e9[e9["view"] == "daicwoz_embed"]; me = e9[(e9["view"] == "daicwoz_meta") & (e9.model == "logreg")]
num("ivdevmin", iv[iv.arm == "train->dev"].subject_auroc.min(), "{:.2f}"); num("ivdevmax", iv[iv.arm == "train->dev"].subject_auroc.max(), "{:.2f}")
num("ivtestmin", iv[iv.arm != "train->dev"].subject_auroc.min(), "{:.2f}"); num("ivtestmax", iv[iv.arm != "train->dev"].subject_auroc.max(), "{:.2f}")
num("txtestmin", tx[tx.arm != "train->dev"].subject_auroc.min(), "{:.2f}"); num("txtestmax", tx[tx.arm != "train->dev"].subject_auroc.max(), "{:.2f}")
num("emtestmin", em[em.arm != "train->dev"].subject_auroc.min(), "{:.2f}"); num("emtestmax", em[em.arm != "train->dev"].subject_auroc.max(), "{:.2f}")
num("metatest", me[me.arm != "train->dev"].subject_auroc.iloc[0], "{:.2f}"); num("metadev", me[me.arm == "train->dev"].subject_auroc.iloc[0], "{:.2f}")
avf = e9[e9["view"].isin(["daicwoz_audio", "daicwoz_visual", "daicwoz_fused"]) & (e9.arm != "train->dev")]
num("avftestmin", avf.subject_auroc.min(), "{:.2f}"); num("avftestmax", avf.subject_auroc.max(), "{:.2f}")
num("reusek", int(reuse.k_candidates.max()), "{:d}"); num("reuseone", reuse.dev_minus_test_mean.iloc[0]); num("reusefive", reuse[reuse.k_candidates == 5].dev_minus_test_mean.iloc[0])
num("reuseten", reuse[reuse.k_candidates == 10].dev_minus_test_mean.iloc[0]); num("reuseall", reuse.dev_minus_test_mean.iloc[-1])

# --------------------------------------------- Table 5: screening utility + sample size
pick = [("DEPRESJON", "E1/depresjon.logreg.subject_wise", "depresjon", "logreg"), ("PSYKOSE", "E1/psykose.logreg.subject_wise", "psykose", "logreg"),
        ("HYPERAKTIV", "E1/hyperaktiv.logreg.subject_wise", "hyperaktiv", "logreg"),
        ("DAIC-WOZ: sentence embeddings", "E1_daic/daicwoz_embed.xgboost.subject_wise", None, None),
        ("DAIC-WOZ: lexical text", "E1_daic/daicwoz_text.xgboost.subject_wise", None, None),
        ("DAIC-WOZ: fused", "E1_daic/daicwoz_fused.logreg.subject_wise", "daicwoz_fused", "logreg"),
        ("DAIC-WOZ: interviewer prompts", "E1_daic/daicwoz_interviewer.logreg.subject_wise", None, None)]
rows = []
for name, run, coh, mod in pick:
    x = scr[(scr.run == run) & (scr.specificity == 0.9)].set_index("prevalence")
    d = dca[(dca.run == run)].set_index("prevalence")
    rng = lambda p: f"{1000 * max(d.loc[p, 'max_nb_gain_vs_default'], 0):.1f}"
    if coh:
        r = e12[(e12.cohort == coh) & (e12.model == mod)].iloc[0]
        need = f"{int(r.riley_n_required):,}" if r.riley_n_required < 5000 else "$>$5,000"
        have = f"{int(r.n_subjects)}"
    else:
        need, have = "--", f"{NUM['daicn']}"
    rows.append(f"{name} & {MODEL[run.split('.')[1]]} & {x.loc[0.05, 'sensitivity']:.2f} & {x.loc[0.05, 'ppv']:.2f} & {x.loc[0.10, 'ppv']:.2f} & {x.loc[0.05, 'number_needed_to_screen_per_true_case']:.1f} & {rng('0.05')} & {have} & {need} \\\\")
    if name == "HYPERAKTIV":
        rows.append("\\midrule")
write_table("tab_utility", rows, "llrrrrcrr",
            "Dataset / view & Model & Sens. & PPV 5\\% & PPV 10\\% & Pos./case$^{a}$ & NB gain$^{b}$ & $n$ & $n$ req.$^{c}$",
            "Clinical utility and sample size of the honest (participant-wise) models at participant level. Predicted probabilities were recalibrated to screening prevalences of 5\\% and 10\\% by a prior shift before decision analysis.",
            "tab:utility", notes="Sens.: sensitivity at 90\\% specificity. PPV: positive predictive value at that operating point. $n$: participants available. $^{a}$Positive screens per true case at 5\\% prevalence and 90\\% specificity. $^{b}$Largest gain in net benefit over the better of `refer all' and `refer none' across threshold probabilities, per 1,000 people screened at 5\\% prevalence. $^{c}$Minimum development sample by the criteria of Riley et al. (shrinkage $\\geq$0.9, optimism in $R^2 \\leq$0.05, prevalence within $\\pm$0.05) at the observed honest AUROC and the number of candidate predictors; `--' not computed for this view.", star=True)
for coh in ("depresjon", "psykose", "obf_psychiatric"):
    r = e12[(e12.cohort == coh) & (e12.model == "logreg")].iloc[0]
    num(f"riley{coh.replace('_', '')}", int(r.riley_n_required), "{:,d}"); num(f"rileyepp{coh.replace('_', '')}", r.riley_epp_required, "{:.1f}")
num("eppdepresjon", 23 / 28, "{:.1f}"); num("epppsykose", 22 / 28, "{:.1f}")

# selection optimism (E11)
p11 = e11[e11.level == "subject"].pivot_table(index=["cohort", "model"], columns="arm", values="auroc_mean")
p11["opt"] = p11["best_of_grid"] - p11["nested"]; p11["leak"] = p11["leaky_inner"] - p11["nested"]
num("selmax", p11.opt.max()); num("selmedian", p11.opt.median()); num("leakinnermax", p11.leak.max()); num("leakinnermin", p11.leak.min())
rows = [f"{DATA[c]} & {MODEL[m]} & {r.nested:.3f} & {r.leaky_inner:.3f} & {r.best_of_grid:.3f} & {r.median_of_grid:.3f} & {r.opt:+.3f} \\\\" for (c, m), r in p11.iterrows()]
write_table("tab_selection", rows, "llrrrrr", "Dataset & Model & Nested (honest) & Leaky inner folds & Best of grid & Median of grid & Selection optimism",
            "Participant-level AUROC of tuned models: nested participant-wise tuning, tuning on record-wise inner folds, and the best configuration of the grid scored on the outer folds (mean over three seeds). Selection optimism = best of grid $-$ nested.", "tab:selection")

# multiverse numbers + supplementary table
for c in ("depresjon", "psykose", "hyperaktiv", "daicwoz_fused"):
    g = vd[vd.cohort == c].set_index("factor"); k = c.replace("daicwoz_", "d")
    num(f"vdsplit{k}", 100 * g.loc["split", "delta_r2"], "{:.0f}"); num(f"vdfull{k}", 100 * g.full_r2.iloc[0], "{:.0f}")
    top = g.delta_r2.idxmax(); num(f"vdtop{k}", top, "{}"); num(f"vdtopval{k}", 100 * g.delta_r2.max(), "{:.0f}")
    q = mv[(mv.cohort == c) & (mv.metric == "auroc")]
    for sp, tag in (("subject_wise", "h"), ("record_wise", "l")):
        x = q[q.split == sp].value
        num(f"mv{tag}med{k}", x.median(), "{:.2f}"); num(f"mv{tag}max{k}", x.max(), "{:.2f}"); num(f"mv{tag}min{k}", x.min(), "{:.2f}")
    num(f"mvn{k}", len(mv[mv.cohort == c]), "{:,d}")
fac = ["split", "level", "model", "features", "threshold", "metric", "resample", "seed"]
rows = []
for f in fac:
    cells = []
    for c in ("depresjon", "psykose", "hyperaktiv", "daicwoz_fused"):
        g = vd[(vd.cohort == c) & (vd.factor == f)]
        cells.append(f"{100 * g.delta_r2.iloc[0]:.1f}" if len(g) else "--")
    lab = {"split": "Splitting unit", "level": "Scoring level (window/participant)", "model": "Model family", "features": "Feature subset", "threshold": "Decision threshold", "metric": "Metric", "resample": "Resampling (none/SMOTE)", "seed": "Random seed"}[f]
    rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
rows.append("\\midrule")
rows.append("All factors (model $R^2$) & " + " & ".join(f"{100 * vd[vd.cohort == c].full_r2.iloc[0]:.1f}" for c in ("depresjon", "psykose", "hyperaktiv", "daicwoz_fused")) + " \\\\")
write_table("tab_multiverse", rows, "lrrrr", "Analytic choice & DEPRESJON & PSYKOSE & HYPERAKTIV & DAIC-WOZ fused",
            "Share of the variance in reported performance explained uniquely by each analytic choice (drop-one $\\Delta R^2$, \\%) across the multiverse of specifications.", "tab:multiverse",
            notes="Feature subsets were varied for actigraphy only. Values are percentages of the total variance of the reported score across all specifications of a dataset.")

# supplementary: full E1 table at both levels
rows = []
for c in ["depresjon", "psykose", "hyperaktiv"] + VIEWS:
    for m in ("logreg", "rf", "xgboost"):
        name = (DATA[c] if c in ACTI else f"DAIC-WOZ: {DATA[c].lower()}") if m == "logreg" else ""
        rows.append(f"{name} & {MODEL[m]} & {ci(*e1row(c, m, 'subject_wise'))} & {ci(*e1row(c, m, 'record_wise'))} & {ci(*e1inf(c, m))} & {ci(*e1row(c, m, 'subject_wise', 'window'))} & {ci(*e1row(c, m, 'record_wise', 'window'))} & {ci(*e1inf(c, m, 'window'))} \\\\")
(TAB / "tab_s_e1full.tex").write_text("\n".join(rows) + "\n")

# supplementary: all E9 rows
rows = []
for _, r in e9.iterrows():
    rows.append(f"{DATA[r['view']]} & {MODEL[r.model]} & {r.arm.replace('->', '$\\rightarrow$')} & {int(r.n_subjects)} ({int(r.n_cases)}) & {ci(r.subject_auroc, r.subject_auroc_lo, r.subject_auroc_hi)} & {r.subject_brier:.3f} & {r.subject_slope:.2f} & {r.subject_intercept:.2f} \\\\")
(TAB / "tab_s_e9full.tex").write_text("\n".join(rows) + "\n")

# supplementary: development rows (actigraphy) and Riley
rows = [f"{DATA[r.cohort]} & {MODEL[r.model]} & {r.icc_median:.2f} & {r.probe_pi:.3f} & {r.honest:.3f} & {r.leaky:.3f} & {r.observed:+.3f} & {r.forecast:+.3f} \\\\" for _, r in a.iterrows()]
(TAB / "tab_s_dev.tex").write_text("\n".join(rows) + "\n")
rows = []
for _, r in e12.iterrows():
    big = lambda v: f"{int(v):,}" if v < 5000 else "$>$5,000"
    rows.append(f"{DATA[r.cohort]} & {MODEL[r.model]} & {int(r.n_subjects)} & {r.prevalence:.2f} & {int(r.n_predictors)} & {r.honest_auroc_max_n:.3f} & {r.riley_r2cs:.3f} & {big(r.riley_n_crit1_shrinkage)} & {big(r.riley_n_crit2_optimism)} & {big(r.riley_n_crit3_intercept)} & {big(r.riley_n_required)} \\\\")
(TAB / "tab_s_riley.tex").write_text("\n".join(rows) + "\n")

# ------------------------------------------------------------------------ Figure 2
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.55), gridspec_kw={"width_ratios": [1, 1, 0.82]})
lim = (-0.02, 0.68)
ax[0].plot(lim, lim, color=C["grey"], lw=0.7, ls="--", zorder=0)
ax[0].scatter(s.forecast, s.observed, s=9, color=C["sky"], alpha=0.75, lw=0, label=f"Synthetic grid (n = {len(s)})")
ax[0].scatter(a.forecast, a.observed, s=20, color=C["orange"], edgecolor="k", lw=0.3, label=f"Actigraphy cohorts (n = {len(a)})")
ax[0].set(xlim=lim, ylim=lim, xlabel="Fitted inflation", ylabel="Observed AUROC inflation", title="a  Development (law fitted, then frozen)")
ax[0].legend(loc="upper left", fontsize=6, handletextpad=0.1, borderaxespad=0.0)
ax[0].text(0.97, 0.05, f"RMSE {NUM['devrmse']}\nr = {NUM['devr']}", transform=ax[0].transAxes, ha="right", fontsize=6.5)
ax[1].plot(lim, lim, color=C["grey"], lw=0.7, ls="--", zorder=0)
vc = {"daicwoz_interviewer": C["grey"], "daicwoz_embed": C["purple"], "daicwoz_text": C["blue"], "daicwoz_audio": C["green"], "daicwoz_visual": C["orange"], "daicwoz_fused": C["red"]}
mk = {"logreg": "o", "rf": "s", "xgboost": "^"}
for v in VIEWS:
    for m in mk:
        r = pro[(pro.cohort == v) & (pro.model == m)].iloc[0]
        ax[1].scatter(r.forecast, r.observed, s=22, color=vc[v], marker=mk[m], edgecolor="k", lw=0.3)
h1 = [plt.Line2D([], [], marker="o", ls="", color=vc[v], markeredgecolor="k", markeredgewidth=0.3, ms=4, label=DATA[v].replace(" (text+audio+visual)", "")) for v in VIEWS]
h2 = [plt.Line2D([], [], marker=mk[m], ls="", color="w", markeredgecolor="k", ms=4, label=MODEL[m]) for m in mk]
ax[1].legend(handles=h1 + h2, loc="upper left", fontsize=5.6, handletextpad=0.1, labelspacing=0.25, borderaxespad=0.1)
ax[1].set(xlim=lim, ylim=lim, xlabel="Registered forecast", title="b  Prospective test on DAIC-WOZ")
ax[1].text(0.97, 0.05, f"RMSE {NUM['prormse']}\nr = {NUM['pror']}, slope {NUM['proslope']}", transform=ax[1].transAxes, ha="right", fontsize=6.5)
names = ["Identity\nlaw", "Bound\n($\\lambda$=1)", "ICC\nonly", "Const-\nant"]
vals = [im["rmse"], bd["rmse"], il["rmse"], float(NUM["nullrmse"])]
ax[2].bar(range(4), vals, color=[C["red"], C["grey"], C["grey"], C["grey"]], width=0.65)
for i, v in enumerate(vals):
    ax[2].text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=6.5)
ax[2].set_xticks(range(4)); ax[2].set_xticklabels(names, fontsize=5.8)
ax[2].set(ylabel="Prospective RMSE (AUROC)", title="c  Forecast error by method", ylim=(0, 0.25))
fig.tight_layout(w_pad=0.8); fig.savefig(FIG / "fig2_identity_law.pdf"); plt.close(fig)

# ------------------------------------------------------------------------ Figure 3
order = ["daicwoz_interviewer", "daicwoz_embed", "daicwoz_text", "psykose", "depresjon", "hyperaktiv", "daicwoz_audio", "daicwoz_visual", "daicwoz_fused"]
pimap = {**{c: dev[dev.cohort == c].probe_pi.max() for c in ACTI}, **{v: pro[pro.cohort == v].probe_pi.max() for v in VIEWS}}
order = sorted(order, key=lambda c: pimap[c])
fig, ax = plt.subplots(figsize=(7.2, 3.0))
y = 0; yt, yl = [], []
for c in order:
    for m in ("logreg", "rf", "xgboost"):
        h, hl, hh = e1row(c, m, "subject_wise"); l, ll, lh = e1row(c, m, "record_wise")
        ax.plot([h, l], [y, y], color=C["grey"], lw=0.8, zorder=1)
        ax.errorbar(h, y, xerr=[[h - hl], [hh - h]], fmt="o", ms=3.2, color=C["blue"], elinewidth=0.6, zorder=2)
        ax.errorbar(l, y, xerr=[[l - ll], [lh - l]], fmt="s", ms=3.2, color=C["red"], elinewidth=0.6, zorder=2)
        yt.append(y); yl.append(MODEL[m]); y += 1
    ax.text(1.035, y - 2, f"{DATA[c] if c in ACTI else 'DAIC-WOZ: ' + DATA[c].lower()}  ($\\pi$ = {pimap[c]:.2f})", va="center", fontsize=6.6, transform=ax.get_yaxis_transform())
    y += 0.7
ax.axvline(0.5, color="k", lw=0.5, ls=":")
ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=5.5); ax.invert_yaxis()
ax.set(xlim=(0.3, 1.02), xlabel="Participant-level AUROC (95% CI)")
ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=C["blue"], ms=4, label="Participant-wise (honest)"), plt.Line2D([], [], marker="s", ls="", color=C["red"], ms=4, label="Record-wise (leaky)")],
          loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=6.5)
fig.subplots_adjust(left=0.06, right=0.62, top=0.98, bottom=0.2); fig.savefig(FIG / "fig3_honest_vs_leaky.pdf"); plt.close(fig)

# ------------------------------------------------------------------------ Figure 4
fig = plt.figure(figsize=(7.2, 3.0)); gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1, 1])
axv = fig.add_subplot(gs[0]); coh = ["depresjon", "psykose", "hyperaktiv", "daicwoz_fused"]
fcol = {"split": C["red"], "level": C["blue"], "model": C["green"], "features": C["orange"], "threshold": C["purple"], "metric": C["sky"], "resample": C["grey"], "seed": "#BBBBBB"}
flab = {"split": "Splitting unit", "level": "Scoring level", "model": "Model", "features": "Feature subset", "threshold": "Threshold", "metric": "Metric", "resample": "Resampling", "seed": "Seed"}
for i, c in enumerate(coh):
    left = 0
    for f in fac:
        g = vd[(vd.cohort == c) & (vd.factor == f)]
        v = 100 * g.delta_r2.iloc[0] if len(g) else 0
        axv.barh(i, v, left=left, color=fcol[f], height=0.62, label=flab[f] if i == 0 else None); left += v
axv.set_yticks(range(4)); axv.set_yticklabels(["DEPRESJON", "PSYKOSE", "HYPERAKTIV", "DAIC-WOZ\nfused"], fontsize=6.5); axv.invert_yaxis()
axv.set(xlabel="Variance uniquely explained (%)", title="a  What drives the reported score")
axv.legend(fontsize=5.6, ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.2), handlelength=1, columnspacing=0.7, labelspacing=0.25)
for j, (c, t) in enumerate((("hyperaktiv", "b  HYPERAKTIV"), ("daicwoz_fused", "c  DAIC-WOZ fused"))):
    axs = fig.add_subplot(gs[j + 1])
    q = mv[(mv.cohort == c) & (mv.metric == "auroc")].sort_values("value").reset_index(drop=True)
    col = np.where(q.split == "record_wise", C["red"], C["blue"])
    axs.scatter(range(len(q)), q.value, c=col, s=3, lw=0)
    axs.axhline(0.5, color="k", lw=0.5, ls=":")
    axs.set(xlabel="Specification (sorted)", ylabel="AUROC" if j == 0 else "", title=t, ylim=(0.3, 1.02))
    if j == 0:
        axs.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=C["blue"], ms=3, label="Participant-wise"), plt.Line2D([], [], marker="o", ls="", color=C["red"], ms=3, label="Record-wise")], fontsize=6.2, loc="upper left")
fig.tight_layout(w_pad=0.9); fig.savefig(FIG / "fig4_multiverse.pdf"); plt.close(fig)

# ------------------------------------------------------------------------ Figure 5
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
lcc = {"psykose": C["green"], "depresjon": C["blue"], "obf_psychiatric": C["purple"], "daicwoz_fused": C["red"], "hyperaktiv": C["orange"]}
for c, colr in lcc.items():
    g = lc[(lc.cohort == c) & (lc.model == "logreg")].groupby("n_train_subjects").subject_auroc.agg(["mean", "std"]).reset_index()
    ax[0].errorbar(g.n_train_subjects, g["mean"], yerr=g["std"], color=colr, marker="o", ms=3, lw=0.9, elinewidth=0.5, label=DATA[c].replace(" (text+audio+visual)", "") if c in ACTI else "DAIC-WOZ fused")
ax[0].axhline(0.5, color="k", lw=0.5, ls=":"); ax[0].set(xlabel="Participants in training set", ylabel="Honest participant-level AUROC", title="a  Learning curves (logistic regression)", ylim=(0.38, 1.0))
ax[0].legend(fontsize=6, loc="center right")
k = reuse.k_candidates
ax[1].fill_between(k, reuse.dev_minus_test_q05, reuse.dev_minus_test_q95, color=C["sky"], alpha=0.35, lw=0, label="5th to 95th percentile")
ax[1].plot(k, reuse.dev_minus_test_mean, color=C["blue"], marker="o", ms=3, lw=1, label="Mean")
ax[1].axhline(0, color="k", lw=0.5, ls=":")
ax[1].set(xlabel="Pipelines compared on the development set", ylabel="Winner's dev. AUROC $-$ test AUROC", title="b  Reuse of the DAIC-WOZ development set")
ax[1].legend(fontsize=6, loc="lower right")
fig.tight_layout(w_pad=1.2); fig.savefig(FIG / "fig5_curves.pdf"); plt.close(fig)

# --------------------------------------------------------------- numbers.tex
(OUT / "numbers.tex").write_text("% generated by build.py -- do not edit\n" + "\n".join(f"\\newcommand{{\\N{k}}}{{{v}}}" for k, v in sorted(NUM.items())) + "\n")
(OUT / "numbers.json").write_text(json.dumps(NUM, indent=1, sort_keys=True))
print(f"wrote {len(NUM)} numbers, {len(list(TAB.glob('*.tex')))} tables, {len(list(FIG.glob('*.pdf')))} figures")

# ------------------------------------------------- supplementary: scoping audit table
def _esc(x) -> str:
    x = "n.r." if pd.isna(x) else str(x)
    for a, b in (("\\", ""), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"), ("+", " + "), ("/", "/\\allowbreak ")):
        x = x.replace(a, b)
    return x


audit = pd.read_csv(ROOT / "paper" / "integrated" / "part1_studies.csv")
rows = [f"{_esc(r.id)} & {_esc(r.first_author)} {int(r.year)} & {_esc(r.cohorts)} & {_esc(r.best_model)} & {_esc(r.split_unit)} & {_esc(r.best_metric_name)} {_esc(r.best_metric)} & {_esc(r.extraction_basis)} \\\\" for r in audit.itertuples()]
(TAB / "tab_s_audit.tex").write_text("\n".join(rows) + "\n")
