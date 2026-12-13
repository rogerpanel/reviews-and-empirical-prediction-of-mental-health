"""Graphical abstract (Elsevier: at least 1328 x 531 px, landscape). Built from results/real/E7."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "submission"; OUT.mkdir(exist_ok=True)
pro = pd.read_csv(ROOT / "results/real/E7/e7_prospective.csv")
summ = json.loads((ROOT / "results/real/E7/e7_prospective_summary.json").read_text())
C = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00", "purple": "#CC79A7", "grey": "#7F7F7F", "ink": "#222222"}
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})

fig = plt.figure(figsize=(13.28, 5.31)); fig.patch.set_facecolor("white")
fig.text(0.5, 0.94, "Predicting how much validation leakage inflates mental-health models", ha="center", fontsize=17, weight="bold", color=C["ink"])

def box(ax, x, y, w, h, title, lines, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.03", fc="white", ec=col, lw=2))
    ax.text(x + w / 2, y + h - 0.07, title, ha="center", va="top", fontsize=12.5, weight="bold", color=col)
    ax.text(x + w / 2, y + h - 0.2, lines, ha="center", va="top", fontsize=10.5, color=C["ink"], linespacing=1.45)

a = fig.add_axes([0.02, 0.05, 0.43, 0.82]); a.set_xlim(0, 1); a.set_ylim(0, 1); a.axis("off")
box(a, 0.02, 0.56, 0.44, 0.42, "1  The problem", "Windows of one participant on\nboth sides of a split inflate\nAUROC by an unknown amount", C["grey"])
box(a, 0.54, 0.56, 0.44, 0.42, "2  Label-free probe", "How often can a model name\nthe participant behind a\nheld-out window?  rate $\\pi$", C["blue"])
box(a, 0.54, 0.03, 0.44, 0.42, "3  Identity-leakage law", "inflation =\n$(1-\\mathrm{AUROC}_{honest})\\,\\lambda\\pi\\,(2-\\lambda\\pi)$\nfitted on actigraphy, then frozen", C["green"])
box(a, 0.02, 0.03, 0.44, 0.42, "4  Prospective test", "Forecasts for DAIC-WOZ text,\naudio and video registered\nbefore the leaky models were run", C["red"])
for p, q in (((0.47, 0.77), (0.53, 0.77)), ((0.76, 0.545), (0.76, 0.465)), ((0.53, 0.24), (0.47, 0.24))):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, lw=1.8, color=C["ink"]))

b = fig.add_axes([0.52, 0.15, 0.25, 0.68])
vc = {"daicwoz_interviewer": C["grey"], "daicwoz_embed": C["purple"], "daicwoz_text": C["blue"], "daicwoz_audio": C["green"], "daicwoz_visual": C["orange"], "daicwoz_fused": C["red"]}
lab = {"daicwoz_interviewer": "Interviewer prompts", "daicwoz_embed": "Sentence embeddings", "daicwoz_text": "Lexical text", "daicwoz_audio": "Audio", "daicwoz_visual": "Visual", "daicwoz_fused": "Fused"}
b.plot([0, 0.6], [0, 0.6], ls="--", color=C["grey"], lw=1)
for v, col in vc.items():
    g = pro[pro.cohort == v]; b.scatter(g.forecast, g.observed, s=70, color=col, edgecolor="k", lw=0.5, label=lab[v], zorder=3)
b.set_xlim(-0.02, 0.6); b.set_ylim(-0.02, 0.6); b.set_xlabel("Forecast inflation (registered)", fontsize=11); b.set_ylabel("Observed inflation (AUROC)", fontsize=11)
b.spines[["top", "right"]].set_visible(False); b.legend(fontsize=8.5, frameon=False, loc="upper left", handletextpad=0.2)
b.set_title("18 forecasts on clinical interviews", fontsize=12, weight="bold")

c = fig.add_axes([0.80, 0.05, 0.19, 0.82]); c.set_xlim(0, 1); c.set_ylim(0, 1); c.axis("off")
im = summ["identity_mixture"]
c.text(0.5, 0.93, "Forecast error", ha="center", fontsize=12, color=C["ink"])
c.text(0.5, 0.76, f"{im['rmse']:.3f}", ha="center", fontsize=34, weight="bold", color=C["red"])
c.text(0.5, 0.67, "AUROC (RMSE)", ha="center", fontsize=11, color=C["ink"])
c.text(0.5, 0.56, f"inflation range {pro.observed.min():.2f} to {pro.observed.max():.2f}\ncorrelation {im['pearson_r']:.2f}", ha="center", va="top", fontsize=10.5, color=C["ink"], linespacing=1.4)
c.plot([0.1, 0.9], [0.37, 0.37], color=C["grey"], lw=1)
c.text(0.5, 0.31, "Report $\\pi$ beside every\nrepeated-measures result:\nreaders can then discount a\npublished estimate without\naccess to the labels", ha="center", va="top", fontsize=10.5, color=C["ink"], linespacing=1.45)
for ext in ("png", "pdf", "jpg"):
    fig.savefig(OUT / f"graphical_abstract.{ext}", dpi=300)
print("ok")
