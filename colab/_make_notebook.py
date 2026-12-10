"""Generate colab/mlmh_colab.ipynb (run from the repo root)."""
import json, sys
from pathlib import Path

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})

md("""
# MLMH revision — full Colab run (E1–E12, actigraphy + DAIC-WOZ)

This notebook runs every experiment of the revision plan (docs/revision/01–05) end to end:

| Part | Steps | Needs |
|---|---|---|
| **0** | setup, credentials, data download (Simula/Zenodo → Kaggle fallback; DAIC-WOZ/E-DAIC portal) | internet, DAIC login |
| **A** | actigraphy E1–E6 (incl. 1D-CNN on GPU), DAIC feature extraction + sentence embeddings (GPU), **E7 law fit → FREEZE** | ~1–3 h |
| **B** | E7 prospective **forecasts** for DAIC views (before any record-wise DAIC model is fitted) | minutes |
| ⏸ | **Register** the two hash lines outside Colab (GitHub commit / OSF / paste them to Claude) | you |
| **C** | E7 verify, E1-DAIC, E9 audit + transport, E10 clinical utility, E11 selection, E12 sample size, E8 multiverse, TRIPOD tables | ~1–4 h |
| **Final** | zip all outputs and download `mlmh_outputs_*.zip` → upload it to Claude | |

**Runtime advice.** *Runtime → Change runtime type → GPU (L4 or A100) + High-RAM.* The GPU only accelerates the 1D-CNN and the sentence embeddings; everything else is CPU-bound scikit-learn, so the vCPU count of A100/L4 High-RAM runtimes matters more than the GPU itself.
Every step checkpoints to Google Drive, so if the runtime disconnects just **re-run the cells from the top** — finished steps are skipped.

**Licence.** DAIC-WOZ/E-DAIC data stay in this runtime and your Drive. The output zip contains only aggregate metrics, tables and figures (no transcripts, no features, no per-window predictions).
""")

md("## 0.1 Check the runtime")
code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv || echo "No GPU attached (CPU-only run still works, the CNN is just slower)"
import os, multiprocessing
print("vCPUs:", multiprocessing.cpu_count())
!free -g | head -2
""")

md("## 0.2 Settings — edit here")
code("""
PROFILE   = "standard"   # "quick" (smoke test, ~20 min), "standard" (paper numbers), "full" (more seeds / bootstrap)
BRANCH    = "claude/gracious-archimedes-tl7hq8"
REPO_URL  = "https://github.com/rogerpanel/reviews-and-empirical-prediction-of-mental-health.git"
DRIVE_DIR = "/content/drive/MyDrive/mlmh_run"   # checkpoints + outputs survive disconnects here
USE_DAIC_LOGIN = False   # leave False: the DAIC-WOZ link has no username/password

# Datasets already uploaded to Google Drive (used instead of downloading)
D = "/content/drive/MyDrive/Mental_Health_Datasets"
DAIC_SOURCE  = f"{D}/USC_dataset"   # 189 XXX_P.zip + split CSVs
EDAIC_SOURCE = ""                   # no E-DAIC
FETCH_EDAIC  = False                # E9 DAIC-WOZ -> E-DAIC transport is skipped
LOCAL_ACTIGRAPHY = {
    "depresjon":       f"{D}/depresjon.zip",
    "psykose":         f"{D}/psykose.zip",
    "obf_psychiatric": f"{D}/OBF-Psychiatric Dataset.zip",   # HYPERAKTIV (n=85) is built from this archive
}

print("PROFILE:", PROFILE, "| DAIC_SOURCE:", DAIC_SOURCE, "| FETCH_EDAIC:", FETCH_EDAIC)
print("LOCAL_ACTIGRAPHY:", list(LOCAL_ACTIGRAPHY))
print("Settings stored. (Paths are checked after Drive is mounted in cell 0.3.)")
""")

md("## 0.3 Mount Google Drive")
code("""
from google.colab import drive
drive.mount("/content/drive")
os.makedirs(DRIVE_DIR, exist_ok=True)
for name, path in [("DAIC_SOURCE", DAIC_SOURCE), ("EDAIC_SOURCE", EDAIC_SOURCE), *LOCAL_ACTIGRAPHY.items()]:
    if path:
        print(f"{name:16s} {'OK     ' if os.path.exists(path) else 'MISSING'} {path}")
""")

md("""## 0.3b Map your dataset folder on Drive
Lists every sub-folder of `DATASETS_DIR` with its file count, size and a few example names, so the right paths can be set in cell 0.2. Only file names and sizes are read.""")
code(r"""
DATASETS_DIR = "/content/drive/MyDrive/Mental_Health_Datasets"
import re
from collections import defaultdict
stats = defaultdict(lambda: [0, 0, []])
for root, dirs, fns in os.walk(DATASETS_DIR):
    rel = os.path.relpath(root, DATASETS_DIR)
    key = "/".join(rel.split(os.sep)[:2]) if rel != "." else "."
    for f in fns:
        st = stats[key]; st[0] += 1; st[1] += os.path.getsize(os.path.join(root, f))
        if len(st[2]) < 4: st[2].append(f)
for k in sorted(stats):
    n, b, ex = stats[k]
    print(f"{k:55s} {n:6d} files {b/1e9:8.2f} GB   e.g. {', '.join(ex)}")
sess = [os.path.join(r, f) for r, _, fs in os.walk(DATASETS_DIR) for f in fs if re.match(r"\d{3}_P\.(zip|tar\.gz|tar)$", f)]
print("\nDAIC/E-DAIC session archives found:", len(sess), "in", sorted({os.path.dirname(x) for x in sess}))
""")

md("""## 0.4 Get the code and install
A red pip message that *google-colab / cudf require pandas 2.x but you have pandas 3.0.5* is expected and harmless: the experiments run as separate `python -m mlmh` processes with the pinned versions (pandas 3.0.5, numpy 2.4.6, scikit-learn 1.9.0) that the paper's numbers are reproduced with, and the Colab helpers used here (Drive, Secrets, file download) do not depend on pandas. If Colab offers *Restart session*, you may accept it; then just continue with the next cell.""")
code("""
%cd /content
if not os.path.exists("/content/mlmh/.git"):
    !git clone --branch {BRANCH} --depth 1 {REPO_URL} /content/mlmh
else:
    !git -C /content/mlmh pull --ff-only
%cd /content/mlmh
!pip -q install -e ".[cnn,dev]" remotezip sentence-transformers kaggle
!git rev-parse HEAD
""")

md("""
## 0.5 Credentials

All values go in the **🔑 Secrets** panel (left sidebar), with **Notebook access switched ON** for each. Names must match exactly (capitals, underscore, no spaces):

| Secret name | Value | Needed? |
|---|---|---|
| `DAIC_URL` | the download link from your USC ICT approval e-mail | yes (defaults to `https://dcapswoz.ict.usc.edu/wwwdaicwoz/`) |
| `EDAIC_URL` | the E-DAIC link, if E-DAIC was granted | optional |
| `DAIC_USER`, `DAIC_PASS` | only if opening the link in a browser asks for a login | usually **no**: switch them off or delete them |
| `KAGGLE_USERNAME` | your Kaggle username | optional |
| `KAGGLE_KEY` | your Kaggle API token (`KGAT_…` or the key from kaggle.json) | optional |

After adding or editing a secret, click outside the value box so it saves, then re-run this cell. The cell reports, for every name, whether it was found (it never prints the values).

**Kaggle (optional fallback for actigraphy).** Add `KAGGLE_USERNAME` and `KAGGLE_KEY` in 🔑 Secrets (kaggle.com → Settings → *Create New Token*) and enable notebook access. Press Enter at the prompts to skip.
Values only become environment variables of this runtime; nothing is written to disk or Drive.
""")
code("""
from google.colab import userdata

def _secret(name):
    # Read a Colab secret; say exactly why if it cannot be read. Never prints the value.
    try:
        val = (userdata.get(name) or "").strip()
    except Exception as exc:          # SecretNotFoundError / NotebookAccessError
        print(f"  {name:16s} not set  ({type(exc).__name__}; if you did add it, check the exact name and that Notebook access is ON)")
        return ""
    print(f"  {name:16s} found ({len(val)} characters)")
    return val

print("Reading Colab Secrets:")
# --- DAIC-WOZ: the link from the approval e-mail; a login only if the link asks for one
daic_url  = (_secret("DAIC_URL")  or "https://dcapswoz.ict.usc.edu/wwwdaicwoz/").rstrip("/") + "/"
edaic_url = (_secret("EDAIC_URL") or "https://dcapswoz.ict.usc.edu/wwwedaic/").rstrip("/") + "/"
os.environ["DAIC_URL"], os.environ["EDAIC_URL"] = daic_url, edaic_url
daic_user = daic_pass = ""
if USE_DAIC_LOGIN:   # cell 0.2; standard USC ICT grants have no login, so these secrets are not even read
    daic_user, daic_pass = _secret("DAIC_USER"), _secret("DAIC_PASS")
have_daic = bool(daic_user and daic_pass)
if have_daic:
    os.environ["DAIC_USER"], os.environ["DAIC_PASS"] = daic_user, daic_pass

# --- Kaggle (optional fallback for actigraphy)
k_user, k_key = _secret("KAGGLE_USERNAME"), _secret("KAGGLE_KEY")
if k_user.startswith("KGAT_") and not k_key.startswith("KGAT_"):   # values entered the other way round
    k_user, k_key = k_key, k_user
    print("  (KAGGLE_USERNAME and KAGGLE_KEY looked swapped; using them the right way round)")
have_kaggle = bool(k_user and k_key)
if have_kaggle:
    os.environ["KAGGLE_USERNAME"], os.environ["KAGGLE_KEY"] = k_user, k_key
    if k_key.startswith("KGAT_"):                                    # newer Kaggle API tokens
        os.environ["KAGGLE_API_TOKEN"] = k_key

print("\\nDAIC link:", daic_url, "| DAIC login used:", have_daic, "| Kaggle credentials:", have_kaggle)
import requests
r = requests.get(daic_url, timeout=30, auth=(daic_user, daic_pass) if have_daic else None)
print("DAIC link check: HTTP", r.status_code,
      "OK" if r.ok else ("needs a login -> add DAIC_USER / DAIC_PASS in Secrets" if r.status_code == 401 else
      "refused (403): check the link opens in your browser; otherwise use the Drive route (DAIC_SOURCE in cell 0.2)" if r.status_code == 403 else "check the link"))
if r.ok:
    import re
    n = len(set(re.findall(r"(\\d{3})_P\\.zip", r.text)))
    print("session archives listed on that page:", n, "(expect 189 for DAIC-WOZ)" if n else "(none found on this page; the fetcher also looks one level down)")
if have_kaggle:
    import subprocess
    out = subprocess.run(["kaggle", "datasets", "list", "-s", "depresjon", "--csv"], capture_output=True, text=True)
    print("Kaggle check:", "OK" if out.returncode == 0 else "FAILED -> " + (out.stderr or out.stdout).strip()[-300:])
""")

md("""
## 0.6 Download the actigraphy cohorts (DEPRESJON, PSYKOSE, OBF-Psychiatric)
Tries the official Simula / Zenodo downloads first, then Kaggle mirrors. Ends with an integrity check (`mlmh verify-data`).
If a cohort fails, download it manually to Drive and set `LOCAL_ACTIGRAPHY` above.
""")
code("""
import shlex
args = ["--actigraphy"]
if have_kaggle: args.append("--kaggle")
for k, v in LOCAL_ACTIGRAPHY.items(): args += ["--local", f"{k}={v}"]
!python colab/fetch_data.py {" ".join(shlex.quote(a) for a in args)}
""")

md("""
## 0.7 Download DAIC-WOZ (and E-DAIC)
Only the files the experiments need (transcript, COVAREP, formant, CLNF/OpenFace) are pulled out of each session archive with HTTP range requests, so this is much smaller than the full 90 GB corpus. Re-running resumes where it stopped.
""")
code("""
import shlex
args = ["--daic"] + (["--daic-source", DAIC_SOURCE] if DAIC_SOURCE else [])
if FETCH_EDAIC:
    args += ["--edaic"] + (["--edaic-source", EDAIC_SOURCE] if EDAIC_SOURCE else [])
!python colab/fetch_data.py {" ".join(shlex.quote(a) for a in args)} --workers 6
""")

md("""
## Part A — actigraphy E1–E6, DAIC features, E7 law fit → **FREEZE**
Resumable: re-run this cell after a disconnect. At the end it prints two `sha256` lines.
""")
code("""
!python colab/run_all.py --profile {PROFILE} --until freeze --drive {DRIVE_DIR}
""")

md("""
## Part B — E7 prospective forecasts
Uses the frozen law and the label-free re-identification probe on each DAIC view. **No record-wise DAIC model is fitted yet.**
""")
code("""
!python colab/run_all.py --profile {PROFILE} --until forecast --drive {DRIVE_DIR}
from google.colab import files
for f in ["results/real/E7/law_frozen.json", "results/real/E7/forecasts.csv", "results/real/E7/forecasts.sha256"]:
    if os.path.exists(f): files.download(f)
!cat results/real/E7/forecasts.sha256
""")

md("""
## ⏸ Register before continuing (2 minutes, makes E7 a genuine prospective test)
Time-stamp the files you just downloaded **before** running Part C, by any one of:
1. GitHub web UI → the repo → *Add file → Upload files* → put the three files in `registration/` on branch `claude/gracious-archimedes-tl7hq8` and commit; **or**
2. upload them to an OSF project (osf.io) as a registration; **or**
3. paste the `sha256` lines into the chat with Claude, who will commit them.

Then set `REGISTERED = True` below. (If you skip this, Part C still runs everything except `E7_verify`; you can run it later with `--registered --only E7_verify`.)
""")
code("""
REGISTERED = False   # set True once the hashes are time-stamped
""")

md("## Part C — E7 verify, E1-DAIC, E9 audit, E10–E12, E8 multiverse, TRIPOD tables")
code("""
flag = "--registered" if REGISTERED else ""
!python colab/run_all.py --profile {PROFILE} --until end {flag} --drive {DRIVE_DIR}
!python -c "import json;print('finished steps:', json.load(open('results/real/run_state.json'))['done'])"
""")

md("""
## Final — package and download all outputs
Creates `mlmh_outputs_<timestamp>.zip` (metrics, tables, figures, run logs, environment, sha256 manifest), copies it to Drive and downloads it.
**Upload that zip to Claude** to compile the results and finish the manuscript.
""")
code("""
!python colab/package_outputs.py
import glob, shutil
z = sorted(glob.glob("mlmh_outputs_*.zip"))[-1]
shutil.copy(z, DRIVE_DIR)
print("saved to Drive:", os.path.join(DRIVE_DIR, os.path.basename(z)), f"({os.path.getsize(z)/1e6:.1f} MB)")
from google.colab import files
files.download(z)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
Path(sys.argv[1]).write_text(json.dumps(nb, indent=1))
print("wrote", sys.argv[1], len(cells), "cells")
