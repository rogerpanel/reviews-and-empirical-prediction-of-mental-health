#!/usr/bin/env python
"""Run every analysis of the revision in dependency order, resumable, with Drive checkpoints.

    python colab/run_all.py --profile standard --until freeze      # part A: actigraphy E1-E6, DAIC prep, E7 fit
    python colab/run_all.py --profile standard --until forecast    # part B: E7 forecast (then register it!)
    python colab/run_all.py --profile standard --registered        # part C: E7 verify + E1_daic, E9-E12, E8, E10, TRIPOD

Profiles trade compute for precision; the analysis plan is the same in all three:
    quick     smoke test on the real data (2 seeds, 200 bootstrap resamples, small multiverse); ~1-2 h
    standard  what the manuscript reports (configs as written, multiverse trimmed to 5 seeds x 3 models on DAIC); several hours
    full      every config exactly as committed, including the full multiverse; long

The E7 protocol is enforced: ``verify`` refuses to run unless ``--registered`` is given, which you should
only do after the frozen law and the forecasts (printed hashes, downloaded files) have been time-stamped
outside this runtime (OSF registration, a GitHub commit, or the hashes pasted into the Claude session).

State lives in ``results/real/run_state.json``; finished steps are skipped unless ``--force STEP``.
With ``--drive DIR`` the results, processed tables and run log are mirrored to Drive after every step and
restored from there at start, so a disconnected runtime resumes where it stopped.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs"
GEN = CFG / "_colab"
RES = ROOT / "results" / "real"
PROC = ROOT / "data" / "processed" / "real"
STATE = RES / "run_state.json"
LOG = RES / "run_log.jsonl"

PROFILES = {
    "quick": {
        "*": {"seeds": [0, 1], "n_boot": 200},
        "e6_ablation.yaml": {"seeds": [0]},
        "e7_identity_law.yaml": {"seeds": [0], "synthetic_grid": {"icc": [0.2, 0.6], "windows_per_subject": [4, 16], "signal": [0.0, 1.0]}},
        "e8_multiverse.yaml": {"factors": {"split": ["subject_wise", "record_wise"], "model": ["logreg", "xgboost"], "resample": ["none"], "n_splits": [5], "seed": [0]}},
        "e11_selection.yaml": {"seeds": [0], "models": ["logreg", "xgboost"]},
        "e12_sample_size.yaml": {"seeds": [0, 1]},
    },
    "standard": {
        "e8_multiverse.yaml": {"factors": {"split": ["subject_wise", "record_wise"], "model": ["logreg", "rf", "xgboost", "knn"], "resample": ["none", "smote"], "n_splits": [5], "seed": [0, 1, 2]}},
        "e11_selection.yaml": {"seeds": [0, 1, 2]},
    },
    "full": {},
}


# ---------------------------------------------------------------------------- utilities
def sh(cmd: list[str], env: dict | None = None) -> None:
    print("\n$ " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=ROOT, env={**os.environ, **(env or {})})
    if r.returncode != 0:
        raise RuntimeError(f"step failed ({r.returncode}): {' '.join(cmd)}")


def mlmh(*args: str) -> None:
    sh([sys.executable, "-m", "mlmh", *args])


def derived_config(name: str, profile: str) -> Path:
    """Write configs/_colab/<name> = committed config + profile overrides (base.yaml copied alongside)."""
    GEN.mkdir(exist_ok=True)
    shutil.copy2(CFG / "base.yaml", GEN / "base.yaml")
    cfg = yaml.safe_load((CFG / name).read_text())
    over = {**PROFILES[profile].get("*", {}), **PROFILES[profile].get(name, {})}
    cfg.update(over)
    (GEN / name).write_text(yaml.safe_dump(cfg, sort_keys=False))
    return GEN / name


def run_cfg(name: str, profile: str, *extra: str) -> None:
    mlmh("run", str(derived_config(name, profile).relative_to(ROOT)), *extra)


def load_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {"done": []}


def save_state(st: dict) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, indent=1))


def sync_to_drive(drive: Path | None) -> None:
    if not drive:
        return
    for src, dst in ((RES, drive / "results_real"), (PROC, drive / "processed_real"), (ROOT / "paper" / "empirical", drive / "paper_empirical")):
        if src.exists():
            shutil.copytree(src, dst, dirs_exist_ok=True)


def restore_from_drive(drive: Path | None) -> None:
    if not drive:
        return
    for src, dst in ((drive / "results_real", RES), (drive / "processed_real", PROC), (drive / "paper_empirical", ROOT / "paper" / "empirical")):
        if src.exists():
            shutil.copytree(src, dst, dirs_exist_ok=True)
            print(f"[run_all] restored {dst} from {src}")


def have(cohort: str) -> bool:
    return (PROC / f"{cohort}.engineered.features.json").exists()


def environment() -> dict:
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "cpus": os.cpu_count()}
    try:
        env["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        env["gpu"] = "none"
    try:
        env["git_sha"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        pass
    return env


def print_hashes(*files: Path) -> None:
    import hashlib

    print("\n" + "=" * 78)
    print("TIME-STAMP THESE BEFORE CONTINUING (OSF registration, GitHub commit, or paste to Claude):")
    for f in files:
        if f.exists():
            print(f"  sha256  {hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(ROOT)}")
    print("=" * 78 + "\n")


# --------------------------------------------------------------------------------- steps
def cnn_step(cfg: str, profile: str):
    """The 1D-CNN needs torch (pre-installed on Colab). Without it, skip and leave the step unfinished."""
    import importlib.util
    if importlib.util.find_spec("torch") is None:
        print("[run_all] E1_cnn skipped: torch is not installed (pip install -e '.[cnn]'); re-run later to add it.")
        return "skip"
    run_cfg(cfg, profile)


def steps(profile: str, registered: bool):
    daic_raw, edaic_raw = ROOT / "data" / "raw" / "daicwoz", ROOT / "data" / "raw" / "edaic"
    S = []
    # ---- Part A: actigraphy (the development set of the law) ----
    S.append(("prepare_actigraphy", "A", lambda: mlmh("prepare")))
    S.append(("cohort_table", "A", lambda: run_cfg("cohort_table.yaml", profile)))
    for c in ("e1_split_leakage.yaml", "e1_cnn_raw.yaml", "e2_external_val.yaml", "e3_calibration.yaml", "e4_fairness_sex.yaml", "e5_obf_transdiagnostic.yaml", "e6_ablation.yaml"):
        S.append((c.split("_")[0].upper() + ("_cnn" if "cnn" in c else ""), "A", lambda c=c: cnn_step(c, profile) if "cnn" in c else run_cfg(c, profile)))
    S.append(("retable", "A", lambda: mlmh("retable")))
    # ---- DAIC-WOZ / E-DAIC preparation ----
    def prep_daic():
        if not daic_raw.exists():
            print("[run_all] no data/raw/daicwoz -- DAIC steps will be skipped"); return
        mlmh("daic-prepare", "--root", str(daic_raw))
        mlmh("daic-prepare", "--root", str(daic_raw), "--suffix", "_chunk", "--chunk-utterances", "5")
        if edaic_raw.exists():
            mlmh("daic-prepare", "--root", str(edaic_raw), "--corpus", "edaic", "--suffix", "_chunk", "--chunk-utterances", "5")
        try:
            import sentence_transformers  # noqa: F401
            mlmh("daic-embed", "--root", str(daic_raw))
        except ImportError:
            print("[run_all] sentence-transformers not installed: the embedding view is skipped")
    S.append(("prepare_daic", "A", prep_daic))
    S.append(("E7_fit", "A", lambda: run_cfg("e7_identity_law.yaml", profile, "--stage", "fit")))
    S.append(("FREEZE", "A", lambda: print_hashes(RES / "E7" / "law_frozen.json", RES / "E7" / "e7_development.csv")))
    # ---- Part B: prospective forecast ----
    S.append(("E7_forecast", "B", lambda: run_cfg("e7_identity_law.yaml", profile, "--stage", "forecast")))
    S.append(("FORECAST", "B", lambda: print_hashes(RES / "E7" / "law_frozen.json", RES / "E7" / "forecasts.csv")))
    # ---- Part C: everything that may look at leaky DAIC results ----
    def verify():
        if not registered:
            print("[run_all] E7_verify NOT run: pass --registered once law_frozen.json and forecasts.csv are time-stamped.\n"
                  "          The other part-C steps continue; run later with:  --registered --only E7_verify")
            return "skip"
        run_cfg("e7_identity_law.yaml", profile, "--stage", "verify")
    S.append(("E7_verify", "C", verify))
    S.append(("E1_daic", "C", lambda: run_cfg("e1_daic.yaml", profile) if have("daicwoz_text") else print("skip: no DAIC")))
    S.append(("E9", "C", lambda: run_cfg("e9_daic_audit.yaml", profile) if have("daicwoz_text") else print("skip: no DAIC")))
    S.append(("E11", "C", lambda: run_cfg("e11_selection.yaml", profile)))
    S.append(("E12", "C", lambda: run_cfg("e12_sample_size.yaml", profile)))
    S.append(("E10", "C", lambda: run_cfg("e10_clinical_utility.yaml", profile)))
    S.append(("E8", "C", lambda: run_cfg("e8_multiverse.yaml", profile)))
    S.append(("tripod", "C", lambda: mlmh("tripod")))
    return S


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=list(PROFILES), default="standard")
    ap.add_argument("--until", choices=["freeze", "forecast", "end"], default="end")
    ap.add_argument("--registered", action="store_true", help="the frozen law and forecasts have been time-stamped outside Colab")
    ap.add_argument("--drive", help="Google Drive folder for checkpoints, e.g. /content/drive/MyDrive/mlmh_run")
    ap.add_argument("--force", action="append", default=[], help="re-run a finished step (repeatable)")
    ap.add_argument("--only", action="append", default=[], help="run only these steps")
    a = ap.parse_args(argv)
    drive = Path(a.drive) if a.drive else None
    if drive:
        drive.mkdir(parents=True, exist_ok=True)
    restore_from_drive(drive)
    st = load_state()
    st.setdefault("environment", environment())
    st["profile"] = a.profile
    stop_after = {"freeze": "FREEZE", "forecast": "FORECAST", "end": None}[a.until]
    for name, part, fn in steps(a.profile, a.registered):
        if a.only and name not in a.only:
            continue
        if name in st["done"] and name not in a.force and name not in ("FREEZE", "FORECAST"):
            print(f"[run_all] {name}: done earlier, skipped")
        else:
            t0 = time.time()
            print(f"\n[run_all] ===== {name} (part {part}) =====", flush=True)
            if fn() == "skip":
                continue
            dt = time.time() - t0
            if name not in st["done"]:
                st["done"].append(name)
            with open(LOG, "a") as fh:
                fh.write(json.dumps({"step": name, "seconds": round(dt, 1), "profile": a.profile, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
            save_state(st)
            sync_to_drive(drive)
            print(f"[run_all] {name} finished in {dt / 60:.1f} min", flush=True)
        if name == stop_after:
            print(f"[run_all] stopped after {name} as requested (--until {a.until}).")
            break
    save_state(st)
    sync_to_drive(drive)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
