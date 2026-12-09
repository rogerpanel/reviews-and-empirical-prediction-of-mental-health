#!/usr/bin/env python
"""Bundle everything needed to write the manuscript into one zip, and nothing the licences forbid.

Included
    results/real/**            aggregate CSVs, manifests, E7 law + forecasts + prospective summary, run log/state
    paper/empirical/**         generated LaTeX tables and PDF figures
    data/processed/real/*.json prepare summaries and reports, checksums; shared_subjects.csv
    environment.txt            pip freeze, GPU/CPU, git SHA
    MANIFEST.txt               every file with its SHA-256
Excluded (stay in Colab / your Drive only)
    results/real/*/predictions/   per-window predictions keyed by participant ID (derived data)
    data/processed/real/*.csv     window-level feature tables (DAIC-WOZ-derived features may not be redistributed)
    data/raw, data/downloads      raw data
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def files_to_pack() -> list[Path]:
    out = []
    res = ROOT / "results" / "real"
    if res.exists():
        out += [p for p in res.rglob("*") if p.is_file() and "predictions" not in p.parts]
    pe = ROOT / "paper" / "empirical"
    out += [p for p in pe.rglob("*") if p.is_file() and p.suffix in (".tex", ".pdf", ".csv")]
    proc = ROOT / "data" / "processed" / "real"
    if proc.exists():
        out += [p for p in proc.glob("*.json") if not p.name.endswith(".features.json")]
        out += [p for p in proc.glob("shared_subjects.csv")]
    return sorted(set(out))


def main() -> int:
    stamp = time.strftime("%Y%m%d_%H%M")
    dest = ROOT / f"mlmh_outputs_{stamp}.zip"
    files = files_to_pack()
    env = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    try:
        gpu = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        gpu = "no GPU"
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    manifest = []
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in files:
            arc = f.relative_to(ROOT).as_posix()
            z.write(f, arc)
            manifest.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {arc}")
        z.writestr("environment.txt", f"git {sha}\n{gpu}\n\n{env}")
        z.writestr("MANIFEST.txt", "\n".join(manifest) + "\n")
    print(f"[package] {len(files)} files -> {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    print(dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
