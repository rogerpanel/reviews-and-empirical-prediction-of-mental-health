"""Run on YOUR OWN computer (the one whose browser can open your DAIC-WOZ link).

It downloads each session archive from your approved link, keeps only the members the analysis reads
(transcript, COVAREP, formant, CLNF/OpenFace files; the audio WAVs are dropped), writes a small
``XXX_P.zip`` per session plus the split CSVs into an output folder, and deletes each full download as
soon as it is slimmed. About 90 GB is streamed, but only about 10-15 GB is kept on disk at any time.

Upload the output folder to Google Drive (e.g. My Drive/daicwoz_slim) and set in notebook cell 0.2:
    DAIC_SOURCE = "/content/drive/MyDrive/daicwoz_slim"

Requirements: Python 3.9+ only (standard library). Usage:
    python daic_slim_local.py --url https://dcapswoz.ict.usc.edu/wwwdaicwoz/ --out daicwoz_slim
    python daic_slim_local.py --from-folder ~/Downloads/daic_zips --out daicwoz_slim   # zips downloaded in a browser
    (add --delete-originals to free disk space batch by batch; re-run after each batch of browser downloads)
Re-running resumes: finished sessions are skipped. The DAIC-WOZ licence forbids redistribution: keep the
output folder private (your own Drive only).
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

WANTED = ("_TRANSCRIPT.csv", "_Transcript.csv", "_COVAREP.csv", "_FORMANT.csv", "_CLNF_AUs.csv", "_CLNF_AUs.txt",
          "_CLNF_gaze.txt", "_CLNF_pose.txt", "_OpenFace2.1.0_Pose_gaze_AUs.csv")
SPLITS = ("train_split_Depression_AVEC2017.csv", "dev_split_Depression_AVEC2017.csv",
          "test_split_Depression_AVEC2017.csv", "full_test_split.csv",
          "train_split.csv", "dev_split.csv", "test_split.csv", "detailed_lables.csv", "metadata_mapped.csv")
LINK_RE = re.compile(r'href="([^"]+)"', re.I)
SESSION_RE = re.compile(r"(\d{3})_P\.zip$", re.I)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def wanted(name: str) -> bool:
    base = name.split("/")[-1]
    return not base.startswith("._") and base.endswith(WANTED)


def slim(archive: Path, out: Path, pid: str) -> int:
    target = out / f"{pid}_P.zip"
    tmp = target.with_suffix(".part")
    n = 0
    with zipfile.ZipFile(archive) as src, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as dst:
        for m in src.namelist():
            if wanted(m):
                dst.writestr(f"{pid}_P/{Path(m).name}", src.read(m)); n += 1
    if n:
        tmp.replace(target)
    else:
        tmp.unlink(missing_ok=True)
    return n


def fetch(url: str, dest: Path) -> None:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as fh:
                shutil.copyfileobj(r, fh, 1 << 20)
            return
        except Exception as exc:  # noqa: BLE001
            log(f"  download failed ({attempt + 1}/4): {exc}")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"could not download {url}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", help="your DAIC-WOZ (or E-DAIC) link, e.g. https://dcapswoz.ict.usc.edu/wwwdaicwoz/")
    ap.add_argument("--from-folder", help="folder of XXX_P.zip files you already downloaded")
    ap.add_argument("--out", required=True, help="output folder to upload to Google Drive")
    ap.add_argument("--delete-originals", action="store_true",
                    help="with --from-folder: delete each full zip once its slim copy is written (saves disk)")
    ap.add_argument("--keep-downloads", action="store_true", help="do not delete full archives after slimming")
    a = ap.parse_args()
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    done = {p.name[:3] for p in out.glob("*_P.zip")}

    if a.from_folder:
        src = Path(a.from_folder).expanduser()
        for f in src.rglob("*.csv"):
            if f.name in SPLITS:
                shutil.copy2(f, out / f.name)
        for arc in sorted(src.rglob("*_P.zip")):
            pid = SESSION_RE.search(arc.name).group(1)
            if pid in done:
                continue
            k = slim(arc, out, pid)
            log(f"{pid}: {k} files kept")
            if k and a.delete_originals:
                arc.unlink()
    elif a.url:
        base = a.url.rstrip("/") + "/"
        with urllib.request.urlopen(base, timeout=60) as r:
            page = r.read().decode("utf-8", "replace")
        links = sorted({urllib.request.urljoin(base, h) for h in LINK_RE.findall(page)})
        for u in links:
            name = u.rsplit("/", 1)[-1]
            if name in SPLITS and not (out / name).exists():
                fetch(u, out / name); log(f"saved {name}")
        sessions = [u for u in links if SESSION_RE.search(u)]
        log(f"{len(sessions)} session archives listed; {len(done)} already slimmed")
        dl = Path(tempfile.mkdtemp(prefix="daic_dl_", dir=out.parent))
        for i, u in enumerate(sessions, 1):
            pid = SESSION_RE.search(u).group(1)
            if pid in done:
                continue
            arc = dl / f"{pid}_P.zip"
            log(f"[{i}/{len(sessions)}] {pid}: downloading")
            fetch(u, arc)
            log(f"[{i}/{len(sessions)}] {pid}: {slim(arc, out, pid)} files kept")
            if not a.keep_downloads:
                arc.unlink(missing_ok=True)
        shutil.rmtree(dl, ignore_errors=True)
    else:
        ap.error("give --url or --from-folder")

    n = len(list(out.glob("*_P.zip")))
    size = sum(p.stat().st_size for p in out.iterdir()) / 1e9
    log(f"done: {n} slim session archives, {size:.1f} GB in {out}. Upload this folder to Google Drive.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
