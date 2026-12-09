#!/usr/bin/env python
"""Fetch every dataset the revision needs into the layout ``mlmh`` expects (``data/raw/<cohort>/``).

Actigraphy (open data)
    DEPRESJON, PSYKOSE   Simula download pages; fallback: Kaggle mirrors (auto-discovered by search)
    OBF-Psychiatric      Zenodo record 13754984 (also provides the 85 HYPERAKTIV participants);
                         fallback: Kaggle
DAIC-WOZ / E-DAIC (licensed; your credentials)
    The USC portal is a password-protected directory listing.  Each session archive (``XXX_P.zip``) is
    read **remotely with HTTP range requests** and only the small files the pipeline uses are extracted
    (transcript, COVAREP, FORMANT, CLNF AUs/gaze/pose, OpenFace features); the WAV and HOG files are never
    downloaded.  If the server refuses range requests the whole archive is streamed to a temporary file,
    the same members are extracted and the archive is deleted.  ``--daic-source`` instead reads archives
    you already hold (for example in Google Drive).

Every step is idempotent: finished items are skipped on a re-run.  The script ends by running
``python -m mlmh verify-data`` and prints exactly what was found.

Credentials (never written to disk by this script, never printed):
    DAIC_URL                               the private download link from your USC ICT approval e-mail
                                           (default: the public wwwdaicwoz address). Most grants are
                                           just this link, with no login: leave DAIC_USER/DAIC_PASS unset.
    DAIC_USER / DAIC_PASS                  only if your link asks for a username/password (HTTP 401)
    KAGGLE_USERNAME / KAGGLE_KEY           only needed for the Kaggle fallback
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import getpass
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DL = ROOT / "data" / "downloads"

SIMULA = {
    "depresjon": ["https://datasets.simula.no/downloads/depresjon.zip", "https://datasets.simula.no/depresjon/"],
    "psykose": ["https://datasets.simula.no/downloads/psykose.zip", "https://datasets.simula.no/psykose/"],
}
ZENODO_OBF = "https://zenodo.org/api/records/13754984"
KAGGLE_TERMS = {"depresjon": ["depresjon", "depression actigraphy"], "psykose": ["psykose", "schizophrenia actigraphy"],
                "obf_psychiatric": ["obf psychiatric", "obf-psychiatric", "motor activity psychiatric"]}

DAIC_URL = "https://dcapswoz.ict.usc.edu/wwwdaicwoz/"
EDAIC_URL = "https://dcapswoz.ict.usc.edu/wwwedaic/"
WANTED = ("_TRANSCRIPT.csv", "_Transcript.csv", "_COVAREP.csv", "_FORMANT.csv", "_CLNF_AUs.csv", "_CLNF_AUs.txt",
          "_CLNF_gaze.txt", "_CLNF_pose.txt", "_OpenFace2.1.0_Pose_gaze_AUs.csv")
SPLIT_CSV_RE = re.compile(r"(split|detailed_lables|detailed_labels|metadata_mapped)[^/]*\.csv$", re.I)
SESSION_RE = re.compile(r"(?:^|/)(\d{3})_P\.(zip|tar\.gz|tgz|tar)$", re.I)


def log(msg: str) -> None:
    print(f"[fetch {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------ helpers
def download(url: str, dest: Path, auth=None, chunk: int = 1 << 20, retries: int = 4) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, auth=auth, timeout=60) as r:
                r.raise_for_status()
                with open(tmp, "wb") as fh:
                    for b in r.iter_content(chunk):
                        fh.write(b)
            tmp.rename(dest)
            return dest
        except Exception as exc:  # noqa: BLE001
            log(f"  download failed ({attempt + 1}/{retries}) {url}: {exc}")
            time.sleep(2 ** attempt)
    raise RuntimeError(f"could not download {url}")


def extract(archive: Path, into: Path) -> None:
    into.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            z.extractall(into)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            t.extractall(into, filter="data")
    # nested archives (Simula and Zenodo sometimes ship zips inside zips)
    for inner in list(into.rglob("*.zip")):
        if inner != archive:
            sub = inner.with_suffix("")
            if not sub.exists():
                extract(inner, sub)


def _has_csvs(d: Path, n: int = 3) -> bool:
    return d.is_dir() and sum(1 for _ in d.glob("*.csv")) >= n


def locate(root: Path, need: list[list[str]]) -> Path | None:
    """First directory under ``root`` that has, for every alternative group in ``need``, a child folder with CSVs."""
    for d in sorted([root] + [p for p in root.rglob("*") if p.is_dir()], key=lambda p: len(p.parts)):
        if d.name.startswith("__MACOSX"):
            continue
        if all(any(_has_csvs(d / alt) for alt in group) for group in need):
            return d
    return None


LAYOUT = {
    "depresjon": [["condition"], ["control"]],
    "psykose": [["patient", "condition", "patients"], ["control", "controls"]],
    "obf_psychiatric": [["control"], ["depression"], ["schizophrenia"], ["adhd"], ["clinical"]],
}


def install_cohort(name: str, staged: Path) -> bool:
    found = locate(staged, LAYOUT[name])
    if found is None:
        return False
    target = RAW / name
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(found, target)
    # keep sibling metadata files (scores.csv, patients_info.csv, *-info.csv) that may live one level up
    for meta in list(found.glob("*.csv")) + list(found.parent.glob("*.csv")):
        if not (target / meta.name).exists():
            shutil.copy2(meta, target / meta.name)
    log(f"{name}: installed from {found} -> {target}")
    return True


def cohort_ok(name: str) -> bool:
    return locate(RAW / name, LAYOUT[name]) == RAW / name if (RAW / name).exists() else False


# ------------------------------------------------------------------------- actigraphy
class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            for k, v in attrs:
                if k == "href" and v:
                    self.links.append(v)


def _zip_links(page_url: str, auth=None) -> list[str]:
    r = requests.get(page_url, auth=auth, timeout=60)
    r.raise_for_status()
    p = _Links()
    p.feed(r.text)
    return [urljoin(page_url, h) for h in p.links]


def fetch_simula(name: str) -> bool:
    for url in SIMULA[name]:
        try:
            if url.endswith(".zip"):
                arc = download(url, DL / f"{name}.zip")
            else:
                zips = [u for u in _zip_links(url) if u.lower().endswith(".zip")]
                if not zips:
                    continue
                arc = download(zips[0], DL / f"{name}.zip")
            staged = DL / f"{name}_x"
            extract(arc, staged)
            if install_cohort(name, staged):
                return True
        except Exception as exc:  # noqa: BLE001
            log(f"{name}: {url} failed: {exc}")
    return False


def fetch_zenodo_obf() -> bool:
    try:
        rec = requests.get(ZENODO_OBF, timeout=60).json()
        staged = DL / "obf_x"
        for f in rec.get("files", []):
            url = f.get("links", {}).get("self") or f.get("links", {}).get("download")
            key = f.get("key") or Path(urlparse(url).path).name
            arc = download(url, DL / "obf" / key)
            if zipfile.is_zipfile(arc) or tarfile.is_tarfile(arc):
                extract(arc, staged)
            else:
                staged.mkdir(parents=True, exist_ok=True)
                shutil.copy2(arc, staged / key)
        return install_cohort("obf_psychiatric", staged)
    except Exception as exc:  # noqa: BLE001
        log(f"obf_psychiatric: Zenodo failed: {exc}")
        return False


def fetch_kaggle(name: str, explicit: str | None = None) -> bool:
    if not (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")) and not os.environ.get("KAGGLE_API_TOKEN") and not (Path.home() / ".kaggle" / "kaggle.json").exists():
        log(f"{name}: no Kaggle credentials; skipping Kaggle fallback")
        return False
    refs = [explicit] if explicit else []
    if not refs:
        for term in KAGGLE_TERMS[name]:
            out = subprocess.run(["kaggle", "datasets", "list", "-s", term, "--csv"], capture_output=True, text=True)
            for line in out.stdout.splitlines()[1:]:
                ref = line.split(",")[0].strip()
                if ref and ref not in refs:
                    refs.append(ref)
    for ref in refs[:8]:
        staged = DL / f"kaggle_{ref.replace('/', '__')}"
        log(f"{name}: trying Kaggle dataset {ref}")
        r = subprocess.run(["kaggle", "datasets", "download", "-d", ref, "-p", str(staged), "--unzip"], capture_output=True, text=True)
        if r.returncode != 0:
            continue
        for inner in list(staged.rglob("*.zip")):
            extract(inner, inner.with_suffix(""))
        if install_cohort(name, staged):
            log(f"{name}: installed from Kaggle {ref} (record this ref in the paper's data statement)")
            return True
    return False


def fetch_actigraphy(use_kaggle: bool, kaggle_refs: dict[str, str]) -> dict[str, bool]:
    status = {}
    for name in ("depresjon", "psykose", "obf_psychiatric"):
        if cohort_ok(name):
            log(f"{name}: already present")
            status[name] = True
            continue
        ok = fetch_zenodo_obf() if name == "obf_psychiatric" else fetch_simula(name)
        if not ok and use_kaggle:
            ok = fetch_kaggle(name, kaggle_refs.get(name))
        status[name] = ok
        if not ok:
            log(f"{name}: NOT FOUND. Upload the archive to Drive and pass --local {name}=<path to zip or folder>.")
    return status


# --------------------------------------------------------------------------- DAIC-WOZ
def crawl(url: str, auth, depth: int = 2, seen: set | None = None) -> list[str]:
    """All file links under a password-protected Apache/nginx directory listing (bounded depth)."""
    seen = seen or set()
    if url in seen or depth < 0:
        return []
    seen.add(url)
    r = requests.get(url, auth=auth, timeout=60)
    if r.status_code == 403:
        raise PermissionError(
            f"403 Forbidden at {url}: the server refused this request. Check that DAIC_URL is the exact link from "
            "your approval e-mail and that it opens in your browser. If it only works in your browser, download the "
            "archives there, put them in Google Drive and set DAIC_SOURCE / EDAIC_SOURCE in cell 0.2, or ask USC ICT "
            "which download route they intend for your grant.")
    if r.status_code == 401:
        raise PermissionError(f"401 Unauthorized at {url}: this link needs a login; set DAIC_USER / DAIC_PASS, "
                              "or check you used the exact link from your approval e-mail")
    r.raise_for_status()
    p = _Links()
    p.feed(r.text)
    out = []
    for h in p.links:
        if h.startswith(("?", "#", "mailto:")) or h in ("../", "/"):
            continue
        u = urljoin(url, h)
        if not u.startswith(url):  # never climb above the start URL
            continue
        if u.endswith("/"):
            out += crawl(u, auth, depth - 1, seen)
        else:
            out.append(u)
    return out


def _wanted(member: str) -> bool:
    base = member.split("/")[-1]
    return not base.startswith("._") and base.endswith(WANTED)


def _extract_members_local(archive: Path, dest: Path) -> int:
    n = 0
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for m in z.namelist():
                if _wanted(m):
                    (dest / Path(m).name).write_bytes(z.read(m)); n += 1
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            for m in t.getmembers():
                if m.isfile() and _wanted(m.name):
                    (dest / Path(m.name).name).write_bytes(t.extractfile(m).read()); n += 1
    return n


def fetch_session(url: str, out_root: Path, auth) -> str:
    m = SESSION_RE.search(urlparse(url).path)
    pid = m.group(1)
    dest = out_root / f"{pid}_P"
    done = dest / ".complete"
    if done.exists():
        return f"{pid}: cached"
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    if url.lower().endswith(".zip"):
        try:
            from remotezip import RemoteZip

            with RemoteZip(url, auth=auth, timeout=120) as z:
                for mem in z.namelist():
                    if _wanted(mem):
                        (dest / Path(mem).name).write_bytes(z.read(mem)); n += 1
        except Exception as exc:  # noqa: BLE001 -- no range support, or remotezip missing
            log(f"  {pid}: range read failed ({type(exc).__name__}); streaming the whole archive")
            n = 0
    if n == 0:
        with tempfile.TemporaryDirectory(dir=out_root) as td:
            arc = download(url, Path(td) / Path(urlparse(url).path).name, auth=auth)
            n = _extract_members_local(arc, dest)
    if n == 0:
        return f"{pid}: NO WANTED MEMBERS (archive layout differs?)"
    done.write_text(str(n))
    return f"{pid}: {n} files"


def fetch_daic(base_url: str, out_root: Path, auth, workers: int = 4, local_source: Path | None = None) -> dict:
    out_root.mkdir(parents=True, exist_ok=True)
    if local_source:
        archives = sorted(p for p in Path(local_source).rglob("*") if SESSION_RE.search(p.name) and not p.name.startswith("._"))
        by_id: dict[str, list[Path]] = {}
        for arc in archives:
            by_id.setdefault(SESSION_RE.search(arc.name).group(1), []).append(arc)
        dup = {k: v for k, v in by_id.items() if len(v) > 1}
        if dup:
            k, v = next(iter(dup.items()))
            raise SystemExit(f"{len(dup)} session ids occur more than once under {local_source}, e.g. {k}: "
                             + ", ".join(str(x) for x in v[:3])
                             + "\nPoint DAIC_SOURCE / EDAIC_SOURCE at the specific sub-folder of each corpus "
                               "(DAIC-WOZ and E-DAIC reuse ids 300-492).")
        for f in Path(local_source).rglob("*.csv"):
            if SPLIT_CSV_RE.search(f.name) and f.stat().st_size < 5_000_000:
                shutil.copy2(f, out_root / f.name)
        results = []
        for arc in archives:
            pid = SESSION_RE.search(arc.name).group(1)
            dest = out_root / f"{pid}_P"
            if (dest / ".complete").exists():
                continue
            dest.mkdir(exist_ok=True)
            n = _extract_members_local(arc, dest)
            (dest / ".complete").write_text(str(n))
            results.append(f"{pid}: {n}")
        log(f"{out_root.name}: extracted {len(results)} archives from {local_source}")
        return {"sessions": len(archives)}
    base_url = base_url.rstrip("/") + "/"
    links = crawl(base_url, auth)
    sessions = sorted({u for u in links if SESSION_RE.search(urlparse(u).path)})
    csvs = [u for u in links if u.lower().endswith(".csv")]
    docs = [u for u in links if u.lower().endswith(".pdf")]
    log(f"{base_url}: {len(sessions)} session archives, {len(csvs)} CSV files, {len(docs)} PDFs")
    for u in csvs + docs:
        download(u, out_root / Path(urlparse(u).path).name, auth=auth)
    bad = []
    with cf.ThreadPoolExecutor(workers) as pool:
        for msg in pool.map(lambda u: fetch_session(u, out_root, auth), sessions):
            log("  " + msg)
            if "NO WANTED" in msg:
                bad.append(msg)
    return {"sessions": len(sessions), "label_files": [Path(urlparse(u).path).name for u in csvs], "problems": bad}


# ------------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--actigraphy", action="store_true", help="fetch DEPRESJON, PSYKOSE, OBF-Psychiatric")
    ap.add_argument("--kaggle", action="store_true", help="allow the Kaggle fallback for actigraphy")
    ap.add_argument("--kaggle-ref", action="append", default=[], help="force a Kaggle dataset, e.g. depresjon=owner/slug")
    ap.add_argument("--local", action="append", default=[], help="install a cohort from a local zip/folder, e.g. psykose=/content/drive/MyDrive/psykose.zip")
    ap.add_argument("--daic", action="store_true", help="fetch DAIC-WOZ")
    ap.add_argument("--edaic", action="store_true", help="fetch E-DAIC (needs separate approval on the same portal)")
    ap.add_argument("--daic-url", default=os.environ.get("DAIC_URL") or DAIC_URL)
    ap.add_argument("--edaic-url", default=os.environ.get("EDAIC_URL") or EDAIC_URL)
    ap.add_argument("--daic-source", help="folder holding DAIC-WOZ XXX_P.zip archives + split CSVs (e.g. in Drive) instead of the portal")
    ap.add_argument("--edaic-source", help="same, for E-DAIC")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ask", action="store_true", help="prompt for DAIC credentials")
    a = ap.parse_args(argv)

    report = {}
    for spec in a.local:
        name, path = spec.split("=", 1)
        p = Path(path)
        staged = DL / f"local_{name}"
        if p.is_dir():
            shutil.copytree(p, staged, dirs_exist_ok=True)
        else:
            extract(p, staged)
        report[name] = install_cohort(name, staged)
    if a.actigraphy:
        report.update(fetch_actigraphy(a.kaggle, dict(s.split("=", 1) for s in a.kaggle_ref)))
    if a.daic or a.edaic:
        user, pw = os.environ.get("DAIC_USER"), os.environ.get("DAIC_PASS")
        if (not user or not pw) and a.ask:
            user = input("DAIC username: ")
            pw = getpass.getpass("DAIC password: ")
        auth = (user, pw) if user and pw else None
        if auth is None:
            log("DAIC: no login given; using the download link as-is (the normal case for USC ICT grants)")
        if a.daic:
            report["daicwoz"] = fetch_daic(a.daic_url, RAW / "daicwoz", auth, a.workers, Path(a.daic_source) if a.daic_source else None)
        if a.edaic:
            if True:
                try:
                    report["edaic"] = fetch_daic(a.edaic_url, RAW / "edaic", auth, a.workers, Path(a.edaic_source) if a.edaic_source else None)
                except Exception as exc:  # noqa: BLE001
                    log(f"E-DAIC: {exc} (the transport arm of E9 will be skipped)")
    log(f"summary: {report}")
    if a.actigraphy or a.local:
        subprocess.run([sys.executable, "-m", "mlmh", "verify-data"], cwd=ROOT)
    for corpus in ("daicwoz", "edaic"):
        d = RAW / corpus
        if d.exists():
            n = sum(1 for p in d.glob("*_P") if (p / ".complete").exists())
            labs = sorted(p.name for p in d.glob("*.csv"))
            log(f"{corpus}: {n} sessions extracted; label files: {labs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
