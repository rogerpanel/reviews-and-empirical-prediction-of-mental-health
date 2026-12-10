"""DAIC-WOZ (AVEC 2016/2017) and E-DAIC (AVEC 2019) loaders mapped into the WindowedDataset schema.

The DAIC-WOZ licence forbids redistribution: nothing read here is ever written into git.  The loader
works directly on the per-session ``XXX_P.zip`` archives (or on extracted ``XXX_P/`` folders) and reads
only the small files it needs (transcript, COVAREP, FORMANT, CLNF AUs/gaze/pose); the WAV files are
never opened.  ``prepare_daic`` writes one processed table per *view* into ``data/processed/real`` with
the same layout as the actigraphy cohorts, so E1, E3, E6-E12 run on DAIC-WOZ unchanged:

    daicwoz_text         participant lexical/timing features per question-answer exchange
    daicwoz_audio        COVAREP + formant statistics over the participant's speech in the exchange
    daicwoz_visual       CLNF action units, gaze and head pose over the exchange
    daicwoz_fused        text + audio + visual
    daicwoz_interviewer  Ellie's side of the exchange only (shortcut probe: no participant behaviour)
    daicwoz_meta         session-level metadata only (duration, turns, words; shortcut probe)

Window = one *exchange*: an Ellie turn and the participant turns that follow it until the next Ellie
turn.  Labels are participant-level (PHQ-8 >= 10), inherited by every exchange, exactly as days inherit
diagnoses in the actigraphy cohorts.  Known defective sessions (see ``KNOWN_ISSUES``) are excluded by
default and the exclusion is itself a multiverse factor (E8).
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# Session problems catalogued by Bailey & Plumbley (daic_woz_process) and others; verify on your copy.
KNOWN_ISSUES = {
    318: "transcript/audio out of sync", 321: "transcript/audio out of sync", 341: "transcript/audio out of sync",
    362: "transcript/audio out of sync", 373: "long interruption", 444: "long interruption",
    451: "no Ellie transcription", 458: "no Ellie transcription", 480: "no Ellie transcription",
    409: "PHQ8_Score 10 but PHQ8_Binary 0 (label error)",
}
NO_ELLIE = {451, 458, 480}

COVAREP_COLS = (["F0", "VUV", "NAQ", "QOQ", "H1H2", "PSP", "MDQ", "peakSlope", "Rd", "Rd_conf", "creak"]
                + [f"MCEP_{i}" for i in range(25)] + [f"HMPDM_{i}" for i in range(25)] + [f"HMPDD_{i}" for i in range(13)])
COVAREP_USE = ["F0", "NAQ", "QOQ", "H1H2", "PSP", "MDQ", "peakSlope", "Rd", "creak", "MCEP_0", "MCEP_1", "MCEP_2", "MCEP_3", "MCEP_4"]
AU_R = ["AU01_r", "AU02_r", "AU04_r", "AU05_r", "AU06_r", "AU09_r", "AU10_r", "AU12_r", "AU14_r", "AU15_r", "AU17_r", "AU20_r", "AU25_r", "AU26_r"]

# Small open lexicons (LIWC is proprietary).  Category membership is documented, not tuned.
LEX = {
    "i": {"i", "me", "my", "mine", "myself", "i'm", "i've", "i'd", "i'll"},
    "we": {"we", "us", "our", "ours", "ourselves", "we're"},
    "negemo": {"sad", "depressed", "depression", "lonely", "alone", "angry", "anxious", "anxiety", "worried", "upset", "hurt", "cry", "crying",
               "hate", "awful", "terrible", "bad", "worse", "worst", "stress", "stressed", "scared", "afraid", "guilty", "hopeless", "miserable", "pain"},
    "posemo": {"happy", "good", "great", "love", "fun", "enjoy", "nice", "glad", "excited", "proud", "best", "wonderful", "fine", "awesome", "relaxed"},
    "absolutist": {"always", "never", "nothing", "completely", "totally", "entirely", "everything", "everyone", "all", "constantly", "definitely", "absolutely", "whole"},
    "fatigue_sleep": {"tired", "sleep", "sleeping", "asleep", "exhausted", "insomnia", "rest", "energy", "fatigue", "bed", "nap"},
    "clinical": {"therapy", "therapist", "diagnosed", "ptsd", "medication", "meds", "counseling", "counselor", "psychiatrist", "treatment", "disorder"},
    "negation": {"no", "not", "never", "don't", "didn't", "can't", "won't", "isn't", "wasn't", "nope", "nah"},
    "filler": {"um", "uh", "hmm", "mm", "like", "yeah", "you_know"},
}
ELLIE_FOLLOWUP = ["tell me more", "can you give me an example", "why", "how so", "that's so good to hear", "i'm sorry to hear that",
                  "that sounds really hard", "that's great", "mhm", "i see", "how did you feel", "what happened", "when was the last time"]
CLINICAL_PROMPTS = ["diagnosed with depression", "diagnosed with p_t_s_d", "ptsd", "therapy", "served in the military", "feeling lately", "last time you felt really happy"]

_TOKEN = re.compile(r"[a-z']+|<[^>]+>")


# ------------------------------------------------------------------------------ IO
class _Session:
    """Uniform access to one session's files, from a zip archive or a folder."""

    def __init__(self, pid: int, path: Path):
        self.pid, self.path = pid, Path(path)
        self._zip = zipfile.ZipFile(self.path) if self.path.suffix == ".zip" else None

    def _find(self, suffixes: tuple[str, ...]) -> str | None:
        names = self._zip.namelist() if self._zip else [str(p.relative_to(self.path)) for p in self.path.rglob("*")]
        for suf in suffixes:
            for n in names:
                base = n.split("/")[-1]
                if base.startswith("._"):  # macOS AppleDouble
                    continue
                if base.lower() == f"{self.pid}_{suf}".lower():
                    return n
        return None

    def read(self, suffixes: tuple[str, ...]) -> bytes | None:
        n = self._find(suffixes)
        if n is None:
            return None
        return self._zip.read(n) if self._zip else (self.path / n).read_bytes()

    def close(self):
        if self._zip:
            self._zip.close()


def find_sessions(root: Path) -> dict[int, Path]:
    root = Path(root)
    out: dict[int, Path] = {}
    for p in sorted(root.rglob("*_P*")):
        m = re.match(r"^(\d{3})_P(\.zip)?$", p.name)
        if m and (p.is_dir() or p.suffix == ".zip"):
            out.setdefault(int(m.group(1)), p)
    return out


def load_labels(root: Path) -> pd.DataFrame:
    """Merge train/dev/test label files (AVEC 2017 naming or E-DAIC naming) into one table.

    Columns: participant_id, split, label (PHQ-8 >= 10, recomputed from the score), phq8_score, gender,
    label_official (as shipped), and per-item PHQ-8 columns where present.
    """
    root = Path(root)
    frames = []
    for path in sorted(root.rglob("*.csv")):
        name = path.name.lower()
        if not any(k in name for k in ("split", "labels")) or name.startswith("._"):
            continue
        split = "train" if "train" in name else "dev" if "dev" in name else "test" if "test" in name else None
        if split is None:
            continue
        df = pd.read_csv(path)
        df.columns = [c.strip().lower() for c in df.columns]
        idc = next((c for c in df.columns if c in ("participant_id", "participant")), None)
        sc = next((c for c in df.columns if c in ("phq8_score", "phq_score")), None)
        if idc is None or sc is None:
            continue  # e.g. test_split_Depression_AVEC2017.csv carries no labels; full_test_split.csv does
        bc = next((c for c in df.columns if c in ("phq8_binary", "phq_binary")), None)
        out = pd.DataFrame({"participant_id": df[idc].astype(int), "split": split, "phq8_score": pd.to_numeric(df[sc], errors="coerce")})
        out["label_official"] = df[bc].astype(int) if bc else np.nan
        out["gender"] = df["gender"] if "gender" in df.columns else np.nan
        for c in df.columns:
            if c.startswith("phq8_") and c not in ("phq8_score", "phq8_binary"):
                out[c] = df[c]
        out["source_file"] = path.name
        frames.append(out)
    if not frames:
        raise FileNotFoundError(f"no label files with PHQ scores under {root}")
    lab = pd.concat(frames, ignore_index=True).drop_duplicates("participant_id", keep="first")
    lab["label"] = (lab["phq8_score"] >= 10).astype(int)
    return lab.reset_index(drop=True)


# -------------------------------------------------------------------- transcripts
def read_transcript(raw: bytes) -> pd.DataFrame:
    """DAIC-WOZ: tab-separated start_time, stop_time, speaker, value.  E-DAIC: Start_Time, End_Time, Text (participant only)."""
    text = raw.decode("utf-8", errors="replace")
    sep = "\t" if "\t" in text.splitlines()[0] else ","
    df = pd.read_csv(io.StringIO(text), sep=sep)
    df.columns = [c.strip().lower() for c in df.columns]
    ren = {"end_time": "stop_time", "text": "value"}
    df = df.rename(columns=ren)
    if "speaker" not in df.columns:
        df["speaker"] = "Participant"
    # Empty cells (e.g. a blank utterance) are NaN; under pandas 3 astype(str) keeps NaN, so fill first.
    df["speaker"] = df["speaker"].fillna("").astype(str).str.strip()
    df["value"] = df["value"].fillna("").astype(str).str.lower()
    df = df[df["speaker"] != ""]
    df = df.dropna(subset=["start_time", "stop_time"]).sort_values("start_time").reset_index(drop=True)
    return df[["start_time", "stop_time", "speaker", "value"]]


def trim_preamble(tr: pd.DataFrame) -> pd.DataFrame:
    """Drop pre-interview chatter: everything before Ellie's first turn (when Ellie is present)."""
    ellie = tr.index[tr["speaker"].str.lower() == "ellie"]
    return tr.loc[ellie[0]:].reset_index(drop=True) if len(ellie) else tr


def exchanges(tr: pd.DataFrame, min_words: int = 3, chunk_utterances: int | None = None) -> list[dict]:
    """Segment a transcript into windows.

    Default (Ellie present): each Ellie turn opens a window that collects the following participant turns.
    ``chunk_utterances`` (or no Ellie in the file, e.g. E-DAIC ASR transcripts) gives fixed chunks of that
    many participant utterances instead, which is the segmentation shared by DAIC-WOZ and E-DAIC in the
    transport experiment.
    """
    is_ellie = tr["speaker"].str.lower() == "ellie"
    out = []
    if chunk_utterances or not is_ellie.any():
        k = chunk_utterances or 5
        part = tr[~is_ellie].reset_index(drop=True)
        for i in range(0, len(part), k):
            seg = part.iloc[i:i + k]
            out.append({"ellie": "", "ellie_start": np.nan, "ellie_stop": np.nan, "part": seg})
    else:
        cur = None
        for _, r in tr.iterrows():
            if r["speaker"].lower() == "ellie":
                if cur is not None and cur["rows"]:
                    out.append(cur)
                if cur is not None and not cur["rows"]:
                    cur["ellie"] += " " + r["value"]; cur["ellie_stop"] = r["stop_time"]; continue
                cur = {"ellie": r["value"], "ellie_start": r["start_time"], "ellie_stop": r["stop_time"], "rows": []}
            elif cur is not None:
                cur["rows"].append(r)
        if cur is not None and cur["rows"]:
            out.append(cur)
        for e in out:
            e["part"] = pd.DataFrame(e.pop("rows"))
    keep = []
    for e in out:
        words = sum(len(_TOKEN.findall(v)) for v in e["part"]["value"]) if len(e["part"]) else 0
        if words >= min_words:
            e["start"] = float(e["part"]["start_time"].min()) if np.isnan(e["ellie_start"]) else float(e["ellie_start"])
            e["stop"] = float(e["part"]["stop_time"].max())
            keep.append(e)
    return keep


def text_features(e: dict) -> dict[str, float]:
    part = e["part"]
    toks = [t for v in part["value"] for t in _TOKEN.findall(v)]
    words = [t for t in toks if not t.startswith("<")]
    n = max(len(words), 1)
    dur = float((part["stop_time"] - part["start_time"]).clip(lower=0).sum())
    f = {"n_words": float(len(words)), "n_utterances": float(len(part)), "speech_dur": dur,
         "speech_rate": len(words) / dur if dur > 0 else np.nan, "mean_utt_words": len(words) / max(len(part), 1),
         "ttr": len(set(words)) / n, "laughter": float(sum(t.startswith("<laugh") for t in toks)),
         "nonverbal": float(sum(t.startswith("<") for t in toks)), "latency": float(part["start_time"].iloc[0] - e["ellie_stop"]) if not np.isnan(e["ellie_stop"]) else np.nan}
    gaps = (part["start_time"].iloc[1:].to_numpy() - part["stop_time"].iloc[:-1].to_numpy()) if len(part) > 1 else np.array([])
    f["pause_mean"] = float(np.clip(gaps, 0, None).mean()) if gaps.size else 0.0
    for cat, vocab in LEX.items():
        f[f"lex_{cat}"] = sum(w in vocab for w in words) / n
    return f


def interviewer_features(e: dict) -> dict[str, float]:
    ell = e["ellie"]
    f = {"ellie_words": float(len(_TOKEN.findall(ell)))}
    for i, phrase in enumerate(ELLIE_FOLLOWUP):
        f[f"ellie_fu{i:02d}"] = float(phrase in ell)
    for i, phrase in enumerate(CLINICAL_PROMPTS):
        f[f"ellie_cp{i:02d}"] = float(phrase in ell)
    return f


# ------------------------------------------------------------------- audio / visual
def read_covarep(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw), header=None)
    df.columns = COVAREP_COLS[: df.shape[1]] if df.shape[1] <= len(COVAREP_COLS) else list(range(df.shape[1]))
    df["t"] = np.arange(len(df)) * 0.01  # 100 Hz
    return df


def read_formant(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw), header=None)
    df.columns = [f"F{i + 1}" for i in range(df.shape[1])]
    df["t"] = np.arange(len(df)) * 0.01
    return df


def read_clnf(raw: bytes) -> pd.DataFrame:
    text = raw.decode("utf-8", errors="replace")
    df = pd.read_csv(io.StringIO(text), sep=r"\s*,\s*", engine="python")
    df.columns = [c.strip() for c in df.columns]
    ok = next((c for c in df.columns if c in ("success", "detection_success")), None)
    if ok:
        df = df[pd.to_numeric(df[ok], errors="coerce") == 1]
    return df


def _mask_intervals(t: np.ndarray, intervals: list[tuple[float, float]]) -> np.ndarray:
    m = np.zeros(len(t), dtype=bool)
    for a, b in intervals:
        lo, hi = np.searchsorted(t, a), np.searchsorted(t, b)
        m[lo:hi] = True
    return m


def audio_features(e: dict, cov: pd.DataFrame | None, fmt: pd.DataFrame | None) -> dict[str, float]:
    f: dict[str, float] = {}
    iv = list(zip(e["part"]["start_time"], e["part"]["stop_time"]))
    if cov is not None:
        m = _mask_intervals(cov["t"].to_numpy(), iv)
        voiced = m & (cov["VUV"].to_numpy() == 1) if "VUV" in cov else m
        f["voiced_frac"] = float(voiced.sum() / max(m.sum(), 1))
        seg = cov.loc[voiced, [c for c in COVAREP_USE if c in cov.columns]]
        for c in seg.columns:
            f[f"cov_{c}_mean"], f[f"cov_{c}_sd"] = float(seg[c].mean()), float(seg[c].std())
    if fmt is not None:
        m = _mask_intervals(fmt["t"].to_numpy(), iv)
        for c in ("F1", "F2", "F3"):
            if c in fmt:
                f[f"fmt_{c}_mean"] = float(fmt.loc[m, c].replace(0, np.nan).mean())
    return f


def visual_features(e: dict, aus: pd.DataFrame | None, gaze: pd.DataFrame | None, pose: pd.DataFrame | None) -> dict[str, float]:
    f: dict[str, float] = {}
    a, b = e["start"], e["stop"]
    for df, cols, tag in ((aus, AU_R, "au"), (pose, ["Rx", "Ry", "Rz", "Tx", "Ty", "Tz"], "pose"), (gaze, ["x_0", "y_0", "z_0", "x_1", "y_1", "z_1"], "gaze")):
        if df is None or "timestamp" not in df:
            continue
        t = pd.to_numeric(df["timestamp"], errors="coerce").to_numpy()
        m = (t >= a) & (t <= b)
        for c in cols:
            if c in df:
                v = pd.to_numeric(df.loc[m, c], errors="coerce")
                f[f"{tag}_{c}_mean"] = float(v.mean())
                if tag != "au" or c in ("AU12_r", "AU04_r", "AU15_r"):
                    f[f"{tag}_{c}_sd"] = float(v.std())
    return f


# ------------------------------------------------------------------------- prepare
VIEWS = ("text", "audio", "visual", "fused", "interviewer", "meta")


def session_windows(pid: int, path: Path, chunk_utterances: int | None = None, min_words: int = 3) -> tuple[pd.DataFrame, dict]:
    s = _Session(pid, path)
    try:
        raw = s.read(("TRANSCRIPT.csv", "Transcript.csv"))
        if raw is None:
            raise FileNotFoundError(f"{pid}: no transcript")
        tr = trim_preamble(read_transcript(raw))
        cov_raw, fmt_raw = s.read(("COVAREP.csv",)), s.read(("FORMANT.csv",))
        au_raw = s.read(("CLNF_AUs.csv", "CLNF_AUs.txt", "OpenFace2.1.0_Pose_gaze_AUs.csv"))
        gz_raw, po_raw = s.read(("CLNF_gaze.txt", "CLNF_gaze.csv")), s.read(("CLNF_pose.txt", "CLNF_pose.csv"))
        cov = read_covarep(cov_raw) if cov_raw else None
        fmt = read_formant(fmt_raw) if fmt_raw else None
        aus = read_clnf(au_raw) if au_raw else None
        gaze = read_clnf(gz_raw) if gz_raw else (aus if aus is not None and "x_0" in aus else None)
        pose = read_clnf(po_raw) if po_raw else (aus if aus is not None and "Rx" in aus else None)
    finally:
        s.close()
    ex = exchanges(tr, min_words=min_words, chunk_utterances=chunk_utterances)
    part = tr[tr["speaker"].str.lower() != "ellie"]
    meta = {"meta_duration": float(tr["stop_time"].max() - tr["start_time"].min()), "meta_n_turns": float(len(tr)),
            "meta_n_part_words": float(sum(len(_TOKEN.findall(v)) for v in part["value"])), "meta_n_exchanges": float(len(ex))}
    rows = []
    for i, e in enumerate(ex):
        r = {"window_id": f"daic:{pid}:{i:03d}", "subject_id": str(pid), "start": e["start"], "stop": e["stop"]}
        r.update({f"text__{k}": v for k, v in text_features(e).items()})
        r.update({f"audio__{k}": v for k, v in audio_features(e, cov, fmt).items()})
        r.update({f"visual__{k}": v for k, v in visual_features(e, aus, gaze, pose).items()})
        r.update({f"interviewer__{k}": v for k, v in interviewer_features(e).items()})
        r.update({f"meta__{k}": v for k, v in meta.items()})
        rows.append(r)
    return pd.DataFrame(rows), meta


def prepare_daic(data_root: Path, out_dir: Path, corpus: str = "daicwoz", exclude_known_issues: bool = True,
                 chunk_utterances: int | None = None, min_words: int = 3, label_rule: str = "score_ge_10") -> dict:
    """Window, featurise and cache every DAIC-WOZ (or E-DAIC) session into ``out_dir`` as one table per view."""
    data_root, out_dir = Path(data_root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = load_labels(data_root)
    if label_rule == "official":
        labels["label"] = labels["label_official"].fillna(labels["label"]).astype(int)
    sessions = find_sessions(data_root)
    frames, report = [], {"missing_session_files": [], "excluded": {}, "no_label": []}
    for pid, path in sessions.items():
        if pid not in set(labels["participant_id"]):
            report["no_label"].append(pid)
            continue
        if exclude_known_issues and corpus.startswith("daicwoz") and pid in KNOWN_ISSUES:
            report["excluded"][pid] = KNOWN_ISSUES[pid]
            continue
        try:
            w, _ = session_windows(pid, path, chunk_utterances=chunk_utterances, min_words=min_words)
        except (FileNotFoundError, zipfile.BadZipFile, pd.errors.ParserError) as exc:
            report["missing_session_files"].append(f"{pid}: {exc}")
            continue
        frames.append(w)
        print(f"[daic-prepare] {corpus} {pid}: {len(w)} windows")
    if not frames:
        raise RuntimeError(f"no usable sessions under {data_root}")
    allw = pd.concat(frames, ignore_index=True)
    lab = labels.set_index("participant_id")
    subj_ids = sorted(allw["subject_id"].unique(), key=int)
    subjects = pd.DataFrame({"subject_id": subj_ids})
    pid_int = subjects["subject_id"].astype(int)
    subjects["label"] = lab.loc[pid_int, "label"].to_numpy().astype(int)
    subjects["phq8_score"] = lab.loc[pid_int, "phq8_score"].to_numpy()
    subjects["split"] = lab.loc[pid_int, "split"].to_numpy()
    subjects["gender"] = lab.loc[pid_int, "gender"].to_numpy()
    subjects["group"] = np.where(subjects["label"] == 1, "phq8_ge_10", "phq8_lt_10")
    # Identity key shared with the other corpus: same participant ID => same person (E-DAIC re-uses 300-492).
    subjects["series_hash"] = [hashlib.sha256(f"daic-participant:{s}".encode()).hexdigest() for s in subjects["subject_id"]]
    subjects["agent"] = np.where(pid_int >= 600, "autonomous", "wizard_of_oz")
    label_map = dict(zip(subjects["subject_id"], subjects["label"]))
    summary = {}
    for view in VIEWS:
        prefixes = ("text__", "audio__", "visual__") if view == "fused" else (f"{view}__",)
        cols = [c for c in allw.columns if c.startswith(prefixes)]
        cols = [c for c in cols if allw[c].notna().mean() > 0.5]  # drop features absent for most windows (e.g. no CLNF in E-DAIC)
        if not cols:
            continue
        cohort = f"{corpus}_{view}"
        df = allw[["subject_id", "window_id"] + cols].copy()
        df.insert(1, "cohort", cohort)
        df["window_id"] = cohort + ":" + df["window_id"]
        df["label"] = df["subject_id"].map(label_map).astype(int)
        df["group"] = np.where(df["label"] == 1, "phq8_ge_10", "phq8_lt_10")
        df.to_csv(out_dir / f"{cohort}.engineered.csv", index=False)
        (out_dir / f"{cohort}.engineered.features.json").write_text(json.dumps(cols))
        subjects.assign(cohort=cohort).to_csv(out_dir / f"{cohort}.subjects.csv", index=False)
        summary[cohort] = {"n_subjects": int(df["subject_id"].nunique()), "n_cases": int(subjects["label"].sum()), "n_windows": int(len(df)),
                           "n_features": len(cols), "windows_per_subject_median": float(df.groupby("subject_id").size().median())}
        print(f"[daic-prepare] {cohort}: {summary[cohort]}")
    (out_dir / f"{corpus}_prepare_report.json").write_text(json.dumps({"summary": summary, **report}, indent=1, default=str))
    return summary


def overlap_report(ids_a: list, ids_b: list, splits_a: dict | None = None, splits_b: dict | None = None) -> pd.DataFrame:
    """Participants present in both corpora, with their split on each side (DAIC-WOZ vs E-DAIC)."""
    shared = sorted(set(map(int, ids_a)) & set(map(int, ids_b)))
    return pd.DataFrame({"participant_id": shared,
                         "split_a": [(splits_a or {}).get(s) for s in shared], "split_b": [(splits_b or {}).get(s) for s in shared]})
