"""A tiny synthetic DAIC-WOZ-shaped corpus (zip per session + label CSVs) for tests and dry runs.

Nothing here resembles real interviews beyond the file layout.  Depressed sessions use a few more
negative and first-person words, a lower F0 and less AU12; each speaker has an idiosyncratic F0 and
lexical habit (the identity fingerprint).  Ellie asks a clinical follow-up more often when the
participant is depressed, reproducing the interviewer shortcut in miniature.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

QUESTIONS = ["how are you doing today", "where are you from originally", "what do you do to relax", "how have you been feeling lately",
             "when was the last time you felt really happy", "how easy is it for you to get a good night's sleep"]
NEG, POS, NEUTRAL = ["sad", "tired", "alone", "bad", "never"], ["good", "fun", "happy", "great", "nice"], ["work", "home", "family", "friends", "school", "music", "movies", "city"]


def generate_daic(root: Path, n_sessions: int = 40, seed: int = 0, first_id: int = 300) -> Path:
    rng = np.random.default_rng(seed)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in range(n_sessions):
        pid = first_id + k
        score = int(np.clip(rng.normal(7, 5), 0, 24))
        dep = score >= 10
        f0_base = rng.normal(180 if rng.random() < 0.5 else 120, 15) - (3 if dep else 0)
        habit = rng.choice(NEUTRAL, size=2, replace=False)
        lines, t = [], 0.0
        for q in QUESTIONS * 2:
            lines.append((t, t + 2.0, "Ellie", q)); t += 2.5
            nw = int(rng.integers(4, 14))
            vocab = NEUTRAL + list(habit) * 3 + NEG[:2] + POS[:2] + ([NEG[int(rng.integers(5))]] if dep and rng.random() < 0.4 else []) + ["i", "i", "um"]
            words = " ".join(rng.choice(vocab, size=nw))
            dur = nw * rng.uniform(0.3, 0.45) * (1.05 if dep else 1.0)
            lines.append((t, t + dur, "Participant", words)); t += dur + 0.6
            if rng.random() < (0.35 if dep else 0.2):
                lines.append((t, t + 1.5, "Ellie", "can you tell me more about that")); t += 2.0
                lines.append((t, t + 2.0, "Participant", " ".join(rng.choice(NEUTRAL + NEG + ["i"], size=5)))); t += 2.6
        tr = pd.DataFrame(lines, columns=["start_time", "stop_time", "speaker", "value"])
        n = int(np.ceil(t * 100)) + 10
        cov = np.zeros((n, 74))
        cov[:, 0] = f0_base + rng.normal(0, 10, n)
        cov[:, 1] = (rng.random(n) < 0.6).astype(int)
        cov[:, 2:] = rng.normal(0, 1, (n, 72)) + rng.normal(0, 0.5, 72)
        fmt = np.abs(rng.normal([500, 1500, 2500, 3500, 4500], 80, (n, 5)))
        m = int(t * 30) + 5
        au = pd.DataFrame({"frame": np.arange(m), "timestamp": np.arange(m) / 30, "confidence": 0.95, "success": 1})
        for c in ["AU01_r", "AU02_r", "AU04_r", "AU05_r", "AU06_r", "AU09_r", "AU10_r", "AU12_r", "AU14_r", "AU15_r", "AU17_r", "AU20_r", "AU25_r", "AU26_r"]:
            au[c] = np.clip(rng.normal(0.8 - (0.1 if dep and c == "AU12_r" else 0), 0.4, m), 0, 5)
        pose = pd.DataFrame({"frame": np.arange(m), "timestamp": np.arange(m) / 30, "confidence": 0.95, "success": 1,
                             **{c: rng.normal(0, 0.1, m) for c in ["Tx", "Ty", "Tz", "Rx", "Ry", "Rz"]}})
        gaze = pd.DataFrame({"frame": np.arange(m), "timestamp": np.arange(m) / 30, "confidence": 0.95, "success": 1,
                             **{c: rng.normal(0, 0.2, m) for c in ["x_0", "y_0", "z_0", "x_1", "y_1", "z_1"]}})
        with zipfile.ZipFile(root / f"{pid}_P.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr(f"{pid}_TRANSCRIPT.csv", tr.to_csv(sep="\t", index=False))
            buf = io.StringIO(); np.savetxt(buf, cov, delimiter=",", fmt="%.4f"); z.writestr(f"{pid}_COVAREP.csv", buf.getvalue())
            buf = io.StringIO(); np.savetxt(buf, fmt, delimiter=",", fmt="%.2f"); z.writestr(f"{pid}_FORMANT.csv", buf.getvalue())
            z.writestr(f"{pid}_CLNF_AUs.csv", au.to_csv(index=False, sep=","))
            z.writestr(f"{pid}_CLNF_pose.txt", pose.to_csv(index=False, sep=","))
            z.writestr(f"{pid}_CLNF_gaze.txt", gaze.to_csv(index=False, sep=","))
        rows.append({"Participant_ID": pid, "PHQ8_Binary": int(dep), "PHQ8_Score": score, "Gender": int(rng.integers(0, 2))})
    lab = pd.DataFrame(rows)
    n_tr, n_dev = int(0.57 * n_sessions), int(0.19 * n_sessions)
    lab.iloc[:n_tr].to_csv(root / "train_split_Depression_AVEC2017.csv", index=False)
    lab.iloc[n_tr:n_tr + n_dev].to_csv(root / "dev_split_Depression_AVEC2017.csv", index=False)
    t = lab.iloc[n_tr + n_dev:].rename(columns={"PHQ8_Binary": "PHQ_Binary", "PHQ8_Score": "PHQ_Score"})
    t.to_csv(root / "full_test_split.csv", index=False)
    return root
