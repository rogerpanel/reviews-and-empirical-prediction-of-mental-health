"""Frozen sentence-embedding view of DAIC-WOZ (GPU-friendly; optional).

A pre-trained encoder (default ``all-MiniLM-L6-v2``) embeds the participant's words in each exchange.
The encoder is never fitted on DAIC-WOZ, so it cannot leak across folds; only the downstream classifier
is trained, inside the usual pipeline.  Windows are re-derived with the same segmentation and the same
window ids as ``daicwoz_text`` and restricted to the participants present there, so the view is aligned
with every other DAIC-WOZ view (same exclusions, same labels).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .daicwoz import _Session, exchanges, find_sessions, read_transcript, trim_preamble


def prepare_embeddings(data_root: Path, out_dir: Path, corpus: str = "daicwoz", model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                       batch_size: int = 128, chunk_utterances: int | None = None, min_words: int = 3) -> dict:
    from sentence_transformers import SentenceTransformer

    out_dir = Path(out_dir)
    ref = f"{corpus}_text"
    subj = pd.read_csv(out_dir / f"{ref}.subjects.csv")
    keep = set(subj["subject_id"].astype(int))
    texts, rows = [], []
    for pid, path in find_sessions(data_root).items():
        if pid not in keep:
            continue
        s = _Session(pid, path)
        try:
            raw = s.read(("TRANSCRIPT.csv", "Transcript.csv"))
        finally:
            s.close()
        if raw is None:
            continue
        for i, e in enumerate(exchanges(trim_preamble(read_transcript(raw)), min_words=min_words, chunk_utterances=chunk_utterances)):
            texts.append(" ".join(e["part"]["value"].astype(str)))
            rows.append({"subject_id": str(pid), "window_id": f"daic:{pid}:{i:03d}"})
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    enc = SentenceTransformer(model_name, device=dev)
    E = enc.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)
    cohort = f"{corpus}_embed"
    cols = [f"emb__{j:03d}" for j in range(E.shape[1])]
    df = pd.concat([pd.DataFrame(rows), pd.DataFrame(E, columns=cols)], axis=1)
    lab = dict(zip(subj["subject_id"].astype(str), subj["label"]))
    df.insert(1, "cohort", cohort)
    df["window_id"] = cohort + ":" + df["window_id"]
    df["label"] = df["subject_id"].map(lab).astype(int)
    df["group"] = np.where(df["label"] == 1, "phq8_ge_10", "phq8_lt_10")
    df.to_csv(out_dir / f"{cohort}.engineered.csv", index=False)
    (out_dir / f"{cohort}.engineered.features.json").write_text(json.dumps(cols))
    subj.assign(cohort=cohort).to_csv(out_dir / f"{cohort}.subjects.csv", index=False)
    summary = {"cohort": cohort, "model": model_name, "device": dev, "n_windows": len(df), "n_subjects": int(df["subject_id"].nunique()), "dim": E.shape[1]}
    print(f"[daic-embed] {summary}")
    return summary
