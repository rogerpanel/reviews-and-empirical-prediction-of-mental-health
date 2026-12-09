# DAIC-WOZ / E-DAIC runbook

## Licence rules (read first)

- The DAIC-WOZ EULA forbids redistribution. Never commit raw files **or derived features** (the
  `data/processed/*daicwoz*` tables) to git. `.gitignore` now excludes `data/` and `*.zip`.
- Report only aggregate results (tables, figures, manifests). That is what every DAIC-WOZ paper does.
- Keep any GitHub copy of the data in a **private** repository, and check that your EULA permits even that.
  The safest route is to run the pipeline on your own machine or a private Colab session.

## 1. Download

**On Colab (recommended):** `python colab/fetch_data.py --daic --edaic` uses the download link from your approval
e-mail (`DAIC_URL`; no login needed for a standard grant, `DAIC_USER`/`DAIC_PASS` only if the link asks) and crawls the listing. It pulls only the members the loader reads out of
each `XXX_P.zip` (transcript, COVAREP, formant, CLNF/OpenFace) using HTTP range requests, then fetches the
split CSVs and checks the session counts. It resumes after an interruption. If the portal layout differs,
copy the archives to Drive and pass `--daic-source /content/drive/MyDrive/daicwoz`. See `05_colab_guide.md`.

**By hand (your machine):**

From https://dcapswoz.ict.usc.edu/wwwdaicwoz/ download:
- `300_P.zip` … `492_P.zip` (189 sessions);
- `train_split_Depression_AVEC2017.csv`, `dev_split_Depression_AVEC2017.csv` and `full_test_split.csv`;
- the documentation PDF.

The WAV files inside the zips are large, but the loader never reads them, so the zips can stay as they
are.

For E-DAIC (the transport experiment), request access through the same portal (`wwwedaic`). Download
`train_split.csv`, `dev_split.csv`, `test_split.csv` and the session folders/zips.

Check against the documentation:
- 189 session zips are present (one report says the zip for 440 is truncated, so test it with
  `unzip -t 440_P.zip`);
- the label column names match;
- the known-issue sessions match the list in `src/mlmh/data/daicwoz.py` (`KNOWN_ISSUES`).

## 2. Prepare (about 30–60 minutes; on Colab this is the `prepare_daic` step of `run_all.py`)

Install the package from the repository root:

```bash
pip install -e ".[dev]"
```

Build the six DAIC-WOZ views:

```bash
python -m mlmh daic-prepare --root /path/to/daicwoz
```

Build the chunked DAIC-WOZ text view, the segmentation shared with E-DAIC:

```bash
python -m mlmh daic-prepare --root /path/to/daicwoz --suffix _chunk --chunk-utterances 5
```

Build the chunked E-DAIC text view:

```bash
python -m mlmh daic-prepare --root /path/to/edaic --corpus edaic --suffix _chunk --chunk-utterances 5
```

The views are written to `data/processed/real/daicwoz_{text,audio,visual,fused,interviewer,meta}.*`.
Check `data/processed/real/daicwoz_prepare_report.json`: it lists the excluded sessions, sessions without
labels and any unreadable files. If a column name in your copy differs from what the loader expects,
paste that report into the chat and the loader will be adjusted, not the data.

**E-DAIC file names.** E-DAIC transcripts are ASR output and cover the participant side only. The loader
reads `XXX_Transcript.csv` (Start_Time, End_Time, Text), and the fixed-chunk segmentation is used
automatically when Ellie is absent. OpenFace 2.1 features are picked up from
`XXX_OpenFace2.1.0_Pose_gaze_AUs.csv` if present. Transport uses only the shared chunked **text** view;
audio features differ between the corpora (COVAREP vs eGeMAPS).

## 3. Run (order matters for E7)

On Colab: Part A ends at `FREEZE`, Part B at `FORECAST`. Register the downloaded `law_frozen.json`,
`forecasts.csv` and `forecasts.sha256`, then run Part C with `--registered`. By hand: follow
`02_extended_experiments.md` §9. The one rule that cannot be broken: **commit
`results/real/E7/law_frozen.json` before `--stage forecast`, and commit `forecasts.csv` before
`--stage verify`.** The prospective claim rests on those commit timestamps. Also upload both files to an
OSF registration for an independent timestamp.

## 4. Bringing results back for the manuscript

On Colab, the last notebook cell (`colab/package_outputs.py`) builds `mlmh_outputs_<stamp>.zip` with exactly
the aggregate files listed below, plus a sha256 manifest. It excludes predictions, features and raw data.
Upload that zip to Claude.


Commit only `results/real/E*/` (aggregate CSVs, manifests, the frozen law and forecasts) and the
regenerated `paper/empirical/{tables,figures}`. Prediction files under `results/real/E*/predictions/`
contain participant IDs and model scores. They are derived data, and `.gitignore` already keeps them out
of git.

## 5. Dry run without the data

```bash
python -m mlmh daic-synth --n 40
```

```bash
python -m mlmh daic-prepare --synthetic --root data/synthetic/daicwoz
```

```bash
python -m mlmh run configs/e9_daic_audit.yaml --synthetic --seeds 0 --models logreg
```

Every synthetic table is stamped "[SYNTHETIC FIXTURE -- NOT A RESULT]".
