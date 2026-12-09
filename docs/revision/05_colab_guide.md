# 05 — Running the full revision on Google Colab

This is the operational companion to documents 01–04. One notebook, `colab/mlmh_colab.ipynb`, runs every experiment the revision needs, with three scripts behind it:

| Script | Role |
|---|---|
| `colab/fetch_data.py` | Downloads and installs every dataset, then verifies it (`mlmh verify-data`). |
| `colab/run_all.py` | A resumable, Drive-checkpointed runner for E1–E12 plus the TRIPOD tables. |
| `colab/package_outputs.py` | Zips every aggregate output, with an environment report and a sha256 manifest. |

Where each dataset comes from:
- **Actigraphy** (DEPRESJON, PSYKOSE, OBF-Psychiatric): official Simula/Zenodo links first, then Kaggle mirrors if `--kaggle` is set, or local or Drive archives via `--local`.
- **DAIC-WOZ and E-DAIC**: the USC portal, using your login.

## 1. Before you start (10 min)

1. **Open the notebook in Colab.** On GitHub, go to the branch `claude/gracious-archimedes-tl7hq8` and open `colab/mlmh_colab.ipynb`. Click **Open in Colab**, or in Colab use *File → Open notebook → GitHub*, paste the repo URL and pick the branch.
2. **Choose a runtime.** Go to *Runtime → Change runtime type* and select an **L4 or A100 GPU with High-RAM**. Only the 1D-CNN (E1_cnn) and the sentence embeddings (`daicwoz_embed`) use the GPU. Everything else is CPU-bound scikit-learn or XGBoost, which runs on all cores (`n_jobs=-1`). These runtimes have the most vCPUs, and vCPUs decide the wall-clock time.
3. **Add your credentials.** In the left sidebar, open 🔑 **Secrets** and add the names below. Turn on "Notebook access" for each.
   - DAIC-WOZ normally needs **no secret**: the grant is the link in your USC ICT approval e-mail. Paste it into `DAIC_URL` in cell 0.5. Add `DAIC_USER` / `DAIC_PASS` only if that link asks for a login in your browser.
   - `KAGGLE_USERNAME`, `KAGGLE_KEY`: optional. Get them from kaggle.com → Settings → API → *Create New Token*. They are only used if the Simula or Zenodo download fails.

   Credentials only ever become environment variables of the runtime. They are never written to disk, to Drive or to the output zip.
4. **Pick a profile.** Set `PROFILE` in cell 0.2:
   - `quick`: a smoke test of about 20–40 minutes, to check downloads and the pipeline.
   - `standard`: the numbers for the paper.
   - `full`: more seeds and bootstrap replicates, if GPU time is left over.

   We recommend running `quick` once, then `standard`. Finished steps are cached per profile run, so delete `DRIVE_DIR/results_real` before switching profile.

## 2. Run order and why it is split

| Part | Steps (`run_all.py` names) | Time on standard* |
|---|---|---|
| 0 | fetch actigraphy and DAIC/E-DAIC, then verify | 20–90 min, depending on portal speed |
| **A** | `prepare_actigraphy`, `cohort_table`, `E1`, `E1_cnn`, `E2`–`E6`, `retable`, `prepare_daic` (text, audio, visual, fused, interviewer, meta, chunk, E-DAIC chunk, embed), `E7_fit`, **`FREEZE`** | 1–3 h |
| **B** | `E7_forecast`, **`FORECAST`** | < 15 min |
| ⏸ | **Register** `law_frozen.json` and `forecasts.csv` outside Colab | 2 min |
| **C** | `E7_verify`, `E1_daic`, `E9`, `E11`, `E12`, `E10`, `E8`, `tripod` | 1–4 h |
| Final | `package_outputs.py`, which downloads `mlmh_outputs_<stamp>.zip` | 1 min |

\*These are estimates for an A100 High-RAM runtime. The timings you actually get are in `results/real/run_log.jsonl` and end up in the output zip.

The split makes E7 a **prospective** test, the paper's main novelty (doc 02 §2):
- The identity-mixture law is fitted on synthetic and actigraphy data, then frozen.
- Its forecasts for every DAIC view are written using only the label-free re-identification probe.
- Only after that does any record-wise DAIC model get fitted.

Registration makes this order provable. Choose one of:
- commit the three downloaded files (`law_frozen.json`, `forecasts.csv`, `forecasts.sha256`) to `registration/` on the branch through the GitHub web UI;
- upload them to an OSF registration;
- paste the sha256 lines to Claude, who will commit them.

Then set `REGISTERED = True`. Without it, Part C runs everything except `E7_verify`. You can run that step later with `--registered --only E7_verify`.

## 3. If something goes wrong

| Symptom | Fix |
|---|---|
| The runtime disconnects | Re-run from cell 0.1. Drive restores `results/real` and `data/processed/real`, and finished steps are skipped. Raw downloads are not kept on Drive because of the licence and their size. Re-running the fetch cells takes minutes, because only the needed members are pulled. |
| A DAIC download fails with 401 | The link needs a login: add `DAIC_USER` / `DAIC_PASS` in Secrets, or check `DAIC_URL` is the exact link from the approval e-mail. |
| A DAIC download fails with 404 or finds no sessions | The portal layout may differ. Download the `XXX_P.zip` archives and split CSVs to Drive yourself, then set `DAIC_SOURCE` (and `EDAIC_SOURCE`). |
| A remote zip cannot use range requests | The fetcher falls back to streaming the whole archive, extracting what it needs and deleting the rest. This is slower but works. |
| An actigraphy cohort is not found | Download it by hand: DEPRESJON/PSYKOSE from datasets.simula.no, OBF from Zenodo 13754984. Put it on Drive and set `LOCAL_ACTIGRAPHY = {"depresjon": "/content/drive/MyDrive/depresjon.zip", ...}`. |
| No E-DAIC approval | Set `FETCH_EDAIC = False`. E9 transport is then skipped and reported as not available. |
| You want to re-run one step | Run `!python colab/run_all.py --profile standard --force E9 --only E9 --drive $DRIVE_DIR`. |
| You run out of GPU time | Everything after `prepare_daic` also runs on a CPU runtime. Switch the runtime type and re-run the cells. |

## 3b. DAIC-WOZ when Colab gets HTTP 403 (works in your browser)

The portal can refuse requests from cloud machines while your own browser works. Use your own computer:

```bash
python colab/daic_slim_local.py --url https://dcapswoz.ict.usc.edu/wwwdaicwoz/ --out daicwoz_slim
```

This script needs only Python 3.9 or later; download it from the repository's `colab/` folder.
- It streams each session archive (about 90 GB in total), keeps only the transcript, COVAREP, formant and CLNF files, and deletes each full download immediately.
- It writes one slim `XXX_P.zip` per session plus the split CSVs, about 10–15 GB in all. Re-running it resumes where it stopped.
- If you already downloaded the zips, run it with `--from-folder <folder>` instead of `--url`.

Upload `daicwoz_slim` to `My Drive`, set `DAIC_SOURCE = "/content/drive/MyDrive/daicwoz_slim"` in cell 0.2, and run cell 0.7. Do the same with the E-DAIC link and `EDAIC_SOURCE` if you need E-DAIC. Keep the folder private: the licence forbids redistribution.

## 4. What comes back (upload this to Claude)

`mlmh_outputs_<stamp>.zip`, which is also copied to `DRIVE_DIR`, contains:

- `results/real/E1…E12/`: aggregate metric CSVs, run manifests and figures (PDF). Per-window predictions are excluded.
- `results/real/E7/`: `law_frozen.json`, `forecasts.csv`, `forecasts.sha256`, `e7_prospective.csv` and the summary.
- `paper/empirical/`: regenerated LaTeX tables and figures.
- `data/processed/real/*.json`: preparation reports, including DAIC session counts, exclusions and overlap. No features, transcripts or labels.
- `run_state.json`, `run_log.jsonl`, `environment.txt` (pip freeze, GPU, git SHA) and `MANIFEST.txt` (sha256 of every file).

Under the DAIC-WOZ licence, no raw or derived per-participant data leaves your runtime or Drive. The zip holds only aggregates and is safe to share with co-authors and with Claude for compiling the manuscript.

## 5. Mapping to the revision documents

| Lapse (doc 01) | Colab step(s) | Output used in the manuscript |
|---|---|---|
| L1 no novel method; L2 contested novelty | `E7_fit` → `FREEZE` → `E7_forecast` → register → `E7_verify` | Identity-leakage law figure + prospective forecast table (main contribution) |
| L4 fixed, untuned models | `E11` (nested vs leaky-inner vs best-of-grid), `E1_cnn` | Honest tuned ceiling; winner's-curse table |
| L5 "external" validation not external | `prepare_daic` (E-DAIC chunk view), `E9` transport (clean vs contaminated) | Transport table |
| L6 no clinical utility | `E10` | Decision curves at 5 %/10 % prevalence, screening table (PPV/NPV/NNS) |
| L7 window-level primary | all runners report participant level first (`E1`, `E1_daic`, `retable`) | Main tables at participant level |
| L8 underpowered | `E12` | Riley minimum-n, learning curves, HYPERAKTIV minimal detectable AUROC |
| L9 forking paths | `E8` | Specification curve + ΔR² variance decomposition |
| L12 statistical details | `E1`–`E6` single-seed distributions, subject-level BCa | Supplement |
| DAIC-WOZ cross-modal test (new data) | `prepare_daic`, `E1_daic`, `E9` (shortcut probes, dev reuse) | DAIC audit table |
| L3, L10, L11 (review scope, presentation, blinding) | not computational; handled when compiling the manuscript | — |
