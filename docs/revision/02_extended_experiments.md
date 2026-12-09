# Extended experimentation plan (E7–E12, DAIC-WOZ / E-DAIC, reproductions)

Everything here is implemented in this repository and tested on synthetic fixtures. All 36 tests pass,
including `tests/test_extended.py`. None of the numbers in this document come from the real data except
where labelled. Configs are in `configs/e7_*.yaml` … `configs/e12_*.yaml` and `configs/e1_daic.yaml`; code
is in `src/mlmh/experiments_ext.py`, `src/mlmh/evaluation/{identity,clinical,selection,samplesize}.py` and
`src/mlmh/data/daicwoz.py`.

## 0. Design logic of the revised paper

The revised paper keeps E1–E6 as the actigraphy evidence, but they now serve as the *development set* of a
general claim. The claim is:

> **H1:** Record-wise optimism is predictable before any leaky model is fitted. A label-free participant
> re-identification probe, combined with the honest estimate, forecasts it through the identity-mixture law.

**H2:** The forecast transfers across modalities. It is frozen on actigraphy and synthetic data, then
tested on DAIC-WOZ speech, text, face and interviewer views.

**H3:** What survives honest evaluation (tuned, calibrated, participant-level, at realistic prevalence) is
much less than the field reports. Most of the reported number is explained by analytic choices.

Each hypothesis maps to one experiment and a pre-specified estimand. That mapping turns the paper from
an audit into a methods paper.

## 1. Data

| Corpus | Modality | Participants | Windows | Status |
|---|---|---|---|---|
| DEPRESJON, PSYKOSE, HYPERAKTIV, OBF-Psychiatric | wrist actigraphy (Actiwatch, 1 min) | 55 / 54 / 85 / 162 | calendar days | in hand; E1–E6 done |
| **DAIC-WOZ** | interview transcript, COVAREP, formants, CLNF AUs/gaze/pose | 189 sessions (107/35/47 official split) | Ellie question → participant answer exchanges | **access granted**; loader ready |
| E-DAIC (AVEC 2019) | ASR transcripts (participant only), eGeMAPS/MFCC, OpenFace 2.1 | 275 (163/56/56); test = autonomous agent | 5-utterance chunks | request through the same portal (`wwwedaic`) |
| NHANES 2005–06 (optional) | hip ActiGraph counts + PHQ-9 | several thousand adults | days | open, no application; see §8 |

### DAIC-WOZ handling: decisions fixed in code

- **Labels.** PHQ-8 ≥ 10, recomputed from the score; the shipped binary label is the alternative
  (`--label-rule official`). Session 409 is shipped with score 10 but binary 0. Recomputing fixes it,
  and the multiverse varies the choice.
- **Excluded sessions.** The catalogued defective sessions are excluded by default: 318, 321, 341, 362
  (out of sync), 373, 444 (interruptions), 451, 458, 480 (no Ellie) and 409 (label). The exclusion is
  a multiverse factor. Verify the list on your copy: one report says the server's zip for 440 is
  truncated.
- **Preamble.** Pre-interview chatter (everything before Ellie's first turn) is dropped.
- **Six views.** Each view becomes a "cohort", so E1/E3/E6–E12 run on DAIC-WOZ unchanged:
  `text`, `audio`, `visual`, `fused`, and two shortcut probes, `interviewer` (Ellie's side only) and
  `meta` (session duration, turns, words).
- **Shared view for transport.** `--chunk-utterances 5` builds participant-only 5-utterance chunks.
  This is the only segmentation computable in both DAIC-WOZ and E-DAIC, so it is the transport view.
- **Overlap handling.** Identity is keyed on participant ID (`series_hash = sha256("daic-participant:<id>")`),
  so the existing external-validation guard refuses any DAIC-WOZ → E-DAIC run that contains a shared
  participant. The deliberately contaminated arm in E9 bypasses the guard explicitly and is labelled
  "measurement only".
- **Licence.** The loader reads the per-session zips in place and never opens the WAV files. Nothing
  derived from DAIC-WOZ is written to git, because the licence forbids redistribution.

## 2. E7: the identity-leakage law (main methodological contribution)

**Quantities**
- *Probe π:* top-1 accuracy of a participant classifier (same model family as the outcome model)
  trained and tested on **the same record-wise folds as E1**. It needs participant IDs, never labels.
- *ICC(1)* per feature (comparator).
- *Honest AUROC:* subject-wise.

**Law:** AUROC_leaky = 1 − (1 − λπ)²(1 − AUROC_honest), so inflation = (1 − AUROC_h)·λπ(2 − λπ).
λ = 1 is the parameter-free bound (identified windows are scored perfectly). λ is estimated once on the
development set.

**Protocol.** This is what makes the result prospective and is the paper's strongest design element.

1. `--stage fit` on the synthetic grid (ICC × windows per subject × signal) plus the four actigraphy
   cohorts. This writes `results/real/E7/law_frozen.json`, which holds λ, the git SHA and the hash of
   the development table. **Commit and push it, or upload it to OSF.**
2. `--stage forecast` on the DAIC-WOZ views. It runs only the probe and the honest arm, and writes
   `forecasts.csv` plus its SHA-256. **Commit before step 3.** The commit timestamp is the
   pre-registration.
3. `--stage verify` runs the record-wise arm and reports agreement (RMSE, r, calibration slope of
   observed on forecast) for three forecasts:
   - the identity-mixture law;
   - the λ = 1 bound;
   - an ICC-only linear model, which represents what the 2026 simulation literature would predict.

   The paper's claim is that the probe-based law beats the ICC-only model out of sample.

**Pre-specified success criterion.** On the prospective set (5 views × 3 models = 15 points), the
identity-mixture law must achieve RMSE ≤ 0.05 AUROC and a calibration slope in [0.7, 1.3], and must have
lower RMSE than the ICC-linear comparator. Write this into the OSF registration before step 3.

**Synthetic check already run** (RF; 12 cells; ICC 0.2–0.8, 4–12 windows per subject, signal 0–0.8):
λ = 0.69, r = 0.99, RMSE = 0.024, slope 0.95. The law is not tautological there, because π is measured
on the probe task and inflation on the outcome task.

**Expected figure:** forecast vs observed inflation, with synthetic, actigraphy and DAIC-WOZ points and
the identity line (`figures/e7_identity_law.pdf`).

**Secondary analyses**
- Per-participant re-identification probability vs per-participant leaky gain. This is the mechanism
  at the individual level.
- Probe accuracy by modality: text vs voice vs face. This answers which modalities are most
  "fingerprinting".

## 3. E8: multiverse and specification curve

**Factors**
- Fitted: split unit (record / subject), model (LR, RF, XGB, SVM-RBF, k-NN), feature set (all, single
  groups), resampling (none / SMOTE in-fold), k (5 / 10) and seed (3).
- Derived without refitting: level (window / participant), threshold (0.5 / prevalence) and metric
  (accuracy / macro-F1 / AUROC).
- For DAIC-WOZ, add: PHQ rule (≥ 10 / official), exclusion set (on / off), and interviewer turns
  (in / out).

**Outputs**
- The specification curve (sorted estimates, with a factor indicator panel).
- **Variance decomposition**: drop-one ΔR² of a main-effects model, giving the share of variance in
  "reported performance" explained by each choice.
- The **best-of-multiverse** under each split unit, compared with the nested honest estimate, overlaid
  with the Part I published claims.

**Expected headline:** the split unit (and the metric/level for accuracy) explains more variance than the
model class. That is the quantitative form of "progress is an artefact of evaluation design".

**Cost:** about 2 × 5 × 4 × 2 × 2 × 3 = 480 CV runs per cohort. Run it on a workstation or Colab, not
here.

## 4. E9: DAIC-WOZ protocol audit

1. **Participant-level performance per view**, on the official train → dev and train+dev → test splits
   (`e9_daic_audit.csv`, Table E9).
2. **Shortcut probes** on the same split: interviewer-only and session-metadata-only. If either reaches
   the participant view's AUROC, the benchmark rewards interviewer behaviour and session length rather
   than patient signal. This extends Burdisso 2024 (text only, dev only) to all modalities, with
   confidence intervals, on the test set.
3. **Dev-reuse optimism.** Pick the best (view × model) on the 35-participant dev set and report its
   dev − test gap, as a function of the number of candidates k (`e9_dev_reuse_optimism.csv`). This
   puts a number on the winner's curse behind most DAIC-WOZ dev-set claims.
4. **Segment-wise vs participant-wise CV on DAIC-WOZ** (`configs/e1_daic.yaml`, the E1 design).
5. **Transport DAIC-WOZ → E-DAIC** (WoZ → autonomous agent, manual → ASR transcripts) on the chunked text
   view:
   - *clean:* the overlapping IDs are dropped from the test set;
   - *contaminated:* they are kept.

   Report AUROC, calibration slope/intercept and Brier for both. The overlap table is written to
   `overlap_*.csv`.
6. **Optional:** gender-stratified results (E4 design) and label-noise sensitivity (how many participants
   flip at PHQ ±1).

## 5. E10: clinical utility

**Inputs:** all honest participant-level predictions (E1 subject-wise, E2 external, E1_daic, E9 test, E9
clean transport).

**Outputs**
- Decision curves (net benefit vs threshold, against treat-all and treat-none):
  - at the sample prevalence;
  - at **5 % and 10 % screening prevalence** via Bayes prior shift. This is valid when the
    class-conditional score distributions transport; state that assumption.
- The useful threshold range.
- Sensitivity at specificity 0.80 / 0.90 / 0.95, with the PPV, NPV and number needed to screen per true
  case at 5 / 10 / 20 % prevalence.

**Expected message:** even the best honest actigraphy model (PSYKOSE vs healthy controls) has narrow
utility at screening prevalence, and depression models are close to treat-none.

## 6. E11: model-selection optimism and the honest tuned ceiling

Three arms are scored on the same subject-wise outer folds:
- **nested** (subject-wise inner CV);
- **leaky inner** (record-wise inner CV);
- **best-of-grid** (max over configurations on the outer folds).

The grids are in `evaluation/selection.py`. This answers the "untuned models" objection (L4), and the
best-of-grid minus nested gap is the winner's curse.

## 7. E12: sample size

- **Riley minimum n** (shrinkage, optimism and intercept criteria) from the honest AUROC and the number
  of predictors.
- **Participant-level learning curves**, with an inverse-power-law extrapolation to AUROC 0.80.
- **For HYPERAKTIV:** the minimal detectable AUROC at n = 85, which formalises the null.

## 8. Further experiments worth adding (not yet implemented; ranked by value per effort)

- **R. Reproduce published pipelines.** These address the bracketing-only weakness. Run each pipeline
  under both splits, unchanged otherwise, and report its *own* inflation.
  - Actigraphy:
    - Garcia-Ceja 2018 / Jakobsen 2020 / Hicks 2021 (official code on GitHub `simula/*`);
    - the *Algorithms* 2026 LOSO DEPRESJON pipeline, if code is available;
    - one of the 2024 PSYKOSE deep models (S15/S16), re-implemented from its paper.
  - DAIC-WOZ:
    - Burdisso's `idiap/bias_in_daic-woz` (text, with and without Ellie);
    - `adbailey1/DepAudioNet_reproduction` (audio);
    - `PingCheng-Wei/DepressionEstimation` (multimodal features).
- **N. NHANES 2005–06 transport** (hip counts + PHQ-9 ≥ 10; open data). Train on DEPRESJON with
  rank-normalised day features, test on NHANES. This is a genuine device, population and label shift.
  Benchmark against PAT (Ruan et al., AUROC about 0.6 on NHANES depression). Needs one loader for
  `PAXRAW_D.XPT` and `DPQ_D.XPT`. The CDC host is blocked from this session, so download it on your
  machine.
- **F. Foundation-model features.** Two options:
  - PAT embeddings for actigraphy and sentence embeddings for DAIC text, as frozen, pre-trained features
    (no fitting leakage);
  - a zero-shot LLM PHQ-8 rater, as a "no training at all" honest comparator.
- **C. Identity-confounding permutation test** (Chaibub Neto 2019) as a second, established mechanism
  check alongside the probe.
- **V. CVc correction** (Rabinowicz & Rosset 2022) as a comparator for the E7 forecast.

## 9. Run order on real data

**Recommended route: Google Colab.** `colab/mlmh_colab.ipynb` downloads every dataset and runs the order
below automatically, in three resumable parts: A = up to the E7 freeze, B = E7 forecast, then you register
the files, C = everything else. A final cell downloads the output zip. See `05_colab_guide.md`.
The manual commands below are what the notebook runs, for use on your own machine.

Run these from the repository root, on a machine that holds the data.

1. Actigraphy. Run E7 only up to the freeze at this point; forecast and verify come after DAIC-WOZ is
   prepared.

```bash
python -m mlmh prepare
```

```bash
python -m mlmh run configs/e7_identity_law.yaml --stage fit
```

```bash
git add results/real/E7/law_frozen.json results/real/E7/e7_development.csv && git commit -m "E7: freeze identity law" && git push
```

2. DAIC-WOZ. Point `--root` at the folder holding the `XXX_P.zip` files and the split CSVs.

```bash
python -m mlmh daic-prepare --root /path/to/daicwoz
```

```bash
python -m mlmh daic-prepare --root /path/to/daicwoz --suffix _chunk --chunk-utterances 5
```

```bash
python -m mlmh daic-prepare --root /path/to/edaic --corpus edaic --suffix _chunk --chunk-utterances 5
```

3. E7 forecast. Commit and push the forecast before running verify.

```bash
python -m mlmh run configs/e7_identity_law.yaml --stage forecast
```

```bash
git add results/real/E7/forecasts.* && git commit -m "E7: prospective forecasts" && git push
```

```bash
python -m mlmh run configs/e7_identity_law.yaml --stage verify
```

4. Everything else.

```bash
python -m mlmh run configs/e1_daic.yaml
```

```bash
python -m mlmh run configs/e9_daic_audit.yaml
```

```bash
python -m mlmh run configs/e11_selection.yaml
```

```bash
python -m mlmh run configs/e12_sample_size.yaml
```

```bash
python -m mlmh run configs/e8_multiverse.yaml
```

```bash
python -m mlmh run configs/e10_clinical_utility.yaml
```

**Compute.** Everything except E8 runs in hours on a laptop. Reading COVAREP for 189 sessions dominates
`daic-prepare`, at roughly 30–60 minutes. E8 is the long job.
