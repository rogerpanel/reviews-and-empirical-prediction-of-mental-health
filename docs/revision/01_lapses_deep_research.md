# Why the AIIM submission was rejected, and what the 2025–2026 literature now requires

*Prepared 2026-12-09 for the revision of "Machine Learning Models for Mental-Health Prediction from
Actigraphy: A Systematic Appraisal and an Empirical Demonstration" (rejected by Artificial Intelligence in
Medicine: scope misalignment and insufficient contribution for a Q1 venue). Literature facts below come
from web-search snapshots; items marked [verify] could not be checked against the full text from this
session (arxiv.org, PMC, MDPI and Springer were not reachable). Check every [verify] item before citing it.*

## 1. Diagnosis in one paragraph

The paper reports a correct but **already-known phenomenon** (record-wise splitting inflates performance)
on **three tiny, single-site cohorts**, with **fixed, untuned, conventional models**, a **Part I
"systematic appraisal" that rests mostly on abstracts**, and an "external validation" that is a re-split
of one site's controls. For an AI-in-medicine venue, nothing in it is a new method. For a methods venue,
the mechanism is only described, not measured or predicted. Each sentence in the Results reads as
"leakage inflates by X here", which an editor can summarise as "a replication of Saeb et al. (2017) on
DEPRESJON". The fix is to add a **contribution that generalises beyond these cohorts**: a quantitative,
label-free, *prospectively tested* account of when and by how much evaluation design inflates results,
shown across two unrelated modalities (wrist actigraphy and clinical interviews, DAIC-WOZ). The new
experiments E7–E12 are designed to supply it.

## 2. Lapses, ranked by how much they cost the paper

| # | Lapse | Evidence in the manuscript | Why a Q1 reviewer objects | Fix in the revision |
|---|---|---|---|---|
| L1 | **No novel method or theory** | Part II applies four fixed estimators and measures paired differences; "mechanism" (§Discussion) is argued, not measured | AIIM's scope is AI methodology. The leakage-inflation finding exists for wearables (Saeb 2017), Parkinson's voice (Tougui 2021; cross-modality audit arXiv 2611.14533 [verify]), hop tests (Karbalaie, JMIR AI 2026), connectomes (Rosenblatt, Nat Commun 2024), and DAIC-WOZ speech (Yeh et al., arXiv 2604.14354) | **E7 identity-leakage law**: a label-free re-identification probe plus a one-parameter identity-mixture model that *forecasts* record-wise inflation, frozen on actigraphy and synthetic data, then tested **prospectively** on DAIC-WOZ text, audio, face and interviewer views. Synthetic check in this session: r = 0.99, RMSE 0.024 AUROC with one parameter |
| L2 | **Novelty claims are now contested** | "No study has … measured the paired difference …" (§1.3) | 2026 work already reports subject-wise DEPRESJON results: an *Algorithms* 19(10):872 LOSO study and a *Discover AI* segmentation study [verify both]. A May 2026 medRxiv simulation study shows optimism rising with ICC (+0.04 to +0.20 AUROC) [verify]. Your own public repo is indexed with the E1 numbers | Reframe: the novelty is the forecast (E7), the cross-modal prospective test, the transport hazards (shared controls; the DAIC-WOZ/E-DAIC overlap) and clinical utility. Cite the 2026 work and position against it explicitly |
| L3 | **Part I is not a defensible systematic review** | 24/28 rows carry the "abstract and metadata only" flag; not registered; no PRISMA flow; dual appraisal claimed but no κ; PROBAST+AI/TRIPOD+AI per-domain results not shown; red placeholders | Reviewers check PRISMA and PROBAST rigour first; "systematic" with abstract-only extraction invites rejection on its own | Shrink to a **targeted evidence audit** (no "systematic" in the title), verify all full texts, report κ and a PRISMA-style flow in the supplement. Alternatively split it out as a separate short paper. Do not let it carry the paper |
| L4 | **Fixed, untuned, conventional models** | Logistic regression, RF and XGBoost, plus a weak 1D-CNN (worse than the trees) | "Your honest numbers are low because your models are weak" is the first objection; it also means published SOTA claims are not reproduced, only bracketed | **E11** nested subject-wise tuning (an honest *tuned* ceiling), plus reproduction of 2–3 published pipelines with code (see 02_extended_experiments.md §R). The best-of-grid arm quantifies the winner's curse |
| L5 | **"External validation" is not external** | E2 = DEPRESJON↔PSYKOSE: same site, device and controls, re-split | PROBAST+AI applicability; transport claims need a different population/site/device | DAIC-WOZ → E-DAIC (Wizard-of-Oz → autonomous-agent interviews; overlap removed vs kept) in **E9**; optional NHANES 2005–06 (hip counts + PHQ-9, open) for actigraphy |
| L6 | **No clinical utility** | Calibration only; no decision analysis; cohorts are case-control (42 % prevalence) | TRIPOD+AI asks for clinical-utility assessment where relevant; ECE on case-control data says little about screening use | **E10**: participant-level decision curves at sample prevalence and at 5 % / 10 % screening prevalence (Bayes prior shift), sensitivity at fixed specificity, and the PPV it buys |
| L7 | **Window level is the primary metric** | Tables lead with window AUROC; participant level is secondary | The decision unit is the participant; window-level AUROC weights participants by recording length | Make participant level primary everywhere; window level goes to the supplement |
| L8 | **Underpowered without saying how much** | EPV 0.6–0.8 is noted, but there is no sample-size analysis; the HYPERAKTIV null is not formally characterised | A null on n = 85 needs a minimal-detectable-effect statement | **E12**: Riley minimum n from the honest AUROC; learning curves with inverse-power-law extrapolation; minimal detectable AUROC for HYPERAKTIV |
| L9 | **Forking paths not quantified** | E6 varies a few choices one at a time | Published "SOTA" is the maximum over many unreported choices. One-at-a-time ablation cannot show how much of a reported number is analytic freedom | **E8** multiverse / specification curve with variance decomposition: share of variance due to split unit vs model vs features vs threshold vs metric, and best-of-multiverse vs nested estimate |
| L10 | **Presentation and fit** | About 9,500 words; 15 auto-generated tables, several dumped whole (E6 has 66 rows); code URL points to `rogerpanel/cv/...` while the experiments live in this repository; cover letter is AIIM-specific | Editors desk-reject unreadable or misdirected submissions | At most 6 main tables and 6 figures; everything else in the supplement; one consistent repository + Zenodo DOI; venue-specific framing (03_venue_strategy.md) |
| L11 | **Double-blind exposure** | The public repo (with names) is indexed and contains the results | Breaks blinding at double-blind venues | Check whether the target is single- or double-blind. If double-blind, make the repo private or anonymise it (e.g. anonymous.4open.science) until acceptance |
| L12 | **Statistical details reviewers will query** | Seed-ensembled OOF predictions bootstrapped as if a single model; per-cohort tests without multiplicity statement; ECE with 10 bins on ~55 participants | Ensembling over seeds changes the estimator. ECE is unstable at n ≈ 55 | Report the single-seed distribution as primary and the ensemble as sensitivity; use smoothed (loess) calibration curves and the calibration slope/intercept at participant level; state the estimands in advance (E7 freeze) |

*Which Colab step fixes which lapse: see the mapping table in `05_colab_guide.md` §5.*

## 3. What the 2025–2026 literature already covers (so you do not claim it)

**Actigraphy cohorts**
- A subject-wise DEPRESJON analysis exists: *Algorithms* 2026, LOSO, reported accuracy about 0.93 [verify; this would sit above your honest band, so check its pipeline].
- A study of time-segmentation strategies (*Discover AI* 2026) finds subject-wise F1 about 9 % below stratified k-fold [verify].
- A ViT/CoAtNet study on PSYKOSE + DEPRESJON uses a subject-wise three-fold split (arXiv 2512.00103).
- An OSF preprint claims improved HYPERAKTIV performance, which your chance-level finding directly counters.

**ICC and optimism**
- Simulation already shows naive-CV optimism rising with ICC and with fewer clusters (medRxiv 2026.05.27.26354222 [verify]; Karim & Hossain, arXiv 2607.10634).
- A bias-corrected CV estimator for correlated data exists (Rabinowicz & Rosset, JASA 2022; Yuval & Rosset, AISTATS 2025).
- **What is not published:** linking a *measured* re-identification accuracy to CV inflation, and forecasting it before the leaky run. Na et al. (JAMA Netw Open 2018) and WristPrint (CCS 2021) measure re-identification as a *privacy* risk, not as a validity forecast. Chaibub Neto et al. (npj Digit Med 2019) test for identity confounding but do not forecast its size.

**DAIC-WOZ**
- Interviewer-prompt shortcut, text only, dev set: Burdisso et al. 2024.
- Interviewer effects across three corpora: Watawana et al., LREC 2026.
- Speaker leakage in speech, retrospective: Yeh et al. 2026.
- Leakage in PHQ-8 regression; leak-free models worse than a mean predictor: Danylenko & Unold, *Appl Sci* 2026.
- Leakage in 48 % of 25 audio studies: Sha et al. 2025/26.
- CV-vs-test rank instability: Ishikawa & Duke, arXiv 2605.23977.
- Gender bias: Bailey & Plumbley 2021.
- Calibration plus decision curves, internal only: Frontiers in Psychiatry 2025.
- **Not found:**
  - the DAIC-WOZ/E-DAIC participant overlap treated as a leakage hazard (E-DAIC re-uses IDs 300–492);
  - calibration or decision curves under cross-corpus transport;
  - a prospective, cross-modal forecast of segment-vs-participant inflation;
  - a multiverse analysis on DAIC-WOZ.

**Multiverse and specification curves.** Done for mobile sensing of sleep and mood (Niemeijer et al., JMIR 2022), but not for psychiatric actigraphy classification or DAIC-WOZ.

## 4. The reframed contribution (one sentence each)

1. **A label-free forecast of validation optimism.**
   - A participant re-identification probe, run on the same record-wise folds, plus the identity-mixture law (inflation ≈ (1 − AUC_honest)·π(2 − π), with π shrunk by a fitted λ).
   - It forecasts how much record-wise evaluation will inflate a result before any leaky model is fitted.
   - It is frozen on one modality and validated prospectively on three others.
2. **Two transport hazards specific to the field's benchmarks.**
   - The DEPRESJON/PSYKOSE shared controls, and the DAIC-WOZ/E-DAIC shared participants.
   - Their contamination is quantified (clean vs contaminated arms).
3. **The full price of evaluation choices.**
   - Multiverse variance decomposition and the best-of-multiverse optimism (E8).
   - Leaky-tuning and winner's-curse optimism (E11).
   - Dev-set reuse on DAIC-WOZ (E9).
4. **What survives honest evaluation, and whether it is useful.**
   - Honest, tuned, participant-level baselines with calibration.
   - Decision curves at realistic prevalence and sample-size requirements (E10, E12).

## 5. Sources (verify before citing)

- **Leakage and identity**
  - Saeb et al., GigaScience 2017, doi 10.1093/gigascience/gix019
  - Little et al., GigaScience 2017, doi 10.1093/gigascience/gix020
  - Kapoor & Narayanan, Patterns 2023, doi 10.1016/j.patter.2023.100804
  - Chaibub Neto et al., npj Digit Med 2019, doi 10.1038/s41746-019-0178-x
  - Rosenblatt et al., Nat Commun 2024, doi 10.1038/s41467-024-46150-w
  - Tougui et al., Healthc Inform Res 2021, doi 10.4258/hir.2021.27.3.189
  - Karbalaie et al., JMIR AI 2026;5:e87728
  - Na et al., JAMA Netw Open 2018, doi 10.1001/jamanetworkopen.2018.6040
  - Saleheen et al. (WristPrint), ACM CCS 2021, doi 10.1145/3460120.3484799
  - Rabinowicz & Rosset, JASA 2022, doi 10.1080/01621459.2020.1801451
- **ICC and optimism**
  - medRxiv 10.64898/2026.05.27.26354222 [verify]
  - Karim & Hossain, arXiv 2607.10634 [verify]
- **DAIC-WOZ**
  - Burdisso et al., ClinicalNLP 2024, arXiv 2404.14463
  - Watawana et al., LREC 2026, arXiv 2603.24651 [verify]
  - Yeh et al., arXiv 2604.14354 [verify]
  - Danylenko & Unold, Appl Sci 2026;16(1):422, doi 10.3390/app16010422 [verify]
  - Sha et al., engrXiv doi 10.31224/8100 [verify]
  - Ishikawa & Duke, arXiv 2605.23977 [verify]
  - Bailey & Plumbley, EUSIPCO 2021, arXiv 2010.15120
  - Ringeval et al. (AVEC 2019), arXiv 1907.11510
- **Multiverse, decision analysis and sample size**
  - Steegen et al. 2016; Simonsohn et al., Nat Hum Behav 2020; Dafflon et al., Nat Commun 2022
  - Riley et al., BMC Med 2023 (multiverse of madness)
  - Niemeijer et al., JMIR 2022
  - Vickers & Elkin 2006; Vickers, Van Calster & Steyerberg, BMJ 2016
  - Riley et al., BMJ 2020;368:m441; Riley et al., BMJ 2024;384:e074821
  - van der Ploeg et al., BMC Med Res Methodol 2014
  - Varoquaux, NeuroImage 2018
- **External actigraphy**
  - NHANES 2005–06 (PAXRAW_D + DPQ_D, open); NHANES 2011–14 (PAXMIN_G/H + DPQ_G/H, open)
  - Price et al., Psychiatry Res 2024;332:115693 [verify]
  - Ruan et al. (PAT), arXiv 2411.15240
