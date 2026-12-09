# Venue strategy: Q1, hybrid (free subscription route), decision within 4–5 months

*Checked 2026-12-09 from search-engine snapshots of the journals' own "Insights" and statistics pages.
Direct page fetches were blocked from this session, and different snapshots of the same page sometimes
disagree; the table gives the ranges. **Before submitting, re-open the live Insights page and the 2025 JCR
entry for your chosen journal.** Elsevier hybrid journals charge nothing on the subscription route. IEEE
journals charge mandatory overlength fees.*

## Short answer

| Rank | Journal | Why | Speed (journal's own median figures) | Length / type | Free route |
|---|---|---|---|---|---|
| **1** | **Journal of Biomedical Informatics** (Elsevier) | A methods-first informatics journal; the identity-leakage law plus a cross-modal prospective test is exactly a "methodological contribution with empirical validation"; no leakage-forecast paper there yet | ~2 d to first decision; ~140 d submission→acceptance; ~4 d acceptance→online (third-party PubMed median 146 d) | **Research Paper, ~6,000 words**, 300-word abstract; Introduction / Related work / Methods / Results / Discussion / Conclusion | Yes (hybrid). **Q1 status for 2025 must be verified**: one 2026 listing put JBI at Q2 |
| **2** | **Journal of Clinical Epidemiology** (Elsevier) | The home of PROBAST/TRIPOD methodology; direct precedents (Christodoulou 2019; Andaur Navarro 2023 on ML conduct and spin); a 2026 JCE piece warns about CV leakage | ~7 d to first decision; ~122–128 d to acceptance | **Original Article, 3,000 words**, 350-word abstract, ≤5 figures + ≤5 tables, reporting checklist appended (TRIPOD+AI) | Yes; Q1 Health Care Sciences & Services |
| **3** | **International Journal of Medical Informatics** (Elsevier) | Fastest realistic Q1; publishes PROBAST-based appraisals | ~1–3 d to first decision; ~98–135 d to acceptance; ~3–4 d to online (third-party 2025 median 105 d) | Original article, **3,000 words**, 300-word abstract, a 2–4 bullet "summary table" | Yes; **Q1 Health Informatics confirmed (Scimago 2025)** |
| Alt. | Journal of Affective Disorders (Elsevier) | A psychiatry audience, if framed clinically around depression detection (actigraphy + DAIC-WOZ) with decision curves up front | ~17–21 d to first decision; ~136–157 d to acceptance | Research paper | Yes; verify Q1 |
| Avoid | IEEE JBHI | Good fit, but mandatory overlength charges above 8 pages ($250/page for pp. 9–10, $350 from p. 11) break the no-fee requirement unless the paper is cut to 8 pages | ~2.5 months to first decision (FAQ) | 8 pages free | Conditional |
| Avoid | IEEE Trans. Affective Computing | Excellent DAIC-WOZ readership, but slow (~4 months to first decision, by author reports) and $220/page beyond 12 pages | — | — | Conditional |
| Exclude | Psychological Medicine (gold OA since 2025), Artificial Intelligence Review (gold OA since 2024), npj Digital Medicine, JMIR family | Mandatory APCs | — | — | No |
| Too slow | Biomedical Signal Processing & Control (~193–203 d to acceptance), Expert Systems with Applications (~147–187 d), Knowledge-Based Systems (~155–165 d) | — | — | — | — |

**Realistic timing.** Median submission-to-acceptance at these journals is about 3.5–5 months, plus a few
days to online publication. Publication within 4–5 months happens only if the first round returns at most
minor revisions. The revision plan below is designed to minimise the chance of a major revision. If
speed outranks length, choose **IJMI or JCE** and compress the paper to 3,000 words, moving E5, E6, E8 and
the full DAIC tables to the supplement.

**Pre-submission timeline with the Colab route** (counted from the day you open the notebook):

| Day | Step |
|---|---|
| 0 | `quick` profile smoke run on Colab (about 30 min), then the `standard` run Parts A and B |
| 0–1 | Register the E7 freeze and forecast files (GitHub commit or OSF), then run Part C and download `mlmh_outputs_*.zip` |
| 1–7 | Claude compiles the results into the manuscript and supplement; you check the numbers against `MANIFEST.txt` |
| 7–14 | Co-author read, PRISMA/κ fixes for the evidence audit (L3), anonymisation if double-blind (L11), cover letter |
| ~14 | Submit; the journal clock (3.5–5 months to acceptance) starts here |

## Recommendation

**Submit to the Journal of Biomedical Informatics first**, provided its 2025 JCR quartile is Q1 when you
check. It is the only fast Q1 candidate whose word limit holds the integrated story. If JBI's 2025
quartile is Q2, swap ranks 1 and 3: submit a 3,000-word version to IJMI, with JCE as the fallback.

### Framing for JBI

**Title (suggested).** *Forecasting validation optimism in machine-learning prediction of mental disorders
from repeated measures: a label-free identity-leakage law validated across actigraphy and clinical
interviews.*

**Structure (about 6,000 words)**
1. **Introduction.** The leakage problem is known. What is missing is a way to know how much a given
   design inflates a given dataset *before* trusting the number. State three contributions.
2. **Related work.**
   - Leakage studies: Saeb; Kapoor & Narayanan; Rosenblatt; Karbalaie; Yeh; Danylenko.
   - ICC and optimism simulations: medRxiv 2026; Rabinowicz & Rosset.
   - Re-identification as a privacy risk: Na 2018; WristPrint.
   - Identity confounding: Chaibub Neto.
   - DAIC-WOZ validity: Burdisso; Watawana; Ishikawa & Duke.
3. **Methods.**
   - 3.1 Identity-mixture law and probe (derivation; λ).
   - 3.2 Prospective protocol (freeze, forecast, verify; hashes, commit timestamps, OSF).
   - 3.3 Data: actigraphy cohorts, DAIC-WOZ, E-DAIC.
   - 3.4 Honest evaluation: participant-level, nested tuning, calibration, decision curves.
   - 3.5 Multiverse.
   - 3.6 Statistics.
4. **Results.**
   - 4.1 Development fit: synthetic plus actigraphy (E1 becomes evidence here).
   - 4.2 Prospective test on DAIC-WOZ views (E7).
   - 4.3 What drives reported performance (E8, E11, dev reuse).
   - 4.4 Transport hazards: shared controls; DAIC-WOZ/E-DAIC overlap (E2, E9).
   - 4.5 Honest utility and sample size (E10, E12).
5. **Discussion.** A practical rule ("report π with any repeated-measures result"), limitations, and a
   reporting checklist.
6. **Conclusion.**

**Part I (the 28-study appraisal).** Becomes a half-page "motivating audit" with one figure (claims vs
bands). The verified extraction table goes to the supplement. Drop "systematic" unless you complete
PRISMA properly with full texts and κ.

**Abstract.** Structured: Objective / Methods / Results / Conclusion, ≤ 300 words. The headline number is
the prospective forecast error (RMSE of the forecast vs observed inflation on DAIC-WOZ).

**Highlights.** 3–5 bullets, ≤ 85 characters each.

**Supplement**
- TRIPOD+AI checklist (all 27 items)
- PROBAST+AI summary
- Code availability: repository + Zenodo DOI
- DAIC-WOZ licence statement: derived features are not shared; the code reproduces them from the official
  release

### What would get the paper desk-rejected again (avoid)

- Leading with "leakage inflates performance". It is known. Lead with the forecast.
- More than about 6 main tables. The rejected version had 15.
- Calling Part I systematic while it rests on abstracts.
- Code links that point to a different repository from the one the manifests reference
  (`rogerpanel/cv/...` vs this repository).
- A public repository with author names during double-blind review. JBI is single-blind; check before
  submitting elsewhere.

## Cover-letter skeleton (JBI)

> We submit "…" as a Research Paper. Evaluation designs that let a participant's data appear on both sides
> of a train/test split are known to inflate the performance of machine-learning models of mental
> disorders, but authors, reviewers and editors currently have no way to tell, for a given dataset and
> model, how large that inflation is. We propose a label-free participant re-identification probe and an
> identity-mixture law that forecasts it, fitted on wrist-actigraphy cohorts and then tested prospectively,
> with forecasts time-stamped before the leaky analyses were run, on clinical-interview data (DAIC-WOZ
> text, voice, face and interviewer views). We also identify and quantify two transport hazards in the
> field's benchmarks (the shared control group of DEPRESJON and PSYKOSE, and the participants shared by
> DAIC-WOZ and E-DAIC) and report honest, tuned, calibrated participant-level baselines with decision
> curves at screening prevalence. All code is public; derived DAIC-WOZ data are not redistributed, in line
> with its licence. The manuscript has not been published or submitted elsewhere; an earlier, substantially
> different version focused on the actigraphy audit was declined by *Artificial Intelligence in Medicine*.
> We choose the subscription (non-open-access) route.
