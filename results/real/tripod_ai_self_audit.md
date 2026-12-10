# TRIPOD+AI self-audit (auto-generated)

Runs found: 14
- `E1` git=966cd8b1 dirty=True config=7ce9b8eeada6fc28 seeds=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9] synthetic=False
- `E10` git=04cca49b dirty=True config=d4b95b3f96936844 seeds=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9] synthetic=False
- `E11` git=04cca49b dirty=True config=f31f8d207e8cf3a8 seeds=[0, 1, 2] synthetic=False
- `E12` git=04cca49b dirty=True config=cec72fd702c3c0d5 seeds=[0, 1, 2, 3, 4] synthetic=False
- `E1_cnn` git=966cd8b1 dirty=True config=9a75fd82aaccbc07 seeds=[0, 1, 2, 3, 4] synthetic=False
- `E1_daic` git=04cca49b dirty=True config=90f6223cfdbf23de seeds=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9] synthetic=False
- `E2` git=966cd8b1 dirty=True config=e6acd00132b20591 seeds=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9] synthetic=False
- `E3` git=966cd8b1 dirty=True config=9acc61ad71a79231 seeds=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9] synthetic=False
- `E4` git=966cd8b1 dirty=True config=561c730d8ad7114b seeds=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9] synthetic=False
- `E5` git=966cd8b1 dirty=True config=20143a94712db955 seeds=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9] synthetic=False
- `E6` git=966cd8b1 dirty=True config=09de435d8ac1905a seeds=[0, 1, 2, 3, 4] synthetic=False
- `E7` git=42f34ba1 dirty=True config=47340db577744af6 seeds=[0, 1, 2] synthetic=False
- `E8` git=04cca49b dirty=True config=40d6649d410d81a2 seeds=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9] synthetic=False
- `E9` git=04cca49b dirty=True config=1ade8ecf3b00c739 seeds=[0, 1, 2, 3, 4] synthetic=False

| Item | Requirement | Status | Where satisfied |
|---|---|---|---|
| 1 | Title identifies development/validation of a prediction model, target population, outcome | MANUAL: write in manuscript | Title |
| 2 | Abstract reports objective, data, population, outcome, predictors, sample size, model, performance | MANUAL: write in manuscript | Abstract |
| 3a | Background and rationale | MANUAL: write in manuscript | Introduction |
| 3b | Objectives incl. development/validation | MANUAL: write in manuscript | Introduction |
| 4a | Data source described | satisfied by code/manifest | Methods: data (cohort loaders, data/README.md) |
| 4b | Study dates | MANUAL: write in manuscript | Methods: data (dataset publication dates) |
| 5a | Setting, eligibility, recruitment | MANUAL: write in manuscript | Methods: data (source publications) |
| 5b | Treatments received | MANUAL: write in manuscript | Methods: data |
| 6 | Outcome definition and timing | satisfied by code/manifest | Methods: label = diagnostic group (subjects table) |
| 7 | Predictors defined incl. measurement | satisfied by code/manifest | Methods: features (src/mlmh/features/actigraphy.py) |
| 8 | Sample size justified, EPV stated | satisfied by code/manifest | Results: n_subjects / n_windows per cohort, EPV in tables |
| 9 | Missing data handling | satisfied by code/manifest | Median imputation inside pipeline; window validity threshold |
| 10a | Pre-processing | satisfied by code/manifest | Pipeline steps in manifest config |
| 10b | Model types and rationale | satisfied by code/manifest | Model registry |
| 10c | Hyperparameter tuning | satisfied by code/manifest | Fixed a priori; no tuning (registry docstring) |
| 10d | Internal validation (CV scheme, repeats, seeds) | satisfied by code/manifest | Splitter + seeds in manifest |
| 10e | External validation method | satisfied by code/manifest | E2 runner |
| 11 | Class imbalance handling; resampling inside folds | satisfied by code/manifest | resample setting in manifest; imblearn Pipeline |
| 12 | Performance measures incl. discrimination AND calibration | satisfied by code/manifest | metrics.py |
| 13 | Model updating / recalibration | MANUAL: write in manuscript | Discussion (none performed unless E3 recalibration arm run) |
| 14 | Fairness / subgroup performance | MANUAL: write in manuscript | Sex-stratified analysis where sex is available |
| 15 | Interpretability methods | MANUAL: write in manuscript | Not a study aim; state so |
| 16 | Funding | MANUAL: write in manuscript | Declarations |
| 17 | Conflicts of interest | MANUAL: write in manuscript | Declarations |
| 18 | Protocol / registration | MANUAL: write in manuscript | OSF pre-registration of E1-E3 recommended |
| 19 | Data availability | satisfied by code/manifest | data/README.md: sources, terms, checksums |
| 20 | Code availability | satisfied by code/manifest | This repository; git SHA in manifest |
| 21 | Participant flow | satisfied by code/manifest | Windows retained per subject (prepare step log) |
| 22 | Participant characteristics incl. prevalence | satisfied by code/manifest | Cohort table |
| 23 | Full model specification | satisfied by code/manifest | Pipelines + registry, seeds recorded |
| 24 | Performance with uncertainty intervals | satisfied by code/manifest | Subject-level BCa bootstrap CIs |
| 25 | Subgroup / fairness results | MANUAL: write in manuscript | Results |
| 26 | Limitations | MANUAL: write in manuscript | Discussion |
| 27 | Interpretation and implications | MANUAL: write in manuscript | Discussion |
