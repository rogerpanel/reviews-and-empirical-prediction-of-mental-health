# Code and results for "Predicting how much validation leakage inflates mental-health models: a label-free identity-leakage law"

Anonymised package for peer review. It contains the analysis code, the configuration of every experiment,
the registration hashes of the prospective test, and the aggregate results from which every number, table
and figure of the manuscript is generated. It contains no raw data and no participant-level data.

## Contents

| Path | Contents |
|---|---|
| `src/mlmh/` | Analysis package: loaders, windowing, features, splitters, models, metrics, experiments |
| `src/mlmh/evaluation/identity.py` | Re-identification probe, ICC(1) and the identity-mixture law |
| `configs/` | One configuration file per experiment (E1 to E12) |
| `colab/` | Scripts and notebook that fetch the data and run all experiments in three parts (fit, forecast, verify) |
| `registration/` | SHA-256 hashes of the frozen law and of the forecasts, and copies of both files |
| `results/real/` | Aggregate results of the run reported in the manuscript, with the run manifest and environment |
| `paper/jbi/build.py` | Regenerates every table, figure and in-text number from `results/real/` |
| `tests/` | Unit and end-to-end tests, including tests that no participant crosses a participant-wise split |

## Check the manuscript's numbers (about one minute, no data needed)

```bash
pip install -e .
```

```bash
python paper/jbi/build.py
```

This rewrites `paper/jbi/numbers.json`, `paper/jbi/tables/` and `paper/jbi/figures/` from the result files.

## Check the registration

```bash
sha256sum results/real/E7/law_frozen.json results/real/E7/forecasts.csv
```

Compare with `registration/E7_freeze.sha256` and `registration/E7_forecast.sha256`.

## Run the tests (synthetic data, no download)

```bash
pytest -q
```

## Re-run the experiments

The actigraphy datasets (DEPRESJON, PSYKOSE, HYPERAKTIV, OBF-Psychiatric) are public. DAIC-WOZ requires a
signed licence from its provider and is not redistributed here in any form. With the data in place:

```bash
python colab/run_all.py --profile standard --until freeze
```

```bash
python colab/run_all.py --profile standard --until forecast
```

```bash
python colab/run_all.py --profile standard --registered
```

The third command fits the record-wise DAIC-WOZ models and refuses to run the verification stage without
the `--registered` flag. The run reported in the manuscript took about one working day on one T4 GPU and
8 CPU cores.
