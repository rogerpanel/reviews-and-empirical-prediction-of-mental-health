"""Entry point: python -m mlmh <command> [args]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import experiments as ex


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mlmh", description="ML for mental health: leakage / external validation / calibration experiments")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth", help="generate the synthetic fixture under data/synthetic/")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--days", type=int, default=8)
    s.add_argument("--scale", type=float, default=1.0, help="fraction of the real cohort sizes to simulate")

    v = sub.add_parser("verify-data", help="check the on-disk layout of each dataset and print what was recognised")
    v.add_argument("--config", default="configs/base.yaml")
    v.add_argument("--synthetic", action="store_true")

    pr = sub.add_parser("prepare", help="load, window, featurise and cache every cohort")
    pr.add_argument("--config", default="configs/base.yaml")
    pr.add_argument("--synthetic", action="store_true")
    pr.add_argument("--cohorts", nargs="*")

    r = sub.add_parser("run", help="run an experiment config (E1/E2/E3)")
    r.add_argument("config")
    r.add_argument("--synthetic", action="store_true")
    r.add_argument("--seeds", type=int, nargs="*", help="override seeds")
    r.add_argument("--models", nargs="*", help="override models")
    r.add_argument("--n-boot", type=int, help="override bootstrap replicates")
    r.add_argument("--stage", help="E7 only: fit | forecast | verify | all")
    r.add_argument("--cohorts", nargs="*", help="override cohorts")

    rt = sub.add_parser("retable", help="re-emit E1/E2 LaTeX tables from stored results with seed-averaged point estimates")
    rt.add_argument("--config", default="configs/base.yaml")
    rt.add_argument("--synthetic", action="store_true")

    dp = sub.add_parser("daic-prepare", help="window + featurise DAIC-WOZ or E-DAIC sessions (zips or folders) into data/processed")
    dp.add_argument("--root", required=True, help="folder holding XXX_P.zip (or XXX_P/) and the split CSVs")
    dp.add_argument("--corpus", default="daicwoz", choices=["daicwoz", "edaic"])
    dp.add_argument("--chunk-utterances", type=int, default=None, help="fixed participant-utterance chunks instead of Ellie exchanges (use 5 for the DAIC->E-DAIC transport view)")
    dp.add_argument("--keep-known-issues", action="store_true", help="do not exclude the catalogued defective sessions")
    dp.add_argument("--label-rule", default="score_ge_10", choices=["score_ge_10", "official"])
    dp.add_argument("--suffix", default="", help="appended to the corpus name of the written views, e.g. _chunk")
    dp.add_argument("--synthetic", action="store_true")

    de = sub.add_parser("daic-embed", help="frozen sentence-embedding view of DAIC-WOZ (needs sentence-transformers; uses GPU if present)")
    de.add_argument("--root", required=True)
    de.add_argument("--corpus", default="daicwoz")
    de.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    de.add_argument("--synthetic", action="store_true")

    ds_ = sub.add_parser("daic-synth", help="write a tiny synthetic DAIC-WOZ-shaped corpus under data/synthetic/daicwoz")
    ds_.add_argument("--n", type=int, default=40)

    t = sub.add_parser("tripod", help="write the TRIPOD+AI self-audit from run manifests")
    t.add_argument("--synthetic", action="store_true")

    a = p.parse_args(argv)
    root = ex.ROOT
    if a.cmd == "synth":
        from .data.synthetic import generate

        paths = generate(root / "data" / "synthetic", seed=a.seed, n_days=a.days, scale=a.scale)
        for k, v_ in paths.items():
            print(f"[synth] {k}: {v_}")
        return 0

    if a.cmd == "daic-synth":
        from .data.synthetic_daic import generate_daic

        print(f"[daic-synth] {generate_daic(root / 'data' / 'synthetic' / 'daicwoz', n_sessions=a.n)}")
        return 0
    if a.cmd == "daic-embed":
        from .data.daic_embed import prepare_embeddings

        prepare_embeddings(Path(a.root), ex.processed_dir({"synthetic": a.synthetic, "processed_dir": "data/processed"}), corpus=a.corpus, model_name=a.model)
        return 0
    if a.cmd == "daic-prepare":
        from .data.daicwoz import prepare_daic

        cfg = {"synthetic": a.synthetic, "processed_dir": "data/processed"}
        prepare_daic(Path(a.root), ex.processed_dir(cfg), corpus=a.corpus + a.suffix, exclude_known_issues=not a.keep_known_issues,
                     chunk_utterances=a.chunk_utterances, label_rule=a.label_rule)
        return 0

    cfg = ex.load_config(root / a.config) if a.cmd != "tripod" else {}
    if getattr(a, "synthetic", False):
        cfg["synthetic"] = True

    if a.cmd == "verify-data":
        from .data.loaders import load_cohort

        droot = ex.data_root(cfg)
        ok = True
        for name in cfg["cohorts"]:
            croot = ex.ROOT / cfg["cohort_roots"][name] if name in cfg.get("cohort_roots", {}) and not cfg.get("synthetic") else droot / name
            if not croot.exists():
                print(f"[verify] {name}: MISSING at {croot}")
                ok = False
                continue
            try:
                minutes, subjects = load_cohort(name, croot, **cfg.get("loader_kwargs", {}).get(name, {}))
                print(f"[verify] {name}: OK  subjects={len(subjects)} cases={int(subjects['label'].sum())} minutes={len(minutes)}  files={subjects['source_file'].nunique()}")
                print(f"          groups: {subjects['group'].value_counts().to_dict()}")
                print(f"          span: {minutes['timestamp'].min()} -> {minutes['timestamp'].max()}")
            except Exception as e:  # noqa: BLE001
                ok = False
                print(f"[verify] {name}: FAILED -- {type(e).__name__}: {e}")
        return 0 if ok else 1

    if a.cmd == "retable":
        ex.retable(cfg)
        return 0

    if a.cmd == "prepare":
        ex.prepare(cfg, cohorts=a.cohorts)
        return 0

    if a.cmd == "run":
        if a.seeds:
            cfg["seeds"] = a.seeds
        if a.models:
            cfg["models"] = a.models
        if a.n_boot:
            cfg["n_boot"] = a.n_boot
        if a.stage:
            cfg["stage"] = a.stage
        if a.cohorts:
            cfg["cohorts"] = a.cohorts
        exp = cfg.get("experiment")
        from . import experiments_ext as x2
        from . import extras

        runner = {"E1": ex.run_e1, "E2": ex.run_e2, "E3": ex.run_e3, "E4": extras.run_e4, "E5": extras.run_e5, "E6": extras.run_e6, "cohort_table": extras.cohort_table,
                  "E7": x2.run_e7, "E8": x2.run_e8, "E9": x2.run_e9, "E10": x2.run_e10, "E11": x2.run_e11, "E12": x2.run_e12}.get(exp)
        if runner is None:
            print(f"config has no recognised 'experiment' key (got {exp!r})", file=sys.stderr)
            return 2
        runner(cfg)
        return 0

    if a.cmd == "tripod":
        from .reporting.tripod import self_audit

        rdir = root / "results" / ("synthetic" if a.synthetic else "real")
        out = self_audit(rdir, root / "results" / ("synthetic" if a.synthetic else "real") / "tripod_ai_self_audit.md")
        print(f"[tripod] wrote {out}")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
