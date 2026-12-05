"""Command-line interface.

    baseball-gnn fetch                  download raw season stats
    baseball-gnn preprocess             build node/edge CSVs
    baseball-gnn train [options]        train a model into runs/<name>/
    baseball-gnn test [--run DIR]       evaluate a trained run (default: latest)
    baseball-gnn pipeline [options]     train then test (optionally fetch + preprocess first)
    baseball-gnn compare [RUN ...]      compare tested runs against the baseline
    baseball-gnn feature-pca [options]  PCA of batter features vs next-season OBP

`python -m baseball_gnn ...` works the same way.
"""
import argparse
from pathlib import Path

from baseball_gnn.run_config import load_config


def _add_config_args(p):
    """Options shared by train and pipeline: a config file plus per-value overrides."""
    p.add_argument("--config", type=Path, help="TOML config file (default: configs/default.toml)")
    p.add_argument("--name", help="run directory name under runs/ (default: timestamp)")
    p.add_argument("--seeds", type=int, nargs="+", metavar="SEED",
                   help="run once per seed, as runs/<name>-s<seed>/ (overrides --seed)")
    g = p.add_argument_group("config overrides")
    g.add_argument("--seed", type=int)
    g.add_argument("--epochs", type=int)
    g.add_argument("--lr", type=float)
    g.add_argument("--hidden", type=int)
    g.add_argument("--embed-dim", type=int, help="0 disables per-player embeddings")
    g.add_argument("--num-layers", type=int, help="graph conv layers; 0 = MLP on batter features")
    g.add_argument("--dropout", type=float)
    g.add_argument("--weight-decay", type=float)
    g.add_argument("--patience", type=int, help="early-stopping patience in epochs; 0 = off")
    g.add_argument("--clip-z", type=float, help="clip standardized features to +/- this; 0 = off")
    g.add_argument("--all-seasons", action=argparse.BooleanOptionalAction, default=None,
                   help="label every training season (one graph per season)")
    g.add_argument("--edge-season", choices=["next", "current"],
                   help="matchups for a season-s graph: next = season s+1 (legacy), current = season s")
    g.add_argument("--edge-weight", choices=["none", "pa"], help="weight neighbors by plate appearances")
    g.add_argument("--residual-on", choices=["none", "ridge"],
                   help="ridge: learn a correction on top of the ridge reference prediction")
    g.add_argument("--device", choices=["auto", "cpu", "cuda"])
    g.add_argument("--train-seasons", nargs="+", metavar="YEAR")
    g.add_argument("--val-season")
    g.add_argument("--test-season")
    g.add_argument("--current-obp", action=argparse.BooleanOptionalAction, default=None,
                   help="include this season's OBP as a batter feature")
    g.add_argument("--per-pa-rates", action=argparse.BooleanOptionalAction, default=None,
                   help="convert batter counting stats to per-PA rates")


def _build_config(args):
    cfg = load_config(args.config)
    overrides = {
        ("seed",): args.seed,
        ("training", "epochs"): args.epochs,
        ("training", "lr"): args.lr,
        ("data", "edge_season"): getattr(args, "edge_season", None),
        ("data", "edge_weight"): getattr(args, "edge_weight", None),
        ("training", "device"): args.device,
        ("model", "hidden"): args.hidden,
        ("model", "embed_dim"): args.embed_dim,
        ("model", "num_layers"): args.num_layers,
        ("model", "dropout"): args.dropout,
        ("model", "residual_on"): getattr(args, "residual_on", None),
        ("training", "weight_decay"): args.weight_decay,
        ("training", "patience"): args.patience,
        ("data", "label_all_train_seasons"): args.all_seasons,
        ("data", "clip_z"): args.clip_z,
        ("data", "train_seasons"): args.train_seasons,
        ("data", "val_season"): args.val_season,
        ("data", "test_season"): args.test_season,
        ("features", "include_current_obp"): args.current_obp,
        ("features", "per_pa_rates"): args.per_pa_rates,
    }
    for keys, value in overrides.items():
        if value is None:
            continue
        target = cfg
        for k in keys[:-1]:
            target = getattr(target, k)
        setattr(target, keys[-1], value)
    return cfg


def _pool_kwargs(args):
    """Player-pool minimums given on the command line (unset ones fall back to config.MIN_PA / MIN_IP)."""
    return {k: getattr(args, k) for k in ("min_pa", "min_ip") if getattr(args, k, None) is not None}


def _add_pool_args(p):
    p.add_argument("--min-pa", type=int, help="player pool: minimum batter PA (default: config.MIN_PA)")
    p.add_argument("--min-ip", type=float, help="player pool: minimum pitcher IP (default: config.MIN_IP)")


def cmd_fetch(args):
    from baseball_gnn.data.fetch import main
    main(**_pool_kwargs(args))


def cmd_preprocess(args):
    from baseball_gnn.data.preprocessing import main
    main(**_pool_kwargs(args))


def _seed_runs(args):
    """(config, run name) pairs: one per --seeds value, or just the single configured run."""
    cfg = _build_config(args)
    if not args.seeds:
        return [(cfg, args.name)]
    import copy
    from datetime import datetime
    name = args.name or datetime.now().strftime("%Y%m%d-%H%M%S")
    runs = []
    for seed in args.seeds:
        c = copy.deepcopy(cfg)
        c.seed = seed
        runs.append((c, f"{name}-s{seed}"))
    return runs


def cmd_train(args):
    from baseball_gnn.pipeline import train
    for cfg, name in _seed_runs(args):
        train(cfg, run_name=name)


def cmd_test(args):
    from baseball_gnn.pipeline import test
    test(args.run, show=args.show)


def cmd_pipeline(args):
    from baseball_gnn.pipeline import test, train
    runs = _seed_runs(args)
    if args.with_data:
        cmd_fetch(args)
        cmd_preprocess(args)
    run_dirs = []
    for cfg, name in runs:
        run_dirs.append(train(cfg, run_name=name))
        test(run_dirs[-1], show=args.show)
    if len(run_dirs) > 1:
        cmd_compare(argparse.Namespace(runs=run_dirs, out=None))


def cmd_compare(args):
    import pandas as pd
    from baseball_gnn.pipeline import compare
    per_run, by_variant = compare(args.runs or None)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.5f}".format):
        print("Per run:")
        print(per_run.to_string(index=False))
        print()
        print("By variant (runs that differ only in seed are grouped; beats_* = seeds that beat it):")
        print(by_variant.drop(columns=[c for c in by_variant.columns
                                       if "_ci_" in c or c.startswith("diff_vs") or c == "boot_seeds"])
              .to_string(index=False))
        print()
        print("Paired bootstrap vs references, pooled over each variant's seeds "
              "(diff = model MSE - reference MSE; negative = model better):")
        for _, r in by_variant.iterrows():
            parts = []
            for ref in ("linear", "ridge"):
                if pd.isna(r[f"diff_vs_{ref}"]):
                    parts.append(f"{ref}: n/a (no predictions_test.csv; re-test)")
                else:
                    mark = "  significant" if r[f"sig_beats_{ref}"] else ""
                    parts.append(f"{ref}: {r[f'diff_vs_{ref}']:+.5f} "
                                 f"[{r[f'{ref}_ci_low']:+.5f}, {r[f'{ref}_ci_high']:+.5f}]{mark}")
            print(f"  {r['name']} ({r['boot_seeds']} of {r['seeds']} seeds)  " + "   ".join(parts))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        per_run.to_csv(args.out, index=False)
        by_variant.to_csv(args.out.with_name(args.out.stem + "_by_variant.csv"), index=False)
        print(f"Saved {args.out} and its _by_variant.csv")


def cmd_rolling(args):
    from baseball_gnn.pipeline import rolling
    if not args.name:
        raise SystemExit("rolling needs --name")
    rolling(_build_config(args), args.test_seasons, args.seeds or [_build_config(args).seed], args.name,
            first_season=args.first_season)
    cmd_rolling_compare(argparse.Namespace(names=[args.name], out=None))


def cmd_rolling_compare(args):
    import pandas as pd
    from baseball_gnn.pipeline import rolling_compare
    per_fold, pooled, pairwise = rolling_compare(args.names)
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.5f}".format):
        print("Per test season (diff_vs_ridge CI over that season's batters and seeds):")
        print(per_fold.to_string(index=False))
        print()
        print("Pooled over test seasons (bootstrap resamples batters within each season, and seeds):")
        for _, r in pooled.iterrows():
            parts = [f"{ref}: {r[f'diff_vs_{ref}']:+.5f} [{r[f'{ref}_ci_low']:+.5f}, {r[f'{ref}_ci_high']:+.5f}]"
                     + ("  significant" if r[f"sig_beats_{ref}"] else "") for ref in ("linear", "ridge")]
            print(f"  {r['name']}  n={r['n']}  seeds={r['seeds']}  MSE {r['mse']:.5f} "
                  f"(linear {r['linear_mse']:.5f}, ridge {r['ridge_mse']:.5f})   " + "   ".join(parts))
        if len(pairwise):
            print()
            print("Pairwise (diff = first model MSE - other model MSE):")
            for _, r in pairwise.iterrows():
                print(f"  {r['model']} vs {r['vs']}: {r['diff']:+.5f} [{r['ci_low']:+.5f}, {r['ci_high']:+.5f}]"
                      + ("  significant" if r["significant"] else ""))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        for label, df in (("per_fold", per_fold), ("pooled", pooled), ("pairwise", pairwise)):
            df.to_csv(args.out.with_name(f"{args.out.stem}_{label}.csv"), index=False)
        print(f"Saved {args.out.stem}_{{per_fold,pooled,pairwise}}.csv to {args.out.parent}")


def cmd_feature_pca(args):
    from baseball_gnn.feature_analysis import analyze
    from baseball_gnn.paths import ANALYSIS_DIR
    seasons = args.seasons or load_config(args.config).data.train_seasons
    out_dir = args.out_dir or ANALYSIS_DIR / "feature_pca"
    res = analyze(seasons, out_dir, top_n=args.top_n, n_pcs_plot=args.n_pcs)
    print(f"Samples: {res['n_samples']} batter-seasons from {', '.join(res['seasons'])}")
    print(f"PCs for 80% / 90% variance: {res['pcs_for_80pct_variance']} / {res['pcs_for_90pct_variance']}")
    print(f"PCs significantly correlated with next-season OBP: {', '.join(res['significant_pcs']) or 'none'}")
    print("Most OBP-correlated PCs: " + ", ".join(f"{pc} (r={r})" for pc, r in res["most_target_correlated_pcs"].items()))
    print("Top features by |r|: " + ", ".join(f"{f} ({r:+})" for f, r in list(res["top_features_by_abs_r"].items())[:8]))
    print(f"Reference: current-season OBP r = {res['current_season_obp_r']}")
    print(f"Saved tables, figures, and summary.md to {out_dir}")


def build_parser():
    parser = argparse.ArgumentParser(prog="baseball-gnn", description="Baseball GNN: next-season OBP prediction.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch", help="download raw season stats with pybaseball (PA/IP >= pool minimums)")
    _add_pool_args(p)
    p.set_defaults(func=cmd_fetch)
    p = sub.add_parser("preprocess", help="build node/edge CSVs in data/gnn_data_long/ for the player pool")
    _add_pool_args(p)
    p.set_defaults(func=cmd_preprocess)

    p = sub.add_parser("train", help="train a model; saves checkpoint, history, and loss curve")
    _add_config_args(p)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("test", help="evaluate a trained run on its test season")
    p.add_argument("--run", type=Path, help="run directory (default: most recent run)")
    p.add_argument("--show", action="store_true", help="also open the figures in windows")
    p.set_defaults(func=cmd_test)

    p = sub.add_parser("pipeline", help="train then test in one go")
    _add_config_args(p)
    p.add_argument("--with-data", action="store_true", help="run fetch and preprocess first")
    _add_pool_args(p)
    p.add_argument("--show", action="store_true", help="also open the test figures in windows")
    p.set_defaults(func=cmd_pipeline)

    p = sub.add_parser("compare", help="tabulate metrics of tested runs against the baseline")
    p.add_argument("runs", nargs="*", type=Path, help="run directories (default: every tested run in runs/)")
    p.add_argument("--out", type=Path, help="also save the per-run table to this CSV")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("rolling", help="rolling-origin evaluation: train/val/test once per test season")
    _add_config_args(p)
    p.add_argument("--test-seasons", nargs="+", default=["2019", "2020", "2021", "2022", "2023", "2024"],
                   metavar="YEAR", help="test (feature) seasons; each trains on FIRST..T-2 and validates on T-1 "
                                        "(default 2019-2024)")
    p.add_argument("--first-season", default="2015", help="first training season (default 2015)")
    p.set_defaults(func=cmd_rolling)

    p = sub.add_parser("rolling-compare", help="pool rolling-origin variants over test seasons; first vs the rest")
    p.add_argument("names", nargs="+", help="rolling variant names (the --name given to `rolling`)")
    p.add_argument("--out", type=Path, help="also save <stem>_{per_fold,pooled,pairwise}.csv next to this path")
    p.set_defaults(func=cmd_rolling_compare)

    p = sub.add_parser("feature-pca", help="PCA of batter features vs next-season OBP")
    p.add_argument("--config", type=Path, help="take train seasons from this config (default: configs/default.toml)")
    p.add_argument("--seasons", nargs="+", metavar="YEAR", help="feature seasons to pool (overrides --config)")
    p.add_argument("--top-n", type=int, default=20, help="features shown in the correlation chart (default 20)")
    p.add_argument("--n-pcs", type=int, default=20, help="PCs shown in the variance/correlation charts (default 20)")
    p.add_argument("--out-dir", type=Path, help="output directory (default: analysis/feature_pca/)")
    p.set_defaults(func=cmd_feature_pca)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (FileExistsError, FileNotFoundError, RuntimeError) as e:
        parser.exit(1, f"error: {e}\n")


if __name__ == "__main__":
    main()
