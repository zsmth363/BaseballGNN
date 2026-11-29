"""Command-line interface.

    baseball-gnn fetch                  download raw season stats
    baseball-gnn preprocess             build node/edge CSVs
    baseball-gnn train [options]        train a model into runs/<name>/
    baseball-gnn test [--run DIR]       evaluate a trained run (default: latest)
    baseball-gnn pipeline [options]     train then test (optionally fetch + preprocess first)

`python -m baseball_gnn ...` works the same way.
"""
import argparse
from pathlib import Path

from baseball_gnn.run_config import load_config


def _add_config_args(p):
    """Options shared by train and pipeline: a config file plus per-value overrides."""
    p.add_argument("--config", type=Path, help="TOML config file (default: configs/default.toml)")
    p.add_argument("--name", help="run directory name under runs/ (default: timestamp)")
    g = p.add_argument_group("config overrides")
    g.add_argument("--seed", type=int)
    g.add_argument("--epochs", type=int)
    g.add_argument("--lr", type=float)
    g.add_argument("--hidden", type=int)
    g.add_argument("--embed-dim", type=int)
    g.add_argument("--device", choices=["auto", "cpu", "cuda"])
    g.add_argument("--train-seasons", nargs="+", metavar="YEAR")
    g.add_argument("--val-season")
    g.add_argument("--test-season")


def _build_config(args):
    cfg = load_config(args.config)
    overrides = {
        ("seed",): args.seed,
        ("training", "epochs"): args.epochs,
        ("training", "lr"): args.lr,
        ("training", "device"): args.device,
        ("model", "hidden"): args.hidden,
        ("model", "embed_dim"): args.embed_dim,
        ("data", "train_seasons"): args.train_seasons,
        ("data", "val_season"): args.val_season,
        ("data", "test_season"): args.test_season,
    }
    for keys, value in overrides.items():
        if value is None:
            continue
        target = cfg
        for k in keys[:-1]:
            target = getattr(target, k)
        setattr(target, keys[-1], value)
    return cfg


def cmd_fetch(args):
    from baseball_gnn.data.fetch import main
    main()


def cmd_preprocess(args):
    from baseball_gnn.data.preprocessing import main
    main()


def cmd_train(args):
    from baseball_gnn.pipeline import train
    train(_build_config(args), run_name=args.name)


def cmd_test(args):
    from baseball_gnn.pipeline import test
    test(args.run, show=args.show)


def cmd_pipeline(args):
    from baseball_gnn.pipeline import test, train
    cfg = _build_config(args)
    if args.with_data:
        cmd_fetch(args)
        cmd_preprocess(args)
    run_dir = train(cfg, run_name=args.name)
    test(run_dir, show=args.show)


def build_parser():
    parser = argparse.ArgumentParser(prog="baseball-gnn", description="Baseball GNN: next-season OBP prediction.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("fetch", help="download raw season stats with pybaseball").set_defaults(func=cmd_fetch)
    sub.add_parser("preprocess", help="build node/edge CSVs in data/gnn_data_long/").set_defaults(func=cmd_preprocess)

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
    p.add_argument("--show", action="store_true", help="also open the test figures in windows")
    p.set_defaults(func=cmd_pipeline)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (FileExistsError, FileNotFoundError) as e:
        parser.exit(1, f"error: {e}\n")


if __name__ == "__main__":
    main()
