"""High-level train / test steps used by the CLI. Each run lives in its own directory under runs/."""
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from baseball_gnn.analysis import feature_embd_analysis, get_batter_feature_names, permutation_importance
from baseball_gnn.data.hetero_dataset import load_all_data, scale_graphs
from baseball_gnn.evaluation import (REFERENCES, fit_reference_models, paired_bootstrap, reference_predictions,
                                     ridge_node_base)
from baseball_gnn.models import SeasonOBPModel
from baseball_gnn.paths import GNN_DATA_DIR, RUNS_DIR
from baseball_gnn.run_config import RunConfig, to_toml
from baseball_gnn.training import eval_epoch, set_seed, train_one_epoch
from baseball_gnn.visualization import plot_feature_importance, plot_loss_curves, plot_pred_vs_true

CHECKPOINT = "checkpoint.pt"
# Bump when graph building/scaling changes so old checkpoints aren't evaluated on different inputs.
# 2: scalers fit on present players only; optional per-season training graphs.
CHECKPOINT_FORMAT = 2


# ---------------------------------------------------------------- helpers

def resolve_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def new_run_dir(name=None):
    """Create runs/<name>/ (default name: timestamp). Refuses to reuse an existing run."""
    name = name or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = RUNS_DIR / name
    if run_dir.exists():
        raise FileExistsError(f"Run directory already exists: {run_dir}")
    (run_dir / "figures").mkdir(parents=True)
    return run_dir


def latest_run_dir():
    """Most recently modified run that has a checkpoint."""
    runs = [p for p in RUNS_DIR.glob("*") if (p / CHECKPOINT).exists()] if RUNS_DIR.exists() else []
    if not runs:
        raise FileNotFoundError(f"No trained runs found in {RUNS_DIR}. Run `baseball-gnn train` first.")
    return max(runs, key=lambda p: (p / CHECKPOINT).stat().st_mtime)


def load_graphs(cfg):
    """
    Build and scale the graphs for the configured seasons.

    Returns:
        (train_graphs: list, val_graph, test_graph, pmapping, bmapping, train_mean), where
        train_mean is the mean of all labeled training targets (for the mean baseline).
    """
    d = cfg.data
    train_graphs, val_graph, test_graph, pmapping, bmapping = load_all_data(
        GNN_DATA_DIR, d.train_seasons, d.val_season, d.test_season, features=cfg.features,
        label_all_seasons=d.label_all_train_seasons, edge_season=d.edge_season, edge_weight=d.edge_weight)
    train_mean = float(torch.cat([g["batter"].y[g["batter"].mask == 1] for g in train_graphs]).mean())
    if cfg.model.residual_on == "ridge":
        # Offset = ridge reference fit on the same labeled training batter-seasons (in-sample on train)
        refs = fit_reference_models(label_seasons(cfg), cfg.features, clip_z=d.clip_z)
        feature_seasons = label_seasons(cfg) if d.label_all_train_seasons else [d.train_seasons[-1]]
        for g, s in zip([*train_graphs, val_graph, test_graph], [*feature_seasons, d.val_season, d.test_season]):
            g["batter"].base = ridge_node_base(refs, s, bmapping, cfg.features)
    elif cfg.model.residual_on != "none":
        raise ValueError(f"model.residual_on must be 'none' or 'ridge', got {cfg.model.residual_on!r}")
    scale_graphs(train_graphs, [val_graph, test_graph], clip_z=d.clip_z)
    return train_graphs, val_graph, test_graph, pmapping, bmapping, train_mean


def build_model(cfg, graph, pmapping, bmapping):
    """SeasonOBPModel sized from the mappings, the graph's feature widths, and cfg.model."""
    m = cfg.model
    return SeasonOBPModel(num_pitchers=len(pmapping), num_batters=len(bmapping),
                          pitcher_in=graph["pitcher"].x.shape[1], batter_in=graph["batter"].x.shape[1],
                          embed_dim=m.embed_dim, hidden=m.hidden, num_layers=m.num_layers, dropout=m.dropout,
                          weighted=cfg.data.edge_weight == "pa", residual=cfg.model.residual_on == "ridge")


def label_seasons(cfg):
    """Feature seasons whose batters are labeled during training."""
    d = cfg.data
    return list(d.train_seasons) if d.label_all_train_seasons else [d.train_seasons[-1]]


def prediction_table(model, graph, bmapping, refs, cfg, season, device):
    """
    Per-batter predictions for one evaluation season: the GNN plus the reference models.

    Returns:
        DataFrame with columns ID, target, gnn, linear, ridge, one row per labeled batter.
    """
    model.eval()
    with torch.no_grad():
        pred = model.predict_batter_OBP(model(graph.to(device))).cpu().numpy()
    mask = graph["batter"].mask.cpu().numpy().astype(bool)
    idx_to_id = {v: k for k, v in bmapping.items()}
    gnn = pd.DataFrame({"ID": [idx_to_id[i] for i in np.flatnonzero(mask)],
                        "target_graph": graph["batter"].y.cpu().numpy()[mask], "gnn": pred[mask]})
    ref = reference_predictions(refs, season, cfg.features)
    table = gnn.merge(ref, on="ID", how="inner")
    if len(table) != len(gnn) or len(table) != len(ref) or not np.allclose(table["target"], table["target_graph"]):
        raise RuntimeError(f"Graph batters and reference batters differ for season {season} "
                           f"({len(gnn)} graph, {len(ref)} reference, {len(table)} matched)")
    return table.drop(columns="target_graph")[["ID", "target", "gnn", *REFERENCES]]


def baseline_mse(graph, mean):
    y = graph["batter"].y[graph["batter"].mask == 1].cpu().numpy()
    return float(((y - mean) ** 2).mean())


# ---------------------------------------------------------------- steps

def train(cfg: RunConfig, run_name=None):
    """Train a model, save checkpoint, config, loss history, and loss curve. Returns the run dir."""
    run_dir = new_run_dir(run_name)
    (run_dir / "config.toml").write_text(to_toml(cfg))
    print(f"Run directory: {run_dir}")

    set_seed(cfg.seed)
    device = resolve_device(cfg.training.device)
    train_graphs, val_graph, _, pmapping, bmapping, train_mean = load_graphs(cfg)
    n_labeled = sum(int(g["batter"].mask.sum()) for g in train_graphs)
    val_baseline = baseline_mse(val_graph, train_mean)
    print(f"Training labels: {n_labeled} batter-seasons from {', '.join(label_seasons(cfg))}")
    print(f"Baseline val MSE (always predict train mean): {val_baseline:.5f}")

    model = build_model(cfg, train_graphs[0], pmapping, bmapping).to(device)
    t = cfg.training
    optimizer = torch.optim.AdamW(model.parameters(), lr=t.lr, weight_decay=t.weight_decay)

    train_losses, val_losses = [], []
    best_val, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, t.epochs + 1):
        train_loss = train_one_epoch(model, train_graphs, optimizer, device)
        val_loss, _, _ = eval_epoch(model, val_graph, device)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(f"Epoch {epoch:03d} | Train {train_loss:.4f} | Val {val_loss:.4f}")
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if t.patience and epoch - best_epoch >= t.patience:
            print(f"Early stopping: no val improvement for {t.patience} epochs")
            break

    if t.patience:
        # Early stopping keeps the weights from the best validation epoch
        model.load_state_dict(best_state)
        print(f"Restored best weights from epoch {best_epoch} (val {best_val:.5f})")

    torch.save({
        "format": CHECKPOINT_FORMAT,
        "model_state": model.state_dict(),
        "config": cfg.to_dict(),
        "pmapping": {int(k): v for k, v in pmapping.items()},
        "bmapping": {int(k): v for k, v in bmapping.items()},
        "train_mean": train_mean,
    }, run_dir / CHECKPOINT)

    history = {"train_loss": train_losses, "val_loss": val_losses, "val_baseline_mse": val_baseline,
               "best_epoch": best_epoch, "best_val_loss": best_val, "epochs_run": len(train_losses),
               "n_train_labels": n_labeled}
    (run_dir / "history.json").write_text(json.dumps(history, indent=2))
    plot_loss_curves(train_losses, val_losses, baseline_mse=val_baseline,
                     best_epoch=best_epoch if t.patience else None,
                     path=run_dir / "figures" / "loss_curves.png")
    plt.close("all")
    print(f"Saved checkpoint to {run_dir / CHECKPOINT}")
    return run_dir


def test(run_dir=None, show=False):
    """Evaluate a trained run on its test season: metrics.json plus prediction, PCA, and importance figures."""
    run_dir = Path(run_dir) if run_dir is not None else latest_run_dir()
    ckpt = torch.load(run_dir / CHECKPOINT, map_location="cpu", weights_only=False)
    cfg = RunConfig.from_dict(ckpt["config"])
    print(f"Testing run: {run_dir}")
    if ckpt.get("format", 1) != CHECKPOINT_FORMAT:
        raise RuntimeError(f"{run_dir.name} was trained with an older graph/scaling setup (checkpoint format "
                           f"{ckpt.get('format', 1)}, current {CHECKPOINT_FORMAT}). Retrain it with its saved "
                           f"config: baseball-gnn pipeline --config {run_dir / 'config.toml'} --name <new-name>")

    set_seed(cfg.seed)
    device = resolve_device(cfg.training.device)
    _, val_graph, test_graph, pmapping, bmapping, train_mean = load_graphs(cfg)
    if {int(k): v for k, v in pmapping.items()} != ckpt["pmapping"] or \
       {int(k): v for k, v in bmapping.items()} != ckpt["bmapping"]:
        raise RuntimeError("Player ID mappings differ from training. Has data/gnn_data_long/ changed since this run?")

    model = build_model(cfg, test_graph, pmapping, bmapping).to(device)
    model.load_state_dict(ckpt["model_state"])

    refs = fit_reference_models(label_seasons(cfg), cfg.features, clip_z=cfg.data.clip_z)
    tables = {}
    for split, graph, season in (("val", val_graph, cfg.data.val_season), ("test", test_graph, cfg.data.test_season)):
        tables[split] = prediction_table(model, graph, bmapping, refs, cfg, season, device)
        tables[split].to_csv(run_dir / f"predictions_{split}.csv", index=False)

    t = tables["test"]
    true, pred = t["target"].to_numpy(), t["gnn"].to_numpy()
    se = {k: (t[k].to_numpy() - true) ** 2 for k in ("gnn", *REFERENCES)}
    test_mse = float(se["gnn"].mean())
    test_baseline = float(((true - ckpt["train_mean"]) ** 2).mean())
    metrics = {
        "test_season": cfg.data.test_season,
        "target_season": str(int(cfg.data.test_season) + 1),
        "n_test_batters": int(len(true)),
        "test_mse": test_mse,
        "test_mae": float(np.abs(pred - true).mean()),
        "test_baseline_mse": test_baseline,
        "beats_baseline": test_mse < test_baseline,
    }
    for ref in REFERENCES:
        boot = paired_bootstrap(se["gnn"], se[ref])
        metrics |= {f"test_{ref}_mse": float(se[ref].mean()),
                    f"beats_{ref}": test_mse < float(se[ref].mean()),
                    f"diff_vs_{ref}": boot["diff"],
                    f"diff_vs_{ref}_ci": [boot["ci_low"], boot["ci_high"]],
                    f"sig_beats_{ref}": boot["ci_high"] < 0}
    v = tables["val"]
    metrics |= {"val_mse": float(((v["gnn"] - v["target"]) ** 2).mean()),
                "val_baseline_mse": baseline_mse(val_graph, ckpt["train_mean"])}
    for ref in REFERENCES:
        metrics[f"val_{ref}_mse"] = float(((v[ref] - v["target"]) ** 2).mean())
    metrics["ridge_alpha"] = float(refs["ridge"].alpha_)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    fig_dir = run_dir / "figures"
    plot_pred_vs_true(true, pred, baseline_mse=test_baseline,
                      title=f"Predicted vs true OBP ({cfg.data.test_season} features → {metrics['target_season']} OBP)",
                      path=fig_dir / "pred_vs_true_test.png")
    feature_embd_analysis(model, test_graph, device, out_dir=fig_dir)
    importances = permutation_importance(model, test_graph, device)
    names = get_batter_feature_names(GNN_DATA_DIR, cfg.data.test_season, cfg.features)
    plot_feature_importance(importances, names, top_n=cfg.evaluation.top_n_features,
                            path=fig_dir / "feature_importance.png")

    for k, v in metrics.items():
        if isinstance(v, list):
            v = "[" + ", ".join(f"{x:+.5f}" for x in v) + "]"
        print(f"  {k}: {v:.5f}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"Saved metrics and figures to {run_dir}")
    if show:
        plt.show()
    plt.close("all")
    return metrics


def compare(run_dirs=None):
    """
    Tabulate test metrics for trained-and-tested runs.

    Args:
        run_dirs: list of run directories; default = every run under runs/ with a metrics.json.

    Returns:
        (per_run, by_variant) DataFrames. `per_run` has one row per run. `by_variant` groups runs
        whose configs differ only in seed and reports the mean and std of each metric plus how many
        seeds beat the baseline. For variants whose runs saved predictions_test.csv, it also runs a
        paired bootstrap over batters and seeds against each reference model (diff_vs_<ref>,
        <ref>_ci_low/high, sig_beats_<ref> = upper bound below 0).
    """
    import re

    import pandas as pd

    if run_dirs is None:
        run_dirs = sorted(p for p in RUNS_DIR.glob("*") if (p / "metrics.json").exists()) if RUNS_DIR.exists() else []
    if not run_dirs:
        raise FileNotFoundError(f"No tested runs found in {RUNS_DIR}. Run `baseball-gnn pipeline` first.")

    rows = []
    for d in map(Path, run_dirs):
        m = json.loads((d / "metrics.json").read_text())
        cfg = torch.load(d / CHECKPOINT, map_location="cpu", weights_only=False)["config"]
        variant = {k: v for k, v in cfg.items() if k != "seed"}
        rows.append({
            "run": d.name,
            "variant": json.dumps(variant, sort_keys=True),
            "name": re.sub(r"-s\d+$", "", d.name),
            "current_obp": cfg.get("features", {}).get("include_current_obp", False),
            "per_pa_rates": cfg.get("features", {}).get("per_pa_rates", False),
            "seed": cfg["seed"],
            "val_mse": m["val_mse"], "val_baseline_mse": m["val_baseline_mse"],
            "test_mse": m["test_mse"], "test_baseline_mse": m["test_baseline_mse"],
            "test_mae": m["test_mae"], "beats_baseline": m["beats_baseline"],
            "test_linear_mse": m.get("test_linear_mse"), "beats_linear": m.get("beats_linear"),
            "test_ridge_mse": m.get("test_ridge_mse"), "beats_ridge": m.get("beats_ridge"),
            "run_dir": str(d),
        })
    per_run = pd.DataFrame(rows)

    g = per_run.groupby("variant", sort=False)
    by_variant = g.agg(name=("name", "first"), current_obp=("current_obp", "first"), per_pa_rates=("per_pa_rates", "first"),
                       seeds=("seed", "count"),
                       val_mse=("val_mse", "mean"), val_mse_std=("val_mse", "std"),
                       test_mse=("test_mse", "mean"), test_mse_std=("test_mse", "std"),
                       test_baseline_mse=("test_baseline_mse", "first"),
                       beats_baseline=("beats_baseline", "sum"),
                       test_linear_mse=("test_linear_mse", "first"),
                       beats_linear=("beats_linear", "sum"),
                       test_ridge_mse=("test_ridge_mse", "first"),
                       beats_ridge=("beats_ridge", "sum")).reset_index(drop=True)
    by_variant["test_mse_vs_baseline"] = by_variant["test_mse"] / by_variant["test_baseline_mse"]
    # Runs tested before the linear baseline existed have no value: show blank, not 0
    for ref in REFERENCES:
        by_variant[f"beats_{ref}"] = by_variant[f"beats_{ref}"].where(by_variant[f"test_{ref}_mse"].notna())

    boot_rows = [_pooled_bootstrap([Path(d) for d in grp["run_dir"]]) for _, grp in g]
    by_variant = pd.concat([by_variant, pd.DataFrame(boot_rows)], axis=1)
    return per_run.drop(columns=["variant", "name", "run_dir"]), by_variant


def _pooled_bootstrap(run_dirs):
    """
    Paired bootstrap of one variant's seeds vs each reference, over the runs that saved
    predictions_test.csv (runs tested before it existed are skipped; boot_seeds says how many were used).
    """
    import pandas as pd

    paths = [d / "predictions_test.csv" for d in run_dirs if (d / "predictions_test.csv").exists()]
    out = {"boot_seeds": len(paths)}
    if not paths:
        for ref in REFERENCES:
            out |= {f"diff_vs_{ref}": np.nan, f"{ref}_ci_low": np.nan, f"{ref}_ci_high": np.nan,
                    f"sig_beats_{ref}": np.nan}
        return out
    tables = [pd.read_csv(p).sort_values("ID").reset_index(drop=True) for p in paths]
    if any(not t["ID"].equals(tables[0]["ID"]) for t in tables):
        raise RuntimeError(f"Runs {', '.join(p.parent.name for p in paths)} were tested on different batters")
    base = tables[0]
    gnn_err = np.stack([(t["gnn"] - t["target"]).to_numpy() ** 2 for t in tables])
    for ref in REFERENCES:
        b = paired_bootstrap(gnn_err, (base[ref] - base["target"]).to_numpy() ** 2)
        out |= {f"diff_vs_{ref}": b["diff"], f"{ref}_ci_low": b["ci_low"], f"{ref}_ci_high": b["ci_high"],
                f"sig_beats_{ref}": b["ci_high"] < 0}
    return out


# ---------------------------------------------------------------- rolling-origin evaluation

def rolling_folds(test_seasons, first_season="2015"):
    """(train_seasons, val_season, test_season) per test season T: train first..T-2, validate T-1, test T."""
    folds = []
    for t in map(int, test_seasons):
        train = [str(y) for y in range(int(first_season), t - 1)]
        if len(train) < 1:
            raise ValueError(f"Test season {t} leaves no training seasons after {first_season}")
        folds.append((train, str(t - 1), str(t)))
    return folds


def rolling_run_name(name, test_season, seed):
    return f"{name}-T{test_season}-s{seed}"


def rolling(cfg: RunConfig, test_seasons, seeds, name, first_season="2015"):
    """
    Rolling-origin evaluation: for each test season T (features T, targets T+1), train on
    first_season..T-2, early-stop on T-1, test on T, for every seed. Runs are named
    <name>-T<T>-s<seed>; ones that already have metrics.json are skipped, so a stopped run resumes.
    Everything else (model, features, edges, lr, ...) comes from cfg.

    Returns: list of run directories.
    """
    import copy

    run_dirs = []
    for train_seasons, val_season, test_season in rolling_folds(test_seasons, first_season):
        for seed in seeds:
            run_dir = RUNS_DIR / rolling_run_name(name, test_season, seed)
            if not (run_dir / "metrics.json").exists():
                if not (run_dir / CHECKPOINT).exists():
                    if run_dir.exists():
                        raise FileExistsError(f"{run_dir} exists without a checkpoint; delete it to retrain")
                    c = copy.deepcopy(cfg)
                    c.seed = seed
                    c.data.train_seasons, c.data.val_season, c.data.test_season = train_seasons, val_season, test_season
                    train(c, run_name=run_dir.name)
                test(run_dir)
            run_dirs.append(run_dir)
    return run_dirs


def _rolling_errors(name):
    """
    Collect one rolling variant's test predictions.

    Returns:
        (folds, model_err [n_seeds, N], ref_err {ref: [N]}, target [N], strata [N] test season),
        batters concatenated fold by fold (sorted by ID within a fold); only seeds present in every fold.
    """
    import re

    found = {}
    for d in RUNS_DIR.glob(f"{name}-T*-s*"):
        m = re.fullmatch(re.escape(name) + r"-T(\d{4})-s(\d+)", d.name)
        if m and (d / "predictions_test.csv").exists():
            found.setdefault(m.group(1), {})[int(m.group(2))] = d
    if not found:
        raise FileNotFoundError(f"No tested rolling runs named {name}-T<season>-s<seed> in {RUNS_DIR}")
    seeds = sorted(set.intersection(*(set(v) for v in found.values())))
    folds = sorted(found)
    model, refs, target, strata, baseline = [], {r: [] for r in REFERENCES}, [], [], {}
    for t in folds:
        tables = [pd.read_csv(found[t][s] / "predictions_test.csv").sort_values("ID").reset_index(drop=True) for s in seeds]
        model.append(np.stack([(x["gnn"] - x["target"]).to_numpy() ** 2 for x in tables]))
        for r in REFERENCES:
            refs[r].append((tables[0][r] - tables[0]["target"]).to_numpy() ** 2)
        target.append(tables[0]["target"].to_numpy())
        strata += [t] * len(tables[0])
        baseline[t] = json.loads((found[t][seeds[0]] / "metrics.json").read_text())["test_baseline_mse"]
    return (folds, seeds, np.concatenate(model, axis=1), {r: np.concatenate(v) for r, v in refs.items()},
            np.concatenate(target), np.array(strata), baseline)


def rolling_compare(names):
    """
    Summarize rolling-origin variants.

    Returns:
        (per_fold, pooled, pairwise) DataFrames.
        per_fold: one row per variant and test season (n, model / linear / ridge / mean-baseline MSE,
            diff vs ridge with a 95% CI over that fold's batters and seeds).
        pooled: one row per variant over all folds: MSEs, and the season-stratified paired bootstrap vs
            linear and ridge (sig_beats_<ref> = CI upper bound below 0).
        pairwise: names[0] vs each other variant, same stratified bootstrap (other variant's errors
            averaged over its seeds). Variants must cover the same test seasons.
    """
    per_fold, pooled, errs = [], [], {}
    for name in names:
        folds, seeds, model_err, ref_err, target, strata, baseline = _rolling_errors(name)
        errs[name] = (folds, model_err, strata)
        for t in folds:
            sel = strata == t
            b = paired_bootstrap(model_err[:, sel], ref_err["ridge"][sel])
            per_fold.append({"name": name, "test_season": t, "n": int(sel.sum()), "seeds": len(seeds),
                             "mse": float(model_err[:, sel].mean()),
                             **{f"{r}_mse": float(ref_err[r][sel].mean()) for r in REFERENCES},
                             "mean_baseline_mse": baseline[t],
                             "diff_vs_ridge": b["diff"], "ridge_ci_low": b["ci_low"], "ridge_ci_high": b["ci_high"]})
        row = {"name": name, "folds": " ".join(folds), "n": len(target), "seeds": len(seeds),
               "mse": float(model_err.mean()), **{f"{r}_mse": float(ref_err[r].mean()) for r in REFERENCES}}
        for r in REFERENCES:
            b = paired_bootstrap(model_err, ref_err[r], strata=strata)
            row |= {f"diff_vs_{r}": b["diff"], f"{r}_ci_low": b["ci_low"], f"{r}_ci_high": b["ci_high"],
                    f"sig_beats_{r}": b["ci_high"] < 0}
        pooled.append(row)

    pairwise = []
    first = names[0]
    for other in names[1:]:
        fa, ea, sa = errs[first]
        fb, eb, sb = errs[other]
        if fa != fb or not np.array_equal(sa, sb):
            raise RuntimeError(f"{first} and {other} cover different test seasons or batters")
        b = paired_bootstrap(ea, eb.mean(axis=0), strata=sa)
        pairwise.append({"model": first, "vs": other, "diff": b["diff"], "ci_low": b["ci_low"],
                         "ci_high": b["ci_high"], "significant": b["ci_high"] < 0 or b["ci_low"] > 0})
    return pd.DataFrame(per_fold), pd.DataFrame(pooled), pd.DataFrame(pairwise)
