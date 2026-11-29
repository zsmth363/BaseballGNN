"""High-level train / test steps used by the CLI. Each run lives in its own directory under runs/."""
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from baseball_gnn.analysis import feature_embd_analysis, get_batter_feature_names, permutation_importance
from baseball_gnn.data.hetero_dataset import load_all_data, scale_graphs
from baseball_gnn.feature_analysis import build_feature_target_table
from baseball_gnn.models import SeasonOBPModel
from baseball_gnn.paths import GNN_DATA_DIR, RUNS_DIR
from baseball_gnn.run_config import RunConfig, to_toml
from baseball_gnn.training import eval_epoch, get_batter_predictions, set_seed, train_one_epoch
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
        label_all_seasons=d.label_all_train_seasons)
    train_mean = float(torch.cat([g["batter"].y[g["batter"].mask == 1] for g in train_graphs]).mean())
    scale_graphs(train_graphs, [val_graph, test_graph], clip_z=d.clip_z)
    return train_graphs, val_graph, test_graph, pmapping, bmapping, train_mean


def build_model(cfg, graph, pmapping, bmapping):
    """SeasonOBPModel sized from the mappings, the graph's feature widths, and cfg.model."""
    m = cfg.model
    return SeasonOBPModel(num_pitchers=len(pmapping), num_batters=len(bmapping),
                          pitcher_in=graph["pitcher"].x.shape[1], batter_in=graph["batter"].x.shape[1],
                          embed_dim=m.embed_dim, hidden=m.hidden, num_layers=m.num_layers, dropout=m.dropout)


def label_seasons(cfg):
    """Feature seasons whose batters are labeled during training."""
    d = cfg.data
    return list(d.train_seasons) if d.label_all_train_seasons else [d.train_seasons[-1]]


def linear_baseline(cfg):
    """
    Reference model: ordinary least squares of next-season OBP on current-season OBP, fit on the
    same labeled training batter-seasons the GNN uses.

    Returns:
        {"val": mse, "test": mse, "slope": float, "intercept": float}
    """
    from sklearn.linear_model import LinearRegression

    _, y, meta = build_feature_target_table(label_seasons(cfg))
    lr = LinearRegression().fit(meta[["current_obp"]], y)
    out = {"slope": float(lr.coef_[0]), "intercept": float(lr.intercept_)}
    for split, season in (("val", cfg.data.val_season), ("test", cfg.data.test_season)):
        _, ys, ms = build_feature_target_table([season])
        out[split] = float(((lr.predict(ms[["current_obp"]]) - ys) ** 2).mean())
    return out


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

    val_loss, _, _ = eval_epoch(model, val_graph, device)
    pred, true = get_batter_predictions(model, test_graph, device)
    test_mse = float(((pred - true) ** 2).mean())
    test_baseline = float(((true - ckpt["train_mean"]) ** 2).mean())
    linear = linear_baseline(cfg)
    metrics = {
        "test_season": cfg.data.test_season,
        "target_season": str(int(cfg.data.test_season) + 1),
        "n_test_batters": int(len(true)),
        "test_mse": test_mse,
        "test_mae": float(np.abs(pred - true).mean()),
        "test_baseline_mse": test_baseline,
        "beats_baseline": test_mse < test_baseline,
        "test_linear_mse": linear["test"],
        "beats_linear": test_mse < linear["test"],
        "val_mse": float(val_loss),
        "val_baseline_mse": baseline_mse(val_graph, ckpt["train_mean"]),
        "val_linear_mse": linear["val"],
    }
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
        seeds beat the baseline.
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
                       beats_linear=("beats_linear", "sum")).reset_index(drop=True)
    by_variant["test_mse_vs_baseline"] = by_variant["test_mse"] / by_variant["test_baseline_mse"]
    # Runs tested before the linear baseline existed have no value: show blank, not 0
    by_variant["beats_linear"] = by_variant["beats_linear"].where(by_variant["test_linear_mse"].notna())
    return per_run.drop(columns=["variant", "name"]), by_variant
