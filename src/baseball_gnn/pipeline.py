"""High-level train / test steps used by the CLI. Each run lives in its own directory under runs/."""
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from baseball_gnn.analysis import feature_embd_analysis, get_batter_feature_names, permutation_importance
from baseball_gnn.data.hetero_dataset import load_all_data, scale_graph_features
from baseball_gnn.models import SeasonOBPModel
from baseball_gnn.paths import GNN_DATA_DIR, RUNS_DIR
from baseball_gnn.run_config import RunConfig, to_toml
from baseball_gnn.training import eval_epoch, get_batter_predictions, set_seed, train_one_epoch
from baseball_gnn.visualization import plot_feature_importance, plot_loss_curves, plot_pred_vs_true

CHECKPOINT = "checkpoint.pt"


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
    """Build and scale train/val/test graphs for the configured seasons."""
    d = cfg.data
    train_graph, val_graph, test_graph, pmapping, bmapping = load_all_data(
        GNN_DATA_DIR, d.train_seasons, d.val_season, d.test_season, features=cfg.features)
    # Mean of real (masked) training targets, for the predict-the-mean baseline
    train_mean = float(train_graph["batter"].y[train_graph["batter"].mask == 1].mean())
    train_graph, val_graph, test_graph, _, _ = scale_graph_features(train_graph, val_graph, test_graph)
    return train_graph, val_graph, test_graph, pmapping, bmapping, train_mean


def build_model(cfg, graph, pmapping, bmapping):
    """SeasonOBPModel sized from the mappings and the graph's actual feature widths."""
    return SeasonOBPModel(num_pitchers=len(pmapping), num_batters=len(bmapping),
                          pitcher_in=graph["pitcher"].x.shape[1], batter_in=graph["batter"].x.shape[1],
                          embed_dim=cfg.model.embed_dim, hidden=cfg.model.hidden)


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
    train_graph, val_graph, _, pmapping, bmapping, train_mean = load_graphs(cfg)
    val_baseline = baseline_mse(val_graph, train_mean)
    print(f"Baseline val MSE (always predict train mean): {val_baseline:.5f}")

    model = build_model(cfg, train_graph, pmapping, bmapping).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.lr)

    train_losses, val_losses = [], []
    for epoch in range(1, cfg.training.epochs + 1):
        train_loss = train_one_epoch(model, train_graph, optimizer, device)
        val_loss, _, _ = eval_epoch(model, val_graph, device)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(f"Epoch {epoch:03d} | Train {train_loss:.4f} | Val {val_loss:.4f}")

    torch.save({
        "model_state": model.state_dict(),
        "config": cfg.to_dict(),
        "pmapping": {int(k): v for k, v in pmapping.items()},
        "bmapping": {int(k): v for k, v in bmapping.items()},
        "train_mean": train_mean,
    }, run_dir / CHECKPOINT)

    history = {"train_loss": train_losses, "val_loss": val_losses, "val_baseline_mse": val_baseline}
    (run_dir / "history.json").write_text(json.dumps(history, indent=2))
    plot_loss_curves(train_losses, val_losses, baseline_mse=val_baseline,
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
    metrics = {
        "test_season": cfg.data.test_season,
        "target_season": str(int(cfg.data.test_season) + 1),
        "n_test_batters": int(len(true)),
        "test_mse": test_mse,
        "test_mae": float(np.abs(pred - true).mean()),
        "test_baseline_mse": test_baseline,
        "beats_baseline": test_mse < test_baseline,
        "val_mse": float(val_loss),
        "val_baseline_mse": baseline_mse(val_graph, ckpt["train_mean"]),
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
            "current_obp": cfg.get("features", {}).get("include_current_obp", False),
            "per_pa_rates": cfg.get("features", {}).get("per_pa_rates", False),
            "seed": cfg["seed"],
            "val_mse": m["val_mse"], "val_baseline_mse": m["val_baseline_mse"],
            "test_mse": m["test_mse"], "test_baseline_mse": m["test_baseline_mse"],
            "test_mae": m["test_mae"], "beats_baseline": m["beats_baseline"],
        })
    per_run = pd.DataFrame(rows)

    g = per_run.groupby("variant", sort=False)
    by_variant = g.agg(current_obp=("current_obp", "first"), per_pa_rates=("per_pa_rates", "first"),
                       seeds=("seed", "count"),
                       val_mse=("val_mse", "mean"), val_mse_std=("val_mse", "std"),
                       test_mse=("test_mse", "mean"), test_mse_std=("test_mse", "std"),
                       test_baseline_mse=("test_baseline_mse", "first"),
                       beats_baseline=("beats_baseline", "sum")).reset_index(drop=True)
    by_variant["test_mse_vs_baseline"] = by_variant["test_mse"] / by_variant["test_baseline_mse"]
    return per_run.drop(columns="variant"), by_variant
