"""High-level train / test steps used by the CLI. Each run lives in its own directory under runs/."""
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from baseball_gnn.analysis import feature_embd_analysis, get_batter_feature_names, permutation_importance
from baseball_gnn.config import BATTING_DIM, PITCHING_DIM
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
        GNN_DATA_DIR, d.train_seasons, d.val_season, d.test_season)
    # Mean of real (masked) training targets, for the predict-the-mean baseline
    train_mean = float(train_graph["batter"].y[train_graph["batter"].mask == 1].mean())
    train_graph, val_graph, test_graph, _, _ = scale_graph_features(train_graph, val_graph, test_graph)
    return train_graph, val_graph, test_graph, pmapping, bmapping, train_mean


def build_model(cfg, pmapping, bmapping):
    return SeasonOBPModel(num_pitchers=len(pmapping), num_batters=len(bmapping),
                          pitcher_in=PITCHING_DIM, batter_in=BATTING_DIM,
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

    model = build_model(cfg, pmapping, bmapping).to(device)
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

    model = build_model(cfg, pmapping, bmapping).to(device)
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
    names = get_batter_feature_names(GNN_DATA_DIR, cfg.data.test_season)
    plot_feature_importance(importances, names, top_n=cfg.evaluation.top_n_features,
                            path=fig_dir / "feature_importance.png")

    for k, v in metrics.items():
        print(f"  {k}: {v:.5f}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"Saved metrics and figures to {run_dir}")
    if show:
        plt.show()
    plt.close("all")
    return metrics
