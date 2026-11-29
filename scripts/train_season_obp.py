"""Train SeasonOBPModel, then save loss, prediction, PCA, and feature-importance figures."""
import argparse
from pathlib import Path

import torch
import matplotlib.pyplot as plt

from baseball_gnn.analysis import feature_embd_analysis, permutation_importance, get_batter_feature_names
from baseball_gnn.config import (PITCHING_DIM, BATTING_DIM,
                                 TRAIN_SEASONS, VAL_SEASON, TEST_SEASON)
from baseball_gnn.data.hetero_dataset import load_all_data, scale_graph_features
from baseball_gnn.models import SeasonOBPModel
from baseball_gnn.paths import GNN_DATA_DIR, FIGURES_DIR
from baseball_gnn.training import set_seed, train_one_epoch, eval_epoch, get_batter_predictions
from baseball_gnn.visualization import plot_loss_curves, plot_pred_vs_true, plot_feature_importance


def main(args):
    set_seed(args.seed)
    print(f"Seed: {args.seed}")

    train_graph, val_graph, test_graph, pmapping, bmapping = load_all_data(GNN_DATA_DIR, TRAIN_SEASONS, VAL_SEASON, TEST_SEASON)
    pmap_inv = {v: k for k, v in pmapping.items()}
    bmap_inv = {v: k for k, v in bmapping.items()}

    # Only batters with a real target (zero-filled entries would skew the baseline)
    y_train = train_graph["batter"].y[train_graph["batter"].mask == 1].cpu().numpy()
    y_val   = val_graph["batter"].y[val_graph["batter"].mask == 1].cpu().numpy()

    global_mean = y_train.mean()

    mse_baseline = ((y_val - global_mean) ** 2).mean()
    print("Baseline MSE (always predict mean):", mse_baseline)

    # train_set, val_set, test_set = split_data(dataset)
    train_graph, val_graph, test_graph, p_scaler, b_scaler = scale_graph_features(train_graph, val_graph, test_graph)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SeasonOBPModel(num_pitchers=len(pmapping),
                                        num_batters=len(bmapping),
                                        pitcher_in=PITCHING_DIM,
                                        batter_in=BATTING_DIM).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    train_losses = []
    val_losses = []
    for epoch in range(1, 150):
        train_loss = train_one_epoch(model, train_graph, optimizer, device)
        val_loss,val_y,val_pred = eval_epoch(model, val_graph, device)
        print(f"Epoch {epoch:03d} | Train {train_loss:.4f} | Val {val_loss:.4f}")
        train_losses.append(train_loss)
        val_losses.append(val_loss)

    pred_test, true_test = get_batter_predictions(model, test_graph, device)
    test_baseline = ((true_test - global_mean) ** 2).mean()

    # ---- Figures ----
    out_dir = args.out_dir
    plot_loss_curves(train_losses, val_losses, baseline_mse=mse_baseline,
                     path=out_dir / "loss_curves.png")
    plot_pred_vs_true(true_test, pred_test, baseline_mse=test_baseline,
                      title=f"Predicted vs true OBP ({TEST_SEASON} features → {int(TEST_SEASON) + 1} OBP)",
                      path=out_dir / "pred_vs_true_test.png")
    feature_embd_analysis(model, test_graph, device, out_dir=out_dir)

    importances = permutation_importance(model, test_graph, device)
    feature_names = get_batter_feature_names(GNN_DATA_DIR, TEST_SEASON)
    plot_feature_importance(importances, feature_names, top_n=20,
                            path=out_dir / "feature_importance.png")
    print(f"Saved figures to {out_dir}")

    if args.show:
        plt.show()
    plt.close("all")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true", help="also open the figures in windows")
    parser.add_argument("--out-dir", type=Path, default=FIGURES_DIR, help="where to save figures")
    parser.add_argument("--seed", type=int, default=42, help="random seed for repeatable runs")
    return parser.parse_args()


if __name__ == '__main__':
    main(parse_args())
