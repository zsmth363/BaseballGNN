"""Train SeasonOBPModel and plot predicted vs. true batter OBP on the test season."""
import torch
import matplotlib.pyplot as plt

from baseball_gnn.config import (PITCHING_DIM, BATTING_DIM,
                                 TRAIN_SEASONS, VAL_SEASON, TEST_SEASON)
from baseball_gnn.data.hetero_dataset import load_all_data, scale_graph_features
from baseball_gnn.models import SeasonOBPModel
from baseball_gnn.paths import GNN_DATA_DIR
from baseball_gnn.training import train_one_epoch, eval_epoch, get_batter_predictions


def main():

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

    plt.figure(figsize=(6, 6))
    plt.scatter(true_test, pred_test, alpha=0.5, s=20)
    plt.plot([0, 1],
            [0, 1],
            color="red", linestyle="--", linewidth=1)
    plt.xlim([0,0.4])
    plt.ylim([0,0.4])

    plt.xlabel("True Batter OBP")
    plt.ylabel("Predicted Batter OBP")
    plt.title("Predicted vs True Batter OBP")
    plt.grid(True)
    plt.show()

if __name__ == '__main__':
    main()
