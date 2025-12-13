from OBP_GNN import OBPGraphModel
from embOBPGNN import OBPGraphModelWithEmbeddings
from seasonOBPGNN import SeasonOBPModel
import torch
import torch.nn.functional as F
from create_heterodataset import load_all_data, scale_graph_features
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pybaseball as pb
from sklearn.decomposition import PCA
import os

path_to_data = ".\\data\\gnn_data_long"

def main():

    train_graph, val_graph, test_graph, pmapping, bmapping = load_all_data(path_to_data,["2015","2016","2017","2018","2019","2020","2021"],"2022","2023")
    pmap_inv = {v: k for k, v in pmapping.items()}
    bmap_inv = {v: k for k, v in bmapping.items()}

    y_train = train_graph["batter"].y.cpu().numpy()
    y_val   = val_graph["batter"].y.cpu().numpy()

    global_mean = y_train.mean()

    mse_baseline = ((y_val - global_mean) ** 2).mean()
    print("Baseline MSE (always predict mean):", mse_baseline)

    # train_set, val_set, test_set = split_data(dataset)
    train_graph, val_graph, test_graph, p_scaler, b_scaler = scale_graph_features(train_graph, val_graph, test_graph)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SeasonOBPModel(num_pitchers=len(pmapping),
                                        num_batters=len(bmapping),
                                        pitcher_in=76,
                                        batter_in=89).to(device)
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

def train_one_epoch(model, data, optimizer, device):
    model.train()
    data = data.to(device)

    optimizer.zero_grad()

    x_dict = model(data)
    pred= model.predict_batter_OBP(x_dict)

    y_true = data["batter"].y
    mask = data["batter"].mask

    pred = model.predict_batter_OBP(x_dict)

    loss = F.mse_loss(pred[mask==1], y_true[mask==1])

    loss.backward()
    optimizer.step()

    return loss.item()

@torch.no_grad()
def eval_epoch(model, data, device):
    model.eval()
    data = data.to(device)

    x_dict = model(data)
    pred = model.predict_batter_OBP(x_dict)

    y = data["batter"].y.float().to(device)
    loss = F.mse_loss(pred, y)
    

    return loss.item(),y,pred

@torch.no_grad()
def get_batter_predictions(model, graph, device):
    model.eval()
    graph = graph.to(device)

    x_dict = model(graph)
    pred = model.predict_batter_OBP(x_dict)

    # Move to CPU
    pred = pred.cpu().numpy()
    y_true = graph["batter"].y.cpu().numpy()
    mask = graph["batter"].mask.cpu().numpy().astype(bool)

    return pred[mask], y_true[mask]

@torch.no_grad()
def get_batter_embeddings(model, graph, device):
    model.eval()
    graph = graph.to(device)

    x_dict = model(graph)
    emb = x_dict["batter"]                  # shape: [num_batters, hidden]
    mask = graph["batter"].mask.bool()      # only batters active this season

    return emb[mask].cpu().numpy(), mask.cpu().numpy()

def feature_embd_analysis(model,graph,device):
    batter_emb, mask = get_batter_embeddings(model,graph,device)
    pca = PCA(n_components=2)
    emb_2d = pca.fit_transform(batter_emb)

    true_obp = graph["batter"].y[graph["batter"].mask.bool()].cpu().numpy()

    plt.figure(figsize=(7,6))
    sc = plt.scatter(
        emb_2d[:,0], emb_2d[:,1],
        c=true_obp, cmap="viridis", s=25, alpha=0.7
    )
    plt.colorbar(sc, label="True OBP")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PCA of Learned Batter Embeddings (colored by OBP)")
    plt.grid(True)
    plt.show()

    raw_feats = graph["batter"].x[graph["batter"].mask.bool()].cpu().numpy()

    pca_raw = PCA(n_components=2)
    raw_2d = pca_raw.fit_transform(raw_feats)

    plt.figure(figsize=(7,6))
    sc = plt.scatter(
        raw_2d[:,0], raw_2d[:,1],
        c=true_obp, cmap="viridis", s=25, alpha=0.7
    )
    plt.colorbar(sc, label="True OBP")
    plt.xlabel("PC1 (raw)")
    plt.ylabel("PC2 (raw)")
    plt.title("PCA of Raw Batter Features")
    plt.grid(True)
    plt.show()


@torch.no_grad()
def permutation_importance(model, graph, device):
    model.eval()
    graph = graph.to(device)

    # Baseline
    x_dict = model(graph)
    pred = model.predict_batter_OBP(x_dict)
    mask = graph["batter"].mask.bool()
    y = graph["batter"].y
    base_mse = F.mse_loss(pred[mask], y[mask]).item()

    X = graph["batter"].x.clone()
    importances = []

    for j in range(X.size(1)):
        perm = torch.randperm(X.size(0))
        graph["batter"].x[:, j] = X[perm, j]

        x_dict = model(graph)
        pred = model.predict_batter_OBP(x_dict)
        mse = F.mse_loss(pred[mask], y[mask]).item()

        importances.append(mse - base_mse)

        graph["batter"].x[:, j] = X[:, j]  # restore

    return np.array(importances)

def get_batter_feature_names(path, season):
    """
    Returns the batter feature names in the SAME order
    as used to build batter.x
    """
    batting_files = [
        os.path.join(path, f)
        for f in os.listdir(path)
        if season in f and "batting" in f
    ]

    if not batting_files:
        raise RuntimeError(f"No batting files found for season {season}")

    df = pd.read_csv(batting_files[0])

    feature_names = [c for c in df.columns if c not in ["ID", "OBP"]]
    return feature_names

if __name__ == '__main__':
    main()

