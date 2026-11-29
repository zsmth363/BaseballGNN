"""Post-training analysis: embeddings, PCA plots, permutation importance."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA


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
