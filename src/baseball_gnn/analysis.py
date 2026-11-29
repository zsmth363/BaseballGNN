"""Post-training analysis: embeddings, PCA plots, permutation importance."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA

from baseball_gnn.visualization import plot_pca


@torch.no_grad()
def get_batter_embeddings(model, graph, device):
    model.eval()
    graph = graph.to(device)

    x_dict = model(graph)
    emb = x_dict["batter"]                  # shape: [num_batters, hidden]
    mask = graph["batter"].mask.bool()      # only batters active this season

    return emb[mask].cpu().numpy(), mask.cpu().numpy()

def feature_embd_analysis(model, graph, device, out_dir=None):
    """
    PCA of learned batter embeddings and of raw batter features, colored by target OBP.
    Returns (embedding_fig, raw_fig). Saves both to out_dir if given.
    """
    batter_emb, mask = get_batter_embeddings(model,graph,device)
    pca = PCA(n_components=2)
    emb_2d = pca.fit_transform(batter_emb)

    true_obp = graph["batter"].y[graph["batter"].mask.bool()].cpu().numpy()

    emb_fig = plot_pca(
        emb_2d, true_obp,
        title="PCA of learned batter embeddings",
        path=None if out_dir is None else Path(out_dir) / "pca_embeddings.png",
    )

    raw_feats = graph["batter"].x[graph["batter"].mask.bool()].cpu().numpy()

    pca_raw = PCA(n_components=2)
    raw_2d = pca_raw.fit_transform(raw_feats)

    raw_fig = plot_pca(
        raw_2d, true_obp,
        title="PCA of raw batter features",
        xlabel="PC1 (raw)", ylabel="PC2 (raw)",
        path=None if out_dir is None else Path(out_dir) / "pca_raw_features.png",
    )
    return emb_fig, raw_fig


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
