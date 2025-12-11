import torch
from torch_geometric.data import HeteroData, DataLoader
from torch_geometric.transforms import RandomLinkSplit
from torch_geometric.utils import to_undirected
import os
import numpy as np
import pandas as pd



def load_all_data(path, train_seasons, val_season, test_season):

    seasons = train_seasons + [val_season, test_season, str(int(test_season)+1)] # Need to include ids for the target season of the test graph
    all_files = [_ for _ in os.listdir(path) if any(season in _ for season in seasons)]

    # Build global ID mappings (stable across all seasons)
    pmapping, bmapping = build_global_mappings(all_files, path)

    # Build training graph from multiple seasons combined
    train_graph = build_multi_season_graph(train_seasons, path, pmapping, bmapping)

    # Build validation & test graphs (single-season)
    val_graph  = build_season_graph(val_season, path, pmapping, bmapping)[0]
    test_graph = build_season_graph(test_season, path, pmapping, bmapping)[0]

    return train_graph, val_graph, test_graph, pmapping, bmapping

def build_multi_season_graph(seasons, path, pmapping, bmapping):

    num_pitchers = len(pmapping)
    num_batters  = len(bmapping)

    # Global feature matrices (same shape every season!)
    pitcher_x = torch.zeros((num_pitchers, 5), dtype=torch.float32)
    batter_x  = torch.zeros((num_batters, 9), dtype=torch.float32)

    edge_list = []
    attr_list = []

    pmask = torch.zeros(num_pitchers, dtype=torch.float32)
    bmask = torch.zeros(num_batters, dtype=torch.float32)

    for season in seasons:
        g, pmask_update, bmask_update = build_season_graph(season, path, pmapping, bmapping)

        # Aggregate features across seasons
        pitcher_x = pitcher_x + g["pitcher"].x
        batter_x  = batter_x  + g["batter"].x

        pmask += pmask_update
        bmask += bmask_update

        # Collect edges
        edge_list.append(g["pitcher", "obp", "batter"].edge_index)
        attr_list.append(g["pitcher", "obp", "batter"].y)

    # Finalize train graph
    data = HeteroData()

    psafe = pmask.clone()
    psafe[psafe == 0] = 1  # prevent division by zero

    bsafe = bmask.clone()
    bsafe[bsafe == 0] = 1  # prevent division by zero

    data["pitcher"].x = pitcher_x / psafe.unsqueeze(1)
    data["batter"].x  = batter_x  / bsafe.unsqueeze(1)

    # Merge edges
    edge_index = torch.cat(edge_list, dim=1)
    data["pitcher", "obp", "batter"].edge_index = edge_index
    data["pitcher", "obp", "batter"].y = torch.cat(attr_list)

    # Add reverse edges
    data["batter", "rev_obp", "pitcher"].edge_index = edge_index.flip(0).clone()

    return data

def build_season_graph(season, path, pmapping, bmapping):

    pitching_files = [f for f in os.listdir(path) if season in f and "pitching" in f]
    batting_files  = [f for f in os.listdir(path) if season in f and "batting"  in f]
    obp_files      = [f for f in os.listdir(path) if str(int(season)+1) in f and "obp"      in f] # Need to use the obp of the next season as targets

    data = HeteroData()

    # Build aligned, global-feature matrices (zero-filled for missing players)
    data["pitcher"].x, pmask = load_node_features_aligned(pitching_files, path, pmapping, 5)
    data["batter"].x, bmask  = load_node_features_aligned(batting_files,  path, bmapping, 9)

    # Build edges
    edge_index, edge_attr = load_edges(obp_files, path, pmapping, bmapping)
    data["pitcher", "obp", "batter"].edge_index = edge_index
    data["pitcher", "obp", "batter"].y = edge_attr

    # Add reverse edges
    data["batter", "rev_obp", "pitcher"].edge_index = edge_index.flip(0).clone()

    return data, pmask, bmask

def load_node_features_aligned(files, path, mapping, feature_dim):

    x = torch.zeros((len(mapping), feature_dim), dtype=torch.float32)
    mask = torch.zeros(len(mapping), dtype=torch.float32)
    for f in files:
        df = pd.read_csv(os.path.join(path, f))

        for _, row in df.iterrows():
            idx = mapping[row["ID"]]  # global index
            feats = torch.tensor(row.drop(labels=["ID"]).values,
                                 dtype=torch.float32)
            x[idx] = feats
            mask[idx] = 1.0  # Mark player as active this season

    return x, mask

def load_edges(files, path, pmapping, bmapping):

    edge_list = []
    attr_list = []

    for f in files:
        df = pd.read_csv(os.path.join(path, f))
        df["pitcher"] = df["pitcher"].map(pmapping)
        df["batter"]  = df["batter"].map(bmapping)

        edge_list.append(df[["pitcher", "batter"]].values)
        attr_list.append(df["obp"].values)

    if len(edge_list) == 0:
        # No edges; return empty tensor
        return torch.zeros((2,0), dtype=torch.long), torch.zeros((0,), dtype=torch.float32)

    edge_index = torch.tensor(np.vstack(edge_list), dtype=torch.long).T
    edge_attr  = torch.tensor(np.concatenate(attr_list), dtype=torch.float32)

    return edge_index, edge_attr

def build_global_mappings(all_files, path):
    p_ids = set()
    b_ids = set()

    for f in all_files:
        if "pitching" in f:
            df = pd.read_csv(os.path.join(path, f))
            p_ids.update(df["ID"].unique())
        if "batting" in f:
            df = pd.read_csv(os.path.join(path, f))
            b_ids.update(df["ID"].unique())

    pmapping = {pid: i for i, pid in enumerate(sorted(p_ids))}
    bmapping = {bid: i for i, bid in enumerate(sorted(b_ids))}

    return pmapping, bmapping

