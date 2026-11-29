import torch
from torch_geometric.data import HeteroData
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from baseball_gnn.config import BATTING_COUNT_FIELDS, BATTING_DIM, PITCHING_DIM


def batter_feature_frame(df, features=None):
    """
    Turn one season's batting CSV into the batter feature table, in CSV column order.

    Args:
        df: DataFrame read from a {season}_batting_data.csv file (has ID and OBP).
        features: object with bool attributes `include_current_obp` and `per_pa_rates`
            (e.g. run_config.FeatureConfig), or None for the defaults (both False).
              include_current_obp: keep this season's OBP as a feature (the target is next season's).
              per_pa_rates: divide BATTING_COUNT_FIELDS by PA and rename them "<stat>/PA".

    Returns:
        DataFrame [rows, features] without ID. Default: 89 columns; +1 with include_current_obp.
    """
    include_obp = getattr(features, "include_current_obp", False)
    per_pa = getattr(features, "per_pa_rates", False)

    drop = ["ID"] if include_obp else ["ID", "OBP"]
    out = df.drop(columns=drop).astype("float64")
    if per_pa:
        counts = [c for c in BATTING_COUNT_FIELDS if c in out.columns]
        out[counts] = out[counts].div(df["PA"], axis=0)
        out = out.rename(columns={c: f"{c}/PA" for c in counts})
    return out


def batter_feature_names(path, season, features=None):
    """Batter feature names for a season's batting file, in the same order as batter.x."""
    files = sorted(f for f in os.listdir(path) if str(season) in f and "batting" in f)
    if not files:
        raise RuntimeError(f"No batting files found for season {season}")
    return list(batter_feature_frame(pd.read_csv(os.path.join(path, files[0])), features).columns)


def load_all_data(path, train_seasons, val_season, test_season, features=None):

    seasons = train_seasons + [val_season, test_season, str(int(test_season)+1)] # Need to include ids for the target season of the test graph
    all_files = [_ for _ in os.listdir(path) if any(season in _ for season in seasons)]

    # Build global ID mappings (stable across all seasons)
    pmapping, bmapping = build_global_mappings(all_files, path)

    # Build training graph from multiple seasons combined
    train_graph = build_multi_season_graph(train_seasons, path, pmapping, bmapping, features)

    # Build validation & test graphs (single-season)
    val_graph, _, _  = build_season_graph(val_season, path, pmapping, bmapping, features)
    test_graph, _, _  = build_season_graph(test_season, path, pmapping, bmapping, features)

    return train_graph, val_graph, test_graph, pmapping, bmapping

def build_multi_season_graph(seasons, path, pmapping, bmapping, features=None):

    num_pitchers = len(pmapping)
    num_batters  = len(bmapping)

    # ------------------------------------
    # 1. Use *last* training season features,
    #    NOT averages across all seasons.
    # ------------------------------------
    last_season = seasons[-1]
    last_graph, last_pmask, last_bmask  = build_season_graph(
        last_season, path, pmapping, bmapping, features
    )
    pitcher_x = last_graph["pitcher"].x
    batter_x  = last_graph["batter"].x
    batter_y  = last_graph["batter"].y
    batter_mask = last_graph["batter"].mask

    # ------------------------------------
    # 2. Concatenate edges from ALL training seasons
    # ------------------------------------
    edge_list = []
    attr_list = []

    for season in seasons:
        g, _, _ = build_season_graph(season, path, pmapping, bmapping, features)
        edge_list.append(g["pitcher", "obp", "batter"].edge_index)

    all_edge_index = torch.cat(edge_list, dim=1)
    # all_edge_attr  = torch.cat(attr_list, dim=0)

    # ------------------------------------
    # 3. Build final train graph
    # ------------------------------------
    data = HeteroData()
    data["pitcher"].x = pitcher_x
    data["pitcher"].mask = last_pmask

    data["batter"].x  = batter_x
    data["batter"].y  = batter_y          # <-- SEASON OBP TARGET
    data["batter"].mask = batter_mask     # <-- WHO APPEARED THIS SEASON

    data["pitcher", "obp", "batter"].edge_index = all_edge_index
    data["batter", "rev_obp", "pitcher"].edge_index = all_edge_index.flip(0)

    return data

def build_season_graph(season, path, pmapping, bmapping, features=None):

    pitching_files = [f for f in os.listdir(path) if season in f and "pitching" in f]
    batting_files  = [f for f in os.listdir(path) if season in f and "batting"  in f]
    next_season = str(int(season)+1)
    next_batting_files = [f for f in os.listdir(path) if next_season in f and "batting" in f] # next-season OBP is the batter target
    obp_files      = [f for f in os.listdir(path) if next_season in f and "obp"      in f] # Need to use the obp of the next season as targets

    data = HeteroData()

    pitching_dim = PITCHING_DIM

    # Build aligned, global-feature matrices (zero-filled for missing players)
    data["pitcher"].x, pmask = load_pitcher_features(pitching_files, path, pmapping, pitching_dim)
    data["batter"].x,data["batter"].y, bmask  = load_batter_features(batting_files, next_batting_files, path, bmapping, features)

    data["pitcher"].mask = pmask
    data["batter"].mask = bmask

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
        if df.isnull().values.any():

            print("DataFrame contains NaNs")
        for _, row in df.iterrows():
            idx = mapping[row["ID"]]  # global index
            feats = torch.tensor(row.drop(labels=["ID"]).values,
                                 dtype=torch.float32)
            x[idx] = feats
            mask[idx] = 1.0  # Mark player as active this season

    return x, mask

def load_batter_features(files, target_files, path, mapping, features=None):
    """
    Features come from this season's batting files (`files`), built by batter_feature_frame;
    the target is each batter's OBP from next season's batting files (`target_files`).
    mask is 1 only for batters who appear in both seasons.
    """
    frames = [(pd.read_csv(os.path.join(path, f))) for f in files]
    frames = [(df["ID"], batter_feature_frame(df, features)) for df in frames]
    feature_dim = frames[0][1].shape[1] if frames else BATTING_DIM + int(getattr(features, "include_current_obp", False))

    x = torch.zeros((len(mapping), feature_dim), dtype=torch.float32)
    y = torch.zeros(len(mapping), dtype=torch.float32)        # target: next-season OBP
    appeared = torch.zeros(len(mapping), dtype=torch.float32) # 1 if player appeared this season
    has_target = torch.zeros(len(mapping), dtype=torch.float32)

    for ids, feats in frames:
        idx = torch.tensor([mapping[bid] for bid in ids], dtype=torch.long)
        x[idx] = torch.tensor(feats.values, dtype=torch.float32)
        appeared[idx] = 1.0

    for f in target_files:
        df = pd.read_csv(os.path.join(path,f))
        for bid, obp in zip(df["ID"], df["OBP"]):
            idx = mapping.get(bid)
            if idx is not None:
                y[idx] = obp
                has_target[idx] = 1.0

    mask = appeared * has_target
    return x, y, mask

def load_pitcher_features(files, path, mapping, feature_dim):
    x = torch.zeros((len(mapping), feature_dim), dtype=torch.float32)
    mask = torch.zeros(len(mapping), dtype=torch.float32)

    for f in files:
        df = pd.read_csv(os.path.join(path,f))
        for _, row in df.iterrows():
            pid = row["ID"]
            idx = mapping[pid]
            feats = torch.tensor(row.drop(labels=["ID"]).values, dtype=torch.float32)
            x[idx] = feats
            mask[idx] = 1.0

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

def scale_graph_features(train_graph, val_graph, test_graph):
    # ---- Pitchers ----
    p_train = train_graph["pitcher"].x.cpu().numpy()
    p_scaler = StandardScaler()
    p_scaler.fit(p_train)

    train_graph["pitcher"].x = torch.from_numpy(
        p_scaler.transform(p_train)
    ).float()

    val_graph["pitcher"].x = torch.from_numpy(
        p_scaler.transform(val_graph["pitcher"].x.cpu().numpy())
    ).float()

    test_graph["pitcher"].x = torch.from_numpy(
        p_scaler.transform(test_graph["pitcher"].x.cpu().numpy())
    ).float()

    # ---- Batters ----
    b_train = train_graph["batter"].x.cpu().numpy()
    b_scaler = StandardScaler()
    b_scaler.fit(b_train)

    train_graph["batter"].x = torch.from_numpy(
        b_scaler.transform(b_train)
    ).float()

    val_graph["batter"].x = torch.from_numpy(
        b_scaler.transform(val_graph["batter"].x.cpu().numpy())
    ).float()

    test_graph["batter"].x = torch.from_numpy(
        b_scaler.transform(test_graph["batter"].x.cpu().numpy())
    ).float()

    return train_graph, val_graph, test_graph, p_scaler, b_scaler

