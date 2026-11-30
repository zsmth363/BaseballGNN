import torch
from torch_geometric.data import HeteroData
from torch_geometric.utils import scatter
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


EDGE_SEASONS = ("next", "current")
EDGE_WEIGHTS = ("none", "pa")


def load_all_data(path, train_seasons, val_season, test_season, features=None, label_all_seasons=False,
                  edge_season="next", edge_weight="none"):
    """
    Build the training graphs, validation graph, and test graph with shared global ID mappings.

    Args:
        label_all_seasons: if True, training uses one graph per training season, each with its own
            features, next-season targets, and next-season edges, so every season's batters are
            labeled. If False (legacy), training uses a single graph with the last training
            season's features and targets plus edges from all training seasons
            (build_multi_season_graph).
        edge_season: "next" (legacy) builds the graph for feature season s from season s+1 matchups,
            the season being predicted. "current" uses season s matchups, known at prediction time.
        edge_weight: "none" leaves edges unweighted (mean over neighbors). "pa" stores, per edge type,
            each edge's plate appearances normalized over the destination node's incoming edges
            (`edge_weight`, summing to 1 per node), for a PA-weighted mean [04.12].

    Returns:
        (train_graphs: list[HeteroData], val_graph, test_graph, pmapping, bmapping)
    """
    if edge_season not in EDGE_SEASONS or edge_weight not in EDGE_WEIGHTS:
        raise ValueError(f"edge_season must be one of {EDGE_SEASONS} and edge_weight one of {EDGE_WEIGHTS}")
    opts = dict(edge_season=edge_season, edge_weight=edge_weight)
    seasons = train_seasons + [val_season, test_season, str(int(test_season)+1)] # Need to include ids for the target season of the test graph
    all_files = [_ for _ in os.listdir(path) if any(season in _ for season in seasons)]

    # Build global ID mappings (stable across all seasons)
    pmapping, bmapping = build_global_mappings(all_files, path)

    # Build training graph(s)
    if label_all_seasons:
        train_graphs = [build_season_graph(s, path, pmapping, bmapping, features, **opts)[0] for s in train_seasons]
    else:
        train_graphs = [build_multi_season_graph(train_seasons, path, pmapping, bmapping, features, **opts)]

    # Build validation & test graphs (single-season)
    val_graph, _, _  = build_season_graph(val_season, path, pmapping, bmapping, features, **opts)
    test_graph, _, _  = build_season_graph(test_season, path, pmapping, bmapping, features, **opts)

    return train_graphs, val_graph, test_graph, pmapping, bmapping

def build_multi_season_graph(seasons, path, pmapping, bmapping, features=None, edge_season="next",
                             edge_weight="none"):

    num_pitchers = len(pmapping)
    num_batters  = len(bmapping)

    # ------------------------------------
    # 1. Use *last* training season features,
    #    NOT averages across all seasons.
    # ------------------------------------
    last_season = seasons[-1]
    last_graph, last_pmask, last_bmask  = build_season_graph(
        last_season, path, pmapping, bmapping, features, edge_season=edge_season
    )
    pitcher_x = last_graph["pitcher"].x
    batter_x  = last_graph["batter"].x
    batter_y  = last_graph["batter"].y
    batter_mask = last_graph["batter"].mask

    # ------------------------------------
    # 2. Concatenate edges from ALL training seasons
    # ------------------------------------
    edge_list = []
    pa_list = []

    for season in seasons:
        g, _, _ = build_season_graph(season, path, pmapping, bmapping, features, edge_season=edge_season)
        edge_list.append(g["pitcher", "obp", "batter"].edge_index)
        pa_list.append(g["pitcher", "obp", "batter"].pa)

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
    if edge_weight == "pa":
        set_pa_edge_weights(data, torch.cat(pa_list))

    return data

def build_season_graph(season, path, pmapping, bmapping, features=None, edge_season="next", edge_weight="none"):

    pitching_files = [f for f in os.listdir(path) if season in f and "pitching" in f]
    batting_files  = [f for f in os.listdir(path) if season in f and "batting"  in f]
    next_season = str(int(season)+1)
    next_batting_files = [f for f in os.listdir(path) if next_season in f and "batting" in f] # next-season OBP is the batter target
    edge_file_season = next_season if edge_season == "next" else season  # see load_all_data
    obp_files      = [f for f in os.listdir(path) if edge_file_season in f and "obp" in f]

    data = HeteroData()

    pitching_dim = PITCHING_DIM

    # Build aligned, global-feature matrices (zero-filled for missing players)
    data["pitcher"].x, pmask = load_pitcher_features(pitching_files, path, pmapping, pitching_dim)
    data["batter"].x,data["batter"].y, bmask  = load_batter_features(batting_files, next_batting_files, path, bmapping, features)

    data["pitcher"].mask = pmask
    data["batter"].mask = bmask

    # Build edges
    edge_index, edge_attr, edge_pa = load_edges(obp_files, path, pmapping, bmapping)
    data["pitcher", "obp", "batter"].edge_index = edge_index
    data["pitcher", "obp", "batter"].y = edge_attr
    data["pitcher", "obp", "batter"].pa = edge_pa

    # Add reverse edges
    data["batter", "rev_obp", "pitcher"].edge_index = edge_index.flip(0).clone()
    if edge_weight == "pa":
        set_pa_edge_weights(data, edge_pa)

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

    """Returns (edge_index [2, E], edge OBP [E], edge PA [E]); PA is 1 for files without a `pa` column."""
    edge_list = []
    attr_list = []
    pa_list = []

    for f in files:
        df = pd.read_csv(os.path.join(path, f))
        df["pitcher"] = df["pitcher"].map(pmapping)
        df["batter"]  = df["batter"].map(bmapping)

        edge_list.append(df[["pitcher", "batter"]].values)
        attr_list.append(df["obp"].values)
        pa_list.append(df["pa"].values if "pa" in df.columns else np.ones(len(df)))

    if len(edge_list) == 0:
        # No edges; return empty tensor
        return (torch.zeros((2,0), dtype=torch.long), torch.zeros((0,), dtype=torch.float32),
                torch.zeros((0,), dtype=torch.float32))

    edge_index = torch.tensor(np.vstack(edge_list), dtype=torch.long).T
    edge_attr  = torch.tensor(np.concatenate(attr_list), dtype=torch.float32)
    edge_pa    = torch.tensor(np.concatenate(pa_list), dtype=torch.float32)

    return edge_index, edge_attr, edge_pa


def set_pa_edge_weights(data, pa):
    """
    Set `edge_weight` on both edge types: each edge's PA divided by the total PA over the
    destination node's incoming edges, so a node's weights sum to 1 and a sum over neighbors is a
    PA-weighted mean (pitcher->batter normalized per batter, batter->pitcher per pitcher).
    """
    for edge_type in [("pitcher", "obp", "batter"), ("batter", "rev_obp", "pitcher")]:
        ei = data[edge_type].edge_index
        dst = ei[1]
        total = scatter(pa, dst, dim=0, dim_size=data[edge_type[2]].num_nodes, reduce="sum")
        data[edge_type].edge_weight = pa / total[dst]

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

def scale_graphs(train_graphs, eval_graphs, clip_z=0.0):
    """
    Standardize node features with one StandardScaler per node type.

    Scalers are fit only on rows of players who appear that season (non-zero rows) across all
    training graphs, so the zero-filled rows of absent players don't distort the mean and std.
    After transforming, absent players' rows are set back to 0 (i.e. the training mean).
    If clip_z > 0, scaled values are clipped to [-clip_z, clip_z]. This guards against features
    that are nearly constant in the fit rows (e.g. Rep/PA within one season) blowing up on other
    seasons.
    Graphs are modified in place (x is replaced).

    Args:
        train_graphs: list of HeteroData used to fit the scalers (and transformed).
        eval_graphs: list of HeteroData transformed with the fitted scalers.

    Returns:
        {"pitcher": StandardScaler, "batter": StandardScaler}
    """
    scalers = {}
    for node in ("pitcher", "batter"):
        present = lambda g: g[node].x.abs().sum(dim=1) > 0
        fit_rows = torch.cat([g[node].x[present(g)] for g in train_graphs]).cpu().numpy()
        scaler = StandardScaler().fit(fit_rows)
        for g in list(train_graphs) + list(eval_graphs):
            keep = present(g)
            x = torch.from_numpy(scaler.transform(g[node].x.cpu().numpy())).float()
            if clip_z > 0:
                x = x.clamp(-clip_z, clip_z)
            x[~keep] = 0.0
            g[node].x = x
        scalers[node] = scaler
    return scalers
