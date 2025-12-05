import torch
from torch_geometric.data import HeteroData
import os
import pandas as pd

def main():
    path_to_data = ".\\data\\gnn_data"

    pitching_files = [_ for _ in os.listdir(path_to_data) if "pitching" in _]
    batting_files = [_ for _ in os.listdir(path_to_data) if "batting" in _]
    pitch_seq_files = [_ for _ in os.listdir(path_to_data) if "obp" in _]

    data = HeteroData()

    for pfile,bfile,sfile in zip(pitching_files,batting_files,pitch_seq_files):
        print(pfile)
        pitching_feats, pmapping = read_node_csv(os.path.join(path_to_data,pfile),"pitcher","ID")
        batting_feats, bmapping = read_node_csv(os.path.join(path_to_data,bfile),"batter","ID")
        edge_index, edge_attr = read_edge_csv(os.path.join(path_to_data,sfile))
        data["pitcher"].x = pitching_feats
        data["batter"].x = batting_feats
        data["pitcher","obp", "batter"].edge_index = edge_index
        data["batter","obp","pitcher"].edge_index = edge_index.flip(0)

def read_node_csv(path, node_type, index_col,**kwargs):
    df = pd.read_csv(path, index_col=index_col, **kwargs)
    mapping = {index: i for i, index in enumerate(df.index.unique())}
    feats = torch.tensor(df.values)
    return feats,mapping

def read_edge_csv(path):
    df = pd.read_csv(path)
    edge_index = torch.tensor(df[["pitcher","batter"]].values).t()
    edge_attr = torch.tensor(df["obp"].values)
    return edge_index, edge_attr


if __name__ == "__main__":
    main()