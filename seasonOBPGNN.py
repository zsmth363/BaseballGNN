from torch_geometric.nn import HeteroConv, SAGEConv
import torch
import torch.nn as nn
import torch.nn.functional as F


class SeasonOBPModel(nn.Module):
    def __init__(self, num_pitchers, num_batters,
                 pitcher_in, batter_in,
                 embed_dim=16, hidden=64):
        super().__init__()

        # embeddings
        self.pitcher_emb = nn.Embedding(num_pitchers, embed_dim)
        self.batter_emb  = nn.Embedding(num_batters,  embed_dim)

        # GNN
        self.conv1 = HeteroConv({
            ("pitcher","obp","batter"): SAGEConv((pitcher_in+embed_dim,
                                                  batter_in+embed_dim),
                                                  hidden),
            ("batter","rev_obp","pitcher"): SAGEConv((batter_in+embed_dim,
                                                  pitcher_in+embed_dim),
                                                  hidden),
        }, aggr="mean")

        self.conv2 = HeteroConv({
            ("pitcher","obp","batter"): SAGEConv((hidden,hidden), hidden),
            ("batter","rev_obp","pitcher"): SAGEConv((hidden,hidden), hidden),
        }, aggr="mean")

        # Now predict **batter OBP** (node regression)
        self.batter_mlp = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, data):
        # augment stats with embeddings
        p_stats = data["pitcher"].x
        b_stats = data["batter"].x

        p_idx = torch.arange(p_stats.size(0), device=p_stats.device)
        b_idx = torch.arange(b_stats.size(0), device=b_stats.device)

        p = torch.cat([p_stats, self.pitcher_emb(p_idx)], dim=1)
        b = torch.cat([b_stats, self.batter_emb(b_idx)],  dim=1)

        x_dict = {"pitcher": p, "batter": b}

        x_dict = self.conv1(x_dict, data.edge_index_dict)
        x_dict = {k: torch.relu(v) for k, v in x_dict.items()}

        x_dict = self.conv2(x_dict, data.edge_index_dict)
        x_dict = {k: torch.relu(v) for k, v in x_dict.items()}

        return x_dict

    def predict_batter_OBP(self, x_dict):
        return self.batter_mlp(x_dict["batter"]).squeeze(-1)
