from torch_geometric.nn import HeteroConv, SAGEConv
import torch
import torch.nn as nn
import torch.nn.functional as F


class OBPGraphModelWithEmbeddings(nn.Module):
    def __init__(self,
                 num_pitchers,
                 num_batters,
                 in_channels_pitcher,
                 in_channels_batter,
                 embed_dim=16,
                 hidden=64):
        super().__init__()

        self.num_pitchers = num_pitchers
        self.num_batters  = num_batters
        self.embed_dim    = embed_dim

        self.global_bias = nn.Parameter(torch.zeros(1))
        self.pitcher_bias = nn.Embedding(num_pitchers, 1)
        self.batter_bias  = nn.Embedding(num_batters, 1)

        # Learnable per-player embeddings
        self.pitcher_embed = nn.Embedding(num_pitchers, embed_dim)
        self.batter_embed  = nn.Embedding(num_batters,  embed_dim)

        # First-layer in_channels are (stats + embedding)
        in_p_total = in_channels_pitcher + embed_dim
        in_b_total = in_channels_batter  + embed_dim

        self.conv1 = HeteroConv({
            ("pitcher","obp","batter"): SAGEConv((in_p_total, in_b_total), hidden),
            ("batter","rev_obp","pitcher"): SAGEConv((in_b_total, in_p_total), hidden),
        }, aggr="mean")

        self.conv2 = HeteroConv({
            ("pitcher","obp","batter"): SAGEConv((hidden, hidden), hidden),
            ("batter","rev_obp","pitcher"): SAGEConv((hidden, hidden), hidden),
        }, aggr="mean")

        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def _augment_x_dict(self, data):
        """
        Concatenate stat features with learnable embeddings.
        """
        device = next(self.parameters()).device

        x_pitcher_stats = data["pitcher"].x.to(device)
        x_batter_stats  = data["batter"].x.to(device)

        # indices 0..num_nodes-1 for embedding lookup
        pitcher_idx = torch.arange(self.num_pitchers, device=device)
        batter_idx  = torch.arange(self.num_batters,  device=device)

        p_emb = self.pitcher_embed(pitcher_idx)
        b_emb = self.batter_embed(batter_idx)

        x_pitcher = torch.cat([x_pitcher_stats, p_emb], dim=-1)
        x_batter  = torch.cat([x_batter_stats,  b_emb], dim=-1)

        x_dict = {
            "pitcher": x_pitcher,
            "batter":  x_batter
        }
        return x_dict

    def forward(self, data):
        x_dict = self._augment_x_dict(data)

        x_dict = self.conv1(x_dict, data.edge_index_dict)
        x_dict = {k: F.relu(v) for k, v in x_dict.items()}

        x_dict = self.conv2(x_dict, data.edge_index_dict)
        x_dict = {k: F.relu(v) for k, v in x_dict.items()}

        return x_dict

    def predict_obp(self, x_dict, data):
        src, dst = data["pitcher", "obp", "batter"].edge_index
        h_src = x_dict["pitcher"][src]
        h_dst = x_dict["batter"][dst]
        h = torch.cat([h_src, h_dst], dim=-1)
        base = self.edge_mlp(h).squeeze(-1)
        p_bias = self.pitcher_bias(src).squeeze(-1)
        b_bias = self.batter_bias(dst).squeeze(-1)  
        return self.global_bias + base + p_bias + b_bias,src,dst
