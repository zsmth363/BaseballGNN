from torch_geometric.nn import GraphConv, HeteroConv, SAGEConv
import torch
import torch.nn as nn
import torch.nn.functional as F


class SeasonOBPModel(nn.Module):
    """
    Heterogeneous GraphSAGE model that predicts each batter's next-season OBP (node regression).

    Args:
        num_pitchers, num_batters: node counts (global ID mappings).
        pitcher_in, batter_in: input feature widths.
        embed_dim: size of the learned per-player embedding concatenated to the stats; 0 disables it.
        hidden: width of the conv layers and the prediction MLP.
        num_layers: number of HeteroConv layers; 0 skips message passing (an MLP on batter features).
        dropout: dropout probability applied after each conv layer and before the prediction MLP.
        weighted: if True, each conv is a GraphConv with sum aggregation over the graph's
            `edge_weight` (normalized per destination node, so it is a weighted mean of neighbors);
            if False, SAGEConv with an unweighted mean. Same root + neighbor structure either way.
        residual: if True, the prediction is data["batter"].base (the ridge reference's prediction,
            set by pipeline.load_graphs) plus the network output, and the last layer starts at zero,
            so training starts from the ridge prediction and learns a correction.

    Parameter names (conv1, conv2, pitcher_emb, batter_emb, batter_mlp.0/.2) match the original
    two-layer model, so its checkpoints still load with num_layers=2, dropout=0.
    """

    def __init__(self, num_pitchers, num_batters,
                 pitcher_in, batter_in,
                 embed_dim=16, hidden=64, num_layers=2, dropout=0.0, weighted=False, residual=False):
        super().__init__()
        self.weighted = weighted
        self.residual = residual
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.dropout = dropout

        # embeddings
        if embed_dim > 0:
            self.pitcher_emb = nn.Embedding(num_pitchers, embed_dim)
            self.batter_emb  = nn.Embedding(num_batters,  embed_dim)

        # GNN layers, registered as conv1, conv2, ...
        p_dim, b_dim = pitcher_in + embed_dim, batter_in + embed_dim
        for i in range(num_layers):
            if weighted:
                layer = lambda i_dim, o_dim: GraphConv((i_dim, o_dim), hidden, aggr="add")
            else:
                layer = lambda i_dim, o_dim: SAGEConv((i_dim, o_dim), hidden)
            conv = HeteroConv({
                ("pitcher","obp","batter"): layer(p_dim, b_dim),
                ("batter","rev_obp","pitcher"): layer(b_dim, p_dim),
            }, aggr="mean")
            self.add_module(f"conv{i + 1}", conv)
            p_dim = b_dim = hidden

        # Predict batter OBP (node regression)
        self.batter_mlp = nn.Sequential(
            nn.Linear(b_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )
        if residual:
            nn.init.zeros_(self.batter_mlp[2].weight)
            nn.init.zeros_(self.batter_mlp[2].bias)

    def forward(self, data):
        """Returns x_dict = {"pitcher": [Np, d], "batter": [Nb, d]} after the conv layers."""
        p = data["pitcher"].x
        b = data["batter"].x

        # augment stats with embeddings
        if self.embed_dim > 0:
            p_idx = torch.arange(p.size(0), device=p.device)
            b_idx = torch.arange(b.size(0), device=b.device)
            p = torch.cat([p, self.pitcher_emb(p_idx)], dim=1)
            b = torch.cat([b, self.batter_emb(b_idx)],  dim=1)

        x_dict = {"pitcher": p, "batter": b}
        extra = {"edge_weight_dict": data.edge_weight_dict} if self.weighted else {}
        for i in range(self.num_layers):
            x_dict = getattr(self, f"conv{i + 1}")(x_dict, data.edge_index_dict, **extra)
            x_dict = {k: F.dropout(torch.relu(v), self.dropout, self.training) for k, v in x_dict.items()}

        if self.residual:
            if "base" not in data["batter"]:
                raise ValueError("residual model needs data['batter'].base (see pipeline.load_graphs)")
            x_dict["batter_base"] = data["batter"].base
        return x_dict

    def predict_batter_OBP(self, x_dict):
        h = x_dict["batter"]
        if self.num_layers == 0:
            h = F.dropout(h, self.dropout, self.training)
        out = self.batter_mlp(h).squeeze(-1)
        return out + x_dict["batter_base"] if self.residual else out
