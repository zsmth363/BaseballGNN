"""
Class for GNN to regress OBP
"""
from torch_geometric.nn import HeteroConv, SAGEConv
import torch.nn as nn
import torch

class OBPGraphModel(nn.Module):
    def __init__(self, metadata, hidden=64):
        super().__init__()

        # message passing
        self.conv1 = HeteroConv({
            ("pitcher", "obp", "batter"): SAGEConv((-1, -1), hidden),
            ("batter","rev_obp","pitcher"): SAGEConv((-1,-1), hidden)
        })

        self.conv2 = HeteroConv({
            ("pitcher", "obp", "batter"): SAGEConv(hidden, hidden),
            ("batter","rev_obp","pitcher"): SAGEConv(hidden, hidden)
        })

        # regression head
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, data):
        x_dict = self.conv1(data.x_dict, data.edge_index_dict)
        x_dict = {k: x.relu() for k, x in x_dict.items()}

        x_dict = self.conv2(x_dict, data.edge_index_dict)
        x_dict = {k: x.relu() for k, x in x_dict.items()}

        return x_dict

    def predict_obp(self, x_dict, data):
        src, dst = data["pitcher", "obp", "batter"].edge_index
        h_src = x_dict["pitcher"][src]
        h_dst = x_dict["batter"][dst]
        h = torch.cat([h_src, h_dst], dim=-1)
        return self.edge_mlp(h).squeeze(-1),src,dst
