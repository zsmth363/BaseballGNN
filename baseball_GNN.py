import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pybaseball import statcast
from torch_geometric.nn import GATConv
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

# Fetches One Week of Data
start_date = '2023-07-01'
end_date = '2023-07-07'

print("Fetching Data")
data = statcast(start_dt=start_date, end_dt=end_date)
data = data[['pitcher', 'batter', 'release_speed', 'pitch_type', 'events']]

data['hit'] = data['events'].notnull().astype(int)
data['pitch_type'] = data['pitch_type'].fillna('unknown')

pitch_mapping = {p: i for i, p in enumerate(data['pitch_type'].unique())}
data['pitch_type_encoded'] = data['pitch_type'].map(pitch_mapping)

data['release_speed'] = data['release_speed'].fillna(0)
data['pitch_type_encoded'] = data['pitch_type_encoded'].fillna(-1)

batter_stats = data.groupby('batter').agg({'hit': ['sum', 'count']})
batter_stats.columns = ['hits', 'pa']
batter_stats['avg'] = batter_stats['hits'] / batter_stats['pa']
batter_stats = batter_stats.fillna(0)

pitcher_stats = data.groupby('pitcher').agg({'hit': ['sum', 'count']})
pitcher_stats.columns = ['hits_allowed', 'pitches_thrown']
pitcher_stats['avg_allowed'] = pitcher_stats['hits_allowed'] / pitcher_stats['pitches_thrown']
pitcher_stats = pitcher_stats.fillna(0)

scaler_b = StandardScaler()
scaler_p = StandardScaler()
batter_stats_scaled = pd.DataFrame(scaler_b.fit_transform(batter_stats),
                                   index=batter_stats.index,
                                   columns=batter_stats.columns)
pitcher_stats_scaled = pd.DataFrame(scaler_p.fit_transform(pitcher_stats),
                                    index=pitcher_stats.index,
                                    columns=pitcher_stats.columns)

batters_map = {b: i for i, b in enumerate(data['batter'].unique())}
pitchers_map = {p: i + len(batters_map) for i, p in enumerate(data['pitcher'].unique())}

num_nodes = len(batters_map) + len(pitchers_map)
node_features = torch.zeros((num_nodes, 3))

for b, idx in batters_map.items():
    if b in batter_stats_scaled.index:
        node_features[idx] = torch.tensor(batter_stats_scaled.loc[b].values, dtype=torch.float)
for p, idx in pitchers_map.items():
    if p in pitcher_stats_scaled.index:
        node_features[idx] = torch.tensor(pitcher_stats_scaled.loc[p].values, dtype=torch.float)
      
# Edge creation
edge_index = []
y = []

for _, row in data.iterrows():
    b_idx = batters_map[row['batter']]
    p_idx = pitchers_map[row['pitcher']]
    edge_index.append([p_idx, b_idx])
    y.append(row['hit'])

edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()  # [2, num_edges]
y = torch.tensor(y, dtype=torch.float)  # [num_edges]

# Split of taining and test data
num_edges = edge_index.size(1)
indices = torch.randperm(num_edges)
train_size = int(0.8 * num_edges)
train_idx = indices[:train_size]
test_idx = indices[train_size:]

edge_index_train = edge_index[:, train_idx]
edge_index_test = edge_index[:, test_idx]
y_train = y[train_idx]
y_test = y[test_idx]

# GNN
class BatterPitcherEdgeGNN(nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads=2, concat=True)
        self.conv2 = GATConv(hidden_channels*2, hidden_channels, heads=1, concat=True)
        self.edge_mlp = nn.Linear(hidden_channels*2, 1)  # combine batter+pitcher embeddings
    
    def forward(self, x, edge_index):
        x = F.elu(self.conv1(x, edge_index))
        x = F.elu(self.conv2(x, edge_index))
        # edge-level prediction
        b_emb = x[edge_index[0]]  # batter nodes
        p_emb = x[edge_index[1]]  # pitcher nodes
        edge_emb = torch.cat([b_emb, p_emb], dim=1)
        return torch.sigmoid(self.edge_mlp(edge_emb)).squeeze()

model = BatterPitcherEdgeGNN(in_channels=3, hidden_channels=16)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = nn.BCELoss()

# Start of Training
print("Training")
for epoch in range(50):
    model.train()
    optimizer.zero_grad()
    out = model(node_features, edge_index)
    loss = criterion(out, y)
    loss.backward()
    optimizer.step()
    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

# Model Evauluation
model.eval()
with torch.no_grad():
    pred = model(node_features, edge_index).numpy()

auc = roc_auc_score(y.numpy(), pred)
print(f"Hit Prediction AUC : {auc:.4f}")

