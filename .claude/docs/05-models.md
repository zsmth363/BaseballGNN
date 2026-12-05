# 05 — Models (`src/baseball_gnn/models/`)

## Index
- 05.1 Package exports and shared structure
- 05.2 `SeasonOBPModel` (`season_obp.py`) — in use
- 05.3 `OBPGraphModel` (`obp_edge.py`)
- 05.4 `OBPGraphModelWithEmbeddings` (`obp_edge_emb.py`)
- 05.5 Choosing or adding a model

---

## 05.1 Package exports and shared structure

```python
from baseball_gnn.models import SeasonOBPModel, OBPGraphModel, OBPGraphModelWithEmbeddings
```

All three are `torch.nn.Module`s with two `torch_geometric.nn.HeteroConv` layers. Each layer has a
`SAGEConv` for `("pitcher","obp","batter")` and another for `("batter","rev_obp","pitcher")`,
with ReLU after each layer. `forward(data)` takes a `HeteroData` [04.1] and returns
`x_dict = {"pitcher": Tensor[Np, hidden], "batter": Tensor[Nb, hidden]}`. They differ in input
handling and in the prediction head.

| Model | Predicts | Head method | Works with `training.py` |
|---|---|---|---|
| `SeasonOBPModel` | batter (node) OBP | `predict_batter_OBP(x_dict)` | yes |
| `OBPGraphModel` | matchup (edge) OBP | `predict_obp(x_dict, data)` | no |
| `OBPGraphModelWithEmbeddings` | matchup (edge) OBP | `predict_obp(x_dict, data)` | no |

## 05.2 `SeasonOBPModel`

```python
SeasonOBPModel(num_pitchers, num_batters, pitcher_in, batter_in,
               embed_dim=16, hidden=64, num_layers=2, dropout=0.0, weighted=False, residual=False)
```

| Arg | Type | Meaning |
|---|---|---|
| `num_pitchers` | int | `len(pmapping)` |
| `num_batters` | int | `len(bmapping)` |
| `pitcher_in` | int | pitcher feature width (97) |
| `batter_in` | int | batter feature width (78, or 79 with current OBP); `build_model` reads it from the graph |
| `embed_dim` | int | size of the learned per-player embedding; **0 disables embeddings** |
| `hidden` | int | conv and MLP width |
| `num_layers` | int | number of `HeteroConv` layers; **0 = no message passing** (an MLP on batter features) |
| `dropout` | float | applied after each conv layer (and to the MLP input when `num_layers=0`) |
| `weighted` | bool | False: `SAGEConv` (unweighted neighbor mean). True: `GraphConv(aggr="add")` fed `data.edge_weight_dict`, a PA-weighted mean since weights sum to 1 per node [04.12]. `build_model` sets it from `data.edge_weight == "pa"` |
| `residual` | bool | True: the prediction is `data["batter"].base` (the ridge reference's prediction [12.8]) **plus** the network output, and the last `batter_mlp` layer is zero-initialized, so training starts exactly at ridge and learns a correction. `build_model` sets it from `model.residual_on == "ridge"`; `forward` raises `ValueError` if the graph has no `base` |

**Layers**
- `pitcher_emb`, `batter_emb`: `Embedding(N, embed_dim)` (only if `embed_dim > 0`)
- `conv1 … conv{num_layers}`: `HeteroConv` with `SAGEConv` in both edge directions, `aggr="mean"`.
  The first layer takes `(pitcher_in+embed_dim, batter_in+embed_dim)` and later ones take `hidden`.
- `batter_mlp`: `Linear(d, hidden) → ReLU → Linear(hidden, 1)`, where `d = hidden`, or
  `batter_in+embed_dim` when `num_layers=0`

Parameter names match the original two-layer model, so its checkpoints load with the defaults
(`num_layers=2`, `dropout=0`).

**`forward(data)`**: concatenates each node's stats with its embedding (if enabled; looked up by
node index `0..N-1`, so node indices must be the global mapping), then runs the conv layers, each
followed by ReLU and dropout. Returns `x_dict`; a residual model also puts the graph's base under `x_dict["batter_base"]`.

**`predict_batter_OBP(x_dict)`**: returns `Tensor[num_batters]`, a prediction for **every** batter
node (plus `batter_base` for a residual model). Callers apply `batter.mask`. Permutation importance [07.3] of a
residual model measures the correction only, since permuting `batter.x` leaves the ridge base unchanged.

Notes: embeddings are tied to node indices, so the model only works with graphs built from the
same `pmapping`/`bmapping`. Batters with no edges get only the self (root) term from SAGEConv.

## 05.3 `OBPGraphModel`

```python
OBPGraphModel(metadata, hidden=64)
```
- `metadata`: accepted but **unused**
- `conv1` uses lazy `SAGEConv((-1, -1), hidden)`, so input sizes are inferred on the first forward
- `conv2` is `SAGEConv(hidden, hidden)`
- neither layer sets `aggr`, so both use `HeteroConv`'s default `aggr="sum"` (the other two models use `"mean"`)
- `edge_mlp`: `Linear(2*hidden, hidden) → ReLU → Linear(hidden, 1)`

**`forward(data)`** runs on `data.x_dict` directly (no embeddings).

**`predict_obp(x_dict, data)`** returns `(pred [E], src [E], dst [E])`. It uses
`data["pitcher","obp","batter"].edge_index`, concatenates pitcher and batter states per edge, then
applies the MLP. Train it against `data["pitcher","obp","batter"].y`.

## 05.4 `OBPGraphModelWithEmbeddings`

```python
OBPGraphModelWithEmbeddings(num_pitchers, num_batters, in_channels_pitcher, in_channels_batter,
                            embed_dim=16, hidden=64)
```
Same embeddings-plus-stats input as 05.2 (via `_augment_x_dict(data)`), the same two conv layers
(`aggr="mean"`), and an edge MLP like 05.3. It adds learned biases: `global_bias` (scalar),
`pitcher_bias: Embedding(num_pitchers, 1)`, and `batter_bias: Embedding(num_batters, 1)`.

**`predict_obp(x_dict, data)`** returns `(global_bias + mlp + pitcher_bias[src] + batter_bias[dst], src, dst)`.

## 05.5 Choosing or adding a model

- To use an edge-level model you need an edge-level training loop that uses `predict_obp` and
  edge `y`. `training.py` [06] only supports node-level OBP.
- New models go in `src/baseball_gnn/models/` and are re-exported from `models/__init__.py`.
- Keep the `forward(data) -> x_dict` and `predict_*` split so `analysis.py` [07] can reuse
  `x_dict["batter"]` as embeddings.
