# 06 — Training (`src/baseball_gnn/training.py`)

## Index
- 06.1 `set_seed(seed)`
- 06.2 `train_one_epoch(model, data, optimizer, device)`
- 06.3 `eval_epoch(model, data, device)`
- 06.4 `get_batter_predictions(model, graph, device)`
- 06.5 Assumptions

---

## 06.1 `set_seed(seed)`

Seeds `random`, `numpy.random`, `torch.manual_seed`, and `torch.cuda.manual_seed_all`.
**Returns:** `None`. Two CPU runs with the same seed give identical losses and figures (verified).
GPU runs may still vary slightly because some CUDA scatter ops are nondeterministic.

## 06.2 `train_one_epoch(model, data, optimizer, device)`

| Arg | Type | Meaning |
|---|---|---|
| `model` | `SeasonOBPModel` (any model with `predict_batter_OBP`) | |
| `data` | `HeteroData` or `list[HeteroData]` | training graph(s), e.g. one per season [04.2] |
| `optimizer` | `torch.optim.Optimizer` | |
| `device` | `torch.device` or str | |

Runs one full-batch step: `model.train()`, then a forward pass on each graph. Masked predictions
and targets from all graphs are concatenated into one `F.mse_loss`, so every labeled batter-season
counts equally. Then backward and step.

**Returns:** `float` (training MSE). **Side effect:** moves `data` to `device` (PyG `.to` is in place).

## 06.3 `eval_epoch(model, data, device)`

Decorated with `@torch.no_grad()`. Runs `model.eval()`, forward, then computes masked MSE over
batters with `mask == 1`.

**Returns:** `(loss: float, y: Tensor[n_masked], pred: Tensor[n_masked])` (masked tensors on `device`).

## 06.4 `get_batter_predictions(model, graph, device)`

Decorated with `@torch.no_grad()`.

**Returns:** `(pred: np.ndarray[n_masked], y_true: np.ndarray[n_masked])` on CPU, containing only
masked batters. Note the order: predictions first.

## 06.5 Assumptions

- Full-batch training: there are no mini-batches or neighbor sampling, and the whole graph fits in memory.
- Early stopping and best-weight restoring live in `pipeline.train` [09.4], not here.
- The loss is plain MSE on OBP in its natural scale (around 0.25–0.45).
