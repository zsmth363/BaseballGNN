"""Training and evaluation loops for the season OBP model."""
import random

import numpy as np
import torch
import torch.nn.functional as F


def set_seed(seed):
    """Seed Python, NumPy, and PyTorch (CPU and CUDA) so runs are repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, data, optimizer, device):
    """
    One full-batch optimizer step on masked batter MSE.

    `data` is a HeteroData graph or a list of them (e.g. one graph per training season). With a
    list, predictions for every labeled batter in every graph are pooled into a single loss, so
    each labeled batter-season counts equally.
    """
    model.train()
    graphs = data if isinstance(data, (list, tuple)) else [data]

    optimizer.zero_grad()

    preds, targets = [], []
    for g in graphs:
        g = g.to(device)
        pred = model.predict_batter_OBP(model(g))
        mask = g["batter"].mask == 1
        preds.append(pred[mask])
        targets.append(g["batter"].y[mask])

    loss = F.mse_loss(torch.cat(preds), torch.cat(targets))

    loss.backward()
    optimizer.step()

    return loss.item()

@torch.no_grad()
def eval_epoch(model, data, device):
    model.eval()
    data = data.to(device)

    x_dict = model(data)
    pred = model.predict_batter_OBP(x_dict)

    y = data["batter"].y.float().to(device)
    mask = data["batter"].mask == 1  # only batters with a real target

    y, pred = y[mask], pred[mask]
    loss = F.mse_loss(pred, y)

    return loss.item(),y,pred

@torch.no_grad()
def get_batter_predictions(model, graph, device):
    model.eval()
    graph = graph.to(device)

    x_dict = model(graph)
    pred = model.predict_batter_OBP(x_dict)

    # Move to CPU
    pred = pred.cpu().numpy()
    y_true = graph["batter"].y.cpu().numpy()
    mask = graph["batter"].mask.cpu().numpy().astype(bool)

    return pred[mask], y_true[mask]
