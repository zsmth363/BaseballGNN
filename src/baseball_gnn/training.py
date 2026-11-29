"""Training and evaluation loops for the season OBP model."""
import torch
import torch.nn.functional as F


def train_one_epoch(model, data, optimizer, device):
    model.train()
    data = data.to(device)

    optimizer.zero_grad()

    x_dict = model(data)
    pred = model.predict_batter_OBP(x_dict)

    y_true = data["batter"].y
    mask = data["batter"].mask

    loss = F.mse_loss(pred[mask==1], y_true[mask==1])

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
