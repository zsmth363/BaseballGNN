from OBP_GNN import OBPGraphModel
import torch
import torch.nn.functional as F
from create_heterodataset import load_all_data
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pybaseball as pb

path_to_data = ".\\data\\gnn_data"

def main():

    train_graph, val_graph, test_graph = load_all_data(path_to_data,["2015","2016","2017"],"2018","2019")

    # train_set, val_set, test_set = split_data(dataset)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = OBPGraphModel(metadata=train_graph.metadata()).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    
    for epoch in range(1, 200):
        train_loss = train_one_epoch(model, train_graph, optimizer, device)
        val_loss,val_y,val_pred = eval_epoch(model, val_graph, device)
        print(f"Epoch {epoch:03d} | Train {train_loss:.4f} | Val {val_loss:.4f}")

    test_loss,y,pred = eval_epoch(model, test_graph, device)
    print("Test Loss:", test_loss)
    pairs = test_graph["pitcher","obp","batter"].edge_index
    df = pd.DataFrame(list(zip(pairs[0],y,pred,pairs[1])),columns=["pitcher","obp_target","obp_pred","batter"])
    for key, grp in df.groupby(df.pitcher.astype(int)):
        plt.figure()
        plt.scatter(np.arange(len(grp)), grp.obp_target, marker='o')
        plt.scatter(np.arange(len(grp)), grp.obp_pred, marker='o')
        plt.legend(["Target","Prediction"])
        pitcher_name = pb.playerid_reverse_lookup([key],key_type="mlbam")
        plt.title(f'Group {key}')
        # plt.xlim([0,1])
        # plt.ylim([0,1])
        plt.xlabel("Target")
        plt.ylabel("Prediction")
        plt.grid(True)
        plt.show()


def train_one_epoch(model, data, optimizer, device):
    model.train()
    data = data.to(device)

    optimizer.zero_grad()

    x_dict = model(data)
    pred,src,dst = model.predict_obp(x_dict, data)

    y = data["pitcher", "obp", "batter"].y.float().to(device)
    loss = F.mse_loss(pred, y)

    loss.backward()
    optimizer.step()

    return loss.item()

@torch.no_grad()
def eval_epoch(model, data, device):
    model.eval()
    data = data.to(device)

    x_dict = model(data)
    pred,src,dst = model.predict_obp(x_dict, data)

    y = data["pitcher", "obp", "batter"].y.float().to(device)
    loss = F.mse_loss(pred, y)
    

    return loss.item(),y,pred


if __name__ == '__main__':
    main()

