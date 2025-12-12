from OBP_GNN import OBPGraphModel
from embOBPGNN import OBPGraphModelWithEmbeddings
import torch
import torch.nn.functional as F
from create_heterodataset import load_all_data, scale_graph_features
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pybaseball as pb

path_to_data = ".\\data\\gnn_data_long"
clamping_factor = 0.08
def main():

    train_graph, val_graph, test_graph, pmapping, bmapping = load_all_data(path_to_data,["2015","2016","2017","2018","2019","2020"],"2021","2022")
    pmap_inv = {v: k for k, v in pmapping.items()}
    bmap_inv = {v: k for k, v in bmapping.items()}

    y_train = train_graph["pitcher","obp","batter"].y.cpu().numpy()
    y_val   = val_graph["pitcher","obp","batter"].y.cpu().numpy()

    global_mean = y_train.mean()

    mse_baseline = ((y_val - global_mean) ** 2).mean()
    print("Baseline MSE (always predict mean):", mse_baseline)

    # train_set, val_set, test_set = split_data(dataset)
    train_graph, val_graph, test_graph, p_scaler, b_scaler = scale_graph_features(train_graph, val_graph, test_graph)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # model = OBPGraphModel(metadata=train_graph.metadata()).to(device)
    model = OBPGraphModelWithEmbeddings(num_pitchers=len(pmapping),
                                        num_batters=len(bmapping),
                                        in_channels_pitcher=76,
                                        in_channels_batter=90).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    
    for epoch in range(1, 250):
        train_loss = train_one_epoch(model, train_graph, optimizer, device)
        val_loss,val_y,val_pred = eval_epoch(model, val_graph, device)
        print(f"Epoch {epoch:03d} | Train {train_loss:.4f} | Val {val_loss:.4f}")

    test_loss,y,pred = eval_epoch(model, test_graph, device)
    print("Test Loss:", test_loss)
    pairs = test_graph["pitcher","obp","batter"].edge_index

    df = pd.DataFrame(list(zip(pairs[0],y,pred,pairs[1])),columns=["pitcher","obp_target","obp_pred","batter"])
    df_avg = df.groupby(df.pitcher.astype(int), as_index=False)[['obp_target', 'obp_pred']].mean()
    plt.scatter(np.arange(len(df_avg)), df_avg.obp_target, marker='o')
    plt.scatter(np.arange(len(df_avg)), df_avg.obp_pred, marker='o')
    plt.errorbar(np.arange(len(df_avg)),df_avg.obp_pred,df_avg.obp_pred.std())
    # plt.title(f'Pitcher: {name}')
    plt.xlim([-1,len(df_avg)+1])
    plt.ylim([0,1])
    plt.xlabel("Target")
    plt.ylabel("Prediction")
    plt.grid(True)
    plt.show()

    df_avg = df.groupby(df.batter.astype(int), as_index=False)[['obp_target', 'obp_pred']].mean()
    plt.scatter(np.arange(len(df_avg)), df_avg.obp_target, marker='o')
    plt.scatter(np.arange(len(df_avg)), df_avg.obp_pred, marker='o')
    plt.errorbar(np.arange(len(df_avg)),df_avg.obp_pred,df_avg.obp_pred.std())
    plt.title('Batters OBP')
    plt.xlim([-1,len(df_avg)+1])
    plt.ylim([0,1])
    plt.xlabel("Batter")
    plt.ylabel("OBP")
    plt.grid(True)
    plt.show()

    for key, grp in df.groupby(df.pitcher.astype(int)):
        plt.figure()
        plt.scatter(np.arange(len(grp)), grp.obp_target, marker='o')
        plt.scatter(np.arange(len(grp)), grp.obp_pred, marker='o')
        plt.hlines(grp.obp_target.mean(),-1,len(grp)+1)
        plt.hlines(grp.obp_pred.mean(),-1,len(grp)+1,colors="orange")
        plt.legend(["Target","Prediction"])
        arr = pb.playerid_reverse_lookup([pmap_inv[key]],key_type="mlbam")[["name_last","name_first"]].values
        name = " ".join([x.capitalize() for x in arr.flatten()[::-1]])
        plt.title(f'Pitcher: {name}')
        plt.xlim([-1,len(grp)+1])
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

    # This clamps the pitcher and batter bias terms
    with torch.no_grad():
        model.pitcher_bias.weight.clamp_(-clamping_factor, clamping_factor)
        model.batter_bias.weight.clamp_(-clamping_factor, clamping_factor)
        model.global_bias.clamp_(-clamping_factor, clamping_factor)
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

