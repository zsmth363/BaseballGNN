import pandas as pd
import numpy as np
import os
import pybaseball as pb
import tqdm
import logging

# Setup logger
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='preprocessing.log',
    filemode='w'
)
logger = logging.getLogger(__name__)

def main():
    path_to_data = ".\\data"
    preprocess_data_path = ".\\data\\gnn_data_long"
    if not os.path.exists(preprocess_data_path):
        os.mkdir(preprocess_data_path)

    pitching_files = [_ for _ in os.listdir(path_to_data) if "pitching" in _]
    batting_files = [_ for _ in os.listdir(path_to_data) if "batting" in _]
    pitch_seq_files = [_ for _ in os.listdir(path_to_data) if "pitch_" in _]

    for pfile,bfile,sfile in zip(pitching_files,batting_files,pitch_seq_files):

        season = sfile.split("_")[0] # Get season year
        print(f"------Processing data for {season} season-------")

        pitching_data = pd.read_csv(os.path.join(path_to_data,pfile))

        pitching_fields = ["IDfg", "Age", "W", "L", "WAR", "ERA", "G", "GS", "CG", "ShO", "SV", "BS",
                           "IP", "TBF", "H", "R", "ER", "HR", "BB", "IBB", "HBP", "WP", "BK",
                           "SO", "GB", "FB", "LD", "IFFB", "Balls", "Strikes", "Pitches", "RS",
                           "IFH", "BU", "BUH","K/9", "BB/9", "K/BB", "H/9", "HR/9", "AVG", "WHIP",
                           "BABIP", "LOB%","FIP", "GB/FB", "LD%", "GB%", "FB%", "IFFB%", "HR/FB",
                           "IFH%", "BUH%","Clutch","O-Swing%", "Z-Swing%", "Swing%", "O-Contact%",
                           "Z-Contact%","Contact%", "Zone%", "F-Strike%", "SwStr%","K%", "BB%", "SIERA",
                           "RS/9", "E-F","K-BB%", "Pull%", "Cent%", "Oppo%", "Soft%", "Med%", "Hard%","kwERA", "TTO%"] # pitching fields
        
        pitching_df = GNN_data_preprocess(pitching_data,pitching_fields)
        # pitching_df.to_csv(os.path.join(preprocess_data_path,pfile),index=False)

        batting_data = pd.read_csv(os.path.join(path_to_data,bfile))
        batting_fields = ["IDfg", "Age", "G", "AB", "PA", "H", "1B", "2B", "3B", "HR", "R", "RBI","BB", "IBB",
                           "SO", "HBP", "SF", "SH", "GDP", "SB", "CS", "AVG","GB", "FB", "LD", "IFFB", "Pitches", 
                           "Balls", "Strikes","IFH", "BU", "BUH","BB%", "K%", "BB/K", "OBP", "SLG", "OPS", "ISO", 
                           "BABIP","GB/FB", "LD%", "GB%", "FB%", "IFFB%", "HR/FB", "IFH%", "BUH%","wOBA", "wRAA", 
                           "wRC", "Bat", "Rep", "Pos", "RAR", "WAR","Spd", "wRC+", "WPA", "WPA/LI",
                           "Clutch", "FB% (Pitch)", "FBv", "SL%", "SLv", "CT%", "CTv", "CB%", "CBv","CH%", "CHv",
                           "SF%", "SFv", "O-Swing%", "Z-Swing%", "Swing%","O-Contact%", "Z-Contact%", "Contact%",
                           "Zone%", "F-Strike%", "SwStr%","BsR","FA% (sc)","Pull%", "Cent%", "Oppo%","Soft%", "Med%", "Hard%","TTO%"] # batting fields
        batting_df = GNN_data_preprocess(batting_data,batting_fields)
        # batting_df.to_csv(os.path.join(preprocess_data_path,bfile),index=False)

        
        # assert season in pfile and season in bfile, "Season does not match across pitching, batting, and pitch_sequence data files."
        data = pd.read_csv(os.path.join(path_to_data,sfile))
        print(len(data.columns))
        # edge_df = create_edge_tuples(pitching_df,batting_df,data)
        # edge_df.to_csv(os.path.join(preprocess_data_path,f"{season}_pitcher_obp_batter.csv"),index=False)

        print(f"------Finished processing for {season} season------")


def fetch_id_map(df,id_col,id_type):
    """
    Docstring for fetch_id_map
    
    :param df: dataframe with at least one type if id columns
    :param id_col: name of id column
    :param id_type: id type ('mlbam', 'retro', 'bbref', 'fangraphs')
    """
    fg_ids = df[id_col].to_list()
    id_df = pb.playerid_reverse_lookup(fg_ids,key_type=id_type)
    return id_df

def GNN_data_preprocess(data,fields):
    """
    Docstring for GNN_data_preprocess. 
    
    :param data: DataFrame with season-level statistics per pitcher or batter
    fields: List
        List of fields that will be used as node-level features for GNN. ["ERA","K"]  or for batter ["BA","OPS"]
    """
    df = data[fields].copy()
    id_df = fetch_id_map(df,"IDfg","fangraphs")
    df['ID'] = df['IDfg'].map(id_df.set_index('key_fangraphs')['key_mlbam']) # Fetch mlb_am id values
    fields[0] = "ID" # Replace IDfg with ID. 
    df = df[fields].copy() # Filter df to use ID and selected fields
    return df

def create_edge_tuples(pitching_df: pd.DataFrame, batting_df: pd.DataFrame, seq_df: pd.DataFrame):
    pitchers = pitching_df.ID.to_list()
    batters = batting_df.ID.to_list()

    hits = ["single","double","triple","home_run"]
    walks = ["walk","intent_walk"]
    on_base_events = ["hit_by_pitch"] + hits + walks
    at_bat_events = ['strikeout', 'single', 'field_out', 'double',
       'fielders_choice', 'grounded_into_double_play',
       'field_error', 'force_out', 'home_run', 'double_play', 'strikeout_double_play',
       'triple', 'fielders_choice_out',
       'ejection', 'triple_play']
    pvb_tuples = []
    for pitcher in tqdm.tqdm(pitchers,desc="OBP edge loop"):
        for batter in batters:
            df = seq_df[(seq_df.pitcher == pitcher) & (seq_df.batter == batter)]
            if not df.empty:
                grouped = df.groupby(['game_pk','at_bat_number'])
                obp_num = 0
                obp_denom = 0 # Total number of at bats (this includes BB, HBP, and SF)
                for name,pa in grouped:
                    pa_outcome = pa.loc[pa['pitch_number'].idxmax()].events # This value is the result of the final pitch in the bat. 
                    if pa_outcome in at_bat_events+walks+["hit_by_pitch","sac_fly","sac_fly_double_play"]:
                        obp_denom += 1
                    if pa_outcome in on_base_events:
                        obp_num += 1
                if obp_denom <= 0:
                    logger.info(f"GameID: {int(name[0])}, at_bat_num: {int(name[1])}, pitcher: {pitcher}, batter: {batter}")
                # assert obp_denom > 0, "OBP denominator is 0."
                else:
                    obp = obp_num/obp_denom
                    pvb_tuples.append([pitcher,obp,batter])
    pvb_df = pd.DataFrame(pvb_tuples,columns=["pitcher","obp","batter"])
    return pvb_df

                
def pb_OBP(df_groups):
    """
    Docstring for pb_OBP
    
    :param df_groups: pd.groupby object of all at bats between a pitcher and a hitter.
    """
    pass

if __name__ == "__main__":
    main()