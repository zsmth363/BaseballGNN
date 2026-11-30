import json
import logging
import os
import re

import pandas as pd
import pybaseball as pb

from baseball_gnn.config import BATTING_FIELDS, MIN_IP, MIN_PA, PITCH_USAGE_FIELDS, PITCHING_FIELDS
from baseball_gnn.paths import DATA_DIR, GNN_DATA_DIR, LOG_DIR

logger = logging.getLogger(__name__)

POOL_FILE = "pool.json"


def main(min_pa=MIN_PA, min_ip=MIN_IP):
    """
    Build data/gnn_data_long/ from the raw tables in data/:
      {season}_batting_data.csv, {season}_pitching_data.csv   node features (MLBAM "ID" first)
      {season}_pitcher_obp_batter.csv                          matchup edges
      pool.json                                                pool minimums and node counts
    The player pool is batters with PA >= min_pa and pitchers with IP >= min_ip.
    """
    # Setup logger (here rather than at import time so importing this module doesn't clobber the log)
    os.makedirs(LOG_DIR, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        filename=LOG_DIR / 'preprocessing.log',
        filemode='w'
    )

    path_to_data = DATA_DIR
    preprocess_data_path = GNN_DATA_DIR
    os.makedirs(preprocess_data_path, exist_ok=True)

    seasons = sorted({m.group(1) for f in os.listdir(path_to_data)
                      if (m := re.match(r"(\d{4})_pitch_data\.csv$", f))})
    pool = {"min_pa": min_pa, "min_ip": min_ip, "seasons": {}}

    for season in seasons:
        print(f"------Processing data for {season} season-------")
        pfile, bfile, sfile = (f"{season}_pitching_data.csv", f"{season}_batting_data.csv",
                               f"{season}_pitch_data.csv")

        pitching_data = filter_pool(pd.read_csv(os.path.join(path_to_data, pfile)), "IP", min_ip, season)
        pitching_df = GNN_data_preprocess(pitching_data, list(PITCHING_FIELDS))  # copy: it mutates fields
        pitching_df.to_csv(os.path.join(preprocess_data_path, pfile), index=False)

        batting_data = filter_pool(pd.read_csv(os.path.join(path_to_data, bfile)), "PA", min_pa, season)
        batting_df = GNN_data_preprocess(batting_data, list(BATTING_FIELDS))  # copy: it mutates fields
        batting_df.to_csv(os.path.join(preprocess_data_path, bfile), index=False)

        seq_cols = ["pitcher", "batter", "game_pk", "at_bat_number", "pitch_number", "events"]
        data = pd.read_csv(os.path.join(path_to_data, sfile), usecols=seq_cols)
        edge_df = create_edge_tuples(pitching_df, batting_df, data)
        edge_df.to_csv(os.path.join(preprocess_data_path, f"{season}_pitcher_obp_batter.csv"), index=False)

        pool["seasons"][season] = {"batters": len(batting_df), "pitchers": len(pitching_df),
                                   "edges": len(edge_df)}
        print(f"{season}: {len(batting_df)} batters, {len(pitching_df)} pitchers, {len(edge_df)} edges")
        print(f"------Finished processing for {season} season------")

    (preprocess_data_path / POOL_FILE).write_text(json.dumps(pool, indent=2))


def filter_pool(df, col, minimum, season=""):
    """
    Keep rows with df[col] >= minimum (PA for batters, IP for pitchers).

    Warns when the table's smallest value is far above the minimum, which means the raw download
    was itself more restrictive (e.g. FanGraphs' qualified-only default) and players are missing.
    """
    kept = df[df[col] >= minimum]
    smallest = df[col].min()
    msg = f"{season} {col} >= {minimum}: kept {len(kept)} of {len(df)} rows (smallest {col} in raw table: {smallest})"
    logger.info(msg)
    if len(df) and smallest > 2 * minimum:
        warning = (f"WARNING: {season} raw table's smallest {col} is {smallest}, far above the minimum "
                   f"{minimum}. It looks qualified-only, so the pool is smaller than intended. "
                   f"Re-run `baseball-gnn fetch`.")
        print(warning)
        logger.warning(warning)
    return kept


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
    Select feature fields, with the MLBAM "ID" first, and fill missing values.

    The current raw tables (data/sources.py) already carry the MLBAM "ID", so fields[0] == "ID".
    Legacy FanGraphs tables have "IDfg" instead: with fields[0] == "IDfg" it is mapped to MLBAM
    through the Chadwick register and fields[0] is set to "ID" in place.
    Players with no MLBAM ID are dropped (they can't be matched to Statcast edges or to next
    season's rows). Missing feature values are filled by fill_missing_features.

    :param data: DataFrame with season-level statistics per pitcher or batter
    fields: List
        List of fields that will be used as node-level features for GNN. ["ERA","K"]  or for batter ["BA","OPS"]
    """
    df = data[fields].copy()
    id_col = fields[0]
    if id_col == "IDfg":
        id_df = fetch_id_map(df,"IDfg","fangraphs").drop_duplicates("key_fangraphs")
        df['ID'] = df['IDfg'].map(id_df.set_index('key_fangraphs')['key_mlbam']) # Fetch mlb_am id values
        fields[0] = "ID" # Replace IDfg with ID.
        df = df[fields].copy() # Filter df to use ID and selected fields

    unmapped = df["ID"].isna() | (df["ID"] < 0)
    if unmapped.any():
        logger.info(f"Dropping {int(unmapped.sum())} players with no MLBAM ID: {id_col} "
                    f"{data.loc[unmapped[unmapped].index, id_col].tolist()}")
        df = df[~unmapped]
    df["ID"] = df["ID"].astype("int64")
    return fill_missing_features(df).reset_index(drop=True)


def fill_missing_features(df):
    """Fill missing feature values: 0 for pitch-usage shares, the season median otherwise."""
    usage = [c for c in PITCH_USAGE_FIELDS if c in df.columns]
    missing = df.isna().sum()
    if missing.any():
        logger.info(f"Filling missing values: {missing[missing > 0].to_dict()}")
    df = df.copy()
    df[usage] = df[usage].fillna(0.0)
    other = [c for c in df.columns if c not in usage and c != "ID"]
    df[other] = df[other].fillna(df[other].median()).fillna(0.0)  # 0 if a column is entirely missing
    return df


def create_edge_tuples(pitching_df: pd.DataFrame, batting_df: pd.DataFrame, seq_df: pd.DataFrame):
    """
    Matchup edges (pitcher, obp, batter, pa) for every pool pitcher-batter pair with at least one
    plate appearance that counts toward OBP. `pa` is that pair's OBP denominator (plate
    appearances counted toward OBP), used as the edge weight with data.edge_weight = "pa".

    A plate appearance is one (pitcher, batter, game_pk, at_bat_number); its outcome is `events`
    on its last pitch. OBP = on-base PAs / PAs in the OBP denominator. Rows come out in
    pitching_df order, then batting_df order.
    """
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
    denom_events = at_bat_events + walks + ["hit_by_pitch", "sac_fly", "sac_fly_double_play"]

    seq = seq_df[seq_df.pitcher.isin(pitchers) & seq_df.batter.isin(batters)]
    pa_keys = ["pitcher", "batter", "game_pk", "at_bat_number"]
    last_pitch = seq.loc[seq.groupby(pa_keys)["pitch_number"].idxmax()]  # outcome of each PA
    counts = (last_pitch.assign(num=last_pitch.events.isin(on_base_events),
                                den=last_pitch.events.isin(denom_events))
              .groupby(["pitcher", "batter"])[["num", "den"]].sum()
              .reset_index())

    no_denominator = counts[counts.den <= 0]
    for row in no_denominator.itertuples():
        logger.info(f"No OBP plate appearances: pitcher: {row.pitcher}, batter: {row.batter}")
    counts = counts[counts.den > 0]

    p_order = {pid: i for i, pid in reversed(list(enumerate(pitchers)))}  # first occurrence wins
    b_order = {bid: i for i, bid in reversed(list(enumerate(batters)))}
    counts = counts.assign(p_rank=counts.pitcher.map(p_order), b_rank=counts.batter.map(b_order))
    counts = counts.sort_values(["p_rank", "b_rank"])

    return pd.DataFrame({"pitcher": counts.pitcher.to_numpy(),
                         "obp": (counts.num / counts.den).to_numpy(),
                         "batter": counts.batter.to_numpy(),
                         "pa": counts.den.to_numpy().astype("int64")})


if __name__ == "__main__":
    main()
