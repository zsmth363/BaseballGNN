"""
Season tables built from public MLB sources (no FanGraphs):

  MLB Stats API      statsapi.mlb.com/api/v1/stats          standard batting / pitching lines
  Baseball Savant    baseballsavant.mlb.com/leaderboard/custom   Statcast plate discipline, batted ball,
                                                             expected stats, sprint speed, pitch arsenal
  Baseball-Reference war_daily_{bat,pitch}.txt (via pybaseball.bwar_bat / bwar_pitch)   bWAR and components

All three key players by MLBAM ID, so tables join directly and match Statcast's `batter`/`pitcher`.
Column names follow FanGraphs conventions where the meaning is the same; percentages are fractions (0-1).
See .claude/docs/02-data-fetch.md [02.6] for the column-by-column source list.
"""
import io

import numpy as np
import pandas as pd
import pybaseball as pb
import requests

HEADERS = {"User-Agent": "baseball-gnn data fetch"}
STATSAPI_URL = ("https://statsapi.mlb.com/api/v1/stats?stats=season&group={group}&season={season}"
                "&sportId=1&gameType=R&playerPool=ALL&limit=5000")
SAVANT_URL = ("https://baseballsavant.mlb.com/leaderboard/custom?year={season}&type={kind}&filter=&min=1"
              "&selections={selections}&csv=true")

# --- Savant fields: {savant selection: our column}. Percent fields (0-100 on Savant) are listed in _PCT.
_SAVANT_COMMON = {
    "woba": "wOBA", "xwoba": "xwOBA", "xba": "xBA", "xslg": "xSLG",
    "oz_swing_percent": "O-Swing%", "z_swing_percent": "Z-Swing%", "swing_percent": "Swing%",
    "oz_contact_percent": "O-Contact%", "iz_contact_percent": "Z-Contact%", "whiff_percent": "Whiff%",
    "in_zone_percent": "Zone%", "edge_percent": "Edge%", "meatball_percent": "Meatball%",
    "f_strike_percent": "F-Strike%",
    "groundballs": "GB", "flyballs": "FB", "linedrives": "LD", "popups": "PU",
    "groundballs_percent": "GB%", "flyballs_percent": "FB%", "linedrives_percent": "LD%", "popups_percent": "PU%",
    "pull_percent": "Pull%", "straightaway_percent": "Cent%", "opposite_percent": "Oppo%",
    "exit_velocity_avg": "EV", "launch_angle_avg": "LA", "sweet_spot_percent": "SweetSpot%",
    "barrel_batted_rate": "Barrel%", "hard_hit_percent": "HardHit%",
}
SAVANT_BATTER = {**_SAVANT_COMMON, "xobp": "xOBP", "sprint_speed": "SprintSpeed",
                 "b_total_pitches": "_pitches", "b_total_swinging_strike": "_swstr",
                 "b_total_ball": "Balls", "b_total_strike": "Strikes"}
PITCH_TYPES = ("ff", "si", "fc", "sl", "cu", "ch", "fs")
SAVANT_PITCHER = {**_SAVANT_COMMON, "xera": "xERA",
                  **{f"n_{p}_formatted": f"{p.upper()}%" for p in PITCH_TYPES},
                  **{f"{p}_avg_speed": f"{p.upper()}v" for p in PITCH_TYPES}}
_PCT = {c for k, c in {**SAVANT_BATTER, **SAVANT_PITCHER}.items() if k.endswith(("percent", "_rate", "_formatted"))}


# ----------------------------------------------------------------------------- downloads

def statsapi_season(season, group):
    """One row per player (traded players combined): MLBAM `ID` plus the Stats API `stat` fields."""
    resp = requests.get(STATSAPI_URL.format(group=group, season=season), headers=HEADERS, timeout=120)
    resp.raise_for_status()
    splits = resp.json()["stats"][0]["splits"]
    df = pd.DataFrame([{"ID": s["player"]["id"], **s["stat"]} for s in splits])
    if df["ID"].duplicated().any():
        raise RuntimeError(f"Stats API returned duplicate player rows for {season} {group}")
    return df


def savant_season(season, kind, fields):
    """Savant custom leaderboard for every player with >= 1 PA; columns renamed by `fields`, % -> fraction."""
    url = SAVANT_URL.format(season=season, kind=kind, selections=",".join(["pa", *fields]))
    resp = requests.get(url, headers=HEADERS, timeout=180)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text)).rename(columns={"player_id": "ID", **fields})
    df = df[["ID", *fields.values()]]
    df[[c for c in df.columns if c in _PCT]] /= 100.0
    return df


def bwar_tables():
    """(batting, pitching) bWAR per (ID, season), stints summed. Two downloads from Baseball-Reference."""
    return _bwar(pb.bwar_bat(return_all=True), "PA", {
        "WAR": "WAR", "WAA": "WAA", "runs_above_avg": "RAA", "runs_above_rep": "RAR",
        "runs_replacement": "Rep", "runs_bat": "Bat", "runs_br": "BsR", "runs_field": "Fld",
        "runs_position": "Pos"}, weighted={"OPS_plus": "OPS+"}), \
        _bwar(pb.bwar_pitch(return_all=True), "IPouts", {
            "WAR": "WAR", "WAA": "WAA", "runs_above_avg": "RAA", "runs_above_rep": "RAR",
            "RA": "RA", "xRA": "xRA"}, weighted={"ERA_plus": "ERA+"})


def _bwar(df, weight_col, summed, weighted):
    df = df[df["mlb_ID"].notna()].copy()
    df["ID"] = df["mlb_ID"].astype("int64")
    df["season"] = df["year_ID"].astype("int64")
    cols = list(summed) + list(weighted) + [weight_col]
    df[cols] = df[cols].apply(pd.to_numeric, errors="coerce")
    for col in weighted:  # rate stats: playing-time-weighted mean across stints
        df[col] = df[col] * df[weight_col]
    g = df.groupby(["ID", "season"])
    out = g[list(summed)].sum(min_count=1)
    w = g[weight_col].sum()
    for col in weighted:
        out[col] = g[col].sum(min_count=1) / w.replace(0, np.nan)
    return out.rename(columns={**summed, **weighted}).reset_index()


# ----------------------------------------------------------------------------- season tables

def batting_table(season, bwar_bat):
    """Every batter with >= 1 PA in `season`: Stats API line + derived rates + Savant + bWAR."""
    s = statsapi_season(season, "hitting")
    s = s[s["plateAppearances"] > 0]
    b = pd.DataFrame({
        "ID": s["ID"], "Age": s["age"], "G": s["gamesPlayed"], "AB": s["atBats"], "PA": s["plateAppearances"],
        "H": s["hits"], "2B": s["doubles"], "3B": s["triples"], "HR": s["homeRuns"], "R": s["runs"],
        "RBI": s["rbi"], "BB": s["baseOnBalls"], "IBB": s["intentionalWalks"], "SO": s["strikeOuts"],
        "HBP": s["hitByPitch"], "SF": s["sacFlies"], "SH": s["sacBunts"], "GDP": s["groundIntoDoublePlay"],
        "SB": s["stolenBases"], "CS": s["caughtStealing"], "Pitches": s["numberOfPitches"],
        "GO": s["groundOuts"], "AO": s["airOuts"],
    })
    b.insert(6, "1B", b["H"] - b["2B"] - b["3B"] - b["HR"])
    tb = b["1B"] + 2 * b["2B"] + 3 * b["3B"] + 4 * b["HR"]
    b["AVG"] = _div(b["H"], b["AB"])
    b["OBP"] = _div(b["H"] + b["BB"] + b["HBP"], b["AB"] + b["BB"] + b["HBP"] + b["SF"])
    b["SLG"] = _div(tb, b["AB"])
    b["OPS"] = b["OBP"] + b["SLG"]
    b["ISO"] = b["SLG"] - b["AVG"]
    b["BABIP"] = _div(b["H"] - b["HR"], b["AB"] - b["SO"] - b["HR"] + b["SF"])
    b["BB%"] = _div(b["BB"], b["PA"])
    b["K%"] = _div(b["SO"], b["PA"])
    b["BB/K"] = _div(b["BB"], b["SO"])
    b["TTO%"] = _div(b["BB"] + b["SO"] + b["HR"], b["PA"])
    b["GO/AO"] = _div(b.pop("GO"), b.pop("AO"))

    sv = savant_season(season, "batter", SAVANT_BATTER)
    b = b.merge(sv, on="ID", how="left")
    b["SwStr%"] = _div(b.pop("_swstr"), b.pop("_pitches"))
    _savant_derived(b)
    b = b.merge(bwar_bat[bwar_bat["season"] == season].drop(columns="season"), on="ID", how="left")
    return b


def pitching_table(season, bwar_pitch):
    """Every pitcher with >= 1 out in `season`: Stats API line + derived rates (FIP etc.) + Savant + bWAR."""
    s = statsapi_season(season, "pitching")
    s = s[s["outs"] > 0]
    p = pd.DataFrame({
        "ID": s["ID"], "Age": s["age"], "W": s["wins"], "L": s["losses"], "G": s["gamesPitched"],
        "GS": s["gamesStarted"], "GF": s["gamesFinished"], "CG": s["completeGames"], "ShO": s["shutouts"],
        "SV": s["saves"], "BS": s["blownSaves"], "HLD": s["holds"], "IP": s["outs"] / 3.0,
        "TBF": s["battersFaced"], "AB": s["atBats"], "H": s["hits"], "R": s["runs"], "ER": s["earnedRuns"],
        "HR": s["homeRuns"], "BB": s["baseOnBalls"], "IBB": s["intentionalWalks"], "HBP": s["hitBatsmen"],
        "WP": s["wildPitches"], "BK": s["balks"], "SO": s["strikeOuts"], "SF": s["sacFlies"],
        "Pitches": s["numberOfPitches"], "Strikes": s["strikes"],
    })
    p["Balls"] = p["Pitches"] - p["Strikes"]
    ip = p["IP"]
    p.insert(4, "ERA", 9 * p["ER"] / ip)
    p["K/9"], p["BB/9"], p["HR/9"], p["H/9"] = 9 * p["SO"] / ip, 9 * p["BB"] / ip, 9 * p["HR"] / ip, 9 * p["H"] / ip
    p["K/BB"] = _div(p["SO"], p["BB"])
    p["AVG"] = _div(p["H"], p["AB"])
    p["OBP"] = _div(p["H"] + p["BB"] + p["HBP"], p["AB"] + p["BB"] + p["HBP"] + p["SF"])
    p["WHIP"] = (p["BB"] + p["H"]) / ip
    p["BABIP"] = _div(p["H"] - p["HR"], p["AB"] - p["SO"] - p["HR"] + p["SF"])
    p["K%"], p["BB%"] = _div(p["SO"], p["TBF"]), _div(p["BB"], p["TBF"])
    p["K-BB%"] = p["K%"] - p["BB%"]
    p["TTO%"] = _div(p["BB"] + p["SO"] + p["HR"], p["TBF"])
    p["LOB%"] = _div(p["H"] + p["BB"] + p["HBP"] - p["R"], p["H"] + p["BB"] + p["HBP"] - 1.4 * p["HR"])
    p["kwERA"] = 5.40 - 12 * _div(p["SO"] - p["BB"], p["TBF"])

    sv = savant_season(season, "pitcher", SAVANT_PITCHER)
    p = p.merge(sv, on="ID", how="left")
    _savant_derived(p)

    # FIP / xFIP with this season's league constants (all pitchers, before any pool filter).
    fip_core = 13 * p["HR"] + 3 * (p["BB"] + p["HBP"]) - 2 * p["SO"]
    c_fip = 9 * p["ER"].sum() / p["IP"].sum() - fip_core.sum() / p["IP"].sum()
    p["FIP"] = fip_core / ip + c_fip
    has_fb = p["FB"].notna()
    lg_hr_fb = p.loc[has_fb, "HR"].sum() / p.loc[has_fb, "FB"].sum()
    p["xFIP"] = (13 * p["FB"] * lg_hr_fb + 3 * (p["BB"] + p["HBP"]) - 2 * p["SO"]) / ip + c_fip
    p["E-F"] = p["ERA"] - p["FIP"]
    p = p.merge(bwar_pitch[bwar_pitch["season"] == season].drop(columns="season"), on="ID", how="left")
    return p


def _savant_derived(df):
    df["Contact%"] = 1.0 - df.pop("Whiff%")
    df["GB/FB"] = _div(df["GB"], df["FB"])
    df["HR/FB"] = _div(df["HR"], df["FB"])


def _div(num, den):
    return num / den.replace(0, np.nan)
