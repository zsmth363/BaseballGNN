"""Shared constants: feature fields, feature dimensions, and default season splits."""

# Node-level feature fields pulled from pybaseball season stats.
# The first entry is the FanGraphs ID, which preprocessing replaces with the MLBAM "ID".
# Tuples so they can't be mutated in place; pass list(...) where a list is needed.
PITCHING_FIELDS = ("IDfg", "Age", "W", "L", "WAR", "ERA", "G", "GS", "CG", "ShO", "SV", "BS",
                   "IP", "TBF", "H", "R", "ER", "HR", "BB", "IBB", "HBP", "WP", "BK",
                   "SO", "GB", "FB", "LD", "IFFB", "Balls", "Strikes", "Pitches", "RS",
                   "IFH", "BU", "BUH","K/9", "BB/9", "K/BB", "H/9", "HR/9", "AVG", "WHIP",
                   "BABIP", "LOB%","FIP", "GB/FB", "LD%", "GB%", "FB%", "IFFB%", "HR/FB",
                   "IFH%", "BUH%","Clutch","O-Swing%", "Z-Swing%", "Swing%", "O-Contact%",
                   "Z-Contact%","Contact%", "Zone%", "F-Strike%", "SwStr%","K%", "BB%", "SIERA",
                   "RS/9", "E-F","K-BB%", "Pull%", "Cent%", "Oppo%", "Soft%", "Med%", "Hard%","kwERA", "TTO%")

BATTING_FIELDS = ("IDfg", "Age", "G", "AB", "PA", "H", "1B", "2B", "3B", "HR", "R", "RBI","BB", "IBB",
                  "SO", "HBP", "SF", "SH", "GDP", "SB", "CS", "AVG","GB", "FB", "LD", "IFFB", "Pitches",
                  "Balls", "Strikes","IFH", "BU", "BUH","BB%", "K%", "BB/K", "OBP", "SLG", "OPS", "ISO",
                  "BABIP","GB/FB", "LD%", "GB%", "FB%", "IFFB%", "HR/FB", "IFH%", "BUH%","wOBA", "wRAA",
                  "wRC", "Bat", "Rep", "Pos", "RAR", "WAR","Spd", "wRC+", "WPA", "WPA/LI",
                  "Clutch", "FB% (Pitch)", "FBv", "SL%", "SLv", "CT%", "CTv", "CB%", "CBv","CH%", "CHv",
                  "SF%", "SFv", "O-Swing%", "Z-Swing%", "Swing%","O-Contact%", "Z-Contact%", "Contact%",
                  "Zone%", "F-Strike%", "SwStr%","BsR","FA% (sc)","Pull%", "Cent%", "Oppo%","Soft%", "Med%", "Hard%","TTO%")

# Model input sizes. Pitchers drop "ID"; batters drop "ID" and "OBP".
PITCHING_DIM = len(PITCHING_FIELDS) - 1  # 76
BATTING_DIM = len(BATTING_FIELDS) - 2    # 89

# Default season split for training
TRAIN_SEASONS = ["2015", "2016", "2017", "2018", "2019", "2020", "2021"]
VAL_SEASON = "2022"
TEST_SEASON = "2023"
