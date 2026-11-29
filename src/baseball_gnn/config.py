"""Shared constants: feature fields, feature dimensions, and default season splits."""

# Player pool. A batter-season is a node only with PA >= MIN_PA, a pitcher-season only with
# IP >= MIN_IP. fetch requests these from FanGraphs (qual=...), and preprocess enforces them on
# whatever the raw tables contain. Override with `--min-pa` / `--min-ip` on fetch and preprocess.
MIN_PA = 50
MIN_IP = 50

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

# Batter stats that accumulate with playing time. With the per_pa_rates feature option these
# are divided by PA (and renamed "<stat>/PA") so seasons of different length are comparable.
# PA and G stay raw so the model still sees playing time.
BATTING_COUNT_FIELDS = ("AB", "H", "1B", "2B", "3B", "HR", "R", "RBI", "BB", "IBB", "SO", "HBP",
                        "SF", "SH", "GDP", "SB", "CS", "GB", "FB", "LD", "IFFB", "Pitches", "Balls",
                        "Strikes", "IFH", "BU", "BUH", "wRAA", "wRC", "Bat", "Rep", "Pos", "RAR",
                        "WAR", "WPA", "WPA/LI", "Clutch", "BsR")

# Default model input sizes. Pitchers drop "ID"; batters drop "ID" and "OBP".
# With include_current_obp the batter size is BATTING_DIM + 1; code should read the actual size
# from the graph (graph["batter"].x.shape[1]) rather than assume this constant.
PITCHING_DIM = len(PITCHING_FIELDS) - 1  # 76
BATTING_DIM = len(BATTING_FIELDS) - 2    # 89
