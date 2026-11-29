"""Shared constants: feature fields, feature dimensions, and default season splits."""

# Player pool. A batter-season is a node only with PA >= MIN_PA, a pitcher-season only with
# IP >= MIN_IP. fetch writes only those players, and preprocess enforces the minimums again on
# whatever the raw tables contain. Override with `--min-pa` / `--min-ip` on fetch and preprocess.
MIN_PA = 50
MIN_IP = 50

# Node-level feature fields, built by data/sources.py from the MLB Stats API, Baseball Savant, and
# Baseball-Reference bWAR (column sources: docs [02.6]). The first entry is the MLBAM "ID".
# Percentages are fractions (0-1). Tuples so they can't be mutated in place; pass list(...) copies.
BATTING_FIELDS = ("ID", "Age", "G", "AB", "PA", "H", "1B", "2B", "3B", "HR", "R", "RBI", "BB", "IBB",
                  "SO", "HBP", "SF", "SH", "GDP", "SB", "CS", "Pitches", "Balls", "Strikes",
                  "AVG", "OBP", "SLG", "OPS", "ISO", "BABIP", "BB%", "K%", "BB/K", "TTO%", "GO/AO",
                  "wOBA", "xwOBA", "xBA", "xSLG", "xOBP",
                  "O-Swing%", "Z-Swing%", "Swing%", "O-Contact%", "Z-Contact%", "Contact%", "Zone%",
                  "Edge%", "Meatball%", "F-Strike%", "SwStr%",
                  "GB", "FB", "LD", "PU", "GB%", "FB%", "LD%", "PU%", "GB/FB", "HR/FB",
                  "Pull%", "Cent%", "Oppo%", "EV", "LA", "SweetSpot%", "Barrel%", "HardHit%", "SprintSpeed",
                  "WAR", "WAA", "RAA", "RAR", "Rep", "Bat", "BsR", "Fld", "Pos", "OPS+")

PITCHING_FIELDS = ("ID", "Age", "W", "L", "ERA", "G", "GS", "GF", "CG", "ShO", "SV", "BS", "HLD",
                   "IP", "TBF", "AB", "H", "R", "ER", "HR", "BB", "IBB", "HBP", "WP", "BK", "SO", "SF",
                   "Pitches", "Balls", "Strikes",
                   "K/9", "BB/9", "HR/9", "H/9", "K/BB", "AVG", "OBP", "WHIP", "BABIP", "K%", "BB%",
                   "K-BB%", "TTO%", "LOB%", "FIP", "xFIP", "E-F", "kwERA",
                   "wOBA", "xwOBA", "xBA", "xSLG", "xERA",
                   "O-Swing%", "Z-Swing%", "Swing%", "O-Contact%", "Z-Contact%", "Contact%", "Zone%",
                   "Edge%", "Meatball%", "F-Strike%",
                   "GB%", "FB%", "LD%", "PU%", "GB/FB", "HR/FB", "Pull%", "Cent%", "Oppo%",
                   "EV", "LA", "SweetSpot%", "Barrel%", "HardHit%",
                   "FF%", "FFv", "SI%", "SIv", "FC%", "FCv", "SL%", "SLv", "CU%", "CUv", "CH%", "CHv",
                   "FS%", "FSv",
                   "WAR", "WAA", "RAA", "RAR", "RA", "xRA", "ERA+")

# Pitch-usage shares: missing means the pitcher doesn't throw that pitch, so preprocessing fills 0.
PITCH_USAGE_FIELDS = ("FF%", "SI%", "FC%", "SL%", "CU%", "CH%", "FS%")

# Batter stats that accumulate with playing time. With the per_pa_rates feature option these
# are divided by PA (and renamed "<stat>/PA") so seasons of different length are comparable.
# PA and G stay raw so the model still sees playing time.
BATTING_COUNT_FIELDS = ("AB", "H", "1B", "2B", "3B", "HR", "R", "RBI", "BB", "IBB", "SO", "HBP",
                        "SF", "SH", "GDP", "SB", "CS", "Pitches", "Balls", "Strikes",
                        "GB", "FB", "LD", "PU", "WAR", "WAA", "RAA", "RAR", "Rep", "Bat", "BsR",
                        "Fld", "Pos")

# Default model input sizes. Pitchers drop "ID"; batters drop "ID" and "OBP".
# With include_current_obp the batter size is BATTING_DIM + 1; code should read the actual size
# from the graph (graph["batter"].x.shape[1]) rather than assume this constant.
PITCHING_DIM = len(PITCHING_FIELDS) - 1  # 97
BATTING_DIM = len(BATTING_FIELDS) - 2    # 78
