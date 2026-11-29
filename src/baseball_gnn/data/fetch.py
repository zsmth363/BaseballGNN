import os

import pybaseball as pb
import requests

from baseball_gnn.config import BATTING_FIELDS, MIN_IP, MIN_PA, PITCHING_FIELDS
from baseball_gnn.data.sources import batting_table, bwar_tables, pitching_table
from baseball_gnn.paths import DATA_DIR, ID_MAP_DIR

pb.cache.enable()  # caches the two bWAR downloads [PB08]
write_path = DATA_DIR

SEASONS = range(2015, 2026)


def main(min_pa=MIN_PA, min_ip=MIN_IP, seasons=SEASONS):
    """
    Build data/{season}_batting_data.csv and data/{season}_pitching_data.csv for every season in
    `seasons` from the MLB Stats API, Baseball Savant, and Baseball-Reference bWAR (data/sources.py).

    Only the player pool is written: batters with PA >= min_pa, pitchers with IP >= min_ip. League
    constants (FIP, xFIP) are computed from all pitchers before that filter.
    """
    os.makedirs(write_path, exist_ok=True)
    os.makedirs(ID_MAP_DIR, exist_ok=True)
    # Statcast pitch-level download (data/{season}_pitch_data.csv), disabled; see docs [02.3]:
    # for season in seasons:
    #     data = pb.statcast(f"{season}-01-01", f"{season}-12-31")
    #     data.to_csv(os.path.join(write_path, f"{season}_pitch_data.csv"), index=False)

    # Download every season before writing any, so a failure can't leave data/ with a mix of
    # seasons from different runs.
    try:
        bwar_bat, bwar_pitch = bwar_tables()
        tables = {}
        for season in seasons:
            print(f"Downloading {season}...")
            batting = batting_table(season, bwar_bat)
            pitching = pitching_table(season, bwar_pitch)
            tables[season] = (batting[batting["PA"] >= min_pa][list(BATTING_FIELDS)],
                              pitching[pitching["IP"] >= min_ip][list(PITCHING_FIELDS)])
    except requests.exceptions.RequestException as err:
        raise RuntimeError(f"Download failed ({err}). Nothing was written; data/ is unchanged.") from err

    for season, (batting, pitching) in tables.items():
        batting.to_csv(os.path.join(write_path, f"{season}_batting_data.csv"), index=False)
        pitching.to_csv(os.path.join(write_path, f"{season}_pitching_data.csv"), index=False)
        print(f"{season}: {len(batting)} batters (PA >= {min_pa}), {len(pitching)} pitchers (IP >= {min_ip})")


if __name__ == "__main__":
    main()
