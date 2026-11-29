import os

import pybaseball as pb
import requests

from baseball_gnn.config import MIN_IP, MIN_PA
from baseball_gnn.paths import DATA_DIR, ID_MAP_DIR

pb.cache.enable()
write_path = DATA_DIR

SEASONS = range(2015, 2026)


def main(min_pa=MIN_PA, min_ip=MIN_IP, seasons=SEASONS):
    """
    Download FanGraphs season stats for every season in `seasons` into data/.

    Only players at or above the pool minimums are requested: batters with PA >= min_pa and
    pitchers with IP >= min_ip (pybaseball's `qual`). Passing qual explicitly matters, because
    leaving it out returns FanGraphs' *qualified* players only (about 502 PA / 162 IP).
    """
    os.makedirs(write_path, exist_ok=True)
    os.makedirs(ID_MAP_DIR, exist_ok=True)
    # Statcast pitch-level download (data/{season}_pitch_data.csv), disabled; see docs [02.3]:
    # for season in seasons:
    #     data = pb.statcast(f"{season}-01-01", f"{season}-12-31")
    #     data.to_csv(os.path.join(write_path, f"{season}_pitch_data.csv"), index=False)

    # Download every season before writing any, so a failure can't leave data/ with a mix of
    # seasons fetched under different pool minimums.
    tables = {}
    for season in seasons:
        tables[season] = (_fetch(pb.pitching_stats, season, min_ip), _fetch(pb.batting_stats, season, min_pa))

    for season, (pitching_data, batting_data) in tables.items():
        pitching_data.to_csv(os.path.join(write_path, f"{season}_pitching_data.csv"), index=False)
        batting_data.to_csv(os.path.join(write_path, f"{season}_batting_data.csv"), index=False)
        print(f"{season}: {len(batting_data)} batters (PA >= {min_pa}), "
              f"{len(pitching_data)} pitchers (IP >= {min_ip})")


def _fetch(func, season, qual):
    try:
        return func(season, qual=qual)
    except requests.exceptions.HTTPError as err:
        raise RuntimeError(
            f"FanGraphs download failed for {season} ({err}). A 403 means FanGraphs is blocking "
            "pybaseball's scraper of leaders-legacy.aspx; see .claude/pybaseball/docs/"
            "PB11-caveats-and-gnn-usage.md [PB11.1]. Nothing was written; data/ is unchanged."
        ) from err


if __name__ == "__main__":
    main()
