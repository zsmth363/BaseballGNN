import pybaseball as pb
import pandas as pd
import numpy as np
import os

pb.cache.enable()
write_path = r"C:\Users\Zach\OneDrive - Clemson University\baseball_project"
# write_path = r"C:\Users\Zach\OneDrive - Clemson University\baseball_project\data"
id_path = os.path.join(write_path,"id_maps")
if not os.path.exists(id_path):
    os.mkdir(id_path)
def main():
    # season_start_end_dt = [
    #     "2020",
    #     "2021",
    #     "2022",
    #     "2023",
    #     "2024",
    #     "2025",
    # ]

    # for season in season_start_end_dt:
    #     start_dt = f"{season}-01-01"
    #     end_dt = f"{season}-12-31"
    #     data = pb.statcast(start_dt,end_dt)
    #     data.to_csv(os.path.join(write_path,f"{season}_batting_data.csv"),index=False)

    season = 2015
    while season < 2026:
        
        pitching_data = pb.pitching_stats(season,qual=50)
        pitching_data.to_csv(os.path.join(write_path,f"{season}_pitching_data.csv"),index=False)

        batting_data = pb.batting_stats(season,qual=50)
        batting_data.to_csv(os.path.join(write_path,f"{season}_batting_data.csv"),index=False)
        season += 1
        
        

if __name__ == "__main__":
    main()
