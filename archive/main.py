import pybaseball as pb
import pandas as pd
import numpy as np
import os
# from player import Player
# from pitch_data import PitchData

path_to_data = r"C:\Users\Zach\OneDrive - Clemson University\baseball_project\data"
os.mkdir(os.path.join(path_to_data,"batting_averages"))
df2015 = pd.read_csv(os.path.join(path_to_data,"2015_data.csv"))
# p1 = Player(df2015,19330)
pass