from pybaseball import statcast

# Fetches One Week of Data
start_date = '2023-07-01'
end_date = '2023-07-07'

print("Fetching Data")
data = statcast(start_dt=start_date, end_dt=end_date)
data = data[['pitcher', 'batter', 'release_speed', 'pitch_type', 'events']]

# Dictionary of Pitchers and Batters (like who went against who)
matchup_dfs = {
    (p, b): df for (p, b), df in data.groupby(['pitcher', 'batter'])
}

# List first five possible pairs in dictionary
print(list(matchup_dfs.keys())[:5])

# List all possible pairs in dictionary (Careful when using larger set of data)
#for (pitcher, batter) in matchup_dfs.keys():
    #print(f"Pitcher: {pitcher}, Batter: {batter}")

# Access Dictionary for a key
First_key = list(matchup_dfs.keys())[0]
print("Sample key:", First_key)
print(matchup_dfs[First_key].head())
