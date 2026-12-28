import nflreadpy as nfl, pandas as pd
from pathlib import Path 

train_data = nfl.load_pbp(list(range(2021,2027))).to_pandas()

train_data = train_data[(train_data["down"]==4 )& 
                        (train_data["play_type"].isin(["run", "pass", "punt", "field_goal"]))].copy()

train_data = train_data[["season", "week", "posteam", "defteam", "ydstogo", "yardline_100", "play_type",
                          "shotgun", "no_huddle", "score_differential", "game_seconds_remaining", "first_down", "touchdown", "ep", "epa"]]
core_features = [
    "season",
    "week",
    "posteam",
    "defteam",
    "ydstogo",
    "yardline_100",
    "play_type",
    "shotgun",
    "no_huddle",
    "score_differential",
    "game_seconds_remaining",
]

train_data.dropna(subset=core_features, inplace=True)
train_data["converted"] = ((train_data["first_down"] == 1) | (train_data["touchdown"] == 1)).astype(int)

train_data.to_csv("data/processed/fourth_downs.csv", index=False)
