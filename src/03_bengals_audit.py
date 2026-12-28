import pandas as pd
import joblib


fourth_downs = pd.read_csv("data/processed/fourth_downs.csv")

bengals_4d = fourth_downs.query('(posteam=="CIN" or defteam=="CIN") and season==2026').copy()
rf =joblib.load("models/fourth_down_clf.joblib")

bengals_4d["is_pass"] = (bengals_4d["play_type"] == "pass").astype(int)
bengals_4d["is_redzone"] = (bengals_4d["yardline_100"] <= 20).astype(int)
bengals_4d["is_short_yardage"] = (bengals_4d["ydstogo"] <= 2).astype(int)
x= ["ydstogo", "is_pass", "yardline_100", "is_redzone", "is_short_yardage"]


x_run = bengals_4d.copy()
x_run["is_pass"]=0

x_pass = bengals_4d.copy()
x_pass["is_pass"] =1

bengals_4d["pred_conv_prob_run"]= rf.predict_proba(x_run[x])[:,1]
bengals_4d["pred_conv_prob_pass"] = rf.predict_proba(x_pass[x])[:,1]

bengals_4d["best_cfp"] = bengals_4d[["pred_conv_prob_run", "pred_conv_prob_pass"]].max(axis=1)

missed_opps =bengals_4d.query('posteam=="CIN" and (play_type in ["punt","field_goal"]) and best_cfp >0.55 and yardline_100<55')

cols = ["week", "defteam", "play_type", "ydstogo", "yardline_100", "pred_conv_prob_run", "pred_conv_prob_pass", "best_cfp"]
print(missed_opps[cols].sort_values("best_cfp", ascending=False))

bengals_4d.to_csv("data/processed/bengals_2026_scored.csv", index=False)