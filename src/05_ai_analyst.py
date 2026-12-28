import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types
import joblib

load_dotenv()

fourth_down = pd.read_csv("data/processed/fourth_downs.csv")
bengals_2026 = pd.read_csv("data/processed/bengals_2026_scored.csv")
fourth_down
model = joblib.load("models/fourth_down_clf.joblib")
print(model.feature_names_in_)

def predict_play(ydstogo: int, yardline_100: int, score_differential: int = 0, game_seconds_remaining: int = 900, play_type: str = "pass") -> str:
    """yardline_100 means the number of yards from the opponent's end zone
        ydstogo is number of yards to go to first down
        score_differential is the the team's score minus the opponents score. a positive score means the team has a lead of that score
        game_seconds_remaining is the number of seconds left in the game so 3600 indicates the game is at Q1: 15.00
         """
    
    is_redzone = int(yardline_100 <=20)
    is_short_yardage = int(ydstogo <= 2)

    rows = pd.DataFrame([{
            "ydstogo": ydstogo,
            "is_pass": 1,
            "yardline_100": yardline_100,
            "is_redzone": is_redzone,
            "is_short_yardage": is_short_yardage,}
            ,
            {
            "ydstogo": ydstogo,
            "is_pass": 0,
            "yardline_100": yardline_100,
            "is_redzone": is_redzone,
            "is_short_yardage": is_short_yardage,
            }
    ])

    prob= model.predict_proba(rows)[:,1]
    pass_prob = prob[0] * 100
    run_prob = prob[1] * 100

    return f"Predicted conversion probability — Pass: {pass_prob:.2f}%, Run: {run_prob:.2f}%"


def get_team_stats(team: str) -> str:
    """Get 4th-down summary stats for an NFL team (ex: 'CIN', 'KC')."""
    team = team.upper().strip()
    df = fourth_down[fourth_down["posteam"] == team]
    if df.empty:
        return f"No data for {team}"

    counts = df["play_type"].value_counts()
    go = df[df["play_type"].isin(["run", "pass"])]
    return (
        f"{team}: {len(df)} plays  "
        f"{counts.get('punt', 0)} punts  "
        f"{counts.get('field_goal', 0)} FGs  "
        f"{len(go)} go-for-it ({len(go)/len(df):.1%})  "
        f"conv rate: {go['converted'].mean():.1%}"
    )


def get_bengals_missed(top_n: int = 5) -> str:
    """Get top 2026 Bengals 4th-down kick plays with high predicted conversion odds."""
    df = bengals_2026.query(
        'posteam == "CIN" and play_type in ["punt", "field_goal"] and best_cfp > 0.55 and yardline_100 < 55'
    )
    cols = ["week", "defteam", "play_type", "ydstogo", "yardline_100", "best_cfp"]
    return df.sort_values("best_cfp", ascending=False).head(top_n)[cols].to_string(index=False)


client = genai.Client()
chat = client.chats.create(
    model="gemini-3.5-flash-lite",
    config=types.GenerateContentConfig(tools=[get_team_stats, get_bengals_missed, predict_play]),
)

while True:
    q = input("You: ")
    if q.lower() == "quit":
        break
    print("\n" + chat.send_message(q).text + "\n")