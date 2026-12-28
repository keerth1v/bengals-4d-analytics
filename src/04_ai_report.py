from dotenv import load_dotenv
from google import genai
import pandas as pd
import numpy as np
import os


load_dotenv()
client= genai.Client()

bengals_2026= pd.read_csv("data/processed/bengals_2026_scored.csv")

cols= ["week", "defteam", "play_type", "ydstogo", "yardline_100", "pred_conv_prob_run", "pred_conv_prob_pass", "best_cfp", "score_differential", "field_pos", "clock"]

bengals_filtered = bengals_2026.query('posteam=="CIN" and (play_type in ["punt","field_goal"]) and best_cfp >0.55 and yardline_100<55').copy()
bengals_filtered['field_pos'] = np.where(
    bengals_filtered['yardline_100'] < 50,
    bengals_filtered['defteam'] + ' ' + bengals_filtered['yardline_100'].astype(int).astype(str),
    bengals_filtered['posteam'] + ' ' + (100 - bengals_filtered['yardline_100']).astype(int).astype(str)
)

bengals_filtered = bengals_filtered[cols].sort_values("best_cfp", ascending= False).to_string(index=False)

def format_time(seconds):
    if pd.isna(seconds):
        return "Unknown"

    seconds = int(seconds)
    if seconds <= 0:
        return "Q4, 0:00"

    elapsed = 3600 - seconds
    quarter = min((elapsed // 900) + 1, 4)
    q_secs = seconds % 900

    if q_secs == 0:
        q_secs = 900

    mins = q_secs // 60
    secs = q_secs % 60
    return f"Q{quarter}, {mins}:{secs:02d}"
bengals_filtered["clock"] = bengals_filtered["game_seconds_remaining"].apply(format_time)
col_def = {"yardline_100": "yards remaining to the opponent's end zone (e.g., 54.0 = own 46-yard line; 1.0 = opponent's 1-yard line)",
           "score_differential":"Cincinnati's score minus the opponent's score (negative = trailing)",
           "game_seconds_remaining":"seconds left in regulation (3600 = start of game, 0 = end of Q4)"}
prompt =f"""Gemini, you are a NFL analytics assistant.
 The audience is going to be normal laymen and for nfl enjoyers.
   --{bengals_filtered}--
   is the data.
   --{col_def}--
    gives you what the columns mean in more words.
    Use field_pos for the breakdown instead of calculating field position from yardline_100.
   I want a 3-sentence overview including what pattern stands out.
    I also want a breakdown of the top three plays.
    The only guard rails I want to say is to use only the numbers in that data and mention any/if selection bias or game context caveats. 
    MUST NOTs: not to invent final game scores or post-play outcomes.
    """
response = client.models.generate_content(model= "gemini-3.8-flash",contents=prompt)


file_path = "outputs/bengals_scouting_report.md"
with open(file_path, "w", encoding="utf-8") as file:
    file.write(response.text)