# bengals-4d-analytics

An end-to-end NFL 4th-down conversion probability model, a 2026 Cincinnati Bengals kicking audit, and an interactive Gemini-powered terminal analyst with live model inference.

Built to answer two questions:
1. On 2026 4th-down punts and field-goal attempts, when did the Bengals have strong predicted odds to convert?
2. How can an LLM analyst combine exact historical aggregations, audited play-by-play data, and live `scikit-learn` predictions without hallucinating numbers?

---

## Project Structure

- `src/01_fetch_data.py` — Pulls league-wide NFL play-by-play data via  `nflreadpy` library from 2021 to 2026, filters to 4th-down plays (`run`, `pass`, `punt`, `field_goal`), creates the binary `converted` target (`first_down == 1` or `touchdown == 1`), drops rows with missing features, and exports `data/processed/fourth_downs.csv`.
- `src/02_train_model.py` — Engineers pre-snap features, runs a chronological split (2021–2025 train, 2026 test), benchmarks a Random Forest classifier against a Dummy Classifier baseline, and saves the trained model to `models/fourth_down_clf.joblib`.
- `src/03_bengals_audit.py` — Scores 2026 Cincinnati Bengals 4th-down punt and field-goal decisions with predicted run/pass conversion probabilities (`best_cfp`) and saves `data/processed/bengals_2026_scored.csv`.
- `src/04_ai_report.py` — Formats game clock and field position cleanly, then prompts the Gemini API to generate a Markdown scouting brief of high-probability missed opportunities (`outputs/bengals_scouting_report.md`).
- `src/05_ai_analyst.py` — Interactive terminal chat powered by Gemini automatic function calling (`client.chats.create`), wiring three Python tools into a multi-turn Q&A loop.

---

## Data & Modeling

- **Data source:** League-wide NFL 4th-down play-by-play data via `nflreadpy` (seasons 2021–2026).
- **Leakage prevention:**
  - Used a chronological split (`season < 2026` for training, `season == 2026` for holdout evaluation) instead of a random split so future seasons never leak into training.
  - Restricted model inputs strictly to **pre-snap features**—all post-play outcomes were excluded from `X`.
- **Model features (5):**
  - `ydstogo` — Yards needed for a first down or touchdown
  - `is_pass` — Binary indicator (`1` = pass, `0` = run)
  - `yardline_100` — Yards remaining to the opponent's end zone
  - `is_redzone` — Binary indicator (`yardline_100 <= 20`)
  - `is_short_yardage` — Binary indicator (`ydstogo <= 2`)

### Evaluation (2026 Holdout)

| Model | Log Loss (lower is better) | Brier Score (lower is better) |
| :--- | :---: | :---: |
| Dummy Classifier (baseline) | `0.6893` | `0.2481` |
| **Random Forest Classifier** | **`0.6319`** | **`0.2209`** |

---
## Key Limitations & Insights
- **Selection bias on 4th-and-4+ runs:** The model can overestimate run conversion odds in longer-yardage spots because NFL teams historically call runs there mostly as surprise plays, draws, or scrambles against softer defenses.
- **Context vs. model inputs:** Score differential and game clock are shown as context in the audit/chat outputs, not as inputs to the current 5-feature classifier.

## Interactive AI Analyst (`src/05_ai_analyst.py`)

Rather than feeding raw play-by-play CSVs directly into the prompt (which inflates token counts and encourages fuzzy math), the analyst delegates calculations to three Python tools:

| Tool | Purpose |
| :--- | :--- |
| `get_team_stats(team)` | Computes exact play totals, punt/FG counts, go-for-it rate, and conversion rate for any 3-letter NFL team abbreviation (e.g., `CIN`, `KC`, `BAL`). |
| `get_bengals_missed(top_n)` | Queries `bengals_2026_scored.csv` for high-probability 2026 Bengals punt/FG decisions (`best_cfp > 0.55`, `yardline_100 < 55`). |
| `predict_play(ydstogo, yardline_100)` | Loads `fourth_down_clf.joblib`, builds the exact 5-feature DataFrame for both `is_pass=1` and `is_pass=0`, and returns live Pass vs. Run conversion probabilities. |

### Example Terminal Usage


You: What are the conversion odds on 4th-and-2 at the opponent's 35-yard line with 4 minutes left, down 3?

On a 4th-and-2 at the opponent's 35-yard line with 4 minutes remaining and down by 3 points:
- Pass conversion probability: 56.24%
- Run conversion probability: 67.35%

## How to Run:
1. Install dependencies:
    ``` pip install -r requirements.txt```
2. Add your API key: Create a .env file in the project root
    ```GEMINI_API_KEY=your_api_key_here```
3. Run the interactive analyst:
    ```python src/05_ai_analyst.py```
(Type quit to exit the loop.)