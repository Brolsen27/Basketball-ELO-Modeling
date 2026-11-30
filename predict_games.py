"""
Use the Elo model to predict upcoming NBA games, log the predictions, and grade
them once the games have been played.

Usage:
    python predict_games.py LAL:BOS                 # home:away
    python predict_games.py LAL:BOS:0.55 NYK:MIA    # optional 3rd value = market's
                                                    # implied home win prob (price in $)
    python predict_games.py grade                   # grade logged picks vs games.csv

Workflow:
    1. Refresh data (see notes below), so games.csv includes the latest results.
    2. Run predictions before tip-off. They are appended to predictions_log.csv.
    3. After the games, refresh data again and run `python predict_games.py grade`.
"""
import sys
from datetime import date

import numpy as np
import pandas as pd

from nba_elo import run_elo, expected_home_win

GAMES_FILE = "games.csv"
LOG_FILE = "predictions_log.csv"

def fmt_gap(gap: float) -> str:
    """Signed percentage with no '-0.0%' artifacts."""
    return f"{round(gap, 4) + 0.0:+.1%}"


def pick_side(gap: float, home: str, away: str) -> str:
    """Pick from the sign of the gap (model probability minus market price for the HOME side):
    positive -> the model rates home higher than the market does -> home;
    negative -> the model rates away higher than the market does -> away."""
    gap = round(gap, 4)
    if gap > 0:
        return f"{home} (home)"
    if gap < 0:
        return f"{away} (away)"
    return "none (gap is 0)"

def predict(matchups: list[str]) -> None:
    games = pd.read_csv(GAMES_FILE, parse_dates=["date"])
    _, ratings = run_elo(games)
    print(f"Ratings built from {len(games)} games through {games['date'].max().date()}\n")

    rows = []
    for m in matchups:
        parts = m.upper().split(":")
        home, away = parts[0], parts[1]
        market = float(parts[2]) if len(parts) > 2 else np.nan
        if home not in ratings or away not in ratings:
            print(f"  Unknown team in '{m}'. Known: {sorted(ratings)}")
            continue
        p = expected_home_win(ratings[home], ratings[away])
        line = f"  {home} (home) vs {away}: model {p:.1%} home win"
        if not np.isnan(market):
            line += f" | market {market:.1%} | gap {p - market:+.1%}"
        print(line)
        rows.append({"date": date.today().isoformat(), "home_team": home,
                     "away_team": away, "model_p": round(p, 4), "market_p": market,
                     "home_won": np.nan})
        line1 = f"  "
        if not np.isnan(market):
            line1 += (f" | PICK: {pick_side(p - market, home, away)}")
        print(line1)
    if rows:
        new = pd.DataFrame(rows)
        try:
            log = pd.concat([pd.read_csv(LOG_FILE), new], ignore_index=True)
        except FileNotFoundError:
            log = new
        log.to_csv(LOG_FILE, index=False)
        print(f"\nLogged {len(rows)} prediction(s) to {LOG_FILE}")


def grade() -> None:
    """Fill in results for logged predictions and score model vs market."""
    log = pd.read_csv(LOG_FILE)
    games = pd.read_csv(GAMES_FILE, parse_dates=["date"])
    games["date"] = games["date"].dt.date.astype(str)
    games["won"] = (games.home_pts > games.away_pts).astype(int)
    key = ["date", "home_team", "away_team"]

    log = log.drop(columns="home_won").merge(games[key + ["won"]], on=key, how="left")
    log = log.rename(columns={"won": "home_won"})
    log.to_csv(LOG_FILE, index=False)

    done = log.dropna(subset=["home_won"])
    print(f"{len(done)} of {len(log)} logged games have results.")
    if done.empty:
        return

    def ll(p, y):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())

    y = done["home_won"].to_numpy()
    print(f"Model log loss:  {ll(done['model_p'].to_numpy(), y):.4f}")
    with_mkt = done.dropna(subset=["market_p"])
    if len(with_mkt):
        ym = with_mkt["home_won"].to_numpy()
        print(f"Market log loss: {ll(with_mkt['market_p'].to_numpy(), ym):.4f} "
              f"(on {len(with_mkt)} games with a market price)")
        print(f"Model log loss, same games: {ll(with_mkt['model_p'].to_numpy(), ym):.4f}")
    print("\nLower log loss is better. Expect noise until you have hundreds of games.")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        print(__doc__)
    elif args[0].lower() == "grade":
        grade()
    else:
        predict(args)
