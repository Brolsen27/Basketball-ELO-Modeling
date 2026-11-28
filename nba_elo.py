"""
Simple NBA Elo model.

Input CSV columns (one row per game, sorted or sortable by date):
    date, season, home_team, away_team, home_pts, away_pts
Optional column:
    neutral   1 for a neutral-site game (no home-court bonus), else 0

Usage:
    python nba_elo.py games.csv
    python nba_elo.py            # runs on synthetic demo data
"""
import sys
import math
import numpy as np
import pandas as pd

# ---- Tunable parameters (start here, then test changes on held-out seasons) ----
START_ELO = 1500.0
K = 20.0                 # how fast ratings move after each game
HOME_ADV = 100.0         # Elo points added to the home team's rating
SEASON_CARRYOVER = 0.75  # fraction of rating kept between seasons (rest regresses to mean)


def expected_home_win(home_elo: float, away_elo: float, home_adv: float = HOME_ADV) -> float:
    """Win probability for the 'home' team, including home-court advantage.
    Pass home_adv=0 for a neutral-site game."""
    diff = (home_elo + home_adv) - away_elo
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))


def mov_multiplier(margin: float, winner_elo_diff: float) -> float:
    """Scale updates by margin of victory, damped when the favorite blows out
    a weak team (so big favorites don't inflate quickly)."""
    return ((abs(margin) + 3) ** 0.8) / (7.5 + 0.006 * winner_elo_diff)


def run_elo(games: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Walk through games in date order. For each game, record the prediction
    BEFORE updating ratings (no leakage), then update."""
    games = games.sort_values("date").reset_index(drop=True)
    ratings: dict[str, float] = {}
    current_season = None
    preds = []

    for g in games.itertuples(index=False):
        # Regress ratings toward the mean at the start of each new season
        if g.season != current_season:
            if current_season is not None:
                for t in ratings:
                    ratings[t] = START_ELO + SEASON_CARRYOVER * (ratings[t] - START_ELO)
            current_season = g.season

        h = ratings.setdefault(g.home_team, START_ELO)
        a = ratings.setdefault(g.away_team, START_ELO)

        # Neutral-site games (Paris, Mexico City, Cup semifinals) get no home bonus
        adv = 0.0 if getattr(g, "neutral", 0) == 1 else HOME_ADV

        p_home = expected_home_win(h, a, adv)
        preds.append(p_home)

        # Update
        home_won = 1.0 if g.home_pts > g.away_pts else 0.0
        margin = g.home_pts - g.away_pts
        winner_diff = (h + adv - a) if home_won else (a - h - adv)
        shift = K * mov_multiplier(margin, winner_diff) * (home_won - p_home)
        ratings[g.home_team] = h + shift
        ratings[g.away_team] = a - shift

    games["p_home"] = preds
    games["home_won"] = (games.home_pts > games.away_pts).astype(int)
    return games, ratings


def evaluate(df: pd.DataFrame) -> None:
    """Accuracy, log loss, Brier score, and a calibration table."""
    p = df["p_home"].clip(1e-6, 1 - 1e-6)
    y = df["home_won"]
    acc = ((p > 0.5) == y).mean()
    logloss = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
    brier = ((p - y) ** 2).mean()
    base = -(y.mean() * math.log(y.mean()) + (1 - y.mean()) * math.log(1 - y.mean()))
    print(f"Games: {len(df)}")
    print(f"Accuracy: {acc:.3f}")
    print(f"Log loss: {logloss:.4f}  (always-home-rate baseline: {base:.4f})")
    print(f"Brier:    {brier:.4f}")

    # Calibration: when we say X%, does it happen X% of the time?
    bins = pd.cut(p, [0, .3, .4, .5, .6, .7, .8, 1.0])
    cal = df.groupby(bins, observed=True).agg(
        n=("home_won", "size"), predicted=("p_home", "mean"), actual=("home_won", "mean")
    )
    print("\nCalibration:")
    print(cal.round(3).to_string())


def demo_data(seasons=3, teams=30, games_per_team=82, seed=0) -> pd.DataFrame:
    """Synthetic league so the script runs without downloading anything."""
    rng = np.random.default_rng(seed)
    names = [f"T{i:02d}" for i in range(teams)]
    strength = dict(zip(names, rng.normal(0, 4, teams)))  # true point-margin strength
    rows, day = [], 0
    for s in range(seasons):
        for _ in range(teams * games_per_team // 2):
            h, a = rng.choice(names, 2, replace=False)
            margin = strength[h] - strength[a] + 3 + rng.normal(0, 12)
            hp = int(round(110 + margin / 2 + rng.normal(0, 3)))
            ap = int(round(110 - margin / 2 + rng.normal(0, 3)))
            if hp == ap:
                hp += 1
            rows.append((day // 7, 2020 + s, h, a, hp, ap))
            day += 1
    return pd.DataFrame(rows, columns=["date", "season", "home_team", "away_team",
                                       "home_pts", "away_pts"])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        data = pd.read_csv(sys.argv[1], parse_dates=["date"])
    else:
        print("No CSV given: using synthetic demo data.\n")
        data = demo_data()

    results, final = run_elo(data)
    evaluate(results)

    print("\nTop 5 / bottom 5 ratings:")
    ranked = sorted(final.items(), key=lambda kv: kv[1], reverse=True)
    for t, r in ranked[:5] + ranked[-5:]:
        print(f"  {t}: {r:.0f}")
