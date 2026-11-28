"""
Pull NBA regular-season games from the NBA API and write a CSV in the format
nba_elo.py expects:
    date, season, home_team, away_team, home_pts, away_pts

Setup:
    pip install nba_api pandas

Usage:
    python pull_nba_games.py                 # 2015-16 through last full season
    python pull_nba_games.py 2010 2024       # first and last season START year

Raw per-season pulls are cached in ./raw/ so re-runs don't hit the API again.
(Delete raw/<current season>.csv to refresh a season that is still in progress.)

After pulling, the data is validated (see validate_games.py). If any check FAILS,
nothing is written to games.csv (the rejected data goes to games_rejected.csv and the
previous games.csv is left untouched). Use --force to write it anyway.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from validate_games import validate, log_run

RAW_DIR = Path("raw")
OUT_FILE = "games.csv"


def season_label(start_year: int) -> str:
    """2023 -> '2023-24' (the format the NBA API expects)."""
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def pull_season(start_year: int) -> pd.DataFrame:
    """One row per TEAM per game for a single regular season. Cached to disk."""
    RAW_DIR.mkdir(exist_ok=True)
    cache = RAW_DIR / f"{start_year}.csv"
    if cache.exists():
        return pd.read_csv(cache, dtype={"GAME_ID": str})

    # Imported here so the reshape logic can be used without the package installed
    from nba_api.stats.endpoints import leaguegamefinder

    finder = leaguegamefinder.LeagueGameFinder(
        player_or_team_abbreviation="T",
        season_nullable=season_label(start_year),
        season_type_nullable="Regular Season",
        league_id_nullable="00",   # NBA only
        timeout=60,
    )
    df = finder.get_data_frames()[0]
    df["SEASON"] = start_year
    df.to_csv(cache, index=False)
    return df


def reshape_with_stats(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Turn two rows per game (one per team) into one row per game, and count
    every row that gets dropped along the way.

    Home and away come from the MATCHUP text: 'LAL vs. BOS' means LAL is home,
    'BOS @ LAL' means LAL is home. Neutral-site games (international games, Cup
    semifinals) show the SAME text on both rows (e.g. 'MIA @ WAS' twice), so they
    are detected that way and flagged neutral=1 instead of being dropped.
    """
    stats = {"raw_rows": len(raw)}
    raw = raw.copy()

    before = len(raw)
    raw = raw.drop_duplicates(subset=["GAME_ID", "TEAM_ABBREVIATION"])
    stats["duplicate_rows_dropped"] = before - len(raw)

    before = len(raw)
    raw = raw.dropna(subset=["PTS"])
    stats["unfinished_rows_dropped"] = before - len(raw)

    parts = raw["MATCHUP"].str.extract(r"^\s*(\w+)\s+(vs\.|@)\s+(\w+)\s*$")
    raw["_home"] = np.where(parts[1] == "vs.", parts[0], parts[2])
    raw["_away"] = np.where(parts[1] == "vs.", parts[2], parts[0])
    ok = parts[0].notna() & ((raw["TEAM_ABBREVIATION"] == raw["_home"]) | (raw["TEAM_ABBREVIATION"] == raw["_away"]))
    stats["unrecognized_matchup_rows_dropped"] = int((~ok).sum())
    raw = raw[ok]

    is_home = raw["TEAM_ABBREVIATION"] == raw["_home"]
    home, away = raw[is_home], raw[~is_home]
    games = home.merge(away, on="GAME_ID", suffixes=("_h", "_a"))
    consistent = (games["_home_h"] == games["_home_a"]) & (games["_away_h"] == games["_away_a"])
    stats["unmatched_rows_dropped"] = len(home) + len(away) - 2 * len(games) + 2 * int((~consistent).sum())
    games = games[consistent]

    out = pd.DataFrame({
        "date": pd.to_datetime(games["GAME_DATE_h"]),
        "season": games["SEASON_h"],
        "home_team": games["TEAM_ABBREVIATION_h"],
        "away_team": games["TEAM_ABBREVIATION_a"],
        "home_pts": games["PTS_h"].astype(int),
        "away_pts": games["PTS_a"].astype(int),
        "neutral": (games["MATCHUP_h"] == games["MATCHUP_a"]).astype(int),
    })
    out = out.sort_values("date", kind="stable").reset_index(drop=True)
    stats["games_out"] = len(out)
    stats["neutral_games"] = int(out["neutral"].sum())
    return out, stats


def reshape(raw: pd.DataFrame) -> pd.DataFrame:
    return reshape_with_stats(raw)[0]


if __name__ == "__main__":
    force = "--force" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--force"]
    if len(args) == 2:
        first, last = int(args[0]), int(args[1])
    else:
        first, last = 2015, 2024

    frames = []
    for year in range(first, last + 1):
        print(f"Pulling {season_label(year)}...")
        frames.append(pull_season(year))
        time.sleep(2)  # be polite; the NBA site rate-limits

    games, stats = reshape_with_stats(pd.concat(frames, ignore_index=True))
    dropped = stats["raw_rows"] - 2 * stats["games_out"]
    print(f"\nLoaded {stats['raw_rows']} team-game rows -> {stats['games_out']} games "
          f"({dropped} rows dropped: {stats['duplicate_rows_dropped']} duplicates, "
          f"{stats['unfinished_rows_dropped']} unfinished, "
          f"{stats['unmatched_rows_dropped']} missing their opponent's row, "
          f"{stats['unrecognized_matchup_rows_dropped']} unrecognized)")
    print(f"{stats['neutral_games']} neutral-site game(s) flagged (no home-court bonus in Elo)\n")

    report = validate(games)
    report.print()
    log_run(report, rows_loaded=stats["raw_rows"], rows_dropped=dropped, source="pull_nba_games.py")

    if report.ok or force:
        games.to_csv(OUT_FILE, index=False)
        note = " (written anyway because of --force)" if not report.ok else ""
        print(f"\nWrote {OUT_FILE}{note}. Next: python nba_elo.py {OUT_FILE}")
    else:
        games.to_csv("games_rejected.csv", index=False)
        print(f"\nValidation FAILED, so {OUT_FILE} was NOT updated. "
              f"The rejected data is in games_rejected.csv.")
        print("Fix the problem, delete the affected file(s) in raw/ and re-run, "
              "or use --force to write it anyway.")
        sys.exit(1)
