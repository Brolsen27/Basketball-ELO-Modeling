"""
Tests for validate_games.py and the reshape step in pull_nba_games.py.

Run:  python test_validate.py        (or: pytest test_validate.py)

Each test starts from a clean, realistic synthetic season (30 teams x 82 games),
breaks ONE thing, and asserts the matching check catches it.
"""
import sys
import numpy as np
import pandas as pd
from datetime import date

from validate_games import validate, reconcile, sample_games, CURRENT_TEAMS
from pull_nba_games import reshape_with_stats, reshape
from nba_elo import run_elo, expected_home_win

TEAMS = sorted(CURRENT_TEAMS)
TODAY_DONE = date(2023, 6, 1)        # after the 2022-23 season: everything is "complete"


def make_season(season: int = 2022, seed: int = 0, full: bool = True) -> pd.DataFrame:
    """Valid schedule: round-robin by the circle method, so every team plays exactly once
    per round. 29 + 29 + 24 rounds = 82 games per team, 1230 games total."""
    rng = np.random.default_rng(seed)
    n = len(TEAMS)
    arr = list(TEAMS)
    rounds = []
    for _ in range(n - 1):
        pairs = [(arr[i], arr[n - 1 - i]) for i in range(n // 2)]
        rounds.append(pairs)
        arr = [arr[0]] + [arr[-1]] + arr[1:-1]
    sched = list(rounds) + [[(b, a) for a, b in rd] for rd in rounds] + rounds[:24]
    rows = []
    start = pd.Timestamp(f"{season}-10-22")
    for i, rd in enumerate(sched):
        day = start + pd.Timedelta(days=2 * i)
        for h, a in rd:
            hp = int(rng.integers(98, 128))
            ap = int(rng.integers(95, 125))
            if hp == ap:
                hp += 1
            rows.append((day, season, h, a, hp, ap))
    df = pd.DataFrame(rows, columns=["date", "season", "home_team", "away_team", "home_pts", "away_pts"])
    return df


def status_of(report, name_part: str) -> str:
    hits = [r for r in report.results if name_part in r.check]
    assert hits, f"no check containing '{name_part}'. Have: {[r.check for r in report.results]}"
    return hits[0].status


def run(df, today=TODAY_DONE):
    return validate(df, today)


# ---------- baseline ----------
def test_clean_data_passes_everything():
    df = make_season()
    assert len(df) == 1230
    rep = run(df)
    bad = [(r.check, r.message) for r in rep.results if r.status in ("WARN", "FAIL")]
    assert not bad, bad
    assert rep.ok and not rep.warnings


# ---------- structural ----------
def test_missing_column_fails_schema():
    rep = run(make_season().drop(columns=["away_pts"]))
    assert status_of(rep, "required columns") == "FAIL" and not rep.ok


def test_renamed_column_fails_schema():
    rep = run(make_season().rename(columns={"home_pts": "HOME_PTS"}))
    assert status_of(rep, "required columns") == "FAIL"


def test_null_values_fail():
    df = make_season()
    df.loc[5, "home_pts"] = np.nan
    df.loc[9, "home_team"] = ""
    rep = run(df)
    assert status_of(rep, "Missing values") == "FAIL"


def test_bad_types_fail():
    df = make_season().astype({"home_pts": object, "away_pts": object, "date": object})
    df.loc[3, "home_pts"] = "abc"
    df.loc[4, "away_pts"] = 101.5
    df.loc[6, "date"] = "not-a-date"
    rep = run(df)
    assert status_of(rep, "column types") == "FAIL"


def test_exact_duplicate_row_fails():
    df = make_season()
    rep = run(pd.concat([df, df.iloc[[10]]], ignore_index=True))
    assert status_of(rep, "Duplicates") == "FAIL"


def test_team_playing_twice_in_a_day_fails():
    df = make_season()
    df.loc[15, "date"] = df.loc[0, "date"]           # a round-2 game moved onto round 1's date
    assert status_of(run(df), "Duplicates") == "FAIL"


def test_season_far_short_fails():
    df = make_season().iloc[:1100]
    rep = run(df)
    assert status_of(rep, "Row counts") == "FAIL"
    assert status_of(rep, "Games per team") == "FAIL"


def test_a_few_missing_games_only_warns():
    df = make_season()
    # drop 5 games from one round: no team loses more than 1 game, season is 0.4% short
    df = df.drop(df.index[:5]).reset_index(drop=True)
    rep = run(df)
    assert status_of(rep, "Row counts") == "WARN"
    assert status_of(rep, "Games per team") == "WARN"
    assert rep.ok


def test_season_in_progress_is_not_a_failure():
    df = make_season().iloc[:300]
    rep = run(df, today=date(2022, 12, 20))
    assert status_of(rep, "Row counts") == "PASS"
    assert rep.ok


def test_too_many_games_in_progress_season_fails():
    df = pd.concat([make_season(), make_season(seed=5).iloc[:50]], ignore_index=True)
    rep = run(df, today=date(2022, 12, 20))
    assert status_of(rep, "Row counts") == "FAIL"


# ---------- value ----------
def test_negative_and_huge_scores_fail():
    df = make_season()
    df.loc[2, "home_pts"] = -4
    df.loc[3, "away_pts"] = 250
    assert status_of(run(df), "Range: scores") == "FAIL"


def test_unusual_score_warns():
    df = make_season()
    df.loc[2, "home_pts"] = 55
    df.loc[2, "away_pts"] = 50
    rep = run(df)
    assert status_of(rep, "Range: scores") == "WARN"
    assert rep.ok


def test_tie_fails():
    df = make_season()
    df.loc[7, "away_pts"] = df.loc[7, "home_pts"]
    assert status_of(run(df), "every game has a winner") == "FAIL"


def test_huge_margin_warns():
    df = make_season()
    df.loc[8, "home_pts"] = 160
    df.loc[8, "away_pts"] = 90
    assert status_of(run(df), "margin of victory") == "WARN"


def test_future_date_fails():
    df = make_season()
    df.loc[20, "date"] = pd.Timestamp("2023-09-01")
    assert status_of(run(df), "future dates") == "FAIL"


def test_date_outside_season_fails():
    df = make_season()
    df.loc[30, "date"] = pd.Timestamp("2022-03-15")  # before the 2022-23 season began
    assert status_of(run(df), "date matches season") == "FAIL"


def test_team_playing_itself_fails():
    df = make_season()
    df.loc[0, "away_team"] = df.loc[0, "home_team"]
    assert status_of(run(df), "Range: scores") == "FAIL"


def test_unrecognized_team_name_fails():
    df = make_season()
    df.loc[df.home_team == "NYK", "home_team"] = "NY"
    assert status_of(run(df), "recognized abbreviations") == "FAIL"


def test_renamed_franchise_warns():
    df = make_season()
    df.loc[df.home_team == "BKN", "home_team"] = "NJN"   # some games under the old name
    rep = run(df)
    assert status_of(rep, "renamed franchises") == "WARN"
    assert status_of(rep, "30 teams per season") == "FAIL"   # now 31 distinct names


def test_wrong_team_count_fails():
    df = make_season()
    df = df[(df.home_team != "UTA") & (df.away_team != "UTA")]
    assert status_of(run(df), "30 teams per season") == "FAIL"


# ---------- process ----------
def test_gap_in_schedule_warns():
    df = make_season()
    df = df[~((df.date >= "2023-01-01") & (df.date < "2023-02-01"))]
    assert status_of(run(df), "Schedule gaps") == "WARN"


def test_stale_data_in_season_warns():
    df = make_season().iloc[:300]
    last = df["date"].max().date()
    fresh = validate(df, today=last)
    stale = validate(df, today=date(last.year, last.month, last.day) + pd.Timedelta(days=12))
    assert status_of(fresh, "Freshness") == "PASS"
    assert status_of(stale, "Freshness") == "WARN"


def test_offseason_not_flagged_stale():
    assert status_of(run(make_season()), "Freshness") == "PASS"


# ---------- cross-source + spot checks ----------
def test_reconcile_matches_and_mismatch():
    df = make_season()
    wins = pd.concat([
        df[df.home_pts > df.away_pts].home_team, df[df.away_pts > df.home_pts].away_team
    ]).value_counts()
    standings = pd.DataFrame({"season": 2022, "team": wins.index, "wins": wins.values})
    standings["losses"] = 82 - standings["wins"]
    assert reconcile(df, standings).status == "PASS"
    standings.loc[0, "wins"] += 2
    standings.loc[0, "losses"] -= 2
    assert reconcile(df, standings).status == "FAIL"


def test_sample_games_returns_lines():
    lines = sample_games(make_season(), 3, seed=1)
    assert len(lines) == 3 and all("@" in x for x in lines)


# ---------- reshape step (API format -> one row per game) ----------
def _raw_from(games: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for i, g in enumerate(games.itertuples()):
        gid = f"002{g.season}{i:05d}"
        rows.append(dict(GAME_ID=gid, GAME_DATE=g.date.strftime("%Y-%m-%d"), SEASON=g.season,
                         MATCHUP=f"{g.home_team} vs. {g.away_team}", TEAM_ABBREVIATION=g.home_team, PTS=g.home_pts))
        rows.append(dict(GAME_ID=gid, GAME_DATE=g.date.strftime("%Y-%m-%d"), SEASON=g.season,
                         MATCHUP=f"{g.away_team} @ {g.home_team}", TEAM_ABBREVIATION=g.away_team, PTS=g.away_pts))
    return pd.DataFrame(rows)


def test_reshape_roundtrip_and_validates():
    df = make_season()
    out = reshape(_raw_from(df))
    assert len(out) == 1230
    assert validate(out, TODAY_DONE).ok


def test_reshape_counts_what_it_drops():
    df = make_season()
    raw = _raw_from(df)
    raw = pd.concat([raw, raw.iloc[[0, 1]]], ignore_index=True)   # 2 duplicate rows
    raw.loc[10, "PTS"] = np.nan                                    # an unfinished game (1 row)
    raw = raw.drop(raw.index[20])                                  # an orphan: only one side present
    out, stats = reshape_with_stats(raw)
    assert stats["duplicate_rows_dropped"] == 2
    assert stats["unfinished_rows_dropped"] == 1
    assert stats["unmatched_rows_dropped"] >= 2
    assert len(out) == stats["games_out"] == 1230 - 2


# ---------- neutral-site games (regression test from real API output) ----------
REAL_NEUTRAL_ROWS = [
    # GAME_DATE, MATCHUP, TEAM, PTS  (both rows of a neutral-site game share one MATCHUP string)
    ("2024-11-02", "MIA @ WAS", "WAS", 98), ("2024-11-02", "MIA @ WAS", "MIA", 118),
    ("2024-12-14", "ATL @ MIL", "MIL", 110), ("2024-12-14", "ATL @ MIL", "ATL", 102),
    ("2024-12-14", "HOU @ OKC", "OKC", 111), ("2024-12-14", "HOU @ OKC", "HOU", 96),
    ("2025-01-23", "SAS @ IND", "SAS", 140), ("2025-01-23", "SAS @ IND", "IND", 110),
    ("2025-01-25", "IND @ SAS", "IND", 136), ("2025-01-25", "IND @ SAS", "SAS", 98),
]


def _neutral_raw() -> pd.DataFrame:
    rows, gid = [], {}
    for d, m, team, pts in REAL_NEUTRAL_ROWS:
        gid.setdefault((d, m), f"00224{len(gid):05d}")
        rows.append(dict(GAME_ID=gid[(d, m)], GAME_DATE=d, SEASON=2024, MATCHUP=m,
                         TEAM_ABBREVIATION=team, PTS=pts))
    return pd.DataFrame(rows)


def test_neutral_site_games_are_kept_and_flagged():
    out, stats = reshape_with_stats(_neutral_raw())
    assert len(out) == 5 and stats["neutral_games"] == 5
    assert stats["unmatched_rows_dropped"] == 0
    assert (out["neutral"] == 1).all()
    row = out[out.date == "2024-11-02"].iloc[0]          # "MIA @ WAS": WAS is the designated home team
    assert (row.home_team, row.away_team, row.home_pts, row.away_pts) == ("WAS", "MIA", 98, 118)
    row = out[out.date == "2025-01-25"].iloc[0]          # "IND @ SAS": SAS is the designated home team
    assert (row.home_team, row.away_team, row.home_pts, row.away_pts) == ("SAS", "IND", 98, 136)


def test_normal_and_neutral_games_mixed():
    df = make_season()
    raw = pd.concat([_raw_from(df), _neutral_raw().assign(GAME_ID=lambda x: "NEUT" + x.GAME_ID)], ignore_index=True)
    out, stats = reshape_with_stats(raw)
    assert len(out) == 1230 + 5
    assert int(out["neutral"].sum()) == 5 and stats["unmatched_rows_dropped"] == 0


def test_neutral_flag_validation():
    df = make_season()
    df["neutral"] = 0
    assert status_of(run(df), "Neutral-site flag") == "PASS"
    df.loc[0, "neutral"] = 7
    assert status_of(run(df), "Neutral-site flag") == "FAIL"


def test_elo_gives_no_home_bonus_in_neutral_games():
    assert abs(expected_home_win(1500, 1500, 0) - 0.5) < 1e-9
    assert expected_home_win(1500, 1500) > 0.6
    base = pd.DataFrame([(pd.Timestamp("2024-11-02"), 2024, "WAS", "MIA", 98, 118)],
                        columns=["date", "season", "home_team", "away_team", "home_pts", "away_pts"])
    normal, _ = run_elo(base)
    neutral, _ = run_elo(base.assign(neutral=1))
    assert neutral.p_home[0] == 0.5 and normal.p_home[0] > 0.6
    # a column named neutral that is all zeros must not change anything
    zero, _ = run_elo(base.assign(neutral=0))
    assert zero.p_home[0] == normal.p_home[0]


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:  # noqa: BLE001
            failed.append(name)
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - len(failed)}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
