"""
Validation checks for games.csv (one row per game).

Required columns: date, season, home_team, away_team, home_pts, away_pts
Optional column:  neutral (1 = neutral-site game, 0 = normal)
(season = the year the season STARTED, e.g. 2023 for 2023-24)

Used three ways:
    1. Automatically at the end of pull_nba_games.py (bad data is NOT written to games.csv)
    2. Automatically at the start of predict_games.py (stops on errors)
    3. On its own:
        python validate_games.py games.csv
        python validate_games.py games.csv --standings official_standings.csv
        python validate_games.py games.csv --sample 5

Every run is appended to validation_log.csv (rows loaded, dropped, errors, warnings).

Status meanings:  PASS ok | WARN look at it | FAIL data is not safe to model | INFO context
"""
from __future__ import annotations

import sys
import argparse
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import pandas as pd

REQUIRED = ["date", "season", "home_team", "away_team", "home_pts", "away_pts"]

CURRENT_TEAMS = {
    "ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DAL", "DEN", "DET", "GSW",
    "HOU", "IND", "LAC", "LAL", "MEM", "MIA", "MIL", "MIN", "NOP", "NYK",
    "OKC", "ORL", "PHI", "PHX", "POR", "SAC", "SAS", "TOR", "UTA", "WAS",
}
# Old abbreviations the API may return for older seasons -> the franchise's current one
HISTORICAL_ALIASES = {"NJN": "BKN", "NOH": "NOP", "NOK": "NOP", "SEA": "OKC", "VAN": "MEM"}
KNOWN_TEAMS = CURRENT_TEAMS | set(HISTORICAL_ALIASES)

FIRST_30_TEAM_SEASON = 2004          # before this the league had fewer teams
DEFAULT_SEASON_GAMES = 1230          # 30 teams x 82 games / 2
SEASON_GAMES = {2011: 990, 2019: 1059, 2020: 1080}   # lockout / COVID-shortened seasons
DEFAULT_TEAM_GAMES = 82
TEAM_GAMES = {2011: 66, 2020: 72}
UNEVEN_SEASONS = {2019}              # teams played different numbers of games
COUNT_TOLERANCE = 0.01               # +/-1% of a season's games is a warning, more is a failure
GAP_DAYS = 10                        # longest allowed stretch with no games league-wide
GAP_DAYS_OVERRIDE = {2019: 150}      # COVID hiatus
PTS_ERROR = (30, 200)                # impossible outside this range
PTS_WARN = (70, 170)                 # unusual outside this range
MARGIN_WARN = 60                     # NBA record margin is 73 (MEM 152-79 OKC, 2021)
STALE_DAYS = 3                       # in-season data older than this triggers a warning


def reg_season_end(season: int) -> date:
    return date(season + 1, 8, 31) if season == 2019 else date(season + 1, 4, 30)


def season_complete(season: int, latest: int, today: date) -> bool:
    return season < latest or today > reg_season_end(season)


@dataclass
class Result:
    check: str
    status: str        # PASS, WARN, FAIL, INFO
    message: str


class Report:
    def __init__(self):
        self.results: list[Result] = []

    def add(self, check: str, status: str, message: str = "") -> None:
        self.results.append(Result(check, status, message))

    @property
    def failures(self) -> list[Result]:
        return [r for r in self.results if r.status == "FAIL"]

    @property
    def warnings(self) -> list[Result]:
        return [r for r in self.results if r.status == "WARN"]

    @property
    def ok(self) -> bool:
        return not self.failures

    def counts(self) -> dict:
        checks = [r for r in self.results if r.status != "INFO"]
        return {
            "checks": len(checks),
            "passed": sum(r.status == "PASS" for r in checks),
            "warnings": len(self.warnings),
            "failed": len(self.failures),
        }

    def print(self, only_problems: bool = False) -> None:
        print("DATA VALIDATION")
        for r in self.results:
            if only_problems and r.status in ("PASS", "INFO"):
                continue
            print(f"  [{r.status}] {r.check}" + (f": {r.message}" if r.message else ""))
        c = self.counts()
        verdict = "FAIL" if c["failed"] else ("PASS with warnings" if c["warnings"] else "PASS")
        print(f"  Result: {c['checks']} checks | {c['passed']} passed | "
              f"{c['warnings']} warnings | {c['failed']} failed -> {verdict}")


def _fmt(items: list[str], n: int = 4) -> str:
    items = list(items)
    if len(items) <= n:
        return "; ".join(items)
    return "; ".join(items[:n]) + f" (+{len(items) - n} more)"


def _examples(df: pd.DataFrame, n: int = 3) -> str:
    return _fmt([f"{r.date:%Y-%m-%d} {r.home_team} v {r.away_team} ({r.home_pts}-{r.away_pts})"
                 for r in df.head(n).itertuples()], n)


def _status(fails: list, warns: list) -> str:
    return "FAIL" if fails else ("WARN" if warns else "PASS")


def validate(games: pd.DataFrame, today: date | None = None) -> Report:
    """Run every check and return a Report. Never raises on bad data."""
    today = today or date.today()
    r = Report()

    # ---------- STRUCTURAL: is the data shaped correctly? ----------
    missing_cols = [c for c in REQUIRED if c not in games.columns]
    if missing_cols:
        r.add("Schema: required columns", "FAIL",
              f"missing {missing_cols}; found {list(games.columns)}")
        return r
    r.add("Schema: required columns", "PASS", f"all {len(REQUIRED)} present")

    g = games[REQUIRED].copy()
    if len(g) == 0:
        r.add("Row count: not empty", "FAIL", "file has no rows")
        return r
    for c in ("home_team", "away_team"):
        g[c] = g[c].replace("", np.nan)

    nulls = g.isna().sum()
    nulls = nulls[nulls > 0]
    if len(nulls):
        r.add("Missing values", "FAIL",
              ", ".join(f"{c}: {n}" for c, n in nulls.items()) + " empty cells (those rows are skipped below)")
    else:
        r.add("Missing values", "PASS", "no empty cells in required columns")

    d = pd.to_datetime(g["date"], errors="coerce")
    sn = pd.to_numeric(g["season"], errors="coerce")
    hp = pd.to_numeric(g["home_pts"], errors="coerce")
    ap = pd.to_numeric(g["away_pts"], errors="coerce")
    bad_type = (
        (d.isna() & g["date"].notna())
        | (sn.isna() & g["season"].notna()) | (sn.notna() & (sn % 1 != 0))
        | (hp.isna() & g["home_pts"].notna()) | (hp.notna() & (hp % 1 != 0))
        | (ap.isna() & g["away_pts"].notna()) | (ap.notna() & (ap % 1 != 0))
    )
    if bad_type.any():
        r.add("Schema: column types", "FAIL",
              f"{int(bad_type.sum())} rows have a bad date, non-integer season, or non-integer points "
              f"(dates must parse; season/points must be whole numbers). e.g. row {int(bad_type.idxmax())}")
    else:
        r.add("Schema: column types", "PASS", "dates parse; season and points are whole numbers")

    ok_rows = ~(g.isna().any(axis=1) | bad_type)
    v = pd.DataFrame({
        "date": d[ok_rows], "season": sn[ok_rows].astype(int),
        "home_team": g.loc[ok_rows, "home_team"].astype(str),
        "away_team": g.loc[ok_rows, "away_team"].astype(str),
        "home_pts": hp[ok_rows].astype(int), "away_pts": ap[ok_rows].astype(int),
    }).reset_index(drop=True)
    excluded = len(g) - len(v)
    if excluded:
        r.add("Rows excluded from later checks", "INFO", f"{excluded} of {len(g)} rows had missing or bad values")
    if v.empty:
        r.add("Usable rows", "FAIL", "no valid rows remain after cleaning")
        return r

    long = pd.concat([
        v[["date", "season", "home_team"]].rename(columns={"home_team": "team"}),
        v[["date", "season", "away_team"]].rename(columns={"away_team": "team"}),
    ], ignore_index=True)

    # Duplicates
    dup_exact = v.duplicated(keep="first")
    dup_game = v.duplicated(["date", "home_team", "away_team"], keep="first")
    twice = long.duplicated(["date", "team"], keep=False)
    msgs = []
    if dup_exact.any():
        msgs.append(f"{int(dup_exact.sum())} fully duplicated rows")
    if (dup_game & ~dup_exact).any():
        msgs.append(f"{int((dup_game & ~dup_exact).sum())} repeated matchups on the same date with different scores")
    if twice.any():
        teams = sorted(set(long.loc[twice, "team"]))
        msgs.append(f"{len(teams)} team(s) play twice on one date ({_fmt(teams, 3)})")
    if msgs:
        r.add("Duplicates", "FAIL", "; ".join(msgs))
    else:
        r.add("Duplicates", "PASS", "no repeated games or teams playing twice in a day")

    # Row counts
    latest = int(v["season"].max())
    fails, warns, notes = [], [], []
    for s, sub in v.groupby("season"):
        s, n = int(s), len(sub)
        if s < FIRST_30_TEAM_SEASON:
            notes.append(f"{s}: {n} games (no expected count for pre-{FIRST_30_TEAM_SEASON} seasons)")
            continue
        exp = SEASON_GAMES.get(s, DEFAULT_SEASON_GAMES)
        if season_complete(s, latest, today):
            diff = n - exp
            if diff == 0:
                continue
            msg = f"{s}: {n} games, expected {exp} ({diff:+d})"
            (warns if abs(diff) <= COUNT_TOLERANCE * exp else fails).append(msg)
        elif n > exp:
            fails.append(f"{s}: {n} games already exceeds the {exp} in a season")
        else:
            notes.append(f"{s}: {n} of {exp} games so far (season in progress)")
    msg = _fmt(fails + warns) if (fails or warns) else \
        f"{v['season'].nunique()} season(s) match expected game counts"
    if notes and not (fails or warns):
        msg += "; " + _fmt(notes)
    r.add("Row counts per season", _status(fails, warns), msg)

    # Games per team
    cnt = long.groupby(["season", "team"]).size()
    fails, warns = [], []
    for s in sorted(long["season"].unique()):
        s = int(s)
        if s < FIRST_30_TEAM_SEASON or s in UNEVEN_SEASONS:
            continue
        exp = TEAM_GAMES.get(s, DEFAULT_TEAM_GAMES)
        c = cnt.loc[s]
        if season_complete(s, latest, today):
            for team, n in c.items():
                if n != exp:
                    (fails if abs(n - exp) > 1 else warns).append(f"{s} {team}: {n} games (expected {exp})")
        else:
            for team, n in c.items():
                if n > exp:
                    fails.append(f"{s} {team}: {n} games already exceeds {exp}")
            if c.max() - c.min() > 4:
                warns.append(f"{s}: teams' game counts differ by {int(c.max() - c.min())}")
    r.add("Games per team (wins + losses = games played)", _status(fails, warns),
          _fmt(fails + warns) if (fails or warns) else "every team has the expected number of games")

    # ---------- VALUE: do the numbers make sense? ----------
    fails, warns = [], []
    same = v["home_team"] == v["away_team"]
    if same.any():
        fails.append(f"{int(same.sum())} rows where a team plays itself")
    pts = pd.concat([v["home_pts"], v["away_pts"]])
    err_mask = (v["home_pts"].lt(PTS_ERROR[0]) | v["home_pts"].gt(PTS_ERROR[1])
                | v["away_pts"].lt(PTS_ERROR[0]) | v["away_pts"].gt(PTS_ERROR[1]))
    if err_mask.any():
        fails.append(f"{int(err_mask.sum())} impossible scores, e.g. {_examples(v[err_mask], 2)}")
    warn_mask = (v["home_pts"].lt(PTS_WARN[0]) | v["home_pts"].gt(PTS_WARN[1])
                 | v["away_pts"].lt(PTS_WARN[0]) | v["away_pts"].gt(PTS_WARN[1])) & ~err_mask
    if warn_mask.any():
        warns.append(f"{int(warn_mask.sum())} unusual scores to verify, e.g. {_examples(v[warn_mask], 2)}")
    r.add("Range: scores", _status(fails, warns),
          _fmt(fails + warns) if (fails or warns)
          else f"all scores between {int(pts.min())} and {int(pts.max())}")

    ties = v["home_pts"] == v["away_pts"]
    if ties.any():
        r.add("Consistency: every game has a winner", "FAIL",
              f"{int(ties.sum())} tied games, e.g. {_examples(v[ties], 2)}")
    else:
        r.add("Consistency: every game has a winner", "PASS", "no ties")

    margin = (v["home_pts"] - v["away_pts"]).abs()
    big = margin > MARGIN_WARN
    if big.any():
        r.add("Outliers: margin of victory", "WARN",
              f"{int(big.sum())} games decided by more than {MARGIN_WARN}, e.g. {_examples(v[big], 2)}")
    else:
        r.add("Outliers: margin of victory", "PASS", f"largest margin {int(margin.max())}")

    fut = v["date"].dt.date > today
    if fut.any():
        r.add("Range: no future dates", "FAIL",
              f"{int(fut.sum())} games dated after today ({today}), e.g. {_examples(v[fut], 2)}")
    else:
        r.add("Range: no future dates", "PASS", f"latest game {v['date'].max():%Y-%m-%d}")

    start = pd.to_datetime((v["season"].astype(str) + "-10-01"))
    end = pd.to_datetime(((v["season"] + 1).astype(str) + "-08-31"))
    outside = (v["date"] < start) | (v["date"] > end)
    if outside.any():
        r.add("Consistency: date matches season", "FAIL",
              f"{int(outside.sum())} games outside their season's Oct-Aug window, e.g. {_examples(v[outside], 2)}")
    else:
        r.add("Consistency: date matches season", "PASS", "every game falls inside its season")

    # Team names
    names = set(v["home_team"]) | set(v["away_team"])
    unknown = sorted(names - KNOWN_TEAMS)
    if unknown:
        r.add("Team names: recognized abbreviations", "FAIL",
              f"unrecognized {unknown}. Expected NBA API abbreviations like NYK, GSW, NOP")
    else:
        r.add("Team names: recognized abbreviations", "PASS", f"{len(names)} distinct names, all recognized")

    both = [f"{old} and {new}" for old, new in HISTORICAL_ALIASES.items() if old in names and new in names]
    if both:
        r.add("Team names: renamed franchises", "WARN",
              f"{_fmt(both)} both appear; Elo treats each as a separate team. Map old names to current ones")
    else:
        r.add("Team names: renamed franchises", "PASS", "no franchise appears under two names")

    fails, warns = [], []
    for s, sub in v.groupby("season"):
        s = int(s)
        if s < FIRST_30_TEAM_SEASON:
            continue
        n_teams = len(set(sub["home_team"]) | set(sub["away_team"]))
        if n_teams != 30:
            early = not season_complete(s, latest, today) and len(sub) < 100
            (warns if early and n_teams < 30 else fails).append(f"{s}: {n_teams} teams (expected 30)")
    r.add("Referential integrity: 30 teams per season", _status(fails, warns),
          _fmt(fails + warns) if (fails or warns) else "30 teams in every season")

    if "neutral" in games.columns:
        flag = pd.to_numeric(games["neutral"], errors="coerce")
        bad_flag = flag.isna() | ~flag.isin([0, 1])
        if bad_flag.any():
            r.add("Neutral-site flag", "FAIL", f"{int(bad_flag.sum())} rows where 'neutral' is not 0 or 1")
        else:
            r.add("Neutral-site flag", "PASS",
                  f"{int((flag == 1).sum())} neutral-site game(s) flagged (Elo gives them no home bonus)")

    # ---------- PROCESS: does it keep working? ----------
    gaps = []
    for s, sub in v.groupby("season"):
        days = np.sort(sub["date"].dt.normalize().unique())
        if len(days) < 2:
            continue
        diffs = np.diff(days).astype("timedelta64[D]").astype(int)
        thr = GAP_DAYS_OVERRIDE.get(int(s), GAP_DAYS)
        for i in np.where(diffs > thr)[0]:
            gaps.append(f"{int(s)}: {diffs[i]} days with no games after {pd.Timestamp(days[i]):%Y-%m-%d}")
    r.add("Schedule gaps", "WARN" if gaps else "PASS",
          _fmt(gaps) + " (missing games?)" if gaps else f"no stretch longer than {GAP_DAYS} days without games")

    latest_date = v["date"].max().date()
    lag = (today - latest_date).days
    if today > reg_season_end(latest) or today < date(latest, 10, 1):
        r.add("Freshness", "PASS", f"offseason; latest game {latest_date}")
    elif lag <= STALE_DAYS:
        r.add("Freshness", "PASS", f"latest game {latest_date} ({lag} day(s) old)")
    else:
        r.add("Freshness", "WARN",
              f"latest game is {latest_date}, {lag} days old. Re-run the pull (delete the current season's "
              f"file in raw/ first) or predictions use stale ratings")
    return r


def reconcile(games: pd.DataFrame, standings: pd.DataFrame) -> Result:
    """Compare W-L records computed from games against an official standings file
    with columns: season, team, wins, losses."""
    need = {"season", "team", "wins", "losses"}
    if not need.issubset(standings.columns):
        return Result("Cross-source: official standings", "FAIL", f"standings file needs columns {sorted(need)}")
    w = pd.concat([
        pd.DataFrame({"season": games["season"], "team": games["home_team"],
                      "w": (games["home_pts"] > games["away_pts"]).astype(int)}),
        pd.DataFrame({"season": games["season"], "team": games["away_team"],
                      "w": (games["away_pts"] > games["home_pts"]).astype(int)}),
    ])
    mine = w.groupby(["season", "team"])["w"].agg(wins="sum", games="size").reset_index()
    mine["losses"] = mine["games"] - mine["wins"]
    m = standings.merge(mine, on=["season", "team"], how="left", suffixes=("_off", "_mine"))
    bad = []
    for x in m.itertuples():
        if pd.isna(x.wins_mine):
            bad.append(f"{x.season} {x.team}: not in games.csv")
        elif (x.wins_off, x.losses_off) != (x.wins_mine, x.losses_mine):
            bad.append(f"{x.season} {x.team}: official {x.wins_off}-{x.losses_off}, "
                       f"yours {int(x.wins_mine)}-{int(x.losses_mine)}")
    if bad:
        return Result("Cross-source: official standings", "FAIL", _fmt(bad))
    return Result("Cross-source: official standings", "PASS", f"{len(m)} team-seasons match exactly")


def sample_games(games: pd.DataFrame, n: int = 5, seed: int | None = None) -> list[str]:
    """Random games to verify by hand against a trusted site."""
    s = games.sample(min(n, len(games)), random_state=seed)
    return [f"{pd.to_datetime(x.date):%Y-%m-%d}  {x.away_team} {x.away_pts} @ {x.home_team} {x.home_pts}"
            for x in s.itertuples()]


def log_run(report: Report, rows_loaded: int, rows_dropped: int = 0, source: str = "",
            path: str = "validation_log.csv") -> None:
    """Append one line per run: what was loaded, dropped, and how the checks came out."""
    c = report.counts()
    row = pd.DataFrame([{
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "source": source, "rows_loaded": rows_loaded, "rows_dropped": rows_dropped,
        "checks": c["checks"], "warnings": c["warnings"], "failed": c["failed"],
        "status": "FAIL" if c["failed"] else "PASS",
        "failed_checks": "; ".join(x.check for x in report.failures),
    }])
    try:
        old = pd.read_csv(path)
        row = pd.concat([old, row], ignore_index=True)
    except FileNotFoundError:
        pass
    row.to_csv(path, index=False)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Validate games.csv")
    ap.add_argument("csv")
    ap.add_argument("--standings", help="CSV of official standings: season,team,wins,losses")
    ap.add_argument("--sample", type=int, default=0, help="print N random games to spot-check by hand")
    ap.add_argument("--today", help="override today's date (YYYY-MM-DD), for testing")
    a = ap.parse_args(argv)

    games = pd.read_csv(a.csv)
    today = datetime.strptime(a.today, "%Y-%m-%d").date() if a.today else None
    report = validate(games, today)
    if a.standings:
        res = reconcile(games.assign(date=pd.to_datetime(games["date"])), pd.read_csv(a.standings))
        report.results.append(res)
    report.print()
    if a.sample:
        print("\nSpot-check these against a trusted source (e.g. Basketball-Reference):")
        for line in sample_games(games, a.sample):
            print("  " + line)
    log_run(report, rows_loaded=len(games), source="validate_games.py")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
