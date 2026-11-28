# NBA Game Outcome Model

Predict the probability of NBA game outcomes (who wins), log every prediction, and grade the model against what actually happened and against market prices.

**Goal:** a calibrated, well-tested forecasting pipeline that starts with team strength and home court, then expands to include **rest, injuries, and road trips**.

> Research and learning project. Nothing here is financial or betting advice, and a simple model like this will usually just reproduce what the market already knows. The point is to measure honestly whether it adds anything.

## Status

Working prototype. The Elo model, prediction log, data validation and tests run end to end. Everything was built and tested on synthetic data, so the first real `nba_api` pull still needs to be checked (see [Known limitations](#known-limitations)).

---

## What I'm using now

| Piece | What it does |
|---|---|
| **Elo model** (`nba_elo.py`) | One strength rating per team. Updates after every game using opponent strength, margin of victory and home-court advantage. Outputs a home win probability. |
| **Data pull** (`pull_nba_games.py`) | Downloads regular-season games from the NBA API (`nba_api`) and reshapes them to one row per game. |
| **Validation** (`validate_games.py`) | Checks the data before it is used (see [Data validation](#data-validation)). |
| **Predict and grade** (`predict_games.py`) | Runs the Elo model for upcoming games, compares it with market prices you enter, logs everything, and grades finished games. |
| **P&L tracker** (`nba_pnl_tracker.xlsx`) | Hypothetical bet tracker with a cumulative P&L chart. |
| **Tests** (`test_validate.py`) | Injects faults into clean data to confirm each validation check catches them. |

Market prices (for example from Kalshi) and fees are entered by hand. The project does not connect to any trading platform.

## Quick start

Requires Python 3.9 or newer (developed and tested on 3.12).

```bash
pip install pandas numpy nba_api

# 1. Pull and validate data (seasons are start years: 2026 = 2026-27)
python pull_nba_games.py 2015 2026

# 2. Check the model on history
python nba_elo.py games.csv

# 3. Predict upcoming games
python predict_games.py IND:PHI:0.58

# 4. After the games: refresh data, then grade
python predict_games.py grade
```

Running `nba_elo.py` with no file uses synthetic demo data.

### Prediction input format

```
HOME:AWAY[:market_home_price]
```

- `HOME` is the home team, as an NBA API abbreviation (`NYK`, `GSW`, `NOP`, ...).
- Prices are decimals from 0 to 1 (62¢ = `0.62`).
- Add `--no-validate` to skip the data checks (not recommended).

## Game-night workflow

1. **Refresh data.** Delete `raw/<current season>.csv`, then run `python pull_nba_games.py 2015 2026`. The pull is rejected if validation fails, and your previous `games.csv` is left untouched.
2. **Check injuries and rest yourself.** The model cannot see them yet.
3. **Record market prices** at a consistent time before tip-off (for example one hour before) so comparisons are fair.
4. **Run predictions.** They are saved to `predictions_log.csv`. Re-running the same game on the same day replaces the earlier ungraded row.
5. **Next morning:** refresh data again and run `python predict_games.py grade`.
6. **Log any hypothetical bets** in `nba_pnl_tracker.xlsx`.

## How the model works

### Elo (win probability)

- Every team starts at 1500 and its rating moves after each game.
- The home team gets a +100 Elo bonus when predicting.
- Updates are scaled by margin of victory, damped when a big favorite blows out a weak team.
- Between seasons, ratings keep 75% of their distance from 1500 (rosters change).
- Each prediction is made **before** the game is added to the ratings, so there is no leakage.

### Current parameters

All are starting guesses, **not tuned on real data**.

| Parameter (`nba_elo.py`) | Value | Meaning |
|---|---|---|
| `START_ELO` | 1500 | Starting rating |
| `K` | 20 | How fast ratings move |
| `HOME_ADV` | 100 | Home bonus, in Elo points |
| `SEASON_CARRYOVER` | 0.75 | Share of rating kept between seasons |

## Data validation

Runs automatically at the end of every pull and at the start of every prediction. Failures stop the run.

- **Structure:** required columns and types, missing values, duplicate games, expected games per season, games per team.
- **Values:** score ranges, no ties, margin-of-victory outliers, no future dates, dates inside their season, recognized team abbreviations, renamed franchises, 30 teams per season.
- **Cross-source:** optional comparison with an official standings file (`--standings`) and random games to spot-check by hand (`--sample`).
- **Process:** gaps in the schedule, freshness of the latest game, and a run log (`validation_log.csv`) with rows loaded, dropped, warnings and failures.

```bash
python validate_games.py games.csv --sample 5
python validate_games.py games.csv --standings official_standings.csv
python test_validate.py
```

## Evaluation

- **Walk-forward:** every prediction uses only games played before it.
- **Log loss and Brier score** for win probability (lower is better), with baselines such as "always pick the home team".
- **Calibration table:** when the model says 70%, do those teams win about 70% of the time?
- **Against the market:** `predict_games.py grade` compares model log loss with the market's on the same games. Beating the closing price consistently is the real test.
- **Gap column** in the log (`elo_gap`) is the model probability minus the market price, for studying whether larger gaps are worth anything. A gap is a reason to investigate, not proof of mispricing.

### Prediction log (`predictions_log.csv`)

`date, home_team, away_team, model_version, model_p, market_p, elo_gap, home_won`

Keep one cumulative log. Start a new file (or filter on `model_version`) when the model changes materially, and back it up now and then.

## P&L tracker

`nba_pnl_tracker.xlsx` has a **Bets** sheet (one row per bet, with price, stake, fees and result) and a **Summary** sheet (win rate, ROI, drawdown, bankroll, and a cumulative P&L chart). Win profit is contracts × (1 − price) − fees; a loss is −stake − fees. Row 2 is a fictional example to clear before real use. Results are hypothetical and ignore slippage.

## Roadmap

### Planned

- [ ] **Rest:** days off and back-to-backs
- [ ] **Injuries:** adjust for who is actually playing
- [ ] **Road trips:** trip length and travel burden

### Under consideration

- [ ] Tune `K`, home advantage and season carryover on past seasons using time-ordered validation (hold out whole seasons)
- [ ] A fast and a slow Elo blended together, with the weight fit on history
- [ ] Calibration table and a "gap size vs. hit rate" report in `grade`
- [ ] Report win rate alongside log loss
- [ ] Price snapshots at several times before tip-off, to measure line movement
- [ ] Tracker upgrades: order type (maker or taker), fill status, an early-exit price, and a fee estimator
- [ ] Player-level ratings
- [ ] Pull the upcoming schedule automatically instead of typing matchups

## Known limitations

- **Not yet verified on real data.** Everything was tested on synthetic data. The expected game counts in `validate_games.py` (1,230 per normal season; 990, 1,059 and 1,080 for the shortened ones) are assumptions to confirm on the first real pull, especially for seasons with in-season tournament games.
- **No injuries, rest, travel or lineup information yet.** This is the biggest gap and the reason the model often disagrees with the market for the wrong reasons.
- **Parameters are untuned.** Re-tune them on historical seasons before trusting any comparison.
- **Small samples are noise.** A night or two of games says almost nothing; expect to need hundreds of logged games.
- **Markets are efficient.** A model built from standard results data will mostly reproduce market prices.

## Files

```
pull_nba_games.py     download, reshape and validate games -> games.csv
validate_games.py     data validation checks
nba_elo.py            Elo win-probability model
predict_games.py      predict, log and grade
test_validate.py      tests for the validation checks
nba_pnl_tracker.xlsx  hypothetical P&L tracker

# created when you run things
games.csv             one row per game
raw/                  cached per-season downloads
predictions_log.csv   every prediction, with results after grading
validation_log.csv    one line per validation run
games_rejected.csv    data that failed validation (not used by the model)
```
