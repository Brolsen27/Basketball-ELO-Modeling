import pandas as pd
raw = pd.read_csv("raw/2024.csv", dtype={"GAME_ID": str})
home = raw[raw.MATCHUP.str.contains(r"vs\.")]
away = raw[raw.MATCHUP.str.contains("@", regex=False)]
bad = set(home.GAME_ID) ^ set(away.GAME_ID)
print(raw[raw.GAME_ID.isin(bad)][["GAME_DATE","MATCHUP","TEAM_ABBREVIATION","PTS"]].sort_values("GAME_DATE"))