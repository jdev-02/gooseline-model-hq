import pandas as pd
import numpy as np
from collections import deque

FRANCHISE_MAP = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

EPA_STATS = ["off_epa_pass", "off_epa_rush", "def_epa_pass", "def_epa_rush", "cpoe"]

FEATURE_COLS = ["pdiff_ewma_diff", "off_pass_diff", "off_rush_diff",
                "def_pass_diff", "def_rush_diff", "cpoe_diff",
                "rest_diff", "div_game"]

# Weather a covered game gets: the roof is the point, so neutral means calm and
# mild rather than the outdoor average.
NEUTRAL_TEMP, NEUTRAL_WIND = 70.0, 0.0

# A blank roof (a retractable roof before kickoff) takes the stadium's record:
# covered if it was covered in at least this share of its earlier completed
# games, once it has this many. Same rule as the MLB totals model.
ROOF_MIN_GAMES = 10
ROOF_ASSUME_RATE = 0.5


def load_games(path, first_season=2010, reg_only=True, keep_unplayed=False):
    df = pd.read_csv(path, low_memory=False)
    df = df[df["season"] >= first_season]
    if reg_only:
        df = df[df["game_type"] == "REG"]
    if not keep_unplayed:
        df = df[df["result"].notna()]
    df = df.copy()
    df["home_team"] = df["home_team"].replace(FRANCHISE_MAP)
    df["away_team"] = df["away_team"].replace(FRANCHISE_MAP)
    df["gameday"] = pd.to_datetime(df["gameday"])
    df = df.sort_values(["gameday", "game_id"]).reset_index(drop=True)
    return df


def load_team_game_stats(path):
    stats = pd.read_csv(path)
    stats["team"] = stats["team"].replace(FRANCHISE_MAP)
    return {(r.game_id, r.team): r for r in stats.itertuples(index=False)}


def weather_columns(df, override=None):
    """Temperature and wind as the model should see them, one value per game.

    Ported from upstream (HowlsCastle97/nfl-model-hq, a1ede41), where it feeds
    the totals model. Here it is deliberately NOT called from build_features:
    the margin model's frame must not change. The weather layer
    (src/nfl/weather_layer.py) calls it, passing Open-Meteo values through
    `override`.

    Three cases. A covered roof gets NEUTRAL_TEMP and NEUTRAL_WIND, because the
    weather is not in the building and an average outdoor day would be a fiction.
    An outdoor game with a reading uses it. An outdoor game without one, which is
    every game that has not kicked off, gets the median of outdoor games played
    in the same calendar month, so a December game is cold and a September game
    is not, without anybody pretending to know Sunday's forecast.

    Those medians come from completed games only. They are climate, not outcome,
    but taking them from the same rows the model is about to predict would be the
    kind of shortcut that is hard to argue with later.

    override, keyed by game_id, wins over all of it, including a dome: that is
    where a real forecast goes on game day, so callers pass it only for outdoor
    games and only with finite values.
    """
    def col(name):
        """A numeric column, or an all-missing one if this frame has no such column.

        Synthetic frames in the tests carry only the columns under test, and a
        weather reading is exactly the kind of thing they leave out. Missing is
        already a case this function handles, so it should not be an error.
        """
        if name not in df.columns:
            return pd.Series(np.nan, index=df.index, dtype=float)
        return pd.to_numeric(df[name], errors="coerce")

    indoor = (df["roof"].isin(["dome", "closed"]) if "roof" in df.columns
              else pd.Series(False, index=df.index))
    temp, wind = col("temp"), col("wind")
    gd = (pd.to_datetime(df["gameday"], errors="coerce") if "gameday" in df.columns
          else pd.Series(pd.NaT, index=df.index))
    month = gd.dt.month
    played_outdoor = (~indoor) & df["result"].notna()
    ht, hw = played_outdoor & temp.notna(), played_outdoor & wind.notna()
    tn = temp[ht].groupby(month[ht]).median()
    wn = wind[hw].groupby(month[hw]).median()
    temp = temp.fillna(month.map(tn)).fillna(
        float(tn.median()) if len(tn) else NEUTRAL_TEMP)
    wind = wind.fillna(month.map(wn)).fillna(
        float(wn.median()) if len(wn) else NEUTRAL_WIND)
    temp = temp.where(~indoor, NEUTRAL_TEMP)
    wind = wind.where(~indoor, NEUTRAL_WIND)
    if override:
        for gid, w in override.items():
            m = df["game_id"] == gid
            if "temp" in w:
                temp = temp.where(~m, float(w["temp"]))
            if "wind" in w:
                wind = wind.where(~m, float(w["wind"]))
    return temp.astype(float).values, wind.astype(float).values


def indoor_flags(df):
    """1 for a covered game (dome or closed roof), 0 otherwise, one per row.

    nflverse leaves `roof` blank for a retractable-roof game until it has been
    played, because nobody knows yet whether the roof will be shut. Reading
    that blank as open-air is the wrong guess at exactly those stadiums: in
    completed regular-season games since 2010, Dallas and Arizona were covered
    over 90% of the time, Houston too, Indianapolis 78% and Atlanta 75%. The
    model learned what those covered games look like, then was shown the same
    stadiums' upcoming games as if they were outdoors.

    So a blank roof takes the stadium's own record: covered when at least
    ROOF_ASSUME_RATE of its earlier completed games were, once it has
    ROOF_MIN_GAMES of them. Only games before the row's date count, so the
    guess never uses a result that had not happened yet. Thinner history, or a
    frame with no stadium_id, keeps the old answer of 0.

    Every completed game since 2010 carries a roof value, so this changes no
    training row; only unplayed games move. ops/healthcheck_nfl.py fails the
    run if that stops being true or a roof label appears that this code does
    not know.
    """
    covered = df["roof"].isin(["dome", "closed"])
    flag = covered.astype(int)
    blank = df["roof"].isna()
    if not blank.any() or "stadium_id" not in df.columns:
        return flag
    gd = pd.to_datetime(df["gameday"])
    done = df["roof"].notna() & df["result"].notna()
    hist = pd.DataFrame({"sid": df["stadium_id"], "gd": gd, "cov": covered})[done]
    for i in df.index[blank]:
        h = hist[(hist["sid"] == df.at[i, "stadium_id"]) & (hist["gd"] < gd[i])]
        if len(h) >= ROOF_MIN_GAMES and h["cov"].mean() >= ROOF_ASSUME_RATE:
            flag.at[i] = 1
    return flag


def build_features(df, stats_lookup=None, form_half_life_games=8, rest_clip=(3, 21),
                   epa_season_revert=1.0, form_season_revert=1.0):
    """Leakage-safe features, chronologically.

    epa_season_revert and form_season_revert are experiment knobs and default to
    1.0, which is no change: state carries across the offseason at full strength,
    exactly as it always has. Below 1.0 the deviation from the league mean is
    multiplied by that factor at each season boundary, the same shape of
    treatment kalman.py already applies to team ratings (season_revert 0.7).

    They exist because that asymmetry is accidental rather than considered: the
    ratings admit a roster turns over and the EPA features do not. Whether
    fixing it helps is a question for walk-forward, not for taste, so the
    default stays where the tuned numbers were measured.
    """
    df = df.copy()
    decay = 0.5 ** (1.0 / form_half_life_games)
    pdiff = {}
    epa_state = {}

    home_form = np.empty(len(df))
    away_form = np.empty(len(df))
    home_qbfam = np.empty(len(df))
    away_qbfam = np.empty(len(df))
    qb_hist = {}
    epa_sides = {s: (np.empty(len(df)), np.empty(len(df))) for s in EPA_STATS}
    # How many games this season already back each side's EPA, counted before
    # the game in question. Zero in week 1, so a model given this can learn how
    # much to discount numbers that are really last season's.
    epa_games = np.empty(len(df))
    season_games = {}
    prev_season = None

    def get_state(team):
        return epa_state.setdefault(team, {s: 0.0 for s in EPA_STATS})

    def familiarity(team, qb_id):
        hist = qb_hist.setdefault(team, deque(maxlen=16))
        if len(hist) == 0:
            return 0.5
        if qb_id is None or (isinstance(qb_id, float) and np.isnan(qb_id)):
            qb_id = hist[-1]
        return sum(1 for q in hist if q == qb_id) / len(hist)

    for i, row in enumerate(df.itertuples(index=False)):
        h, a = row.home_team, row.away_team
        season = int(row.season)
        if prev_season is not None and season != prev_season:
            # A new season. Ratings already get this treatment in kalman.py;
            # these knobs let the same question be asked of the EPA and form
            # states, shrinking each team's deviation from the league mean.
            season_games = {}
            if epa_season_revert != 1.0 and epa_state:
                for s in EPA_STATS:
                    mean_s = np.mean([st[s] for st in epa_state.values()])
                    for st in epa_state.values():
                        st[s] = mean_s + epa_season_revert * (st[s] - mean_s)
            if form_season_revert != 1.0 and pdiff:
                mean_f = np.mean(list(pdiff.values()))
                for k in pdiff:
                    pdiff[k] = mean_f + form_season_revert * (pdiff[k] - mean_f)
        prev_season = season
        epa_games[i] = min(season_games.get(h, 0), season_games.get(a, 0))
        home_form[i] = pdiff.get(h, 0.0)
        away_form[i] = pdiff.get(a, 0.0)
        home_qbfam[i] = familiarity(h, row.home_qb_id)
        away_qbfam[i] = familiarity(a, row.away_qb_id)
        if stats_lookup is not None:
            hs, as_ = get_state(h), get_state(a)
            for s in EPA_STATS:
                epa_sides[s][0][i] = hs[s]
                epa_sides[s][1][i] = as_[s]
        if pd.isna(row.result):
            continue
        margin = float(row.result)
        season_games[h] = season_games.get(h, 0) + 1
        season_games[a] = season_games.get(a, 0) + 1
        pdiff[h] = decay * pdiff.get(h, 0.0) + (1 - decay) * margin
        pdiff[a] = decay * pdiff.get(a, 0.0) + (1 - decay) * (-margin)
        qb_hist[h].append(row.home_qb_id)
        qb_hist[a].append(row.away_qb_id)
        if stats_lookup is not None:
            for team, state in ((h, get_state(h)), (a, get_state(a))):
                obs = stats_lookup.get((row.game_id, team))
                if obs is not None:
                    for s in EPA_STATS:
                        state[s] = decay * state[s] + (1 - decay) * getattr(obs, s)

    df["pdiff_ewma_diff"] = home_form - away_form
    df["qb_fam_diff"] = home_qbfam - away_qbfam
    df["indoor"] = indoor_flags(df)
    if stats_lookup is not None:
        df["off_pass_diff"] = epa_sides["off_epa_pass"][0] - epa_sides["off_epa_pass"][1]
        df["off_rush_diff"] = epa_sides["off_epa_rush"][0] - epa_sides["off_epa_rush"][1]
        df["def_pass_diff"] = epa_sides["def_epa_pass"][0] - epa_sides["def_epa_pass"][1]
        df["def_rush_diff"] = epa_sides["def_epa_rush"][0] - epa_sides["def_epa_rush"][1]
        df["cpoe_diff"] = epa_sides["cpoe"][0] - epa_sides["cpoe"][1]

    hr = df["home_rest"].clip(*rest_clip).fillna(7)
    ar = df["away_rest"].clip(*rest_clip).fillna(7)
    df["rest_diff"] = hr - ar
    df["div_game"] = df["div_game"].fillna(0).astype(int)
    df["y"] = df["result"].astype(float)
    return df
