"""The weather layer's inputs and arithmetic, on synthetic data (no network)."""
import numpy as np
import pandas as pd
import pytest

from src.nfl import prep_pbp


def test_style_rows_from_play_by_play(tmp_path):
    """Air yards average over attempts that have them; giveaways count
    fumbles and interceptions per play; the defence's row mirrors the offence."""
    plays = pd.DataFrame({
        "game_id": ["2024_01_A_B"] * 5,
        "season_type": ["REG"] * 5,
        "posteam": ["A", "A", "A", "A", "B"],
        "defteam": ["B", "B", "B", "B", "A"],
        "epa": [0.1, -0.2, 0.3, 0.0, 0.5],
        "pass": [1, 1, 1, 0, 1],
        "rush": [0, 0, 0, 1, 0],
        "pass_attempt": [1, 1, 1, 0, 1],
        "air_yards": [10.0, 20.0, np.nan, np.nan, 4.0],   # third pass: a sack, no air yards
        "pass_oe": [10.0, 20.0, 30.0, -40.0, 5.0],
        "fumble": [0, 1, 0, 0, 0],
        "interception": [0, 0, 1, 0, 0],
    })
    plays.to_parquet(tmp_path / "pbp_2024.parquet")
    st = prep_pbp.season_team_game_style(2024, pbp_dir=str(tmp_path)).set_index("team")
    assert st.at["A", "off_air_ypa"] == pytest.approx(15.0)
    assert st.at["A", "off_pass_oe"] == pytest.approx(5.0)
    assert st.at["A", "off_giveaway"] == pytest.approx(2 / 4)
    assert st.at["B", "def_takeaway"] == pytest.approx(2 / 4)     # B's defence took them
    assert st.at["B", "def_air_ypa"] == pytest.approx(15.0)       # and allowed A's air yards
    assert st.at["A", "def_air_ypa"] == pytest.approx(4.0)
