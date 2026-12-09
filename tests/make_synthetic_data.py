"""SMOKE-TEST ONLY. Builds fake Statcast-like data with the same columns so the pipeline code can be
tested without internet. The numbers it produces mean NOTHING about real baseball.
Fake rules: each pitcher has a favourite pitch, and 2-strike counts push toward sliders (so models have
something to learn)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import RAW_DIR, SEED, KEEP_COLS, TRAIN_SEASONS, TEST_SEASON

rng = np.random.default_rng(SEED)
PITCHES = ["FF", "SI", "FC", "SL", "CU", "CH"]
n_pitchers = 60
base_mix = rng.dirichlet(np.ones(len(PITCHES)) * 0.7, size=n_pitchers)  # each pitcher's usual mix
names = [f"Pitcher {i:02d}" for i in range(n_pitchers)]

for season in TRAIN_SEASONS + [TEST_SEASON]:
    rows = []
    game_pk = season * 10000
    for g in range(120):
        game_pk += 1
        pitchers = rng.choice(n_pitchers, size=2, replace=False)
        ab = 0
        for inning in range(1, 10):
            for half in ["Top", "Bot"]:
                p = pitchers[0] if half == "Top" else pitchers[1]
                for _ in range(rng.integers(3, 6)):
                    ab += 1
                    balls = strikes = 0
                    for pn in range(1, 9):
                        mix = base_mix[p].copy()
                        if strikes == 2:
                            mix[3] += 0.4  # slider more likely with two strikes
                        mix /= mix.sum()
                        pt = rng.choice(PITCHES, p=mix)
                        desc = rng.choice(["ball", "called_strike", "swinging_strike", "foul"], p=[.35, .2, .15, .3])
                        rows.append(dict(
                            game_date=f"{season}-06-{1 + g % 28:02d}", game_pk=game_pk, game_type="R",
                            at_bat_number=ab, pitch_number=pn, pitcher=1000 + p, player_name=names[p],
                            batter=int(rng.integers(5000, 5400)), stand=rng.choice(["L", "R"]),
                            p_throws="R" if p % 4 else "L", balls=balls, strikes=strikes,
                            outs_when_up=int(rng.integers(0, 3)), inning=inning, inning_topbot=half,
                            on_1b=float(rng.integers(1, 9)) if rng.random() < .25 else np.nan,
                            on_2b=float(rng.integers(1, 9)) if rng.random() < .15 else np.nan,
                            on_3b=float(rng.integers(1, 9)) if rng.random() < .1 else np.nan,
                            bat_score=int(rng.integers(0, 6)), fld_score=int(rng.integers(0, 6)),
                            pitch_type=pt, description=desc))
                        if desc == "ball":
                            balls += 1
                        elif desc in ("called_strike", "swinging_strike") or (desc == "foul" and strikes < 2):
                            strikes += 1
                        if balls == 4 or strikes == 3:
                            break
    df = pd.DataFrame(rows)[KEEP_COLS]
    df.to_parquet(RAW_DIR / f"statcast_{season}.parquet", index=False)
    print(f"{season}: wrote {len(df):,} synthetic pitches")
