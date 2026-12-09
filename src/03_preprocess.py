"""Step 3: turn raw Statcast rows into a modeling table.

Rule that protects against leakage: every feature must be KNOWN BEFORE the pitch is thrown.
So we use the count, inning, score, runners, handedness, and what happened on earlier pitches of the
same at-bat. We do NOT use velocity, spin, or location of the pitch being predicted (measured after release).

Output: train.parquet (2023-2024) and test.parquet (2025) in data/processed/<mode>/.
"""
import numpy as np
import pandas as pd

from config import RAW_DIR, PROC_DIR, TRAIN_SEASONS, TEST_SEASON, PITCH_GROUPS

CLASSES = sorted(set(PITCH_GROUPS.values()))


def collapse_result(desc: str) -> str:
    """Collapse Statcast's many 'description' values into 5 buckets describing the previous pitch's result."""
    if not isinstance(desc, str):
        return "none"
    if "ball" in desc or "blocked" in desc or "hit_by_pitch" in desc:
        return "ball"
    if "called_strike" in desc:
        return "called_strike"
    if "swinging_strike" in desc or "missed_bunt" in desc or "foul_tip" in desc:
        return "swing_miss"
    if "foul" in desc:
        return "foul"
    return "other"


def load(season: int) -> pd.DataFrame:
    df = pd.read_parquet(RAW_DIR / f"statcast_{season}.parquet")
    df["season"] = season
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    # keep order exactly as the game happened, so "previous pitch" means the true previous pitch
    df = df.sort_values(["game_date", "game_pk", "at_bat_number", "pitch_number"]).reset_index(drop=True)

    df["pitch_group"] = df["pitch_type"].map(PITCH_GROUPS)  # NaN for dropped/rare types
    df["result_group"] = df["description"].map(collapse_result)

    # previous pitches within the SAME at-bat (shift inside each at-bat group)
    # Computed BEFORE dropping rare pitch types so pitch_number stays consistent with what the batter saw.
    g = df.groupby(["game_pk", "at_bat_number"], sort=False)
    df["prev_pitch_1"] = g["pitch_group"].shift(1)
    df["prev_pitch_2"] = g["pitch_group"].shift(2)
    df["prev_result"] = g["result_group"].shift(1)
    for c in ["prev_pitch_1", "prev_pitch_2", "prev_result"]:
        df[c] = df[c].fillna("none")  # 'none' = first pitch of at-bat (or previous pitch was a dropped type)

    # game-state features
    df["is_top"] = (df["inning_topbot"] == "Top").astype(int)
    df["runner_1b"] = df["on_1b"].notna().astype(int)  # on_1b holds the runner's ID, NaN when base empty
    df["runner_2b"] = df["on_2b"].notna().astype(int)
    df["runner_3b"] = df["on_3b"].notna().astype(int)
    df["score_diff"] = df["fld_score"] - df["bat_score"]  # positive = pitcher's team is ahead
    df["same_hand"] = (df["stand"] == df["p_throws"]).astype(int)
    df["count"] = df["balls"].astype(int).astype(str) + "-" + df["strikes"].astype(int).astype(str)

    # drop rows we cannot predict (rare/odd pitch types) or that lack core fields
    needed = ["pitch_group", "balls", "strikes", "outs_when_up", "inning", "score_diff", "stand", "p_throws"]
    df = df.dropna(subset=needed).reset_index(drop=True)
    return df


def add_pitcher_mix(train: pd.DataFrame, test: pd.DataFrame):
    """Add each pitcher's overall pitch mix (share of each pitch type) as features.

    Computed from TRAINING seasons only, then looked up for test rows -> no test information leaks in.
    Pitchers not seen in training get the league-wide mix (so the model degrades gracefully for rookies).
    Note: a training row's own pitch is part of its pitcher's mix. With thousands of pitches per pitcher
    that influence is tiny, but it is a known small optimism for the training score (not the test score).
    """
    mix = (train.groupby("pitcher")["pitch_group"].value_counts(normalize=True)
           .unstack(fill_value=0).reindex(columns=CLASSES, fill_value=0))
    league = train["pitch_group"].value_counts(normalize=True).reindex(CLASSES, fill_value=0)
    mix.columns = [f"mix_{c}" for c in mix.columns]
    league.index = [f"mix_{c}" for c in league.index]

    def attach(df):
        out = df.merge(mix, how="left", left_on="pitcher", right_index=True)
        out["pitcher_seen_in_train"] = out[mix.columns[0]].notna().astype(int)
        out[mix.columns] = out[mix.columns].fillna(league)
        return out

    return attach(train), attach(test), mix


if __name__ == "__main__":
    train_raw = pd.concat([load(s) for s in TRAIN_SEASONS], ignore_index=True)
    test_raw = load(TEST_SEASON)

    # features are built per split so "previous pitch" never crosses seasons
    train = build_features(train_raw)
    test = build_features(test_raw)
    train, test, mix = add_pitcher_mix(train, test)

    print(f"train rows: {len(train):,}  test rows: {len(test):,}")
    print(f"test pitchers never seen in training: "
          f"{(test.groupby('pitcher')['pitcher_seen_in_train'].first() == 0).sum()}")
    print("\ntrain class balance:\n", train["pitch_group"].value_counts(normalize=True).round(3))

    train.to_parquet(PROC_DIR / "train.parquet", index=False)
    test.to_parquet(PROC_DIR / "test.parquet", index=False)
    mix.to_csv(PROC_DIR / "pitcher_mix_from_train.csv")
