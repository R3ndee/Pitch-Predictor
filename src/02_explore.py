"""Step 2: data understanding. Prints and saves basic facts about the raw data (size, missing values,
pitch-type mix) so the report can describe the dataset honestly."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # draw to files, no screen needed
import matplotlib.pyplot as plt

from config import RAW_DIR, RESULTS_DIR, TRAIN_SEASONS, TEST_SEASON, PITCH_GROUPS

frames = {}
for s in TRAIN_SEASONS + [TEST_SEASON]:
    frames[s] = pd.read_parquet(RAW_DIR / f"statcast_{s}.parquet")

# 1) size per season
summary = pd.DataFrame({
    "pitches": {s: len(f) for s, f in frames.items()},
    "pitchers": {s: f["pitcher"].nunique() for s, f in frames.items()},
    "games": {s: f["game_pk"].nunique() for s, f in frames.items()},
})
print(summary)
summary.to_csv(RESULTS_DIR / "dataset_summary.csv")

# 2) missing values in the columns we care about
allp = pd.concat(frames.values(), keys=frames.keys(), names=["season", "row"]).reset_index("season")
missing = allp.isna().mean().sort_values(ascending=False).round(4)
print("\nShare missing per column:\n", missing)
missing.to_csv(RESULTS_DIR / "missing_values.csv", header=["share_missing"])
# on_1b/on_2b/on_3b are NaN when base is empty (not an error) - the preprocessing step turns them into 0/1.

# 3) raw pitch-type counts and what share we keep after grouping
raw_counts = allp["pitch_type"].value_counts(dropna=False)
raw_counts.to_csv(RESULTS_DIR / "pitch_type_counts_raw.csv", header=["count"])
kept = allp["pitch_type"].isin(PITCH_GROUPS)
print(f"\nPitches kept after grouping: {kept.mean():.2%} ({kept.sum():,} of {len(allp):,})")

grouped = allp.loc[kept, "pitch_type"].map(PITCH_GROUPS).value_counts(normalize=True)
fig, ax = plt.subplots(figsize=(7, 4))
(grouped * 100).plot.bar(ax=ax, color="#1f77b4")
ax.set_ylabel("% of pitches")
ax.set_title("Pitch-type mix after grouping (all seasons)")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "pitch_type_mix.png", dpi=150)
print("\nGrouped pitch mix (%):\n", (grouped * 100).round(1))
