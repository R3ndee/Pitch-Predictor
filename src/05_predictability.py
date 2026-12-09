"""Step 5: rank pitchers by how predictable they were in 2025.

Two rankings (you asked for both):
  1. accuracy        - how often the best model guessed this pitcher's next pitch right
  2. lift            - model accuracy minus the accuracy of 'always guess his usual pitch'.
                       Lift answers: does the game situation tell us something BEYOND his usual pitch?
Only pitchers with at least MIN_PITCHES_RANKING test pitches are ranked (small samples are too noisy).
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import RESULTS_DIR, MIN_PITCHES_RANKING

df = pd.read_csv(RESULTS_DIR / "per_pitcher_results.csv")
df = df[df["n_pitches"] >= MIN_PITCHES_RANKING].copy()
print(f"{len(df)} pitchers with >= {MIN_PITCHES_RANKING} pitches in the test season")

for col, label in [("model_accuracy", "accuracy"), ("lift_over_baseline", "lift")]:
    ranked = df.sort_values(col, ascending=False).reset_index(drop=True)
    ranked.index += 1
    ranked.to_csv(RESULTS_DIR / f"ranking_by_{label}.csv", index_label="rank")

    top, bottom = ranked.head(10), ranked.tail(10)
    plot = pd.concat([top, bottom])
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#2ca02c"] * len(top) + ["#d62728"] * len(bottom)
    ax.barh(plot["player_name"][::-1], plot[col][::-1] * 100, color=colors[::-1])
    ax.set_xlabel(f"{label} (percentage points)" if label == "lift" else "accuracy (%)")
    ax.set_title(f"10 most (green) and least (red) predictable pitchers by {label}")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"ranking_by_{label}.png", dpi=150)
    plt.close(fig)
    print(f"\nMost predictable by {label}:\n", top[["player_name", "n_pitches", col]].head(5).to_string(index=False))
    print(f"Least predictable by {label}:\n", bottom[["player_name", "n_pitches", col]].tail(5).to_string(index=False))

# how much do the two rankings agree? (Spearman rank correlation)
rho = df["model_accuracy"].corr(df["lift_over_baseline"], method="spearman")
print(f"\nSpearman correlation between the accuracy ranking and the lift ranking: {rho:.2f}")
pd.Series({"spearman_accuracy_vs_lift": rho, "pitchers_ranked": len(df)}).to_csv(
    RESULTS_DIR / "ranking_agreement.csv", header=["value"])
