"""Step 4: baselines + models, evaluated on the held-out 2025 season.

Reported numbers (all on 2025 data the models never saw):
  accuracy  - share of pitches whose type was guessed right
  macro-F1  - F1 averaged over pitch types, so rare pitches count as much as fastballs
Benchmarks:
  per-pitcher most common pitch (MAIN baseline) - for each pitcher, always guess the pitch he threw most in training
  league-wide most common pitch (reference)     - always guess the single most common pitch overall
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import PROC_DIR, RESULTS_DIR, SEED, RF_PARAMS, SHAP_SAMPLE

train = pd.read_parquet(PROC_DIR / "train.parquet")
test = pd.read_parquet(PROC_DIR / "test.parquet")

TARGET = "pitch_group"
CLASSES = sorted(train[TARGET].unique())
mix_cols = [c for c in train.columns if c.startswith("mix_")]
NUMERIC = (["balls", "strikes", "outs_when_up", "inning", "score_diff", "pitch_number", "is_top",
            "runner_1b", "runner_2b", "runner_3b", "same_hand", "pitcher_seen_in_train"] + mix_cols)
CATEGORICAL = ["stand", "p_throws", "prev_pitch_1", "prev_pitch_2", "prev_result"]

X_train, y_train = train[NUMERIC + CATEGORICAL], train[TARGET]
X_test, y_test = test[NUMERIC + CATEGORICAL], test[TARGET]

results = []


def score(name, y_pred):
    row = {"model": name,
           "accuracy": accuracy_score(y_test, y_pred),
           "macro_f1": f1_score(y_test, y_pred, average="macro")}
    results.append(row)
    print(f"{name:42s} accuracy={row['accuracy']:.4f}  macro-F1={row['macro_f1']:.4f}")


# ---------- baselines ----------
league_mode = y_train.mode()[0]
pitcher_mode = train.groupby("pitcher")[TARGET].agg(lambda s: s.mode()[0])  # most common pitch per pitcher
base_league = pd.Series(league_mode, index=test.index)
base_pitcher = test["pitcher"].map(pitcher_mode).fillna(league_mode)  # unseen pitchers -> league mode
score("Baseline: league-wide most common pitch", base_league)
score("Baseline: per-pitcher most common pitch", base_pitcher)

# ---------- models ----------
def make_pipeline(model, scale: bool):
    num = StandardScaler() if scale else "passthrough"  # scaling helps logistic regression, not trees
    pre = ColumnTransformer([
        ("num", num, NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([("prep", pre), ("model", model)])

lr = make_pipeline(LogisticRegression(max_iter=300, random_state=SEED), scale=True)
rf = make_pipeline(RandomForestClassifier(n_jobs=-1, random_state=SEED, **RF_PARAMS), scale=False)

fitted = {}
for name, pipe in [("Logistic regression", lr), ("Random forest", rf)]:
    print(f"fitting {name} on {len(X_train):,} rows ...")
    pipe.fit(X_train, y_train)
    fitted[name] = pipe
    score(name, pipe.predict(X_test))

metrics = pd.DataFrame(results)
metrics["accuracy_gain_vs_pitcher_baseline"] = metrics["accuracy"] - metrics.loc[
    metrics["model"] == "Baseline: per-pitcher most common pitch", "accuracy"].iloc[0]
metrics.round(4).to_csv(RESULTS_DIR / "metrics.csv", index=False)

# ---------- confusion matrix for each model ----------
for name, pipe in fitted.items():
    pred = pipe.predict(X_test)
    cm = confusion_matrix(y_test, pred, labels=CLASSES, normalize="true")  # rows = true pitch, share predicted
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=ax, cmap="Blues", values_format=".2f",
                                                            xticks_rotation=45, colorbar=False)
    ax.set_title(f"{name}: 2025 test (row-normalised)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"confusion_{name.split()[0].lower()}.png", dpi=150)
    plt.close(fig)

# ---------- per-pitcher results (feeds the predictability ranking in step 5) ----------
best_name = max(fitted, key=lambda n: f1_score(y_test, fitted[n].predict(X_test), average="macro"))
test_out = test[["pitcher", "player_name"]].copy()
test_out["actual"] = y_test.values
test_out["model_pred"] = fitted[best_name].predict(X_test)
test_out["baseline_pred"] = base_pitcher.values
test_out["model_correct"] = (test_out["actual"] == test_out["model_pred"]).astype(int)
test_out["baseline_correct"] = (test_out["actual"] == test_out["baseline_pred"]).astype(int)
per_pitcher = test_out.groupby("pitcher").agg(
    player_name=("player_name", "first"), n_pitches=("actual", "size"),
    model_accuracy=("model_correct", "mean"), baseline_accuracy=("baseline_correct", "mean")).reset_index()
per_pitcher["lift_over_baseline"] = per_pitcher["model_accuracy"] - per_pitcher["baseline_accuracy"]
per_pitcher.to_csv(RESULTS_DIR / "per_pitcher_results.csv", index=False)
with open(RESULTS_DIR / "best_model.json", "w") as f:
    json.dump({"best_model_by_macro_f1": best_name}, f)

# ---------- feature importance ----------
rf_pipe = fitted["Random forest"]
names = rf_pipe["prep"].get_feature_names_out()
imp = pd.Series(rf_pipe["model"].feature_importances_, index=names).sort_values(ascending=False)
imp.to_csv(RESULTS_DIR / "rf_feature_importance.csv", header=["importance"])

# SHAP on a small random sample of test rows (SHAP is slow; the sample is seeded so it is repeatable)
sample = X_test.sample(n=min(SHAP_SAMPLE, len(X_test)), random_state=SEED)
Xs = rf_pipe["prep"].transform(sample)
sv = shap.TreeExplainer(rf_pipe["model"]).shap_values(Xs)
sv = np.stack(sv, axis=-1) if isinstance(sv, list) else sv  # shap versions return a list OR a 3-D array
mean_abs = pd.Series(np.abs(sv).mean(axis=(0, 2)), index=names).sort_values(ascending=False)
mean_abs.to_csv(RESULTS_DIR / "rf_shap_mean_abs.csv", header=["mean_abs_shap"])

fig, ax = plt.subplots(figsize=(7, 5))
mean_abs.head(15)[::-1].plot.barh(ax=ax, color="#1f77b4")
ax.set_xlabel("mean |SHAP value| (averaged over pitch types)")
ax.set_title("Random forest: top 15 features")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "rf_shap_top_features.png", dpi=150)
print("\nDone. Best model by macro-F1:", best_name)
