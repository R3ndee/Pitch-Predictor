# Reading a Pitcher's Mind: Predicting the Next Pitch with Statcast

**Author:** Rendy Rodriguez , solo project
**Course:** FIN410-Data Mining and ML, NJIT, Fall 2026


## 1. Problem
Can a model predict which type of pitch an MLB pitcher throws next, using only information that is known before the pitch is thrown (the count, the inning, the score, the runners, who is batting, and what the previous pitches in the at-bat were)? The second goal is a ranking of pitchers from most to least predictable.

In baseball, understanding what kind of pitch is likely to be used in the at-bat can help coaches and hitters create an strategy of what the play will be.
A pitcher whose predictability is high enough can give the batter the confidence to wait for a certain pitch and greatly increase its chances of putting the ball in play. On the other hand, knowing when a  pitcher is predictable can help him and his team address this issue and work on randomizing his pitches so ti becomes harder to hit. 

## 2. Data
- **Source:** MLB Statcast pitch-by-pitch data from Baseball Savant, downloaded with the `pybaseball` library. No account or API key is needed.
- **Seasons:** regular seasons 2023 and 2024 for training, 2025 for testing.
- **Size (raw pitches):**

| Season | Pitches | Pitchers | Games |
|---|---|---|---|
| 2023 | 720,684 | 863 | 2,430 |
| 2024 | 711,322 | 855 | 2,427 |
| 2025 | 712,528 | 873 | 2,430 |

- **Missing values:** the runner columns are empty when a base is empty (about 70% to 90% of rows), which is expected and is converted to 0/1 flags. The pitch type is missing for about 0.4% of pitches, and those rows are dropped.
- **Sharing:** the raw data is **not** stored in this repository. `src/01_download_data.py` downloads it again. 

## 3. Approach
1. **Explore** (`src/02_explore.py`): dataset size, missing values, pitch-type counts.
2. **Preprocess** (`src/03_preprocess.py`):
   - The raw Statcast codes are grouped into 6 pitch classes: Four-seam, Sinker, Cutter, Slider (includes sweepers), Curveball, Changeup (includes splitters). Rare codes (about 1% of pitches) are dropped.
   - **Only information known before the pitch is used**: balls, strikes, outs, inning, top or bottom, runners on each base, score difference, batter and pitcher handedness, the previous two pitch types and the result of the previous pitch in the same at-bat.
   - Each pitcher's overall pitch mix (share of each pitch type) is added as a feature. It is computed **from the training seasons only**, so no 2025 information leaks into the features.
   - Speed, spin and location of the pitch being predicted are **not** used, because they are only measured after the pitch is thrown.
3. **Split by season** (not randomly): train on 2023 and 2024, test on 2025, so the model is judged on a future season it never saw.
4. **Benchmarks:** (main) always guess the pitcher's most common pitch from the training seasons; (reference) always guess the league's most common pitch.
5. **Models** (`src/04_train_evaluate.py`): logistic regression and random forest. All random seeds are fixed (`SEED = 42`).
6. **Analysis** (`src/04` and `src/05`): accuracy, macro-F1, confusion matrices, random forest feature importance, SHAP, and a pitcher predictability ranking by accuracy and by lift over each pitcher's own baseline.

## 4. Results
All numbers are on the 2025 test season (712,528 raw pitches). Macro-F1 averages the F1 score over the pitch classes, so rarer pitches count as much as fastballs.

| Model | Accuracy | Macro-F1 |
|---|---|---|
| League-wide most common pitch (reference) | 32.0% | 0.081 |
| Per-pitcher most common pitch (main baseline) | 39.3% | 0.276 |
| Logistic regression | 42.0% | 0.340 |
| Random forest | 43.4% | 0.335 |

Source: `results/full/metrics.csv`.

**Main findings**
- Knowing *who* is pitching is worth about 7 accuracy points (32.0% to 39.3%).
- The game situation adds a smaller gain on top: +2.6 points for logistic regression and +4.1 points for random forest over the per-pitcher baseline.
- Random forest has the best accuracy; logistic regression has the best macro-F1, so the pitcher ranking uses logistic regression (the pipeline picks the model with the higher macro-F1).
- The most important features are each pitcher's pitch mix and whether the batter and pitcher have the same handedness; far behind them come the number of strikes, the previous pitch and the number of balls (`results/full/rf_shap_top_features.png`).

![Top features](results/full/rf_shap_top_features.png)
![Predictability by lift](results/full/ranking_by_lift.png)

**Pitcher ranking** (478 pitchers with at least 500 test pitches; `results/full/ranking_by_accuracy.csv` and `ranking_by_lift.csv`). The two rankings disagree (Spearman correlation -0.31). 

**What worked / what didn't:** Pitchers often change arsenals between seasons, which means that they become random in between sesons even though they are predictable during the seasons.

## 5. How to reproduce (from a fresh clone)
```bash
git clone https://github.com/R3ndee/Pitch-Predictor.git
cd Pitch-Predictor
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py --quick     # a few minutes: two weeks of June per season (reduced version of the results)
python run_all.py             # full run: downloads 3 seasons, then trains and analyses
```
Outputs are written to `results/quick/` or `results/full/`. Everything uses relative paths and fixed seeds, and no API keys are needed.

- **Tested on:** Google Colab (free CPU runtime), Python 3.13. 
- **Run time on Colab:** the full run took roughly 20 to 25 minutes in my run (about 15 minutes of downloading and about 7 minutes of modeling). 
- **Repeatability check:** a fresh clone of this repo was run with `--quick` and produced exactly the same `metrics.csv` as the original quick run.
- **Download glitch:** Baseball Savant occasionally returns a malformed response during a long download. The download script retries automatically (up to 5 times per season), and downloaded seasons are cached, so re-running continues where it stopped.
- **Fake-data smoke test (no internet, meaningless numbers):** `python run_all.py --synthetic`.

## 6. Repository layout
```
run_all.py            single entry point (--quick or --synthetic available)
src/                  config + the five numbered pipeline steps
tests/                synthetic-data generator for smoke tests
results/full/         metrics, figures and rankings from the full run
ai_log/               prompts given to the AI agent + notes on what was kept/fixed
report/               write-up (max 4 pages)
slides/               final presentation
```

## 7. Use of an AI coding agent
I used Claude to help write the pipeline code, to plan the project, and to debug problems while running it. The details, including where I corrected or changed its work, are in `ai_log/ai_log.md`. 
The agent was excelent in coding and debugging the project. Specially understanding the errors  and how to fix them. Its project outline was excelent and the step by step guide on how to build it as well.
It had some trouble understanding what the main goal of the entire project was. And in some intances hallucinated and required manual intervention.
