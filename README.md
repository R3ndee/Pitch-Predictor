# Reading a Pitcher's Mind: Predicting the Next Pitch with Statcast

**Author:** Rendy Rodriguez (rr834@njit.edu) — solo project
**Course:** <!-- TODO: course name/number --> , NJIT, Fall 2026

> TODO (your own words): replace every `TODO` below. The professor grades the writing as yours.

## 1. Problem
<!-- TODO: 3-5 sentences. Question from your proposal: can a model predict the next pitch type using only
information the batter and catcher have before the pitch? Why it matters. The predictability ranking. -->

## 2. Data
- **Source:** MLB Statcast via Baseball Savant, downloaded with the `pybaseball` library. Free, no API key.
- **Seasons:** 2023 and 2024 (train), 2025 (test). Regular season only.
- **Size:** <!-- TODO: fill from results/full/dataset_summary.csv after the full run -->
- **License / sharing:** raw data is NOT in this repo. `src/01_download_data.py` re-creates it.
  <!-- TODO: check Baseball Savant / MLB terms of use and state them here -->

## 3. Approach
1. **Explore** (`src/02_explore.py`): size, missing values, pitch-type mix.
2. **Preprocess** (`src/03_preprocess.py`): pitch types grouped into 6 classes (Four-seam, Sinker, Cutter, Slider, Curveball, Changeup); only information known *before* the pitch is used (count, inning, score difference, runners, handedness, previous two pitches and the previous result in the at-bat, and each pitcher's usual pitch mix computed from training seasons only).
3. **Split by season:** train 2023-2024, test 2025, so the model is judged on a future season it never saw.
4. **Benchmarks:** (main) always guess the pitcher's most common pitch from training; (reference) always guess the league's most common pitch.
5. **Models:** logistic regression and random forest (`src/04_train_evaluate.py`). Seeds fixed (`SEED = 42`).
6. **Analysis:** accuracy, macro-F1, confusion matrices, random forest feature importance and SHAP, and a pitcher predictability ranking by accuracy and by lift over the pitcher's own baseline (`src/05_predictability.py`).

## 4. Results
<!-- TODO: paste the table from results/full/metrics.csv and describe it in your own words -->

| Model | Accuracy | Macro-F1 |
|---|---|---|
| League-wide most common pitch (reference) | TODO | TODO |
| Per-pitcher most common pitch (main baseline) | TODO | TODO |
| Logistic regression | TODO | TODO |
| Random forest | TODO | TODO |

Figures are in `results/full/`. <!-- TODO: embed 2-3 key figures with ![caption](path) -->

**What worked / what didn't:** TODO (honest discussion counts toward the grade)

## 5. How to reproduce (from a fresh clone)
```bash
git clone <this repo's URL>
cd <repo folder>
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py --quick     # minutes: two weeks of June per season (reduced version of the results)
python run_all.py             # full run: downloads 3 seasons, then trains (TODO: state how long it took you)
```
Outputs land in `results/quick/` or `results/full/`. Everything uses relative paths and fixed seeds.
No API keys are needed. Python version tested: <!-- TODO: fill from `python --version` on the machine you ran the full run on -->.

*Code-only smoke test (no internet, fake data, meaningless numbers):* `python run_all.py --synthetic`

## 6. Repository layout
```
run_all.py            single entry point
src/                  config + the 5 numbered pipeline steps
tests/                synthetic-data generator for smoke tests
results/              saved metrics, figures, rankings
ai_log/               prompts given to the AI agent + notes on what was kept/fixed
report/               write-up (max 4 pages)
slides/               final presentation
```

## 7. Use of an AI coding agent
See `ai_log/`. <!-- TODO: 2-3 sentences in your own words -->
