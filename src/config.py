"""Central settings. Every other script imports from here, so there is one place to change things.

MODE controls how big the run is (set by run_all.py through the PITCH_MODE environment variable):
  full       - 2023+2024 train, 2025 test, whole regular seasons (needs the real download; slow)
  quick      - same design but only two weeks of June each season (minutes, for testing)
  synthetic  - fake data with the same columns, ONLY to smoke-test the code (never real results)
"""
import os
from pathlib import Path

SEED = 42  # fixed everywhere (splits, sampling, model init) so reruns give the same numbers

ROOT = Path(__file__).resolve().parent.parent  # repo root, found relative to this file (no absolute paths)
MODE = os.environ.get("PITCH_MODE", "full")
assert MODE in {"full", "quick", "synthetic"}, f"unknown PITCH_MODE {MODE}"

RAW_DIR = ROOT / "data" / "raw" / MODE
PROC_DIR = ROOT / "data" / "processed" / MODE
RESULTS_DIR = ROOT / "results" / MODE
for d in (RAW_DIR, PROC_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

TRAIN_SEASONS = [2023, 2024]
TEST_SEASON = 2025

# Date ranges pulled from Statcast (regular season is filtered later with game_type == "R").
SEASON_DATES = {
    "full": {2023: ("2023-03-30", "2023-10-01"),
             2024: ("2024-03-20", "2024-09-29"),
             2025: ("2025-03-18", "2025-09-28")},
    "quick": {2023: ("2023-06-01", "2023-06-14"),
              2024: ("2024-06-01", "2024-06-14"),
              2025: ("2025-06-01", "2025-06-14")},
}

# Columns we keep from Statcast (everything else is dropped to save memory).
KEEP_COLS = [
    "game_date", "game_pk", "game_type", "at_bat_number", "pitch_number",
    "pitcher", "player_name", "batter", "stand", "p_throws",
    "balls", "strikes", "outs_when_up", "inning", "inning_topbot",
    "on_1b", "on_2b", "on_3b", "bat_score", "fld_score",
    "pitch_type", "description",
]

# Pitch-type grouping (DESIGN DECISION - see README). Statcast has ~15 raw codes; rare ones are noisy.
# Codes not listed here (PO, IN, EP, AB, UN, FA, SC ...) are dropped.
PITCH_GROUPS = {
    "FF": "Four-seam", "SI": "Sinker", "FT": "Sinker", "FC": "Cutter",
    "SL": "Slider", "ST": "Slider", "SV": "Slider",
    "CU": "Curveball", "KC": "Curveball", "CS": "Curveball",
    "CH": "Changeup", "FS": "Changeup", "FO": "Changeup",
}

# Pitcher must have at least this many test-season pitches to appear in the predictability ranking.
MIN_PITCHES_RANKING = {"full": 500, "quick": 50, "synthetic": 50}[MODE]

# Model sizes. Quick/synthetic modes are smaller so they finish fast.
RF_PARAMS = {
    "full": dict(n_estimators=100, max_depth=20, min_samples_leaf=50, max_samples=0.3),
    "quick": dict(n_estimators=60, max_depth=14, min_samples_leaf=20, max_samples=0.5),
    "synthetic": dict(n_estimators=60, max_depth=14, min_samples_leaf=20, max_samples=0.5),
}[MODE]
SHAP_SAMPLE = {"full": 500, "quick": 200, "synthetic": 200}[MODE]
