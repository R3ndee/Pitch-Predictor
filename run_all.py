"""Single entry point.  Usage:
    python run_all.py              # full run (real data, 2023-24 train / 2025 test) - slow
    python run_all.py --quick      # two weeks of June per season - finishes in minutes
    python run_all.py --synthetic  # fake data, code smoke-test only (NOT real results)
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
g = ap.add_mutually_exclusive_group()
g.add_argument("--quick", action="store_true")
g.add_argument("--synthetic", action="store_true")
args = ap.parse_args()

mode = "quick" if args.quick else "synthetic" if args.synthetic else "full"
env = {**os.environ, "PITCH_MODE": mode}
root = Path(__file__).resolve().parent

steps = ["tests/make_synthetic_data.py"] if mode == "synthetic" else ["src/01_download_data.py"]
steps += ["src/02_explore.py", "src/03_preprocess.py", "src/04_train_evaluate.py", "src/05_predictability.py"]

print(f"=== mode: {mode} ===")
for step in steps:
    print(f"\n>>> {step}", flush=True)
    subprocess.run([sys.executable, str(root / step)], check=True, env=env, cwd=root)
print(f"\nAll steps finished. Results are in results/{mode}/")
