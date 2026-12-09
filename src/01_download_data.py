"""Step 1: download Statcast pitch-by-pitch data with pybaseball and save one parquet file per season.

Raw data is NOT committed to GitHub (large, and Baseball Savant's terms don't clearly allow redistribution).
Anyone who clones the repo re-creates it by running this script.

Needs internet access to baseballsavant.mlb.com. No API key is required.
"""
import sys
import time
import pandas as pd
from pybaseball import statcast, cache

from config import MODE, RAW_DIR, SEASON_DATES, KEEP_COLS

if MODE == "synthetic":
    sys.exit("Synthetic mode doesn't download. Run tests/make_synthetic_data.py instead.")

cache.enable()  # pybaseball caches chunks on disk, so an interrupted download can resume

for season, (start, end) in SEASON_DATES[MODE].items():
    out = RAW_DIR / f"statcast_{season}.parquet"
    if out.exists():
        print(f"{season}: {out.name} already exists, skipping")
        continue
    print(f"{season}: downloading {start} -> {end} (full seasons take a while)")
    # Baseball Savant occasionally returns a malformed response (seen as a pandas ParserError).
    # It is a temporary server glitch, so retry; pybaseball's cache keeps chunks already fetched.
    for attempt in range(1, 6):
        try:
            df = statcast(start_dt=start, end_dt=end, verbose=False)
            break
        except Exception as e:
            print(f"{season}: attempt {attempt} failed ({type(e).__name__}: {str(e)[:80]}); retrying in 10s")
            if attempt == 5:
                raise
            time.sleep(10)
    df = df[df["game_type"] == "R"][KEEP_COLS]  # regular season only
    df.to_parquet(out, index=False)
    print(f"{season}: saved {len(df):,} pitches to {out.name}")
