"""
run_pipeline.py
───────────────
Local runner for one item. Same steps as the CI matrix job:

  1. preprocess.py       — full Weird Gloop history, features, training window
  2. train_model.py      — walk-forward backtest vs the naive baseline
  3. predict_trends.py   — 7-day forecast + chart in output/

Optionally rebuilds the global model from data/history/*.csv first
(copy several items' output/{item_id}.csv files there to use it locally).
"""

import os
import subprocess
import sys


def run_script(script_name: str, *args, required: bool = True) -> bool:
    print(f"\n{'=' * 52}\n  EXECUTING: {script_name} {' '.join(args)}\n{'=' * 52}")
    script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src', script_name)
    try:
        subprocess.run([sys.executable, script_path, *args], check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n  ✗ ERROR: {script_name} failed (exit code {e.returncode}).")
        if required:
            sys.exit(1)
        return False


if __name__ == "__main__":
    item_query = input("Enter the OSRS item to track (Enter = re-use saved item): ").strip()

    run_script("build_global_model.py", required=False)
    run_script("preprocess.py", *(["--item-name", item_query] if item_query else []))
    run_script("train_model.py")
    run_script("predict_trends.py")
    print("\nDone — see output/ for the forecast JSON and chart.")
