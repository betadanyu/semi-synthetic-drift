"""Runs every step in order, then compares the results with the original run's. Needs the raw data (README)."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for step in ["data.py", "stream_types.py", "bayesian_network.py", "simulate.py", "results.py", "compare.py"]:
    print(f"\n==== {step}", flush=True)
    code = subprocess.run([sys.executable, os.path.join(HERE, step)], cwd=HERE).returncode
    if code and step not in ("results.py", "compare.py"):      # those two report mismatches themselves
        sys.exit(f"{step} failed")
