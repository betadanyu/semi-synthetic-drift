"""Compares a full run with the original run behind the paper: every alarm rate, gap and 95% interval (results/
alarm_rates.csv against results/original/alarm_rates.csv), and the logs of the data and Bayesian-network steps against
the original's (results/original). All should be identical. Exits with status 1 if anything differs.
"""
import json
import os
import sys

from settings import RESULTS, WORK
import pandas as pd

O = os.path.join(RESULTS, "original")
problems = []


def report(what, ok, detail=""):
    print(f"{'same     ' if ok else 'DIFFERENT'}  {what}" + (f"  ({detail})" if detail else ""))
    if not ok:
        problems.append(what)


# alarm rates, gaps and intervals. A real difference is at least one alarm in 36,000 checks (0.003 points); smaller
# ones are formatting: the original's tables were read and written again with pandas, which changed some values in
# their 16th digit.
new = pd.read_csv(os.path.join(RESULTS, "alarm_rates.csv"), float_precision="round_trip")
old = pd.read_csv(os.path.join(O, "alarm_rates.csv"), float_precision="round_trip")
m = old.merge(new, on=["data", "size", "detector", "quantity"], how="left", suffixes=("_orig", "_new"))
diff = pd.concat([(m[f"{c}_orig"] - m[f"{c}_new"]).abs() for c in ("value", "lo", "hi")], axis=1).max(axis=1)
report(f"{len(old)} alarm rates, gaps and 95% intervals", m.value_new.notna().all() and diff.max() < 1e-9,
       f"largest difference {diff.max():.2g}" + "".join(f"; {r.data} {r.size} {r.detector} {r.quantity}"
                                                        for r in m[diff >= 1e-9].head(8).itertuples()))

# taxi: trips per file before and after the filters, and the number sampled
if os.path.exists(os.path.join(WORK, "taxi_counts.csv")):
    c = pd.read_csv(os.path.join(WORK, "taxi_counts.csv"))
    c["file"] = c.year.astype(str) + "-" + c.month.map("{:02d}".format)
    log = pd.read_csv(os.path.join(O, "prep_log.csv"))
    j = log.merge(c, on=["file", "period"], suffixes=("_orig", "_new"))
    month_kept = c.groupby("file").kept.sum()            # the original logged December 2022's whole month
    ok = (len(j) == len(log) and (j.rows_orig == j.rows_new).all() and (j.sampled_orig == j.sampled_new).all()
          and (j.kept_orig == j.file.map(month_kept)).all())
    report("taxi: trips in each TLC file, kept by the filters and sampled (24 months)", ok)
    k = c.set_index(["file", "period"]).kept     # recorded in the original's code (build_taxi.py)
    report("taxi: trips kept in Dec 2021 and on each side of the drift date in Dec 2022",
           (k["2021-12", "pre"], k["2022-12", "pre"], k["2022-12", "post"]) == (2_942_072, 1_995_549, 1_066_167),
           f"{k['2021-12', 'pre']:,}, {k['2022-12', 'pre']:,}, {k['2022-12', 'post']:,}")

# the T-100 counts the flights recreations use
if os.path.exists(os.path.join(WORK, "t100_q1_2017.csv")):
    a = pd.read_csv(os.path.join(WORK, "t100_q1_2017.csv"), dtype={"carrier": str})
    b = pd.read_csv(os.path.join(RESULTS, "t100_q1_2017.csv"), dtype={"carrier": str})
    report("T-100 counts per airline and route, Jan-Mar 2017", a.equals(b))

# the Bayesian network's log: every number both runs recorded
if os.path.exists(os.path.join(WORK, "bayesian_network.json")):
    def leaves(d, path=()):
        for k, v in d.items():
            yield from leaves(v, path + (k,)) if isinstance(v, dict) else [(path + (k,), v)]
    orig = dict(leaves(json.load(open(os.path.join(O, "build_bnhand.json")))))
    mine = dict(leaves(json.load(open(os.path.join(WORK, "bayesian_network.json")))))
    common = [p for p in mine if p in orig]
    diff = [p for p in common if mine[p] != orig[p]]
    report(f"Bayesian network: {len(common)} logged numbers (fit, drift size, closeness to the data)", not diff,
           "; ".join(f"{'/'.join(map(str, p))}: {mine[p]} vs {orig[p]}" for p in diff[:5]))

print("\nIdentical to the original run." if not problems else f"\n{len(problems)} DIFFERENT: " + "; ".join(problems))
sys.exit(1 if problems else 0)
