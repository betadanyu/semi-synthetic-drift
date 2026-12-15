"""Step 5. Thresholds, alarm rates, realism gaps and intervals; Fig. 2 and the paper's numbers (paper, Methods: "Detector
thresholds", "Outcomes"; Results).

Threshold   for each detector and check size: the value exceeded by one check in twelve across the 3,000 drift-free
            tuning streams (24 checks each). All stream types use the real-world data's thresholds, except the
            Bayesian network, which uses its own.
Alarm rate  % of the 12 weekly checks after the drift date that alarm, over the 3,000 evaluation streams.
Gap         a recreation's alarm rate minus the real-world stream's, in percentage points.
Intervals   95% percentile bootstrap, 2,000 replicates; each resamples the evaluation streams (the same rows for every
            stream type, as they are paired), the tuning streams (thresholds recomputed) and the separately drawn streams
            (no seasonality; Bayesian network).
With the simulation outputs (work/sim) this recomputes results/alarm_rates.csv; without them it uses the table that
comes with the code (from the original run). Either way it then draws Fig. 2 and checks every number the paper quotes.
Writes results/alarm_rates.csv and results/fig2_alarm_rates.png / .pdf.
"""
import os
import sys

from settings import CHECK_SIZES, DETECTORS, FALSE_ALARM, N_BOOT, N_CHECKS, N_STREAMS, RESULTS, WORK
import numpy as np
import pandas as pd

Q = 1 - FALSE_ALARM
CALENDAR = ["real", "rule", "resample", "removed", "earlier"]
TABLE = os.path.join(RESULTS, "alarm_rates.csv")


def rate(stats, threshold):
    """% of checks whose statistic is above the threshold."""
    return 100 * float((stats > threshold).mean())


def add(rows, data, size, det, point, reps, n_eval, n_tune):
    for k, v in point.items():
        lo, hi = np.percentile([r[k] for r in reps], [2.5, 97.5])
        rows.append(dict(data=data, size=size, detector=det, quantity=k, value=v, lo=lo, hi=hi, n_eval=n_eval, n_tune=n_tune))


def resample_sets(rng, sizes):
    """Bootstrap index sets: per replicate, one set of rows for each table, in the given order."""
    return [[rng.integers(n, size=n) for n in sizes] for _ in range(N_BOOT)]


def tables():
    load = lambda name, size: np.load(os.path.join(WORK, "sim", f"{name}_{size}.npz"))
    rows = []
    # Real-world streams, recreations with seasonality and the two no-drift controls, at the real-world thresholds.
    # ORIGINAL RUN: seeds, and the order of the random index sets, as in the original analysis scripts (one per dataset,
    # so the seed restarts); the third set resampled a table the paper does not use, but is still drawn so the
    # intervals match the original's to the last digit. The same holds below.
    for data in ("taxi", "flights"):
        rng = np.random.default_rng(20261116)
        for size in CHECK_SIZES:
            S, NS = load(data, size), load(f"{data}_noseason", size)
            ne, nt, nr = S["eval_real"].shape[1], S["tune"].shape[1], NS["eval_rule"].shape[1]
            idx = resample_sets(rng, (ne, nt, N_STREAMS, nr))
            for i, det in enumerate(DETECTORS):
                tune, post = S["tune"][i], {k: S[f"eval_{k}"][i][:, N_CHECKS:] for k in CALENDAR}

                def q(ie, it):     # ie, it: which evaluation and tuning streams (all, or a bootstrap resample)
                    thr = np.quantile(tune[it], Q)
                    o = {k: rate(post[k][ie], thr) for k in CALENDAR}
                    o["gap_rule"], o["gap_resample"] = o["rule"] - o["real"], o["resample"] - o["real"]
                    return o
                add(rows, data, size, det, q(np.arange(ne), np.arange(nt)), [q(b[0], b[1]) for b in idx], ne, nt)
    # Rule-based without seasonality, at the real-world thresholds (own streams, so not paired).
    # At these seasonal thresholds, drift-free streams without seasonality alarm on 0-8% of checks rather than 8.3%, so
    # part of this variant's gap comes from the thresholds, not only from missing seasonality.
    rng = np.random.default_rng(20261118)
    for data in ("taxi", "flights"):
        for size in CHECK_SIZES:
            S, NS = load(data, size), load(f"{data}_noseason", size)
            ne, nt, nr = S["eval_real"].shape[1], S["tune"].shape[1], NS["eval_rule"].shape[1]
            idx = resample_sets(rng, (ne, nt, N_STREAMS, nr))
            for i, det in enumerate(DETECTORS):
                tune, real, wy = S["tune"][i], S["eval_real"][i][:, N_CHECKS:], NS["eval_rule"][i]

                def q(ie, it, ir):
                    thr = np.quantile(tune[it], Q)
                    o = {"rule_noseason": rate(wy[ir], thr)}
                    o["gap_rule_noseason"] = o["rule_noseason"] - rate(real[ie], thr)
                    return o
                add(rows, data, size, det, q(np.arange(ne), np.arange(nt), np.arange(nr)), [q(b[0], b[1], b[3]) for b in idx], nr, nt)
    # Bayesian network, at its own thresholds (its tuning streams are generated too)
    rng = np.random.default_rng(20261116)
    for data in ("taxi", "flights"):
        for size in CHECK_SIZES:
            B, S = load(f"{data}_bn", size), load(data, size)
            ne, nt, no, nto = B["eval_bn"].shape[1], B["tune"].shape[1], S["eval_real"].shape[1], S["tune"].shape[1]
            idx = resample_sets(rng, (ne, nt, no, nto))
            for i, det in enumerate(DETECTORS):
                bn, bn0, bn_tune = B["eval_bn"][i], B["eval_bn_nodrift"][i], B["tune"][i]
                real, real_tune = S["eval_real"][i], S["tune"][i]

                def q(ie, it, ro, rt):
                    tb, tr = np.quantile(bn_tune[it], Q), np.quantile(real_tune[rt], Q)
                    o = {"bn": rate(bn[ie, N_CHECKS:], tb), "bn_nodrift": rate(bn0[ie, N_CHECKS:], tb),
                         "bn_before": rate(bn[ie, :N_CHECKS], tb)}
                    o["gap_bn"] = o["bn"] - rate(real[ro, N_CHECKS:], tr)
                    return o
                add(rows, data, size, det, q(np.arange(ne), np.arange(nt), np.arange(no), np.arange(nto)),
                    [q(*b) for b in idx], ne, nt)
    pd.DataFrame(rows).to_csv(TABLE, index=False, lineterminator="\n")
    print("saved", TABLE)


def figure(t):
    """Fig. 2: alarm rate by check size; rows = datasets, columns = detectors. Solid = with the drift, broken = no drift."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
                         "pdf.fonttype": 42, "axes.unicode_minus": False})
    INK, MUTED, GRID, AXIS = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7"
    style = {   # drawn in this order
        "removed": ("Real-world", dict(color=INK, lw=1.0, ls=(0, (1.0, 1.5)), marker="o", ms=2.6, mec="white", mew=0.4)),
        "earlier": ("Same weeks a year earlier", dict(color=MUTED, lw=0.9, ls=(0, (2.2, 1.6)), marker="D", ms=2.6, mfc="white", mec=MUTED, mew=0.7)),
        "rule_noseason": ("Rule-based, built without seasonality", dict(color="#e0406a", lw=1.1, marker="^", ms=3.4, mfc="white", mec="#e0406a", mew=0.8)),
        "bn": ("Bayesian network (Lammers et al.)", dict(color="#0f9bb0", lw=1.1, marker="X", ms=4.2, mec="white", mew=0.4)),
        "real": ("Real-world", dict(color=INK, lw=1.6, marker="o", ms=3.4, mec="white", mew=0.5)),
        "resample": ("Resample", dict(color="#6250d6", lw=1.1, marker="s", ms=3.4, mec="white", mew=0.5)),
        "rule": ("Rule-based", dict(color="#008300", lw=1.1, marker="^", ms=3.8, mec="white", mew=0.5))}
    v = t.set_index(["data", "detector", "quantity", "size"])["value"]
    H = 6.7
    fig, axes = plt.subplots(2, 3, figsize=(12.2 / 2.54, H / 2.54), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.098, right=0.982, top=1 - 0.43 / H, bottom=2.13 / H, wspace=0.09, hspace=0.20)
    for r, (data, dlab) in enumerate([("taxi", "Taxi"), ("flights", "Flights")]):
        for c, (det, title) in enumerate([("KS", "KS"), ("MMD", "MMD"), ("C2ST", "Classifier test")]):
            ax = axes[r, c]
            for y in (0, 25, 50, 75, 100):
                ax.axhline(y, color=GRID, lw=0.4, zorder=0)
            for z, (q, (_, kw)) in enumerate(style.items()):
                ax.plot(CHECK_SIZES, [v[data, det, q, n] for n in CHECK_SIZES], zorder=2 + z, clip_on=False, **kw)
            mk = {k: x for k, x in style["bn"][1].items() if k not in ("lw", "color")}   # network markers on top
            ax.plot(CHECK_SIZES, [v[data, det, "bn", n] for n in CHECK_SIZES], ls="none", color="#0f9bb0",
                    zorder=3 + len(style), clip_on=False, **mk)
            ax.set_xscale("log")
            ax.set_xlim(7.5, 1350)
            ax.set_ylim(-4, 104)
            ax.set_xticks(CHECK_SIZES, ["10", "20", "50", "250", "1,000"])
            ax.set_xticks([], minor=True)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.tick_params(length=2, width=0.4, color=AXIS, labelsize=6.3, labelcolor="#52514e", pad=1.5)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set(color=AXIS, linewidth=0.5)
            if r == 0:
                ax.set_title(title, fontsize=7, fontweight="bold", color=INK, pad=3)
            if c == 0:
                ax.set_ylabel(f"{dlab} alarms (%)", fontsize=6.3, color="#52514e", labelpad=2)
    fig.text(0.545, 1.46 / H, "Samples per weekly check (log scale)", ha="center", va="center", fontsize=6.3, color="#52514e")
    kw = dict(frameon=False, fontsize=6.3, handlelength=2.1, handletextpad=0.4, columnspacing=0.8, borderaxespad=0, borderpad=0)
    for y, label, keys in ((0.97, "With the drift:", ["real", "resample", "rule"]), (0.58, None, ["rule_noseason", "bn"]),
                           (0.19, "No drift:", ["removed", "earlier"])):
        if label:
            fig.text(0.012, y / H, label, ha="left", va="center", fontsize=6.3, color="#52514e")
        fig.legend(handles=[Line2D([], [], **style[k][1]) for k in keys], labels=[style[k][0] for k in keys],
                   loc="center left", bbox_to_anchor=(0.165, y / H), ncol=len(keys), **kw)
    for ext, k in (("png", {"dpi": 400}), ("pdf", {})):
        fig.savefig(os.path.join(RESULTS, f"fig2_alarm_rates.{ext}"), facecolor="white", **k)
    print("saved results/fig2_alarm_rates.png and .pdf")


def paper_numbers(t):
    """Every number the paper quotes, recomputed from the table (and from the data, when step 1 has been run)."""
    checks = []
    check = lambda where, claim, computed, ok: checks.append((where, claim, computed, bool(ok)))
    v = t.pivot_table(index=["data", "size", "detector"], columns="quantity", values="value")
    real, rule, res, removed, earlier, wy, bn = (v[k] for k in ("real", "rule", "resample", "removed", "earlier", "rule_noseason", "bn"))
    cal = t[t.quantity.isin(CALENDAR)]
    check("Methods", "3,000 streams for each dataset, check size and stream type (and tuning streams)",
          f"{cal.n_eval.min()}-{cal.n_eval.max()} evaluation, {cal.n_tune.min()}-{cal.n_tune.max()} tuning",
          (t.n_eval == 3000).all() and (t.n_tune == 3000).all())
    t100 = os.path.join(WORK, "t100_q1_2017.csv")
    T = pd.read_csv(t100 if os.path.exists(t100) else os.path.join(RESULTS, "t100_q1_2017.csv"), dtype={"carrier": str})
    p_new = 100 * T[T.carrier.isin(["9E", "MQ", "OH", "YV", "YX", "G4"])].dep.sum() / T.dep.sum()
    check("Methods", "in Jan-Mar 2017 the new airlines flew 18.5% of the 18 airlines' flights (T-100)",
          f"{p_new:.2f}% of {T.carrier.nunique()} airlines", round(p_new, 1) == 18.5 and T.carrier.nunique() == 18)
    if os.path.exists(os.path.join(WORK, "taxi.parquet")) and os.path.exists(os.path.join(WORK, "flights.parquet")):
        x = pd.read_parquet(os.path.join(WORK, "taxi.parquet"))
        pre = x[(x.part != "after") & (x.week != 38)]
        per_week = pre.groupby("week").size()
        check("Methods", "taxi: about 9,300 trips sampled a week, 11 inputs", f"median {per_week.median():,.0f} a week",
              round(per_week.median(), -2) == 9300)
        before, after = np.average(pre.fare, weights=pre.day_weight), np.average(pre.fare_new_rates, weights=pre.day_weight)
        check("Methods", "the new rates raise the mean fare by 36%", f"${before:.2f} -> ${after:.2f}, +{100 * (after / before - 1):.1f}%",
              round(100 * (after / before - 1)) == 36)
        f = pd.read_parquet(os.path.join(WORK, "flights.parquet"), columns=["wk", "Reporting_Airline"])
        pre, post = f[f.wk <= 51], f[f.wk >= 52]
        check("Methods", "flights: 5.66 million flights in 2017", f"{len(pre) / 1e6:.3f} million", round(len(pre) / 1e6, 2) == 5.66)
        a0, a1 = pre.Reporting_Airline.nunique(), post.Reporting_Airline.nunique()
        check("Methods", "six airlines added overnight (12 to 18)", f"{a0} to {a1}", a0 == 12 and a1 == 18)
        share = 100 * post.Reporting_Airline.isin(["9E", "MQ", "OH", "YV", "YX", "G4"]).mean()
        check("Methods", "the new airlines flew 20% of flights after the drift", f"{share:.1f}%", round(share) == 20)
    else:
        print("(work/taxi.parquet and work/flights.parquet not found: the numbers about the data are skipped)\n")

    best, differ = {}, []          # the real-world detector alarming most, and where it leads by more than 3 points
    for (data, size), g in real.groupby(level=[0, 1]):
        r = g.droplevel([0, 1]).sort_values(ascending=False)
        best[data, size] = r.index[0]
        if r.iloc[0] - r.iloc[1] > 3:
            differ.append((data, size))
    check("Outcomes", "real-world detectors differ by more than 3 points at some check sizes",
          f"{len(differ)} of 10: " + ", ".join(f"{d} {n}" for d, n in differ), len(differ) == 6)
    shown = t[t.quantity.isin(CALENDAR + ["rule_noseason", "bn"])]
    hw = ((shown.hi - shown.lo) / 2).max()
    check("Fig. 2", "95% bootstrap intervals within +-1.4 percentage points", f"widest +-{hw:.2f}", hw <= 1.4)

    gap = rule - real
    inf = (real > 15) & (real < 95)              # informative: the real-world rate between 15% and 95%
    check("Results", "rule-based within 10 points for every detector and check size",
          f"largest gap {gap.abs().max():.1f} ({' '.join(map(str, gap.abs().idxmax()))})", gap.abs().max() < 10)
    check("Results", "rule-based: 3.7 points on average where the real-world rate was between 15% and 95% (13 of 30)",
          f"{gap[inf].abs().mean():.2f} over {int(inf.sum())} of 30", round(gap[inf].abs().mean(), 1) == 3.7 and inf.sum() == 13)
    for lab, s, n_below, worst in (("resampling", res, 15, {"taxi": 79, "flights": 38}),
                                   ("Bayesian network", bn, 11, {"taxi": 66, "flights": 21})):
        g = s - real
        short = (-g).groupby(level=0).max()
        check("Results", f"{lab}: more than 10 points below the real-world rate in {n_below} of 30, by up to "
              f"{worst['taxi']} (taxi) and {worst['flights']} (flights)",
              f"{int((g < -10).sum())} of 30, up to {short['taxi']:.1f} and {short['flights']:.1f}",
              (g < -10).sum() == n_below and all(round(short[d]) == worst[d] for d in worst))

    def half_size(s, data):           # smallest check size at which some detector alarms on half of the checks
        return next((n for n in CHECK_SIZES if s.loc[(data, n)].max() >= 50), None)
    for lab, s, want in (("real-world", real, (20, 250)), ("rule-based", rule, (20, 250)), ("Bayesian network", bn, (250, 1000)),
                         ("rule-based without seasonality", wy, (20, 250))):
        got = (half_size(s, "taxi"), half_size(s, "flights"))
        check("Results", f"{lab}: alarms on half of the checks from {want[0]} taxi and {want[1]} flights samples",
              f"{got[0]} and {got[1]}", got == want)
    mx = res.loc["taxi"].max()
    check("Results", "resampled taxi streams never passed 51%", f"highest {mx:.1f}% ({' '.join(map(str, res.loc['taxi'].idxmax()))})", mx < 51)
    real_best = {d: sorted({best[k] for k in differ if k[0] == d}) for d in ("taxi", "flights")}
    check("Results", "on the real drift the classifier test alarmed most for the taxi and MMD for flights, where detectors differ",
          f"taxi {real_best['taxi']}, flights {real_best['flights']}", real_best == {"taxi": ["C2ST"], "flights": ["MMD"]})
    picks = {}
    for lab, s in (("rule-based", rule), ("Bayesian network", bn), ("resampling", res), ("rule-based without seasonality", wy)):
        picks[lab] = {k: s.loc[k].idxmax() for k in differ}
        wrong = [k for k in differ if picks[lab][k] != best[k]]
        want = [("taxi", 10), ("taxi", 20), ("taxi", 50)] if lab == "resampling" else []
        check("Results", f"{lab} favours the real-world best detector "
              + ("except MMD for the taxi" if lab == "resampling" else "at every check size where they differ"),
              ("wrong at " + ", ".join(f"{d} {n} ({picks[lab][(d, n)]})" for d, n in wrong)) if wrong else "right at all", wrong == want)
    regret = max((real.loc[k + (best[k],)] - real.loc[k + (picks["resampling"][k],)] for k in differ), default=0.0)
    check("Results", "resampling's choice for the taxi alarmed up to 74 points less often than the classifier test",
          f"{regret:.1f}", round(regret) == 74)
    big = real[real.index.get_level_values(1) >= 250]
    check("Results", "with the drift taken out, the real-world streams alarmed on at most 18% of checks",
          f"highest {removed.max():.1f}% ({' '.join(map(str, removed.idxmax()))})", removed.max() <= 18.5)
    check("Results", "with the drift, 35-100% at 250 or more samples", f"{big.min():.1f}-{big.max():.1f}%",
          round(big.min()) == 35 and round(big.max()) == 100)
    check("Results", "the same taxi weeks a year earlier alarmed on up to 33%", f"{earlier.loc['taxi'].max():.1f}%",
          round(earlier.loc["taxi"].max()) == 33)
    gap_wy = wy - real
    ratio = gap_wy.abs().mean() / gap.abs().mean()
    check("Results", "built without seasonality: about twice as far on average, gaps of up to 20 points",
          f"mean {gap_wy.abs().mean():.2f} against {gap.abs().mean():.2f} (x{ratio:.1f}), largest {gap_wy.abs().max():.1f}",
          1.5 <= ratio <= 2.5 and round(gap_wy.abs().max()) == 20)

    w = max(len(c[1]) for c in checks)
    for where, claim, computed, ok in checks:
        print(f"{'ok  ' if ok else 'FAIL'}  {where:9s} {claim:{w}s}  | {computed}")
    bad = sum(not c[3] for c in checks)
    print(f"\n{len(checks) - bad} of {len(checks)} numbers match the paper" + (f"; {bad} DO NOT" if bad else ""))
    return bad


if __name__ == "__main__":
    sets = ["taxi", "flights", "taxi_noseason", "flights_noseason", "taxi_bn", "flights_bn"]
    if all(os.path.exists(os.path.join(WORK, "sim", f"{s}_{n}.npz")) for s in sets for n in CHECK_SIZES):
        tables()
    else:
        print("(no simulation outputs in work/sim: using results/alarm_rates.csv as it came with the code)\n")
    t = pd.read_csv(TABLE)
    figure(t)
    sys.exit(1 if paper_numbers(t) else 0)
