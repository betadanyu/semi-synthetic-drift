"""Step 4. Streams and the detectors' statistics (paper, Methods: "Stream structure" and "Detector thresholds"; Fig. 1).

A stream has a reference of 2,000 records spread evenly over the pre-drift year (an equal share from each week), then
weekly checks of n records from one calendar week each (n = check size), each compared with the reference by the three
detectors. No record appears twice in a stream: records are drawn without replacement, in proportion to their weights.
  tuning      3,000 drift-free streams of 24 consecutive pre-drift weeks, from a random start week (wrapping round the
              year); a detector's threshold is the value exceeded by one check in twelve across them (results.py)
  evaluation  3,000 streams: 12 pre-drift checks (weeks 40-51), then the 12 weekly checks after the drift date. Every
              stream type draws those 12 checks from its own records (stream_types.py), with the same reference and
              pre-drift checks, so the stream types are compared on paired streams.
  no seasonality   3,000 streams with their own references, whose 12 checks draw from the whole pre-drift year.
The Bayesian network's worlds are run like the real data, with their own tuning streams.
Streams were run in batches seeded by the batch's name; the batches and names here are those of the original run, so
the statistics are identical to it.
Writes work/sim/<stream set>_<check size>.npz. Usage: python simulate.py (DRIFT_JOBS=4 runs 4 batches side by side).
"""
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

from settings import CHECK_SIZES, JOBS, N_CHECKS, N_REF, N_STREAMS, N_TUNE_WEEKS, WORK
import numpy as np

from detectors import Reference, statistics

# Stream sets: world file, batch name, and each stream type's name in the original run (it seeds the type's draws)
SETS = {"taxi": ("taxi", "taxi_season", {"real": "real", "earlier": "null", "removed": "real_undo",
                                          "resample": "res_tilt", "rule": "edit_keep"}),
        "flights": ("flights", "flights", {"real": "real", "earlier": "null", "removed": "real_old",
                                           "resample": "res_t100", "rule": "mix_t100"}),
        "taxi_bn": ("taxi_bn", "taxi_bnhand", {"bn": "bn", "bn_nodrift": "bn_null"}),
        "flights_bn": ("flights_bn", "flights_bnhand", {"bn": "bn", "bn_nodrift": "bn_null"})}
NOSEASON = {"taxi": ["rule", "resample"], "flights": ["resample", "rule"]}   # order of the original run (shared draws)


def batches(name, size):
    """ORIGINAL RUN: the batches the streams were made in. Flights ran in six batches of 500 tuning and 500 evaluation
    streams at every check size; the others in one batch of 3,000 + 3,000, except six batches at checks of 1,000."""
    tag = SETS[name][1]
    if name == "flights" or size == 1000:
        return [(f"{tag}_c{c}", N_STREAMS // 6, N_STREAMS // 6) for c in range(1, 7)]
    return [(tag, N_STREAMS, N_STREAMS)]


def draw(rng, rows, w, m):
    """m of rows without replacement, one after another, each with probability proportional to its weight.
    Records with large weights run out in big checks, so the taxi fare resampling carries less of its intended fare
    rise at 250 and 1,000 samples."""
    return rng.choice(rows, m, replace=False, p=w / w.sum())


def by_week(rows, week, offset):
    """rows grouped by calendar week (week - offset, from 0 to 51), each group in its original order."""
    wk = week[rows] - offset
    keep = (wk >= 0) & (wk < 52)
    rows, wk = rows[keep], wk[keep]
    o = np.argsort(wk, kind="stable")
    rows, wk = rows[o], wk[o]
    b = np.searchsorted(wk, np.arange(53))
    return [rows[b[w]:b[w + 1]] for w in range(52)]


class World:
    def __init__(self, name):
        D = np.load(os.path.join(WORK, f"world_{name}.npz"))
        self.X, self.week, self.dw = D["X"], D["week"].astype(np.int64), D["day_weight"].astype(np.float64)
        self.X_edited = D["X_edited"] if "X_edited" in D.files else None
        self.std = (D["mu"].astype(np.float64), D["sd"].astype(np.float64), float(D["sigma"]))
        skip = set(D["skip_weeks"].tolist())
        self.weeks = np.array([w for w in range(52) if w not in skip])     # the weeks of the year, in order
        self.eval_start = int(D["eval_start"])
        self.pre_by_week = by_week(D["pre"], self.week, 0)
        self.D = D

    def stream_type(self, k):
        """Records of stream type k by calendar week, their weights (as a full-length array) and which inputs to use."""
        rows = self.D[f"rows_{k}"]
        w = np.zeros(len(self.X))
        w[rows] = self.D[f"weight_{k}"]
        return by_week(rows, self.week, int(self.D[f"offset_{k}"])), w, bool(self.D[f"edited_{k}"])

    def reference_and_checks(self, rng, check_weeks, size):
        """A reference with an equal share of 2,000 records from every week of the year, and one check of `size`
        records for each of check_weeks (in that order); all from pre-drift records and all different."""
        L = len(self.weeks)
        k = np.full(L, N_REF // L)
        k[rng.choice(L, N_REF - k.sum(), replace=False)] += 1          # the remainder goes to random weeks
        ref, chk, wanted = [], {}, set(check_weeks)
        for i, w in enumerate(self.weeks):
            pool = self.pre_by_week[w]
            take = draw(rng, pool, self.dw[pool], k[i] + (size if w in wanted else 0))
            if w in wanted:
                chk[w], take = take[:size], take[size:]
            ref.append(take)
        return np.concatenate(ref), np.concatenate([chk[w] for w in check_weeks])


def calendar_batch(name, size, tag, n_tune, n_eval):
    """One batch of tuning and evaluation streams. Returns the statistics [detector, stream, check]."""
    W = World(SETS[name][0])
    seed_names = SETS[name][2]
    types = {k: W.stream_type(k) for k in seed_names}
    rng = np.random.default_rng([zlib.crc32(tag.encode()), size, 2026])      # ORIGINAL RUN: seeded by the batch name
    L, T = len(W.weeks), N_TUNE_WEEKS

    # Tuning streams: drift-free, 24 consecutive weeks of pre-drift records from a random start week
    tune = np.zeros((3, n_tune, T), np.float32)
    starts = rng.integers(L, size=n_tune)
    for s in range(n_tune):
        weeks = [int(W.weeks[(starts[s] + t) % L]) for t in range(T)]
        ref_rows, checks = W.reference_and_checks(rng, weeks, size)
        ref = Reference(W.X[ref_rows], W.std, rng)
        for t in range(T):
            tune[:, s, t] = statistics(ref, W.X[checks[t * size:(t + 1) * size]], rng)

    # Evaluation streams also have 12 pre-drift checks (weeks 40-51) before the 12 after the drift date. The paper's
    # alarm rates use only the 12 after; the Bayesian network's pre-drift checks show its thresholds work (results.py).
    ev = {k: np.zeros((3, n_eval, 2 * N_CHECKS), np.float32) for k in types}
    p0 = int(np.flatnonzero(W.weeks == W.eval_start)[0])
    cal = [int(W.weeks[(p0 + t) % L]) for t in range(2 * N_CHECKS)]       # weeks 40-51, then weeks 0-11
    free = np.ones(len(W.X), bool)
    for s in range(n_eval):
        ref_rows, pre = W.reference_and_checks(rng, cal[:N_CHECKS], size)
        ref = Reference(W.X[ref_rows], W.std, rng)
        pre_stats = np.array([statistics(ref, W.X[pre[t * size:(t + 1) * size]], rng) for t in range(N_CHECKS)]).T
        used = np.r_[ref_rows, pre]
        free[used] = False                                   # none of these may appear again in this stream
        for k, (weekly, w, edited) in types.items():      # the 12 checks after the drift date, per stream type
            # ORIGINAL RUN: each type's own random numbers, seeded by the stream's number and the type's original name
            r = np.random.default_rng([zlib.crc32(tag.encode()), size, 2026, 99, s, zlib.crc32(seed_names[k].encode())])
            rows = []
            for t in range(N_CHECKS):
                c = weekly[cal[N_CHECKS + t]]
                c = c[free[c]]
                rows.append(draw(r, c, w[c], size))
            Xk = (W.X_edited if edited else W.X)[np.concatenate(rows)]
            ev[k][:, s, :N_CHECKS] = pre_stats
            for t in range(N_CHECKS):
                ev[k][:, s, N_CHECKS + t] = statistics(ref, Xk[t * size:(t + 1) * size], r)
        free[used] = True
    return tune, ev


def noseason_batch(name, size, n):
    """Streams without seasonality: the usual reference, then 12 checks per stream type drawn from the whole
    pre-drift year (records already in the reference excluded)."""
    W = World(name)
    rng = np.random.default_rng([zlib.crc32(name.encode()), size, 2026, 8])
    pools = {w: W.pre_by_week[w] for w in W.weeks}
    cum_pool = {w: np.cumsum(W.dw[p] / W.dw[p].sum()) for w, p in pools.items()}
    kinds = []
    for k in NOSEASON[name]:
        rows, wc = W.D[f"ns_rows_{k}"], W.D[f"ns_weight_{k}"]
        keep = wc > 0
        kinds.append((k, rows[keep], np.cumsum(wc[keep] / wc[keep].sum()), W.X_edited if bool(W.D[f"ns_edited_{k}"]) else W.X))

    def pick(rows, cum, m, taken):
        """ORIGINAL RUN: draws as the original made them (with replacement, skipping records already taken; the same
        as drawing without replacement in proportion to the weights)."""
        out = []
        while len(out) < m:
            pos = np.minimum(np.searchsorted(cum, rng.random(int((m - len(out)) * 1.3) + 16), side="right"), len(cum) - 1)
            for c in rows[pos]:
                if not taken[c]:
                    taken[c] = True
                    out.append(c)
                    if len(out) == m:
                        break
        return np.array(out)

    st = {k: np.zeros((3, n, N_CHECKS), np.float32) for k, *_ in kinds}
    taken = np.zeros(len(W.X), bool)
    L = len(W.weeks)
    for s in range(n):
        kk = np.full(L, N_REF // L)
        kk[rng.choice(L, N_REF - kk.sum(), replace=False)] += 1
        ref_rows = []
        for i, w in enumerate(W.weeks):
            got = 0
            while got < kk[i]:
                c = pools[w][min(np.searchsorted(cum_pool[w], rng.random(), side="right"), len(pools[w]) - 1)]
                if not taken[c]:
                    taken[c] = True
                    ref_rows.append(c)
                    got += 1
        ref = Reference(W.X[np.array(ref_rows)], W.std, rng)
        for k, rows, cum, Xk in kinds:
            sel = pick(rows, cum, N_CHECKS * size, taken)
            for t in range(N_CHECKS):
                st[k][:, s, t] = statistics(ref, Xk[sel[t * size:(t + 1) * size]], rng)
            taken[sel] = False
        taken[np.array(ref_rows)] = False
    return st


def job(spec):
    t0 = time.time()
    kind, name, size, *rest = spec
    out = calendar_batch(name, size, *rest) if kind == "calendar" else noseason_batch(name, size, *rest)
    print(f"  {kind} {name} {size} {rest[0] if kind == 'calendar' else ''}: {time.time() - t0:.0f} s", flush=True)
    return spec, out


if __name__ == "__main__":
    os.makedirs(os.path.join(WORK, "sim"), exist_ok=True)
    specs = [("calendar", name, size) + b for name in SETS for size in CHECK_SIZES for b in batches(name, size)]
    specs += [("noseason", name, size, N_STREAMS) for name in NOSEASON for size in CHECK_SIZES]
    specs.sort(key=lambda s: -s[2] * (s[-1] if s[0] == "noseason" else s[-1] + s[-2]))   # longest first
    print(f"{len(specs)} batches, {JOBS} at a time", flush=True)
    with ProcessPoolExecutor(JOBS) as ex:
        done = dict(ex.map(job, specs))
    for name in SETS:
        for size in CHECK_SIZES:
            parts = [done[("calendar", name, size) + b] for b in batches(name, size)]
            ev = {k: np.concatenate([p[1][k] for p in parts], axis=1) for k in parts[0][1]}
            np.savez(os.path.join(WORK, "sim", f"{name}_{size}.npz"), tune=np.concatenate([p[0] for p in parts], axis=1),
                     **{f"eval_{k}": v for k, v in ev.items()})
    for name in NOSEASON:
        for size in CHECK_SIZES:
            st = done[("noseason", name, size, N_STREAMS)]
            np.savez(os.path.join(WORK, "sim", f"{name}_noseason_{size}.npz"), **{f"eval_{k}": v for k, v in st.items()})
    print("saved work/sim")
