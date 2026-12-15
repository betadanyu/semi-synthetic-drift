"""Step 3. The Bayesian network generator of Lammers et al. [12] (paper, Methods: "Bayesian network").

Fitted to the pre-drift year (so it has no seasonality), it generates whole streams, reference included. Numeric inputs
are cut into 20 quantile bins of the fitting records; every other input is a category. Each input's probability table
given its parents is counted from the fitting records (as DataSynthesizer does with no privacy noise), with a uniform
row for parent combinations never seen; a generated bin becomes a number drawn uniformly within the bin. The structures
are written by hand (below), as no published causal graphs exist for these data.
Drift, as Lammers et al. induce it: every row of one table is multiplied by one factor per category and renormalised,
with the factors tuned so that the generated records match what was known (taxi: the fitting trips' fares at the new
rates; flights: the T-100 shares of three airline types).
Each world holds generated pre-drift records (240,000 taxi, 260,000 flights), spread at random over the weeks of the
pre-drift year, and 120,000 generated with the drift, spread over the 12 weeks after; streams are drawn from them as
from the real data (simulate.py), and the network gets thresholds from its own drift-free streams.
Writes work/world_taxi_bn.npz, work/world_flights_bn.npz and work/bayesian_network.json (how close it is to the data).
"""
import json
import os

from settings import WORK
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from data import INPUTS_FLIGHTS, INPUTS_TAXI, new_rates
from stream_types import REGIONAL, ULTRA_LOW_COST, save_world

rng = np.random.default_rng(2028)

STRUCTURE_TAXI = [                  # (input, its parents), from when a trip starts to what it costs; weekday is the root
    ("hour", ["weekday"]),
    ("passengers", ["weekday", "hour"]),
    ("pu_airport", ["weekday", "hour"]),
    ("do_airport", ["hour", "pu_airport"]),
    ("manhattan_core", ["hour", "pu_airport", "do_airport"]),
    ("jfk_flat", ["pu_airport", "do_airport"]),
    ("distance", ["pu_airport", "do_airport", "manhattan_core"]),
    ("duration", ["hour", "manhattan_core", "distance"]),
    ("tolls", ["pu_airport", "do_airport", "distance"]),
    ("fare", ["jfk_flat", "distance", "duration"])]
STRUCTURE_FLIGHTS = [               # from airline to route to times; the airline type is the root
    ("distance", ["airline_type"]),
    ("origin_size", ["airline_type", "distance"]),
    ("dest_size", ["airline_type", "distance", "origin_size"]),
    ("origin_lon", ["airline_type", "origin_size"]),
    ("origin_lat", ["origin_size", "origin_lon"]),
    ("dest_lon", ["distance", "dest_size", "origin_lon"]),
    ("dest_lat", ["distance", "origin_lat", "dest_lon"]),
    ("duration", ["distance", "origin_lon", "dest_lon"]),
    ("dep_time", ["airline_type", "distance", "origin_size"]),
    ("arr_time", ["dep_time", "duration", "dest_lon"]),
    ("weekday", ["airline_type", "distance"])]
TYPE_SHARES = {0: 0.6241, 1: 0.3283, 2: 0.0476}   # other, regional, ultra-low-cost: T-100 Jan-Mar 2017 (rounded)


def fit_network(table, structure):
    """The categories of every column (its sorted values) and each column's probability table given its parents."""
    values, code = {}, {}
    for c in table.columns:
        values[c], code[c] = np.unique(table[c].to_numpy(), return_inverse=True)
    card = {c: len(v) for c, v in values.items()}
    root = structure[0][1][0]
    tables = {root: np.bincount(code[root], minlength=card[root]) / len(table)}
    for child, parents in structure:
        key, size = np.zeros(len(table), np.int64), 1
        for p in parents:                                   # one row per combination of the parents' categories
            key, size = key * card[p] + code[p], size * card[p]
        counts = np.bincount(key * card[child] + code[child], minlength=size * card[child]).reshape(size, card[child])
        n = counts.sum(1, keepdims=True)
        tables[child] = np.where(n > 0, counts / np.maximum(n, 1), 1.0 / card[child])
    return dict(structure=structure, root=root, values=values, card=card, tables=tables)


def edit(model, column, f):
    """Lammers et al.'s drift: every row of the column's table multiplied by f (one factor per category), renormalised."""
    t = model["tables"][column] * f
    s = t.sum(-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        new = np.where(s > 0, t / s, model["tables"][column])
    return {**model, "tables": {**model["tables"], column: new}}


def sample(model, n, rng):
    """n records: the root's category from its table, then every other column's given its parents' categories."""
    card, tables, root = model["card"], model["tables"], model["root"]
    p = tables[root]
    code = {root: rng.choice(len(p), size=n, p=p / p.sum())}
    for child, parents in model["structure"]:
        key = np.zeros(n, np.int64)
        for q in parents:
            key = key * card[q] + code[q]
        P = tables[child][key]
        P = P / P.sum(1, keepdims=True)
        code[child] = np.minimum((P.cumsum(1) < rng.random(n)[:, None]).sum(1), card[child] - 1)
    return {c: model["values"][c][code[c]] for c in code}


def decode(gen, numeric, edges):
    """Bins of numeric inputs back to numbers, uniformly between the bin's edges. A bin holding many equal values (tolls
    of $0, about 92% of trips) is spread over the bin too, so no generated trip has exactly zero tolls."""
    out = {c: v.astype(float) for c, v in gen.items()}
    for c in numeric:
        e = edges[c]
        b = np.clip(gen[c].astype(int), 0, len(e) - 2)
        out[c] = rng.uniform(e[b], e[b + 1])
    return out


def binned(fit, numeric):
    """20 quantile bins for each numeric input (fewer where quantiles coincide)."""
    edges = {c: np.unique(np.quantile(fit[c], np.linspace(0, 1, 21))) for c in numeric}
    out = fit.copy()
    for c in numeric:
        out[c] = np.clip(np.searchsorted(edges[c], fit[c], side="right") - 1, 0, len(edges[c]) - 2)
    return out, edges


def spread(n, weeks):
    """Calendar weeks for n generated records: the weeks repeated in turn, in random order."""
    w = np.resize(np.asarray(weeks), n)
    rng.shuffle(w)
    return w.astype(np.int32)


def lda_auc(A, B, mu, sd, lam=0.1):
    """Two-fold AUC of the classifier test's learner for telling records B from records A (0.5: indistinguishable)."""
    Fa = np.hstack([(A - mu) / sd, ((A - mu) / sd) ** 2])
    Fb = np.hstack([(B - mu) / sd, ((B - mu) / sd) ** 2])
    ia, ib = rng.permutation(len(Fa)), rng.permutation(len(Fb))
    ha, hb = len(Fa) // 2, len(Fb) // 2
    out = []
    for tra, tea, trb, teb in ((ia[:ha], ia[ha:], ib[:hb], ib[hb:]), (ia[ha:], ia[:ha], ib[hb:], ib[:hb])):
        m0, m1 = Fa[tra].mean(0), Fb[trb].mean(0)
        Sw = ((Fa[tra] - m0).T @ (Fa[tra] - m0) + (Fb[trb] - m1).T @ (Fb[trb] - m1)) / (len(tra) + len(trb) - 2)
        w = np.linalg.solve(Sw + lam * np.eye(Fa.shape[1]), m1 - m0)
        s0, s1 = np.sort(Fa[tea] @ w), Fb[teb] @ w
        out.append((np.searchsorted(s0, s1, "left") + np.searchsorted(s0, s1, "right")).sum() / (2.0 * len(s0) * len(s1)))
    return float(np.mean(out))


def fidelity(gen, real, names, mu, sd, n=20_000):
    """How far 20,000 records of gen are from 20,000 of real (largest KS distance over inputs; classifier AUC), next to
    two real samples of the same size."""
    g = gen[rng.choice(len(gen), n, replace=False)].astype(np.float64)
    r = real[rng.choice(len(real), 2 * n, replace=False)].astype(np.float64)
    r1, r2 = r[:n], r[n:]
    ks = {nm: float(ks_2samp(g[:, j], r1[:, j]).statistic) for j, nm in enumerate(names)}
    top = sorted(ks.items(), key=lambda t: -t[1])[:3]
    return dict(ks_max=round(max(ks.values()), 4), ks_top=", ".join(f"{k} {v:.3f}" for k, v in top),
                auc=round(lda_auc(r1, g, mu, sd), 4),
                real_vs_real_ks_max=round(max(float(ks_2samp(r1[:, j], r2[:, j]).statistic) for j in range(len(names))), 4),
                real_vs_real_auc=round(lda_auc(r1, r2, mu, sd), 4))


def world(name, Xp, Xd, W):
    weeks = [w for w in range(52) if w not in set(W["skip_weeks"].tolist())]
    week = np.r_[spread(len(Xp), weeks), 52 + spread(len(Xd), range(12))].astype(np.int32)
    pre, drift, ones = np.arange(len(Xp)), np.arange(len(Xp), len(Xp) + len(Xd)), np.ones(len(Xp) + len(Xd))
    save_world(name, np.r_[Xp, Xd].astype(np.float32), week, ones, pre, (W["mu"], W["sd"], float(W["sigma"])),
               W["skip_weeks"], {"bn": (drift, 52, ones[drift], False), "bn_nodrift": (pre, 0, ones[pre], False)}, {})


def taxi(info):
    W = np.load(os.path.join(WORK, "world_taxi.npz"))
    pool = pd.read_parquet(os.path.join(WORK, "taxi_bn_fit.parquet"))       # the set-aside half of the 2022 card trips
    fit = pool.iloc[np.random.default_rng(31).choice(len(pool), 200_000, replace=False)].reset_index(drop=True)
    numeric = ["distance", "duration", "fare", "tolls"]
    table, edges = binned(fit[INPUTS_TAXI], numeric)
    model = fit_network(table, STRUCTURE_TAXI)

    # Drift: tune the fare table's factors until the generated fare bins match the fitting trips' fares at the new
    # rates (put into the same bins; fares above the top bin count in it). 100 rounds, close to where the tuning settles.
    e = edges["fare"]
    repriced = new_rates(fit["fare"].to_numpy(), fit["jfk_flat"].to_numpy())
    want = np.bincount(np.clip(np.searchsorted(e, repriced, side="right") - 1, 0, len(e) - 2), minlength=len(e) - 1) / len(repriced)
    bins = model["values"]["fare"]
    target = want[bins]
    f = np.ones(len(bins))
    for _ in range(100):
        s = sample(edit(model, "fare", f), 100_000, rng)["fare"]
        got = np.bincount(s, minlength=len(e) - 1)[bins] / len(s)
        f = f * np.where(target > 0, target / np.maximum(got, 1e-6), 0.0)
    s0 = sample(model, 100_000, rng)["fare"]
    got0 = np.bincount(s0, minlength=len(e) - 1)[bins] / len(s0)

    gen_pre = decode(sample(model, 240_000, rng), numeric, edges)
    gen_drift = decode(sample(edit(model, "fare", f), 120_000, rng), numeric, edges)
    Xp = np.column_stack([gen_pre[c] for c in INPUTS_TAXI]).astype(np.float32)
    Xd = np.column_stack([gen_drift[c] for c in INPUTS_TAXI]).astype(np.float32)
    # real trips for the comparison below (drawn with their day weights)
    pre, dw, X = W["pre"], W["day_weight"], W["X"]
    real = X[rng.choice(pre, 200_000, replace=True, p=dw[pre] / dw[pre].sum())]
    after = W["rows_real"][(W["week"][W["rows_real"]] >= 52) & (W["week"][W["rows_real"]] <= 63)]
    real_after = X[rng.choice(after, 200_000, replace=True, p=dw[after] / dw[after].sum())]
    world("taxi_bn", Xp, Xd, W)
    info["taxi"] = dict(
        fare_bin_error_after_tuning=round(float(np.abs(got - target).max()), 4),
        fare_mean_bin=dict(network=round(float(got0 @ bins), 2), edited=round(float(got @ bins), 2),
                           target=round(float(target @ bins), 2)),
        fidelity_no_drift=fidelity(Xp, real, INPUTS_TAXI, W["mu"], W["sd"]),
        drift_seen_network=fidelity(Xd, Xp, INPUTS_TAXI, W["mu"], W["sd"]),
        drift_seen_real=fidelity(real_after, real, INPUTS_TAXI, W["mu"], W["sd"]),
        mean_fare_network=round(float(Xp[:, 2].mean()), 2), mean_fare_edited=round(float(Xd[:, 2].mean()), 2),
        mean_fare_fit=round(float(fit["fare"].mean()), 2), mean_fare_fit_new_rates=round(float(repriced.mean()), 2))


def flights(info):
    W = np.load(os.path.join(WORK, "world_flights.npz"))
    airline = pd.read_parquet(os.path.join(WORK, "flights.parquet"), columns=["Reporting_Airline"]).Reporting_Airline.to_numpy()
    typ = np.where(np.isin(airline, REGIONAL), 1, np.where(np.isin(airline, ULTRA_LOW_COST), 2, 0))
    pre, X = W["pre"], W["X"]
    rows = rng.choice(pre, 200_000, replace=False)                 # 200,000 flights at random from the pre-drift year
    fit = pd.DataFrame(X[rows].astype(np.float64), columns=INPUTS_FLIGHTS)
    fit["weekday"] = fit["weekday"].round().astype(int)
    fit["airline_type"] = typ[rows]
    numeric = [c for c in INPUTS_FLIGHTS if c != "weekday"]
    table, edges = binned(fit, numeric)
    model = fit_network(table, STRUCTURE_FLIGHTS)

    # Drift: tune the airline-type table's factors until the generated types match the T-100 shares
    cats = model["values"]["airline_type"]
    target = np.array([TYPE_SHARES[c] for c in cats])
    f = np.ones(len(cats))
    for _ in range(10):
        s = sample(edit(model, "airline_type", f), 150_000, rng)["airline_type"]
        f = f * target / np.maximum(np.array([(s == c).mean() for c in cats]), 1e-6)
    gen_pre = decode(sample(model, 260_000, rng), numeric, edges)
    gen_drift = decode(sample(edit(model, "airline_type", f), 120_000, rng), numeric, edges)
    Xp = np.column_stack([gen_pre[c] for c in INPUTS_FLIGHTS]).astype(np.float32)
    Xd = np.column_stack([gen_drift[c] for c in INPUTS_FLIGHTS]).astype(np.float32)
    real = X[rng.choice(pre, 200_000, replace=False)]
    after = W["rows_real"][(W["week"][W["rows_real"]] >= 52) & (W["week"][W["rows_real"]] <= 63)]
    real_after = X[rng.choice(after, 200_000, replace=False)]
    world("flights_bn", Xp, Xd, W)
    shares = lambda t: {int(c): round(float((t == c).mean()), 4) for c in cats}
    info["flights"] = dict(
        type_shares_fit=shares(fit["airline_type"].to_numpy()), type_shares_network=shares(gen_pre["airline_type"]),
        type_shares_edited=shares(gen_drift["airline_type"]),
        drift_seen_network=fidelity(Xd, Xp, INPUTS_FLIGHTS, W["mu"], W["sd"]),
        drift_seen_real=fidelity(real_after, real, INPUTS_FLIGHTS, W["mu"], W["sd"]),
        fidelity_no_drift=fidelity(Xp, real, INPUTS_FLIGHTS, W["mu"], W["sd"]))


if __name__ == "__main__":
    info = {}
    taxi(info)
    print("taxi:", json.dumps(info["taxi"], indent=1), flush=True)
    flights(info)
    print("flights:", json.dumps(info["flights"], indent=1))
    json.dump(info, open(os.path.join(WORK, "bayesian_network.json"), "w"), indent=1)
