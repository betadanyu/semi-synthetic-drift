"""Step 2. What each stream type draws its weekly checks from (paper, Methods: "Stream types" and Table 1).

For each stream type: a set of records, each with a calendar week and a weight. A check of n samples for calendar week
w is n of the type's records from week w, drawn without replacement in proportion to their weights (simulate.py).
The real-world streams draw from the 12 weeks after the drift (weeks 52-63); the year-earlier control and the
recreations draw from the same calendar weeks a year earlier (weeks 0-11), with the drift added from what was known
before it. Only data from before the drift go into the recreations.

              Taxi                                          Flights
  real        trips after 19 Dec 2022                       flights after 1 Jan 2018
  earlier     trips a year earlier, unchanged               flights a year earlier, unchanged
  removed     trips after 19 Dec 2022, fares repriced       flights after 1 Jan 2018 by the 12 airlines that
              at the old rates                              already reported
  resample    trips a year earlier, higher fares drawn      flights a year earlier, flights on the new airlines'
              more often                                    routes drawn more often
  rule        trips a year earlier, fares repriced at       flights a year earlier (81.5%) and composed new-airline
              the new rates                                 flights (18.5%)
The rule-based and resampled recreations without seasonality draw from the whole pre-drift year instead, every week
carrying the same total weight.
Writes work/world_taxi.npz and work/world_flights.npz.
"""
import datetime
import os
import zoneinfo

from settings import WORK
import airportsdata
import numpy as np
import pandas as pd

from data import EXTRA_AIRPORTS, INPUTS_FLIGHTS, INPUTS_TAXI, NEW_AIRLINES
from detectors import standardisation

FARE, JFK = INPUTS_TAXI.index("fare"), INPUTS_TAXI.index("jfk_flat")


def save_world(name, X, week, day_weight, pre, std, skip_weeks, types, noseason, X_edited=None):
    """types: {name: (rows, offset, weights, edited)}; a check for calendar week w draws from the rows whose week minus
    the offset is w (offset 52 for records after the drift). noseason: {name: (rows, weights, edited)}."""
    out = dict(X=X, week=week, day_weight=day_weight, pre=pre, mu=std[0], sd=std[1], sigma=std[2],
               skip_weeks=np.array(skip_weeks, int), eval_start=40)
    if X_edited is not None:
        out["X_edited"] = X_edited
    for k, (rows, offset, w, edited) in types.items():
        out.update({f"rows_{k}": rows, f"offset_{k}": offset, f"weight_{k}": w, f"edited_{k}": edited})
    for k, (rows, w, edited) in noseason.items():
        out.update({f"ns_rows_{k}": rows, f"ns_weight_{k}": w, f"ns_edited_{k}": edited})
    np.savez(os.path.join(WORK, f"world_{name}.npz"), **out)


def whole_year(pre, week, day_weight, n, skip):
    """Weights over the whole pre-drift year: every week the same total, within a week in proportion to day weights."""
    base = np.zeros(n)
    for w in range(52):
        if w not in skip:
            idx = pre[week[pre] == w]
            base[idx] = day_weight[idx] / day_weight[idx].sum()
    return base


# ---------------------------------------------------------------------------------------------------------- taxi
def taxi():
    t = pd.read_parquet(os.path.join(WORK, "taxi.parquet"))
    X, week, dw = t[INPUTS_TAXI].to_numpy(np.float32), t.week.to_numpy(), t.day_weight.to_numpy()
    X_new = X.copy()
    X_new[:, FARE] = t.fare_new_rates.to_numpy(np.float32)        # pre-drift trips at the new rates
    pool, dec21 = np.flatnonzero(t.part == "pool"), np.flatnonzero(t.part == "dec21")
    pre, after = np.flatnonzero(t.part != "after"), np.flatnonzero(t.part == "after")
    SKIP = [38]   # 12-18 Sep 2022: the TLC records stop on the 17th, so the week is left out of the year (all streams)

    # Resample: "drawn with higher fares more likely, so that the mean fare matches the updated rates". Weight
    # exp(b z) for the standardised fare z, with b found by bisection so that the weighted mean fare of the pool equals
    # its mean fare at the new rates; December 2021 trips get the same function of their fare.
    fare = X[pool, FARE].astype(np.float64)
    target = X_new[pool, FARE].astype(np.float64).mean()
    fm, fs = fare.mean(), fare.std()
    z = (fare - fm) / fs
    lo, hi = 0.0, 10.0
    for _ in range(80):
        b = (lo + hi) / 2
        w = np.exp(b * z - (b * z).max())
        lo, hi = (b, hi) if (w * fare).sum() / w.sum() < target else (lo, b)
    top = (b * z).max()
    tilt = np.zeros(len(X))
    tilt[pool] = np.exp(b * z - top)
    tilt[dec21] = np.exp(b * (X[dec21, FARE].astype(np.float64) - fm) / fs - top)

    # No seasonality: whole-year weights (rule-based: as they are; resample: times the fare weights)
    # ORIGINAL RUN: normalised over the original's taxi table, i.e. before the drift-removed copies are appended below
    base = whole_year(pre, week, dw, len(X), SKIP)
    base /= base.sum()

    # Drift removed: the real trips of the 12 weeks after the drift with every fare repriced at the old rates (the exact
    # inverse of the new rates), appended as new records.
    sel = after[(week[after] >= 52) & (week[after] <= 63)]
    U = X[sel].astype(np.float64)
    jfk = U[:, JFK] == 1
    U[~jfk, FARE] = 2.50 + (U[~jfk, FARE] - 3.00) / 1.4
    U[jfk, FARE] = np.where(U[jfk, FARE] == 70, 52, U[jfk, FARE])
    removed = np.arange(len(X), len(X) + len(sel))
    X, X_new = np.r_[X, U.astype(np.float32)], np.r_[X_new, U.astype(np.float32)]
    week, dw = np.r_[week, week[sel]], np.r_[dw, dw[sel]]
    tilt, base = np.r_[tilt, np.zeros(len(sel))], np.r_[base, np.zeros(len(sel))]

    types = {"real": (after, 52, dw[after], False),
             "earlier": (pre, 0, dw[pre], False),
             "removed": (removed, 52, dw[removed], False),
             "resample": (pre, 0, (dw * tilt)[pre], False),
             "rule": (pre, 0, dw[pre], True)}                            # True: draw from the repriced copies
    noseason = {"rule": (pre, base[pre], True), "resample": (pre, (tilt * base)[pre], False)}
    # ORIGINAL RUN: the pool's inputs stored column by column, as in the original, so its sums round the same way
    std = standardisation(np.asfortranarray(X[pool]), "taxi_real")
    save_world("taxi", X, week, dw, pre, std, SKIP, types, noseason, X_new)
    print(f"taxi: resampling exponent {b:.4f}; mean fare of the pool {fare.mean():.2f}, at the new rates {target:.2f}; "
          f"{len(sel):,} drift-removed trips")


# ------------------------------------------------------------------------------------------------------- flights
NEW = NEW_AIRLINES
REGIONAL, ULTRA_LOW_COST = ["OO", "EV", "9E", "MQ", "OH", "YV", "YX"], ["F9", "NK", "G4"]    # airline types 1 and 2
TYPE_NEW = {a: (2 if a in ULTRA_LOW_COST else 1) for a in NEW}
EXTRA_TZ = {"PBI": "America/New_York", "ISN": "America/Chicago"}
POOL = 40_000        # composed flights per week: the new airlines' T-100 share of a 40,000-flight week


def groups(mask, keys):
    """Indices of the records in mask, grouped by the values of keys: {(key values): indices}."""
    idx = np.flatnonzero(mask)
    df = pd.DataFrame({f"k{i}": k[idx] for i, k in enumerate(keys)})
    df["i"] = idx
    return {k: g.i.to_numpy() for k, g in df.groupby([f"k{i}" for i in range(len(keys))])}


def flights():
    d = pd.read_parquet(os.path.join(WORK, "flights.parquet"))
    X, wk = d[INPUTS_FLIGHTS].to_numpy(np.float32), d.wk.to_numpy()
    n0 = len(X)
    route, origin = (d.Origin + "-" + d.Dest).to_numpy(), d.Origin.to_numpy()
    airline = d.Reporting_Airline.to_numpy()
    typ = np.where(np.isin(airline, REGIONAL), 1, np.where(np.isin(airline, ULTRA_LOW_COST), 2, 0))   # 0 other
    pre, early, post = wk <= 51, wk <= 11, wk >= 52
    circ, dw = np.flatnonzero(pre), np.ones(n0)

    # What was known: the T-100 counts of Jan-Mar 2017 (data.py). The new airlines' share of the 18 airlines' scheduled
    # flights, each new airline's share among them, and each one's routes with how often it flew them.
    T = pd.read_csv(os.path.join(WORK, "t100_q1_2017.csv"), dtype={"carrier": str, "origin": str, "dest": str})
    p_new = T[T.carrier.isin(NEW)].dep.sum() / T.dep.sum()
    # The airports kept here, and the route distances below, come from all on-time records, including the 12 weeks
    # after the drift, not only the pre-drift year.
    codes = pd.unique(pd.concat([d.Origin, d.Dest]))
    Tn = T[T.carrier.isin(NEW) & T.origin.isin(codes) & T.dest.isin(codes)].copy()
    Tn["route"] = Tn.origin + "-" + Tn.dest
    a_share = Tn.groupby("carrier").dep.sum().reindex(NEW) / Tn.dep.sum()
    r_share = {a: Tn[Tn.carrier == a].groupby("route").dep.sum() / Tn[Tn.carrier == a].dep.sum() for a in NEW}
    r_cum = {a: (r_share[a].cumsum().to_numpy(), r_share[a].index.to_numpy()) for a in NEW}
    r_all = Tn.groupby("route").dep.sum() / Tn.dep.sum()
    t_dist = Tn.groupby("route").distance.median()
    r_dist = d.groupby(route).distance.median()                                       # on-time records' distance
    r_dist = pd.concat([r_dist, t_dist[~t_dist.index.isin(r_dist.index)]])           # else T-100's
    print(f"flights: the new airlines' T-100 share {100 * p_new:.2f}%; "
          f"{100 * (1 - Tn.dep.sum() / T[T.carrier.isin(NEW)].dep.sum()):.2f}% of their flights dropped (airports never "
          "in the on-time records)")

    A = airportsdata.load("IATA")
    lat = {c: (A[c]["lat"] if c in A else EXTRA_AIRPORTS[c][0]) for c in codes}
    lon = {c: (A[c]["lon"] if c in A else EXTRA_AIRPORTS[c][1]) for c in codes}
    tz = {c: zoneinfo.ZoneInfo(A[c]["tz"] if c in A else EXTRA_TZ[c]) for c in codes}
    size_o = pd.Series(X[:, 5], index=d.Origin).groupby(level=0).first().to_dict()
    size_d = pd.Series(X[:, 6], index=d.Dest).groupby(level=0).first().to_dict()

    def compose(airlines, rng, copy_from, build_from, dist, weekday_p, day):
        """Composed new-airline flights ("airline and route from the T-100 counts and their other inputs from similar
        flights by reporting airlines"). For each airline drawn, a route from its T-100 route shares. Weekday, departure
        and arrival time and duration: copied together from one real flight on that route (the first non-empty group of
        copy_from); for a route the reporting airlines never flew, built: departure time from a flight of the same
        airline type at that airport (build_from), duration from one of the 50 flights of that type nearest in
        distance, weekday from that type's weekday mix, arrival = departure + duration + the time-zone difference.
        Distance is the route's; airport size and location as for every record."""
        out = np.zeros((len(airlines), 11), np.float32)
        built = np.zeros(len(airlines), bool)
        for j, a in enumerate(airlines):
            t = TYPE_NEW[a]
            cum, names = r_cum[a]
            r = names[min(np.searchsorted(cum, rng.random() * cum[-1], side="right"), len(names) - 1)]
            o, de = r.split("-")
            src = next((s for s in copy_from(r, t) if s is not None), None)
            if src is not None:
                i = src[rng.integers(len(src))]
                out[j, [0, 1, 2, 4]] = X[i, [0, 1, 2, 4]]
            else:
                built[j] = True
                s2 = next(s for s in build_from(o, t) if s is not None)
                dep = X[s2[rng.integers(len(s2))], 0]
                v, ii = dist[t]
                k = np.searchsorted(v, r_dist[r])
                dur = X[ii[rng.integers(max(0, k - 25), min(len(v), k + 25))], 2]
                when = day()
                out[j, 0], out[j, 2] = dep, dur
                out[j, 1] = (dep + dur / 60 + (tz[de].utcoffset(when) - tz[o].utcoffset(when)).total_seconds() / 3600) % 24
                out[j, 4] = rng.choice(7, p=weekday_p(t))
            out[j, 3] = r_dist[r]
            out[j, 5], out[j, 6] = size_o.get(o, 0.0), size_d.get(de, 0.0)
            out[j, 7], out[j, 8], out[j, 9], out[j, 10] = lat[o], lon[o], lat[de], lon[de]
        return out, built

    # Rule-based, with seasonality: in each week a year earlier, P_NEW of the draws are composed flights
    g_rwt, g_rw = groups(early, [route, wk, typ]), groups(early, [route, wk])
    g_rt, g_r, g_rpre = groups(early, [route, typ]), groups(early, [route]), groups(pre, [route])
    g_ot, g_o, g_t = groups(early, [origin, typ]), groups(early, [origin]), groups(early, [typ])
    # Many flights share a distance, and numpy's default sort can order equal values differently on different
    # computers, so built flights can borrow different durations; the flights rule-based results can then differ from
    # the published ones by a few alarms in 36,000 checks. np.argsort(v, kind="stable") would give the same flights on
    # every computer (below, too), but would not match the published run.
    dist = {}
    for t in (1, 2):
        v, i = X[g_t[(t,)], 3], g_t[(t,)]
        o = np.argsort(v)
        dist[t] = (v[o], i[o])
    wd = {(t, w): np.bincount(X[g_t[(t,)], 4][wk[g_t[(t,)]] == w].astype(int), minlength=7) / (wk[g_t[(t,)]] == w).sum()
          for t in (1, 2) for w in range(12)}
    m_new = int(round(p_new * POOL))
    rng = np.random.default_rng(20261118)
    composed, built = [], []
    for w in range(12):
        Xw, bw = compose(rng.choice(NEW, m_new, p=a_share.to_numpy()), rng,
                         lambda r, t: (g_rwt.get((r, w, t)), g_rw.get((r, w)), g_rt.get((r, t)), g_r.get((r,)), g_rpre.get((r,))),
                         lambda o, t: (g_ot.get((o, t)), g_o.get((o,)), g_t[(t,)]), dist, lambda t: wd[(t, w)],
                         lambda: datetime.datetime(2018, 1, 3) + datetime.timedelta(days=7 * w))
        composed.append(Xw)
        built.append(bw)
    Xn = np.concatenate(composed)
    print(f"  composed {m_new:,} new-airline flights a week; {100 * np.concatenate(built).mean():.1f}% on routes never flown "
          "by the reporting airlines")

    # Rule-based, without seasonality: composed flights for the whole year (12 x m_new), from the whole pre-drift year
    gy_rt, gy_r = groups(pre, [route, typ]), groups(pre, [route])
    gy_ot, gy_o, gy_t = groups(pre, [origin, typ]), groups(pre, [origin]), groups(pre, [typ])
    dist_y = {}
    for t in (1, 2):
        v, i = X[gy_t[(t,)], 3], gy_t[(t,)]
        o = np.argsort(v)
        dist_y[t] = (v[o], i[o])
    wd_y = {t: np.bincount(X[gy_t[(t,)], 4].astype(int), minlength=7) / len(gy_t[(t,)]) for t in (1, 2)}
    rng_y = np.random.default_rng(20261119)
    Y, _ = compose(rng_y.choice(NEW, 12 * m_new, p=a_share.to_numpy()), rng_y,
                   lambda r, t: (gy_rt.get((r, t)), gy_r.get((r,))),
                   lambda o, t: (gy_ot.get((o, t)), gy_o.get((o,)), gy_t[(t,)]), dist_y, lambda t: wd_y[t],
                   lambda: datetime.datetime(2017, 1, 4) + datetime.timedelta(days=7 * int(rng_y.integers(52))))

    # Resample: "18.5% of samples are flights by the original 12 airlines on the new airlines' routes, weighted by T-100
    # proportion, and the rest are any flight of that week". In each week a year earlier, a flight's weight is
    # (1 - P_NEW) / (flights that week) + P_NEW x (its route's T-100 share among the routes flown that week)
    #                                            / (flights on its route that week).
    w_res = np.ones(n0)
    for w in range(12):
        idx = np.flatnonzero(wk == w)
        rw = pd.Series(route[idx])
        cnt = rw.value_counts()
        q = r_all.reindex(cnt.index).dropna()
        q = q / q.sum()
        w_res[idx] = (1 - p_new) / len(idx) + p_new * rw.map(q / cnt.reindex(q.index)).fillna(0.0).to_numpy()

    # Rule-based weights: in each week, the real flights share 1 - P_NEW equally, the composed flights P_NEW equally
    new_rows = np.arange(n0, n0 + len(Xn))
    new_wk = np.repeat(np.arange(12), m_new)
    w_mix = np.zeros(n0 + len(Xn))
    for w in range(12):
        w_mix[circ[wk[circ] == w]] = (1 - p_new) / dw[circ[wk[circ] == w]].sum()
        w_mix[new_rows[new_wk == w]] = p_new / m_new
    early_rows = circ[wk[circ] <= 11]

    # Without seasonality: the same designs over the whole pre-drift year
    base = whole_year(circ, wk, dw, n0, set())
    base /= base.sum()
    rc = pd.Series(route[circ])
    totw = pd.Series(base[circ]).groupby(rc.to_numpy()).sum()
    q = r_all.reindex(totw.index).dropna()
    q = q / q.sum()
    wy_res = (1 - p_new) * base
    wy_res[circ] += p_new * rc.map(q / totw.reindex(q.index)).fillna(0.0).to_numpy() * base[circ]
    y_rows = np.arange(n0 + len(Xn), n0 + len(Xn) + len(Y))

    after, after_old = np.flatnonzero(post), np.flatnonzero(post & ~np.isin(airline, NEW))
    Xall = np.r_[X, Xn, Y]
    week = np.r_[wk, new_wk, np.zeros(len(Y), int)]
    dw_all = np.ones(len(Xall))
    types = {"real": (after, 52, dw_all[after], False),
             "earlier": (circ, 0, dw_all[circ], False),
             "removed": (after_old, 52, dw_all[after_old], False),
             "resample": (circ, 0, w_res[circ], False),
             "rule": (np.r_[early_rows, new_rows], 0, w_mix[np.r_[early_rows, new_rows]], False)}
    noseason = {"resample": (circ, wy_res[circ], False),
                "rule": (np.r_[circ, y_rows], np.r_[(1 - p_new) * base[circ], np.full(len(Y), p_new / len(Y))], False)}
    save_world("flights", Xall, week, dw_all, circ, standardisation(X[circ], "flights"), [], types, noseason)


if __name__ == "__main__":
    taxi()
    flights()
