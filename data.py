"""Step 1. The two real-world datasets (paper, Methods: "Real-world drifts").

Every record gets the 11 inputs the detectors compare and its calendar week. Weeks run Monday to Sunday: weeks 0-51
are the pre-drift year and week 52 starts on the drift date.

Taxi     NYC yellow-taxi trips paid by card at the standard rate or the JFK flat fare (drift: new rates from 19 Dec
         2022). Streams use 20 Dec 2021 - 12 Mar 2023; the rest of 2023 is read and kept too, as in the original run,
         but never drawn. A TLC file holds about 3 million trips a month, so 100,000 are drawn from each month (from
         each side of the drift date in December 2022). A drawn trip stands for (trips kept that month) / 100,000
         trips, its day weight, so that draws within a week follow the real number of trips on each day. The pre-drift
         streams draw from a random half of the 2022 card trips (the pool); the other half was set aside for a model in
         an earlier version of the study and is used here only to fit the Bayesian network.
Flights  every scheduled domestic flight of the reporting airlines, 2 Jan 2017 - 25 Mar 2018 (drift: six more airlines
         report from 1 Jan 2018), and the T-100 counts of every airline's scheduled flights per route, Jan-Mar 2017.
Writes work/taxi.parquet, work/taxi_bn_fit.parquet, work/flights.parquet and work/t100_q1_2017.csv.
"""
import os

from settings import DATA, WORK
import airportsdata
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

INPUTS_TAXI = ["distance", "duration", "fare", "tolls", "passengers", "hour", "weekday", "pu_airport", "do_airport",
               "jfk_flat", "manhattan_core"]
INPUTS_FLIGHTS = ["dep_time", "arr_time", "duration", "distance", "weekday", "origin_size", "dest_size", "origin_lat",
                  "origin_lon", "dest_lat", "dest_lon"]
NEW_AIRLINES = ["9E", "MQ", "OH", "YV", "YX", "G4"]                     # report from 1 Jan 2018
OLD_AIRLINES = ["AA", "AS", "B6", "DL", "EV", "F9", "HA", "NK", "OO", "UA", "VX", "WN"]


def new_rates(fare, jfk):
    """The TLC fare change of 19 Dec 2022: metered $2.50 + $0.50 per unit -> $3.00 + $0.70; JFK flat fare $52 -> $70."""
    return np.where(jfk == 1, 70.0, 3.0 + 1.4 * (fare - 2.5))


# ---------------------------------------------------------------------------------------------------------- taxi
TAXI_WEEK0, TAXI_DRIFT = pd.Timestamp("2021-12-20"), pd.Timestamp("2022-12-19")    # both Mondays
COLS = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "passenger_count", "trip_distance", "ratecodeid",
        "pulocationid", "dolocationid", "payment_type", "fare_amount", "tolls_amount", "congestion_surcharge"]


def tlc_month(year, month, rng):
    """One TLC file: the trips kept by the filters, then 100,000 at random from each side of the drift date."""
    t = pq.read_table(os.path.join(DATA, "nyc_taxi", f"yellow_tripdata_{year}-{month:02d}.parquet"))
    d = t.rename_columns([c.lower() for c in t.column_names]).select(COLS).to_pandas()
    rows = len(d)
    pu = d.tpep_pickup_datetime
    d["duration_min"] = (d.tpep_dropoff_datetime - pu).dt.total_seconds() / 60
    keep = ((pu.dt.year == year) & (pu.dt.month == month) & d.duration_min.between(1, 180)
            & d.trip_distance.between(0.1, 60) & d.ratecodeid.isin([1, 2])        # 1 standard rate, 2 JFK flat fare
            & d.payment_type.isin([1, 2]) & d.passenger_count.between(1, 6)       # 1 card, 2 cash
            & (d.fare_amount > 0))
    d = d[keep]
    d["period"] = np.where(d.tpep_pickup_datetime < TAXI_DRIFT, "pre", "post")
    parts, counts = [], []
    for period in sorted(set(d.period)):                  # "post" before "pre", as in the original run
        g = d[d.period == period]
        n = min(100_000, len(g))
        parts.append(g.iloc[rng.choice(len(g), n, replace=False)])
        counts.append(dict(year=year, month=month, period=period, rows=rows, kept=len(g), sampled=n))
    return pd.concat(parts), counts


def taxi_inputs(t, fare=None):
    """The 11 inputs of each trip (all known when the trip [ends])."""
    ts = t.tpep_pickup_datetime
    return np.column_stack([
        t.trip_distance, t.duration_min, t.fare_amount if fare is None else fare, t.tolls_amount, t.passenger_count,
        ts.dt.hour, ts.dt.weekday,
        t.pulocationid.isin([132, 138]),        # picked up at an airport (JFK, LaGuardia)
        t.dolocationid.isin([1, 132, 138]),     # dropped at an airport (Newark, JFK, LaGuardia)
        t.ratecodeid == 2,                      # JFK flat fare
        t.congestion_surcharge > 0]).astype(np.float32)   # trip touches Manhattan below 96th St


def taxi():
    rng = np.random.default_rng(20261105)
    months, counts = [], []
    for year, month in [(y, m) for y in (2022, 2023) for m in range(1, 13)]:
        t, c = tlc_month(year, month, rng)
        months.append(t)
        counts += c
    trips = pd.concat(months, ignore_index=True)
    dec21, c = tlc_month(2021, 12, np.random.default_rng(20261111))
    counts += c
    kept = {(c["year"], c["month"], c["period"]): c["kept"] for c in counts}

    card = trips[trips.payment_type == 1]
    pre = card[(card.tpep_pickup_datetime.dt.year == 2022) & (card.period == "pre")]
    set_aside = np.random.default_rng(11).random(len(pre)) < 0.5        # half of the 2022 card trips (see above)
    pool, bn_fit = pre[~set_aside], pre[set_aside]
    dec21 = dec21[(dec21.payment_type == 1) & (dec21.tpep_pickup_datetime >= TAXI_WEEK0)]
    after = card[card.period == "post"]                                  # from 19 Dec 2022

    parts = []
    for name, t, factor in (("pool", pool, 2.0), ("dec21", dec21, 1.0), ("after", after, 1.0)):
        X = taxi_inputs(t)
        if name == "pool":
            fare_new = new_rates(t.fare_amount.to_numpy(float), (t.ratecodeid == 2).to_numpy())
        elif name == "dec21":
            # ORIGINAL RUN: December 2021 fares were repriced from their single-precision copy (last-digit rounding)
            fare_new = new_rates(X[:, 2].astype(float), X[:, 9])
        else:
            fare_new = X[:, 2]                    # after the drift the recorded fares are already at the new rates
        p = pd.DataFrame(X, columns=INPUTS_TAXI)
        p["fare_new_rates"] = fare_new.astype(np.float32)
        p["week"] = ((t.tpep_pickup_datetime - TAXI_WEEK0).dt.days // 7).to_numpy()
        ts = t.tpep_pickup_datetime
        k = [kept[(y, m, per)] for y, m, per in zip(ts.dt.year, ts.dt.month, t.period)]
        # day weight: trips a record stands for; the pool is half the card trips, so its records stand for twice as many
        p["day_weight"] = factor * np.array(k, float) / 100_000
        p["part"] = name
        parts.append(p)
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(os.path.join(WORK, "taxi.parquet"), index=False)
    pd.DataFrame(counts).to_csv(os.path.join(WORK, "taxi_counts.csv"), index=False)

    ts = bn_fit.tpep_pickup_datetime          # the set-aside half, for the Bayesian network (with exact values)
    pd.DataFrame({"distance": bn_fit.trip_distance.to_numpy(float), "duration": bn_fit.duration_min.to_numpy(float),
                  "fare": bn_fit.fare_amount.to_numpy(float), "tolls": bn_fit.tolls_amount.to_numpy(float),
                  "passengers": bn_fit.passenger_count.to_numpy().astype(int), "hour": ts.dt.hour.to_numpy(),
                  "weekday": ts.dt.weekday.to_numpy(), "pu_airport": bn_fit.pulocationid.isin([132, 138]).to_numpy().astype(int),
                  "do_airport": bn_fit.dolocationid.isin([1, 132, 138]).to_numpy().astype(int),
                  "jfk_flat": (bn_fit.ratecodeid == 2).to_numpy().astype(int),
                  "manhattan_core": (bn_fit.congestion_surcharge > 0).to_numpy().astype(int)}
                 ).to_parquet(os.path.join(WORK, "taxi_bn_fit.parquet"), index=False)
    pre_rows = out[out.part != "after"]
    per_week = pre_rows[pre_rows.week != 38].groupby("week").size()
    n12 = int((out[out.part == "after"].week <= 63).sum())
    print(f"taxi: {len(pool):,} pool trips and {len(dec21):,} from 20-31 Dec 2021 (median {per_week.median():,.0f} a week), "
          f"{n12:,} in the 12 weeks after the drift; {len(bn_fit):,} set aside")


# ------------------------------------------------------------------------------------------------------- flights
FLIGHTS_WEEK0 = pd.Timestamp("2017-01-02")       # Monday; week 52 starts on 1 Jan 2018
EXTRA_AIRPORTS = {"PBI": (26.6832, -80.0956), "ISN": (48.1779, -103.6424)}    # missing from airportsdata


def flights():
    files = [f"flights_{y}_{m}.csv.gz" for y, m in [(2017, m) for m in range(1, 13)] + [(2018, m) for m in (1, 2, 3)]]
    d = pd.concat([pd.read_csv(os.path.join(DATA, "bts_ontime", f), low_memory=False,
                               usecols=["FlightDate", "Reporting_Airline", "Origin", "Dest", "CRSDepTime", "CRSArrTime",
                                        "CRSElapsedTime", "Distance"],
                               dtype={"Reporting_Airline": str, "Origin": str, "Dest": str, "CRSDepTime": str,
                                      "CRSArrTime": str}) for f in files], ignore_index=True)
    d["FlightDate"] = pd.to_datetime(d.FlightDate)
    for c in ("CRSDepTime", "CRSArrTime"):                     # scheduled local clock times, hhmm
        d[c] = pd.to_numeric(d[c], errors="coerce").astype("float32")
    for c in ("CRSElapsedTime", "Distance"):
        d[c] = d[c].astype("float32")
    d["wk"] = ((d.FlightDate - FLIGHTS_WEEK0).dt.days // 7).astype(int)
    d = d[(d.wk >= 0) & (d.wk <= 63)].reset_index(drop=True)
    assert (d.groupby("wk").FlightDate.nunique().reindex(range(64)) == 7).all(), "every week needs all seven days"

    A = airportsdata.load("IATA")
    codes = pd.unique(pd.concat([d.Origin, d.Dest]))
    lat = pd.Series({c: (A[c]["lat"] if c in A else EXTRA_AIRPORTS.get(c, (np.nan, np.nan))[0]) for c in codes})
    lon = pd.Series({c: (A[c]["lon"] if c in A else EXTRA_AIRPORTS.get(c, (np.nan, np.nan))[1]) for c in codes})
    pre = d.wk <= 51
    n_dep, n_arr = d.Origin[pre].value_counts(), d.Dest[pre].value_counts()    # airport size: its pre-drift flights
    X = pd.DataFrame({
        "dep_time": (d.CRSDepTime // 100) + (d.CRSDepTime % 100) / 60,        # hours
        "arr_time": (d.CRSArrTime // 100) + (d.CRSArrTime % 100) / 60,
        "duration": d.CRSElapsedTime, "distance": d.Distance, "weekday": d.FlightDate.dt.weekday.astype(float),
        "origin_size": np.log10(1 + d.Origin.map(n_dep).fillna(0)), "dest_size": np.log10(1 + d.Dest.map(n_arr).fillna(0)),
        "origin_lat": d.Origin.map(lat), "origin_lon": d.Origin.map(lon), "dest_lat": d.Dest.map(lat),
        "dest_lon": d.Dest.map(lon)})
    ok = X.notna().all(axis=1) & (X.duration > 0) & (X.distance > 0)          # complete inputs
    out = pd.DataFrame(X[ok].to_numpy(np.float32), columns=INPUTS_FLIGHTS)
    for c in ("wk", "Reporting_Airline", "Origin", "Dest"):
        out[c] = d.loc[ok, c].to_numpy()
    out.to_parquet(os.path.join(WORK, "flights.parquet"), index=False)
    pre, post = out.wk <= 51, out.wk >= 52
    print(f"flights: {int(pre.sum()):,} in the pre-drift year ({out.Reporting_Airline[pre].nunique()} airlines), "
          f"{int(post.sum()):,} in the 12 weeks after ({out.Reporting_Airline[post].nunique()} airlines, "
          f"{100 * out.Reporting_Airline[post].isin(NEW_AIRLINES).mean():.1f}% by the new ones)")


def t100():
    """Scheduled passenger flights (class F) per airline and route, Jan-Mar 2017 (BTS T-100 domestic segment, all
    carriers): what was known about the new airlines a year before they had to report."""
    cols = ["year", "month", "origin", "origin_id", "origin_wac", "origin_city", "dest", "dest_id", "dest_wac",
            "dest_city", "carrier", "entity", "group", "distance", "cls", "ac_group", "ac_type", "ac_config",
            "dep_perf", "dep_sched", "payload", "seats", "pax", "freight", "mail", "ramp", "air", "f28"]
    t = pd.read_csv(os.path.join(DATA, "bts_t100", "dd.db28ds.wac.201701.201712.asc"), sep="|", header=None, names=cols,
                    dtype=str, encoding="latin-1")
    for c in ("month", "distance", "dep_perf", "dep_sched"):
        t[c] = pd.to_numeric(t[c])
    q = t[(t.cls == "F") & t.month.between(1, 3) & t.carrier.isin(NEW_AIRLINES + OLD_AIRLINES)]
    g = q.groupby(["carrier", "origin", "dest"], as_index=False).agg(
        dep=("dep_sched", "sum"), dep_perf=("dep_perf", "sum"), distance=("distance", "median"))
    g = g[g.dep > 0]
    g.to_csv(os.path.join(WORK, "t100_q1_2017.csv"), index=False)
    print(f"T-100: the new airlines flew {100 * g[g.carrier.isin(NEW_AIRLINES)].dep.sum() / g.dep.sum():.2f}% of the "
          f"{g.carrier.nunique()} airlines' scheduled flights in Jan-Mar 2017")


if __name__ == "__main__":
    os.makedirs(WORK, exist_ok=True)
    taxi()
    flights()
    t100()
