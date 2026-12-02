"""Forecast lab, round 3 (strict): same as round 2, but every weather input is the forecast as it stood
24 hours earlier (Open-Meteo Previous Runs API, "_previous_day1"), which is what the live model really sees.
Round 2: test upgrades against the current setup on the same past days.

Experiments (each adds to the one before):
  A  current setup: 6 cities, one weather source, 2 years of history
  B  + three weather models averaged (American GFS, European ECMWF, German ICON)
  C  + 20 weather points across all 11 pricing areas
  D  + one model per pricing area, added up for the state
  E  + about 4 years of history instead of 2

Backtest: retrain at the start of each month, forecast every day of that month, last 6 full months.
Scored only on hours where the grid operator's day-ahead forecast also exists, so the comparison is fair.
Nothing here touches the live forecast or its ledger.
"""
import io, json, os, sys, time, zipfile, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, holidays
from sklearn.ensemble import HistGradientBoostingRegressor

NY = "https://mis.nyiso.com/public/csv"
CACHE = "lab3_cache"; os.makedirs(CACHE, exist_ok=True)
LONG_START = pd.Timestamp("2023-01-01")
SHORT_START = pd.Timestamp("2024-12-01")
MID_START = pd.Timestamp("2024-01-01")   # day-ahead archive for most weather models starts here
DAY1 = "_previous_day1"
TEST_FROM, TEST_TO = pd.Timestamp("2026-06-01"), pd.Timestamp("2026-11-30")
ZONES = ["WEST", "GENESE", "CENTRL", "NORTH", "MHK VL", "CAPITL", "HUD VL", "MILLWD", "DUNWOD", "N.Y.C.", "LONGIL"]
ISO_COL = {"WEST": "West", "GENESE": "Genese", "CENTRL": "Centrl", "NORTH": "North", "MHK VL": "Mhk Vl", "CAPITL": "Capitl",
           "HUD VL": "Hud Vl", "MILLWD": "Millwd", "DUNWOD": "Dunwod", "N.Y.C.": "N.Y.C.", "LONGIL": "Longil"}
POINTS = {  # name: (lat, lon, zone)
    "buf": (42.89, -78.88, "WEST"), "jam": (42.10, -79.24, "WEST"), "roch": (43.16, -77.61, "GENESE"),
    "syr": (43.05, -76.15, "CENTRL"), "bing": (42.10, -75.91, "CENTRL"), "plat": (44.70, -73.45, "NORTH"),
    "utica": (43.10, -75.23, "MHK VL"), "alb": (42.65, -73.76, "CAPITL"), "sara": (43.08, -73.78, "CAPITL"),
    "pough": (41.70, -73.92, "HUD VL"), "wpl": (41.03, -73.76, "MILLWD"), "yonk": (40.93, -73.90, "DUNWOD"),
    "nyc": (40.71, -74.01, "N.Y.C."), "jfk": (40.64, -73.78, "N.Y.C."), "bronx": (40.84, -73.87, "N.Y.C."),
    "bk": (40.65, -73.95, "N.Y.C."), "si": (40.58, -74.15, "N.Y.C."),
    "li": (40.79, -73.10, "LONGIL"), "hemp": (40.71, -73.62, "LONGIL"), "river": (40.92, -72.66, "LONGIL"),
}
OLD6 = {"nyc": 0.36, "li": 0.14, "buf": 0.10, "roch": 0.07, "syr": 0.10, "alb": 0.23}   # today's live setup
OLD_VARS = ["temperature_2m", "apparent_temperature", "relative_humidity_2m", "cloud_cover",
            "shortwave_radiation", "precipitation", "snowfall", "wind_speed_10m"]
NEW_VARS = ["temperature_2m", "dew_point_2m", "cloud_cover", "shortwave_radiation", "wind_speed_10m", "precipitation"]
MODELS = ["gfs_seamless", "ecmwf_ifs025", "icon_seamless"]

def get(url, tries=8):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=300) as r: return r.read()
        except Exception as e:
            err = e; print("  retry", i, str(e)[:120], flush=True)
            time.sleep(70 if "429" in str(e) else 5)
    raise err

# ---------- 1. actual load by pricing area (NYISO integrated hourly) ----------
def pal_month(m):
    f = f"{CACHE}/pal_{m:%Y%m}.csv"
    if os.path.exists(f): return pd.read_csv(f)
    z = zipfile.ZipFile(io.BytesIO(get(f"{NY}/palIntegrated/{m:%Y%m%d}palIntegrated_csv.zip")))
    d = pd.concat([pd.read_csv(z.open(n)) for n in z.namelist()])
    d = d[["Time Stamp", "Name", "Integrated Load"]]; d.to_csv(f, index=False); return d
months = pd.date_range(LONG_START - pd.DateOffset(months=1), TEST_TO, freq="MS")
pal = pd.concat(ThreadPoolExecutor(6).map(pal_month, months))
pal["ts"] = pd.to_datetime(pal["Time Stamp"]); pal["date"] = pal.ts.dt.normalize(); pal["hour"] = pal.ts.dt.hour
act = pal.pivot_table(index=["date", "hour"], columns="Name", values="Integrated Load", aggfunc="mean").reset_index()
act = act[["date", "hour"] + ZONES]; act["STATE"] = act[ZONES].sum(axis=1)
print("actual rows", len(act), act.date.min().date(), act.date.max().date(), flush=True)

# ---------- 2. grid operator's day-ahead forecast, by area ----------
def isolf_month(m):
    f = f"{CACHE}/isolf_{m:%Y%m}.csv"
    if os.path.exists(f): return pd.read_csv(f)
    z = zipfile.ZipFile(io.BytesIO(get(f"{NY}/isolf/{m:%Y%m%d}isolf_csv.zip"))); out = []
    for n in z.namelist():
        df = pd.read_csv(z.open(n)); df["ts"] = pd.to_datetime(df["Time Stamp"])
        df = df[df.ts.dt.normalize() == pd.to_datetime(n[:8]) + pd.Timedelta(days=1)]
        out.append(df)
    d = pd.concat(out); d.to_csv(f, index=False); return d
iso = pd.concat(ThreadPoolExecutor(6).map(isolf_month, pd.date_range(TEST_FROM - pd.DateOffset(months=1), TEST_TO, freq="MS")))
iso["ts"] = pd.to_datetime(iso["ts"]); iso["date"] = iso.ts.dt.normalize(); iso["hour"] = iso.ts.dt.hour
iso = iso.rename(columns={v: f"iso_{k}" for k, v in ISO_COL.items()} | {"NYISO": "iso_STATE"})
iso = iso.groupby(["date", "hour"], as_index=False)[[c for c in iso.columns if c.startswith("iso_")]].mean()
print("operator forecast rows", len(iso), flush=True)

# ---------- 3. weather, as it was forecast at the time ----------
def om(names, variables, start, end, model=None):
    tag = f"{model or 'best'}_{'-'.join(names) if len(names) < 7 else str(len(names))+'pts'}_{len(variables)}v_{start:%Y%m%d}_{end:%Y%m%d}"
    f = f"{CACHE}/wx_{tag}.parquet"
    if os.path.exists(f): return pd.read_parquet(f)
    q = {"latitude": ",".join(str(POINTS[n][0]) for n in names), "longitude": ",".join(str(POINTS[n][1]) for n in names),
         "hourly": ",".join(v + DAY1 for v in variables), "timezone": "America/New_York", "start_date": f"{start:%Y-%m-%d}", "end_date": f"{end:%Y-%m-%d}"}
    if model: q["models"] = model
    j = json.loads(get("https://previous-runs-api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(q)))
    j = j if isinstance(j, list) else [j]; parts = []
    for n, loc in zip(names, j):
        h = pd.DataFrame(loc["hourly"]); h["ts"] = pd.to_datetime(h.pop("time"))
        h.columns = [(c.replace(f"_{model}", "") if model else c).replace(DAY1, "") for c in h.columns]
        h = h.rename(columns={v: f"{n}_{v}" for v in variables}); parts.append(h.set_index("ts"))
    w = pd.concat(parts, axis=1).reset_index(); w.to_parquet(f); print("  weather", tag, len(w), flush=True)
    time.sleep(45); return w
def chunks(a, b):
    out, s = [], a
    while s <= b:
        e = min(b, s + pd.DateOffset(years=1) - pd.Timedelta(days=1)); out.append((s, e)); s = e + pd.Timedelta(days=1)
    return out
def to_hourly(w):
    w["date"] = w.ts.dt.normalize(); w["hour"] = w.ts.dt.hour
    return w.drop(columns="ts").groupby(["date", "hour"], as_index=False).mean()
END = TEST_TO + pd.Timedelta(days=1)
Wold = to_hourly(pd.concat([om(list(OLD6), OLD_VARS, s, e) for s, e in chunks(SHORT_START, END)]))
per_model = []
for mdl in MODELS:
    per_model.append(to_hourly(pd.concat([om(list(POINTS), NEW_VARS, s, e, mdl) for s, e in chunks(LONG_START, END)])))
key = ["date", "hour"]; cols = [c for c in per_model[0].columns if c not in key]
stack = np.stack([pm.set_index(key).reindex(per_model[0].set_index(key).index)[cols].to_numpy(float) for pm in per_model])
Wnew = pd.DataFrame(np.nanmean(stack, axis=0), columns=cols, index=per_model[0].set_index(key).index).reset_index()
# how much the models disagree on temperature: a sign of an uncertain day
tcols = [f"{n}_temperature_2m" for n in POINTS]
spread = np.nanstd(np.stack([pm.set_index(key).reindex(Wnew.set_index(key).index)[tcols].to_numpy(float) for pm in per_model]), axis=0).mean(axis=1)
Wnew["temp_spread"] = spread
print("weather ready: old", Wold.shape, "new", Wnew.shape, "nulls new", int(Wnew[cols].isna().sum().sum()), flush=True)

# ---------- 4. NYC events (same as the live model) ----------
def ev_q(ds, where_extra=""):
    q = urllib.parse.urlencode({"$select": "date_trunc_ymd(start_date_time) as d, count(*) as n",
        "$where": f"start_date_time between '{LONG_START:%Y-%m-%d}T00:00:00' and '{END:%Y-%m-%d}T23:59:59'{where_extra}", "$group": "d", "$limit": "50000"})
    try: return pd.DataFrame(json.loads(get(f"https://data.cityofnewyork.us/resource/{ds}.json?{q}", tries=3)))
    except Exception as e: print("events miss", ds, e); return pd.DataFrame(columns=["d", "n"])
f = f"{CACHE}/events.csv"
if os.path.exists(f): ev = pd.read_csv(f, parse_dates=["date"])
else:
    E = pd.concat([ev_q("bkfu-528j"), ev_q("tvpp-9vvx")]); P = pd.concat([ev_q(d, " and (upper(event_name) like '%PARADE%' or upper(event_name) like '%MARATHON%')") for d in ("bkfu-528j", "tvpp-9vvx")])
    E["date"] = pd.to_datetime(E.d).dt.normalize(); P["date"] = pd.to_datetime(P.d).dt.normalize()
    ev = E.assign(n=E.n.astype(int)).groupby("date", as_index=False).n.max().rename(columns={"n": "ev_total"})
    ev = ev.merge(P.assign(n=P.n.astype(int)).groupby("date", as_index=False).n.max().rename(columns={"n": "ev_parade"}), on="date", how="outer").fillna(0)
    ev.to_csv(f, index=False)

# ---------- 5. features ----------
df = act.merge(Wnew, on=key, how="left").merge(ev, on="date", how="left").merge(iso, on=key, how="left")
df = df.sort_values(key).reset_index(drop=True)
for c in ["ev_total", "ev_parade"]: df[c] = df[c].fillna(0)
hol = holidays.country_holidays("US", subdiv="NY", years=range(2022, 2028)); hd = pd.to_datetime(list(hol.keys()))
df["dow"] = df.date.dt.day_of_week; df["month"] = df.date.dt.month; doy = df.date.dt.day_of_year
df["doy_s"] = np.sin(2*np.pi*doy/365.25); df["doy_c"] = np.cos(2*np.pi*doy/365.25)
df["holiday"] = df.date.isin(hd).astype(int)
df["near_holiday"] = (df.date.isin(hd - pd.Timedelta(days=1)) | df.date.isin(hd + pd.Timedelta(days=1))).astype(int)
df["xmas_week"] = (((df.month == 12) & (df.date.dt.day >= 24)) | ((df.month == 1) & (df.date.dt.day <= 1))).astype(int)
CAL = ["hour", "dow", "month", "doy_s", "doy_c", "holiday", "near_holiday", "xmas_week"]
share = act[act.date >= SHORT_START][ZONES].mean(); share = share / share.sum()
def derive(prefix, tcol):  # heating/cooling need and daily shape from a temperature column
    t = df[tcol]; out = {f"{prefix}_cdd": (t - 18).clip(lower=0), f"{prefix}_hdd": (18 - t).clip(lower=0)}
    out[f"{prefix}_tmax"] = df.groupby("date")[tcol].transform("max"); out[f"{prefix}_tmin"] = df.groupby("date")[tcol].transform("min")
    out[f"{prefix}_tprev"] = df.groupby("date")[tcol].transform("mean").shift(24)
    return pd.DataFrame(out)
# A: old 6 cities, best-match weather
# old weather is kept separate (same point names as the new weather), prefixed "old_"
Wo = Wold.set_index(key); Wn = Wnew.set_index(key); idx = pd.MultiIndex.from_frame(df[key])
for v in OLD_VARS: df[f"o6_{v}"] = (sum(Wo[f"{n}_{v}"] * w for n, w in OLD6.items())).reindex(idx).to_numpy()
OLD_W = [f"{n}_{v}" for n in OLD6 for v in OLD_VARS]
oldw = Wo[OLD_W].reindex(idx); oldw.columns = [f"old_{c}" for c in OLD_W]; df = pd.concat([df.reset_index(drop=True), oldw.reset_index(drop=True)], axis=1)
df = pd.concat([df, derive("o6", "o6_temperature_2m")], axis=1)
FEAT_A = [f"old_{c}" for c in OLD_W] + [f"o6_{v}" for v in OLD_VARS] + ["o6_cdd", "o6_hdd", "o6_tmax", "o6_tmin", "o6_tprev"]
# B: same 6 cities, three-model average
for v in NEW_VARS: df[f"m6_{v}"] = (sum(Wn[f"{n}_{v}"] * w for n, w in OLD6.items())).reindex(idx).to_numpy()
df = pd.concat([df, derive("m6", "m6_temperature_2m")], axis=1)
FEAT_B = [f"{n}_{v}" for n in OLD6 for v in NEW_VARS] + [f"m6_{v}" for v in NEW_VARS] + ["m6_cdd", "m6_hdd", "m6_tmax", "m6_tmin", "m6_tprev", "temp_spread"]
# C: 20 points, averaged into each pricing area, plus a state average weighted by each area's demand
ZW = {}
for z in ZONES:
    pts = [n for n, p in POINTS.items() if p[2] == z]; zk = z.replace(" ", "").replace(".", "")
    for v in NEW_VARS: df[f"z_{zk}_{v}"] = df[[f"{n}_{v}" for n in pts]].mean(axis=1)
    df = pd.concat([df, derive(f"z_{zk}", f"z_{zk}_temperature_2m")], axis=1)
    ZW[z] = [f"z_{zk}_{v}" for v in NEW_VARS] + [f"z_{zk}_{s}" for s in ("cdd", "hdd", "tmax", "tmin", "tprev")]
for v in NEW_VARS: df[f"zs_{v}"] = sum(df[f"z_{z.replace(' ', '').replace('.', '')}_{v}"] * share[z] for z in ZONES)
df = pd.concat([df, derive("zs", "zs_temperature_2m")], axis=1)
STATE_W = [f"zs_{v}" for v in NEW_VARS] + ["zs_cdd", "zs_hdd", "zs_tmax", "zs_tmin", "zs_tprev", "temp_spread"]
FEAT_C_STATE = STATE_W + [c for z in ZONES for c in ZW[z][:1] + ZW[z][6:8]]  # state weather + each area's temperature and heat/cool need
for t in ZONES + ["STATE"]:
    df[f"{t}_lag2"] = df[t].shift(48); df[f"{t}_lag7"] = df[t].shift(168); df[f"{t}_lag2dm"] = df.groupby("date")[t].transform("mean").shift(48)
LAGS = lambda t: [f"{t}_lag2", f"{t}_lag7", f"{t}_lag2dm"]
EVS = ["ev_total", "ev_parade"]

# ---------- 6. backtest ----------
test_months = pd.date_range(TEST_FROM, TEST_TO, freq="MS")
P = dict(max_iter=600, learning_rate=0.05, max_leaf_nodes=48, l2_regularization=1.0, random_state=0)
def bt(target, feats, start):
    out = []
    for m in test_months:
        tr = df[(df.date >= start) & (df.date < m) & df[f"{target}_lag7"].notna()]
        te = df[(df.date >= m) & (df.date < m + pd.DateOffset(months=1))]
        mdl = HistGradientBoostingRegressor(**P).fit(tr[feats], tr[target])
        out.append(pd.Series(mdl.predict(te[feats]), index=te.index))
    return pd.concat(out)
test = df[(df.date >= TEST_FROM) & (df.date <= TEST_TO)].copy()
def score(pred, target):
    t = test.assign(p=pred.reindex(test.index), a=test[target], o=test[f"iso_{target}"]).dropna(subset=["p", "a", "o"])
    mape = lambda c: float((abs(t[c] - t.a) / t.a).mean() * 100)
    d = t.groupby("date").agg(a=("a", "max"), p=("p", "max"), o=("o", "max"))
    peak = lambda c: float((abs(d[c] - d.a) / d.a).mean() * 100)
    daily = t.groupby("date").apply(lambda g: pd.Series({"p": (abs(g.p - g.a) / g.a).mean(), "o": (abs(g.o - g.a) / g.a).mean()}))
    return {"ours": round(mape("p"), 2), "operator": round(mape("o"), 2), "peak_ours": round(peak("p"), 2), "peak_operator": round(peak("o"), 2),
            "days_won": int((daily.p < daily.o).sum()), "days": int(len(daily)), "hours": int(len(t))}
R = {}
nyc_ev = lambda f: f + EVS
exps = {
    "A current setup": {"STATE": (CAL + FEAT_A + LAGS("STATE"), SHORT_START), "N.Y.C.": (nyc_ev(CAL + FEAT_A + LAGS("N.Y.C.")), SHORT_START)},
    "B + 3 weather models": {"STATE": (CAL + FEAT_B + LAGS("STATE"), SHORT_START), "N.Y.C.": (nyc_ev(CAL + FEAT_B + LAGS("N.Y.C.")), SHORT_START)},
    "C + 20 weather points": {"STATE": (CAL + FEAT_C_STATE + LAGS("STATE"), SHORT_START), "N.Y.C.": (nyc_ev(CAL + ZW["N.Y.C."] + STATE_W + LAGS("N.Y.C.")), SHORT_START)},
}
for name, spec in exps.items():
    R[name] = {}
    for tgt, (feats, start) in spec.items():
        R[name][tgt] = score(bt(tgt, feats, start), tgt); print(name, tgt, R[name][tgt], flush=True)
def zonal(start):
    preds = {}
    for z in ZONES:
        feats = CAL + ZW[z] + STATE_W + LAGS(z) + (EVS if z == "N.Y.C." else [])
        preds[z] = bt(z, feats, start); print("   area", z, "done", flush=True)
    return preds
for name, start in [("D + one model per area", SHORT_START), ("E + history from 2024", MID_START), ("F + history from 2023 (temperature only in 2023)", LONG_START)]:
    zp = zonal(start)
    R[name] = {"STATE": score(sum(zp[z] for z in ZONES), "STATE"), "N.Y.C.": score(zp["N.Y.C."], "N.Y.C.")}
    print(name, R[name], flush=True)
    if name.startswith("F") or name.startswith("E"):
        for z in ZONES: R[name][f"area {z}"] = score(zp[z], z)
json.dump({"weather": "day-ahead (previous_day1)", "test_from": str(TEST_FROM.date()), "test_to": str(TEST_TO.date()), "results": R}, open("lab3_results.json", "w"), indent=1)
print("RESULTS", json.dumps(R), flush=True)
