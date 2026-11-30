"""Forecast lab: build a day-ahead hourly demand model for NY State and NYC, and backtest it.

Inputs, all public:
  - Grid Pulse data (NYISO hourly integrated load, statewide and NYC, rooftop solar estimate)
  - NYISO's own day-ahead load forecast (isolf), as the benchmark to beat
  - Open-Meteo historical forecasts (what the weather forecast said, not what happened) for 6 cities
  - NYC permitted events (parades, street events) per day
  - US/NY holidays
"""
import io, json, sys, zipfile, urllib.request, urllib.parse, datetime as dt
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, holidays
from sklearn.ensemble import HistGradientBoostingRegressor

SITE = "https://ny-grid-daily.vercel.app"
NY = "https://mis.nyiso.com/public/csv"
CITIES = {  # name: (lat, lon, weight ~ share of state demand)
    "nyc": (40.71, -74.01, 0.36), "li": (40.79, -73.10, 0.14), "west": (42.89, -78.88, 0.10),
    "roch": (43.16, -77.61, 0.07), "syr": (43.05, -76.15, 0.10), "alb": (42.65, -73.76, 0.23),
}
WVARS = ["temperature_2m", "apparent_temperature", "relative_humidity_2m", "cloud_cover",
         "shortwave_radiation", "precipitation", "snowfall", "wind_speed_10m"]

import time, os
def get(url, tries=6):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r: return r.read()
        except Exception as e:
            err = e
            time.sleep(15 * (i + 1) if "429" in str(e) else 2)
    raise err

# ---------- 1. grid history from the site ----------
LOCAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public", "data")
def site_json(name):
    f = os.path.join(LOCAL, name)
    return json.load(open(f)) if os.path.exists(f) else json.loads(get(f"{SITE}/data/{name}"))
index = site_json("index.json")
series = index["series"]; days = [d["d"] for d in index["days"]]
months = sorted({d[:7] for d in days})
rows = []
for m, obj in zip(months, ThreadPoolExecutor(8).map(lambda m: site_json(f"{m}.json"), months)):
    for d, H in obj.items():
        for h, r in enumerate(H):
            rows.append({"date": d, "hour": h, "load": r[series.index("load")], "nyc": r[series.index("nyc")], "btm": r[series.index("solar")]})
grid = pd.DataFrame(rows)
grid["date"] = pd.to_datetime(grid["date"])
print("grid rows", len(grid), grid.date.min().date(), grid.date.max().date(), flush=True)
START, END = grid.date.min(), grid.date.max()

# ---------- 2. NYISO's day-ahead forecast (issued the day before) ----------
def isolf_month(m):
    out = {}
    try:
        z = zipfile.ZipFile(io.BytesIO(get(f"{NY}/isolf/{m.strftime('%Y%m%d')}isolf_csv.zip")))
        for n in z.namelist(): out[n[:8]] = z.read(n).decode()
    except Exception as e: print("isolf zip miss", m, e)
    return out
mstarts = pd.date_range(START - pd.Timedelta(days=31), END, freq="MS")
files = {}
for part in ThreadPoolExecutor(6).map(isolf_month, mstarts): files.update(part)
fc = []
for issue, text in files.items():
    issue_d = pd.to_datetime(issue)
    df = pd.read_csv(io.StringIO(text))
    df["ts"] = pd.to_datetime(df["Time Stamp"])
    tgt = df[df.ts.dt.normalize() == issue_d + pd.Timedelta(days=1)]
    for _, r in tgt.iterrows():
        fc.append({"date": r.ts.normalize(), "hour": r.ts.hour, "iso_load": r["NYISO"], "iso_nyc": r["N.Y.C."]})
iso = pd.DataFrame(fc).groupby(["date", "hour"], as_index=False).mean()
print("iso forecast rows", len(iso), flush=True)

# ---------- 3. weather, as forecast at the time ----------
def weather(city):
    lat, lon, _ = CITIES[city]
    q = urllib.parse.urlencode({"latitude": lat, "longitude": lon, "start_date": START.strftime("%Y-%m-%d"),
        "end_date": END.strftime("%Y-%m-%d"), "hourly": ",".join(WVARS), "timezone": "America/New_York"})
    j = json.loads(get(f"https://historical-forecast-api.open-meteo.com/v1/forecast?{q}"))
    w = pd.DataFrame(j["hourly"]); w["ts"] = pd.to_datetime(w.pop("time"))
    w = w.groupby("ts", as_index=False).mean()
    w.columns = ["ts"] + [f"{city}_{c}" for c in w.columns[1:]]
    return w
if os.path.exists("weather_cache.csv"):
    W = pd.read_csv("weather_cache.csv", parse_dates=["date"])
else:
    W = None
    for c in CITIES:
        w = weather(c); time.sleep(3)
        W = w if W is None else W.merge(w, on="ts", how="outer")
    W["date"] = W.ts.dt.normalize(); W["hour"] = W.ts.dt.hour; W = W.drop(columns="ts").groupby(["date","hour"], as_index=False).mean()
    W.to_csv("weather_cache.csv", index=False)
for v in WVARS:
    W[f"st_{v}"] = sum(W[f"{c}_{v}"] * CITIES[c][2] for c in CITIES)
print("weather rows", len(W), "nulls", int(W.isna().sum().sum()), flush=True)

# ---------- 4. NYC permitted events per day ----------
def events(ds):
    q = urllib.parse.urlencode({"$select": "date_trunc_ymd(start_date_time) as d, event_type, count(*) as n",
        "$where": f"start_date_time between '{START.strftime('%Y-%m-%d')}T00:00:00' and '{(END+pd.Timedelta(days=2)).strftime('%Y-%m-%d')}T00:00:00'",
        "$group": "d, event_type", "$limit": "50000"})
    try: return pd.DataFrame(json.loads(get(f"https://data.cityofnewyork.us/resource/{ds}.json?{q}")))
    except Exception as e: print("events miss", ds, e); return pd.DataFrame()
E = pd.concat([events("bkfu-528j"), events("tvpp-9vvx")], ignore_index=True)
def parades(ds):
    q = urllib.parse.urlencode({"$select": "date_trunc_ymd(start_date_time) as d, count(*) as n",
        "$where": f"start_date_time between '{START.strftime('%Y-%m-%d')}T00:00:00' and '{(END+pd.Timedelta(days=2)).strftime('%Y-%m-%d')}T00:00:00' and (upper(event_name) like '%PARADE%' or upper(event_name) like '%MARATHON%')",
        "$group": "d", "$limit": "50000"})
    try: return pd.DataFrame(json.loads(get(f"https://data.cityofnewyork.us/resource/{ds}.json?{q}")))
    except Exception as e: print("parade miss", ds, e); return pd.DataFrame()
P = pd.concat([parades("bkfu-528j"), parades("tvpp-9vvx")], ignore_index=True)
if len(E):
    E["date"] = pd.to_datetime(E["d"]).dt.normalize(); E["n"] = E["n"].astype(int)
    print("event types", E.groupby("event_type").n.sum().sort_values(ascending=False).head(8).to_dict(), flush=True)
    E = E.groupby(["date", "event_type"], as_index=False).n.max()
    ev = E.pivot_table(index="date", columns="event_type", values="n", aggfunc="sum").fillna(0)
    ev = pd.DataFrame({"ev_total": ev.sum(axis=1), "ev_parade": ev.filter(regex="(?i)parade").sum(axis=1),
                       "ev_street": ev.filter(regex="(?i)street|festival|fair").sum(axis=1)}).reset_index()
    if len(P):
        P["date"] = pd.to_datetime(P["d"]).dt.normalize(); P["n"] = P["n"].astype(int)
        P = P.groupby("date", as_index=False).n.max().rename(columns={"n": "ev_parade_name"})
        ev = ev.drop(columns="ev_parade").merge(P.rename(columns={"ev_parade_name": "ev_parade"}), on="date", how="left")
        print("parade days", int((ev.ev_parade.fillna(0) > 0).sum()), flush=True)
else:
    ev = pd.DataFrame(columns=["date", "ev_total", "ev_parade", "ev_street"])
print("event days", len(ev), flush=True)

# ---------- 5. features ----------
df = grid.merge(W, on=["date", "hour"], how="left").merge(iso, on=["date", "hour"], how="left").merge(ev, on="date", how="left")
for c in ["ev_total", "ev_parade", "ev_street"]: df[c] = df[c].fillna(0).astype(float)
hol = holidays.country_holidays("US", subdiv="NY", years=range(START.year, END.year + 2))
hd = pd.to_datetime(list(hol.keys()))
df["dow"] = df.date.dt.day_of_week; df["month"] = df.date.dt.month; df["doy"] = df.date.dt.day_of_year
df["doy_s"] = np.sin(2*np.pi*df.doy/365.25); df["doy_c"] = np.cos(2*np.pi*df.doy/365.25)
df["holiday"] = df.date.isin(hd).astype(int)
df["near_holiday"] = (df.date.isin(hd - pd.Timedelta(days=1)) | df.date.isin(hd + pd.Timedelta(days=1))).astype(int)
df["xmas_week"] = ((df.month == 12) & (df.date.dt.day >= 24) | (df.month == 1) & (df.date.dt.day <= 1)).astype(int)
df = df.sort_values(["date", "hour"]).reset_index(drop=True)
t = df["st_temperature_2m"]
df["cdd"] = (t - 18).clip(lower=0); df["hdd"] = (18 - t).clip(lower=0)
df["temp_day_max"] = df.groupby("date")["st_temperature_2m"].transform("max")
df["temp_day_min"] = df.groupby("date")["st_temperature_2m"].transform("min")
df["temp_prev_day_mean"] = df.groupby("date")["st_temperature_2m"].transform("mean").shift(24)
# lags known when we forecast tomorrow in the morning: the last full day is 2 days before the target
for tgt in ["load", "nyc"]:
    df[f"{tgt}_lag2"] = df[tgt].shift(48); df[f"{tgt}_lag7"] = df[tgt].shift(168)
    df[f"{tgt}_lag2_daymean"] = df.groupby("date")[tgt].transform("mean").shift(48)

WEATHER = [f"{c}_{v}" for c in list(CITIES) + ["st"] for v in WVARS] + ["cdd", "hdd", "temp_day_max", "temp_day_min", "temp_prev_day_mean"]
CAL = ["hour", "dow", "month", "doy_s", "doy_c", "holiday", "near_holiday", "xmas_week"]
EVENTS = ["ev_total", "ev_parade", "ev_street"]
def lags(tgt): return [f"{tgt}_lag2", f"{tgt}_lag7", f"{tgt}_lag2_daymean"]

# ---------- 6. backtest: retrain monthly, test on the last 6 months ----------
test_months = pd.date_range(END - pd.DateOffset(months=6), END, freq="MS")
def backtest(tgt, feats, label):
    preds = []
    for m in test_months:
        tr = df[(df.date < m) & df[f"{tgt}_lag7"].notna()]
        te = df[(df.date >= m) & (df.date < m + pd.DateOffset(months=1))]
        if not len(te): continue
        mdl = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=48, l2_regularization=1.0, random_state=0)
        mdl.fit(tr[feats], tr[tgt])
        preds.append(pd.DataFrame({"date": te.date, "hour": te.hour, "actual": te[tgt], "pred": mdl.predict(te[feats])}))
    p = pd.concat(preds)
    return p
def score(p, col="pred"):
    p = p.dropna(subset=[col, "actual"])
    mape = (abs(p[col] - p.actual) / p.actual).mean() * 100
    dp = p.groupby("date").agg(a=("actual", "max"), f=(col, "max"))
    peak = (abs(dp.f - dp.a) / dp.a).mean() * 100
    return round(mape, 2), round(peak, 2), len(p)

results, BT = {}, {}
CFG = json.load(open("model_config.json"))
FINAL = "--final" in sys.argv   # only run the chosen setup, to seed the site
def chosen(tgt): return CAL + WEATHER + (EVENTS if CFG["use_events"].get(tgt) else []) + lags(tgt)
for tgt, isocol in [("load", "iso_load"), ("nyc", "iso_nyc")]:
    full = CAL + WEATHER + EVENTS + lags(tgt)
    configs = {"full model": chosen(tgt)} if FINAL else {"full model": full, "no events": CAL + WEATHER + lags(tgt), "no weather": CAL + EVENTS + lags(tgt),
               "no recent demand": CAL + WEATHER + EVENTS}
    res = {}
    base = None
    for name, feats in configs.items():
        p = backtest(tgt, feats, name); res[name] = score(p)
        if name == "full model": base = p
        print(tgt, name, res[name], flush=True)
    te = df[df.date >= test_months[0]]
    naive = te.assign(actual=te[tgt], pred=te[f"{tgt}_lag7"])[["date", "hour", "actual", "pred"]]
    res["same hour last week"] = score(naive)
    isop = te.assign(actual=te[tgt], pred=te[isocol])[["date", "hour", "actual", "pred"]]
    res["grid operator forecast"] = score(isop)
    print(tgt, "naive", res["same hour last week"], "nyiso", res["grid operator forecast"], flush=True)
    results[tgt] = res
    base.to_csv(f"backtest_{tgt}.csv", index=False)
    BT[tgt] = base

# seed the forecast ledger with the backtest, clearly marked as a backtest
seed = []
m = BT["load"].merge(BT["nyc"], on=["date", "hour"], suffixes=("_load", "_nyc")).merge(df[["date", "hour", "iso_load", "iso_nyc"]], on=["date", "hour"], how="left")
for d, g in m.groupby("date"):
    g = g.sort_values("hour")
    if len(g) != 24: continue
    r = lambda c: [round(float(v)) for v in g[c]]
    e = {"date": d.strftime("%Y-%m-%d"), "kind": "backtest", "model": {"load": r("pred_load"), "nyc": r("pred_nyc")},
         "actual": {"load": r("actual_load"), "nyc": r("actual_nyc")}}
    if g.iso_load.notna().all(): e["operator"] = {"load": r("iso_load"), "nyc": r("iso_nyc")}
    seed.append(e)
os.makedirs("history", exist_ok=True)
json.dump(seed, open("history/backtest_seed.json", "w"), separators=(",", ":"))
print("seed days", len(seed), flush=True)

# feature importance (permutation on the last test month, full statewide model)
from sklearn.inspection import permutation_importance
m = test_months[-1]
tr = df[(df.date < m) & df["load_lag7"].notna()]; te = df[(df.date >= m)]
full = chosen("load") if FINAL else CAL + WEATHER + EVENTS + lags("load")
mdl = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=48, l2_regularization=1.0, random_state=0).fit(tr[full], tr["load"])
pi = permutation_importance(mdl, te[full], te["load"], n_repeats=3, random_state=0, scoring="neg_mean_absolute_error")
imp = pd.Series(pi.importances_mean, index=full).sort_values(ascending=False)
print("top features (MW of error added when scrambled):", imp.head(15).round(0).to_dict(), flush=True)
PLAIN = [("lag", "Demand two days earlier and a week earlier"), ("temperature", "Temperature forecast"), ("apparent", "Feels-like temperature"),
         ("cdd", "How much cooling is needed (hot days)"), ("hdd", "How much heating is needed (cold days)"), ("hour", "Hour of the day"),
         ("dow", "Day of the week"), ("holiday", "Holidays"), ("humidity", "Humidity"), ("cloud", "Cloud cover"), ("radiation", "Sunshine"),
         ("precip", "Rain"), ("snow", "Snow"), ("wind", "Wind"), ("ev_", "NYC events and parades"), ("doy", "Time of year"), ("month", "Time of year"), ("xmas", "Holidays"), ("temp_", "Temperature forecast")]
groups = {}
for f, v in imp.items():
    name = "NYC events and parades" if f.startswith("ev_") else next((n for k, n in PLAIN if k in f and k != "ev_"), "Other")
    groups[name] = groups.get(name, 0) + max(0, float(v))
tot = sum(groups.values()) or 1
plain = [{"name": k, "share": round(100 * v / tot, 1)} for k, v in sorted(groups.items(), key=lambda kv: -kv[1])]
print("plain importance", plain, flush=True)
if FINAL and os.path.exists("lab_results.json"):
    prev = json.load(open("lab_results.json")); prev["results"].update({k: {**prev["results"].get(k, {}), **v} for k, v in results.items()}); results = prev["results"]
json.dump({"results": results, "importance": imp.round(1).to_dict(), "importance_plain": plain, "test_from": str(test_months[0].date()), "test_to": str(END.date())}, open("lab_results.json", "w"), indent=1)
df.to_parquet("features.parquet") if False else None
print("done", flush=True)
