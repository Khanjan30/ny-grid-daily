"""Model version 1, kept only as a 30-day shadow check after the switch to version 2 (from 2026-12-04).
In shadow mode (SHADOW=1) it writes only to forecast/history/shadow_v1_*.json and .csv, never the live record.

Original description: Daily forecast job. Run once each morning (New York time), after build_data.py has written public/data.

1. Retrain on every day of history we have (so the model keeps learning from new days).
2. Predict tomorrow's demand, hour by hour, for New York State and New York City.
3. Score every earlier prediction whose day has now finished, and compare with the grid operator's forecast.
4. Write forecast/history/ledger.json (the permanent record) and public/forecast.json (what the site shows).
"""
import re, io, json, os, time, zipfile, urllib.request, urllib.parse, datetime as dt
import numpy as np, pandas as pd, holidays
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "public", "data")
SHADOW = os.environ.get("SHADOW") == "1"
LEDGER = os.path.join(HERE, "history", "shadow_v1_ledger.json" if SHADOW else "ledger.json")
SITE_OUT = os.path.join(HERE, "history", "shadow_v1_site.json") if SHADOW else os.path.join(ROOT, "public", "forecast.json")
TRACK = os.path.join(HERE, "history", "shadow_v1_track_record.csv" if SHADOW else "track_record.csv")
NY = "https://mis.nyiso.com/public/csv"
CITIES = {"nyc": (40.71, -74.01, 0.36), "li": (40.79, -73.10, 0.14), "west": (42.89, -78.88, 0.10),
          "roch": (43.16, -77.61, 0.07), "syr": (43.05, -76.15, 0.10), "alb": (42.65, -73.76, 0.23)}
WVARS = ["temperature_2m", "apparent_temperature", "relative_humidity_2m", "cloud_cover",
         "shortwave_radiation", "precipitation", "snowfall", "wind_speed_10m"]
TARGETS = {"load": "iso_load", "nyc": "iso_nyc"}

def get(url, tries=6):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "grid-pulse-forecast"})
            with urllib.request.urlopen(req, timeout=120) as r: return r.read()
        except Exception as e:
            err = e; time.sleep(15 * (i + 1) if "429" in str(e) else 3)
    raise err

TODAY = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=5)).date()
TARGET = pd.Timestamp(os.environ.get("TARGET_DATE") or (TODAY + dt.timedelta(days=1)))
if SHADOW and TARGET > pd.Timestamp("2027-01-03"):
    print("shadow check finished (30 days from 2026-12-04); nothing to do"); raise SystemExit
print("forecasting", TARGET.date(), flush=True)

# ---------- grid history (from build_data.py output) ----------
index = json.load(open(os.path.join(DATA, "index.json"))); S = index["series"]
rows = []
for f in sorted(os.listdir(DATA)):
    if not re.fullmatch(r"\d{4}-\d{2}\.json", f): continue  # only the monthly demand files (skip index and extra-*.json)
    for d, H in json.load(open(os.path.join(DATA, f))).items():
        for h, r in enumerate(H): rows.append((d, h, r[S.index("load")], r[S.index("nyc")]))
grid = pd.DataFrame(rows, columns=["date", "hour", "load", "nyc"]); grid["date"] = pd.to_datetime(grid["date"])
START, LAST = grid.date.min(), grid.date.max()
print("history", START.date(), "to", LAST.date(), flush=True)

# ---------- weather: what the forecast said for past days, plus the live forecast ahead ----------
def om(base, city, **kw):
    lat, lon, _ = CITIES[city]
    q = urllib.parse.urlencode({"latitude": lat, "longitude": lon, "hourly": ",".join(WVARS), "timezone": "America/New_York", **kw})
    j = json.loads(get(f"{base}?{q}")); w = pd.DataFrame(j["hourly"]); w["ts"] = pd.to_datetime(w.pop("time"))
    w = w.groupby("ts", as_index=False).mean(); w.columns = ["ts"] + [f"{city}_{c}" for c in w.columns[1:]]
    return w
def frame(parts):
    W = None
    for w in parts: W = w if W is None else W.merge(w, on="ts", how="outer")
    W["date"] = W.ts.dt.normalize(); W["hour"] = W.ts.dt.hour
    return W.drop(columns="ts").groupby(["date", "hour"], as_index=False).mean()
hist, live = [], []
for c in CITIES:
    hist.append(om("https://historical-forecast-api.open-meteo.com/v1/forecast", c, start_date=START.strftime("%Y-%m-%d"), end_date=LAST.strftime("%Y-%m-%d"))); time.sleep(2)
    live.append(om("https://api.open-meteo.com/v1/forecast", c, start_date=(LAST + pd.Timedelta(days=1)).strftime("%Y-%m-%d"), end_date=TARGET.strftime("%Y-%m-%d"))); time.sleep(2)
W = pd.concat([frame(hist), frame(live)]).drop_duplicates(["date", "hour"], keep="last")
for v in WVARS: W[f"st_{v}"] = sum(W[f"{c}_{v}"] * CITIES[c][2] for c in CITIES)

# ---------- NYC permitted events per day (future events are scheduled in advance) ----------
def events(ds):
    q = urllib.parse.urlencode({"$select": "date_trunc_ymd(start_date_time) as d, event_type, count(*) as n",
        "$where": f"start_date_time between '{START:%Y-%m-%d}T00:00:00' and '{TARGET + pd.Timedelta(days=1):%Y-%m-%d}T00:00:00'",
        "$group": "d, event_type", "$limit": "50000"})
    try: return pd.DataFrame(json.loads(get(f"https://data.cityofnewyork.us/resource/{ds}.json?{q}")))
    except Exception as e: print("events miss", ds, e); return pd.DataFrame()
E = pd.concat([events("bkfu-528j"), events("tvpp-9vvx")], ignore_index=True)
def parades(ds):
    q = urllib.parse.urlencode({"$select": "date_trunc_ymd(start_date_time) as d, count(*) as n",
        "$where": f"start_date_time between '{START:%Y-%m-%d}T00:00:00' and '{TARGET + pd.Timedelta(days=1):%Y-%m-%d}T00:00:00' and (upper(event_name) like '%PARADE%' or upper(event_name) like '%MARATHON%')",
        "$group": "d", "$limit": "50000"})
    try: return pd.DataFrame(json.loads(get(f"https://data.cityofnewyork.us/resource/{ds}.json?{q}")))
    except Exception as e: print("parade miss", ds, e); return pd.DataFrame()
P = pd.concat([parades("bkfu-528j"), parades("tvpp-9vvx")], ignore_index=True)
if len(E):
    E["date"] = pd.to_datetime(E["d"]).dt.normalize(); E["n"] = E["n"].astype(int)
    E = E.groupby(["date", "event_type"], as_index=False).n.max()
    p = E.pivot_table(index="date", columns="event_type", values="n", aggfunc="sum").fillna(0)
    ev = pd.DataFrame({"ev_total": p.sum(axis=1), "ev_parade": p.filter(regex="(?i)parade").sum(axis=1),
                       "ev_street": p.filter(regex="(?i)street|festival|fair").sum(axis=1)}).reset_index()
    if len(P):
        P["date"] = pd.to_datetime(P["d"]).dt.normalize(); P["n"] = P["n"].astype(int)
        P = P.groupby("date", as_index=False).n.max().rename(columns={"n": "ev_parade"})
        ev = ev.drop(columns="ev_parade").merge(P, on="date", how="left")
else:
    ev = pd.DataFrame(columns=["date", "ev_total", "ev_parade", "ev_street"])

# ---------- the grid operator's forecast for the target day (issued today) ----------
def iso_for(day):
    issue = day - pd.Timedelta(days=1)
    try:
        df = pd.read_csv(io.StringIO(get(f"{NY}/isolf/{issue:%Y%m%d}isolf.csv").decode()))
    except Exception as e:
        print("no operator forecast for", day.date(), e); return None
    df["ts"] = pd.to_datetime(df["Time Stamp"]); df = df[df.ts.dt.normalize() == day]
    df = df.groupby(df.ts.dt.hour)[["NYISO", "N.Y.C."]].mean().reindex(range(24)).ffill().bfill()
    return {"load": [round(v) for v in df["NYISO"]], "nyc": [round(v) for v in df["N.Y.C."]]}

# ---------- features (same recipe as the lab) ----------
target_rows = pd.DataFrame({"date": TARGET, "hour": range(24)})
gap = pd.DataFrame([(d, h) for d in pd.date_range(LAST + pd.Timedelta(days=1), TARGET - pd.Timedelta(days=1)) for h in range(24)], columns=["date", "hour"])
df = pd.concat([grid, gap, target_rows], ignore_index=True).sort_values(["date", "hour"]).reset_index(drop=True)
df = df.merge(W, on=["date", "hour"], how="left").merge(ev, on="date", how="left")
for c in ["ev_total", "ev_parade", "ev_street"]: df[c] = df[c].fillna(0).astype(float)
hol = holidays.country_holidays("US", subdiv="NY", years=range(START.year, TARGET.year + 2)); hd = pd.to_datetime(list(hol.keys()))
df["dow"] = df.date.dt.day_of_week; df["month"] = df.date.dt.month; doy = df.date.dt.day_of_year
df["doy_s"] = np.sin(2*np.pi*doy/365.25); df["doy_c"] = np.cos(2*np.pi*doy/365.25)
df["holiday"] = df.date.isin(hd).astype(int)
df["near_holiday"] = (df.date.isin(hd - pd.Timedelta(days=1)) | df.date.isin(hd + pd.Timedelta(days=1))).astype(int)
df["xmas_week"] = (((df.month == 12) & (df.date.dt.day >= 24)) | ((df.month == 1) & (df.date.dt.day <= 1))).astype(int)
t = df["st_temperature_2m"]; df["cdd"] = (t - 18).clip(lower=0); df["hdd"] = (18 - t).clip(lower=0)
df["temp_day_max"] = df.groupby("date")["st_temperature_2m"].transform("max")
df["temp_day_min"] = df.groupby("date")["st_temperature_2m"].transform("min")
df["temp_prev_day_mean"] = df.groupby("date")["st_temperature_2m"].transform("mean").shift(24)
for tgt in TARGETS:
    df[f"{tgt}_lag2"] = df[tgt].shift(48); df[f"{tgt}_lag7"] = df[tgt].shift(168)
    df[f"{tgt}_lag2_daymean"] = df.groupby("date")[tgt].transform("mean").shift(48)
WEATHER = [f"{c}_{v}" for c in list(CITIES) + ["st"] for v in WVARS] + ["cdd", "hdd", "temp_day_max", "temp_day_min", "temp_prev_day_mean"]
CAL = ["hour", "dow", "month", "doy_s", "doy_c", "holiday", "near_holiday", "xmas_week"]
EVENTS = ["ev_total", "ev_parade", "ev_street"]
cfg = json.load(open(os.path.join(HERE, "model_config.json")))
FEATS = {tgt: CAL + WEATHER + (EVENTS if cfg["use_events"].get(tgt, False) else []) + [f"{tgt}_lag2", f"{tgt}_lag7", f"{tgt}_lag2_daymean"] for tgt in TARGETS}

# ---------- train on everything, predict the target day ----------
fut = df[df.date == TARGET]
pred = {}
for tgt in TARGETS:
    tr = df[df[tgt].notna() & df[f"{tgt}_lag7"].notna()]
    mdl = HistGradientBoostingRegressor(**cfg["params"], random_state=0).fit(tr[FEATS[tgt]], tr[tgt])
    pred[tgt] = [round(float(v)) for v in mdl.predict(fut[FEATS[tgt]])]
    print(tgt, "trained on", len(tr), "hours; tomorrow peak", max(pred[tgt]), flush=True)

# ---------- ledger: record today's forecast, score finished days ----------
os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
SEED = os.path.join(HERE, "history", "backtest_seed.json")
ledger = json.load(open(LEDGER)) if os.path.exists(LEDGER) else ([] if SHADOW else (json.load(open(SEED)) if os.path.exists(SEED) else []))
by = {e["date"]: e for e in ledger}
tday = TARGET.strftime("%Y-%m-%d")
entry = by.get(tday, {"date": tday})
# A live forecast is locked once made: later runs never change it, so the record can't be rewritten with hindsight.
if entry.get("kind") != "live":
    entry.update({"kind": "live", "issued": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "model": pred, "operator": iso_for(TARGET)})
    entry.pop("actual", None); entry.pop("score", None)
elif not entry.get("operator"):
    entry["operator"] = iso_for(TARGET)
by[tday] = entry
actual = {d.strftime("%Y-%m-%d"): g for d, g in grid.groupby("date")}
def err(p, a):
    p, a = np.array(p, float), np.array(a, float)
    return {"mape": round(float(np.mean(np.abs(p - a) / a) * 100), 2), "peak_err": round(float((p.max() - a.max()) / a.max() * 100), 2)}
for d, e in by.items():
    if "actual" in e and min(min(e["actual"]["load"]), min(e["actual"]["nyc"])) <= 0:
        e.pop("actual", None); e.pop("score", None)   # an hour was missing when it was first scored: score again once complete
    if d in actual and "actual" not in e:
        g = actual[d].sort_values("hour")
        if len(g) == 24 and g["load"].min() > 0 and g["nyc"].min() > 0:   # only a complete day is scored
            e["actual"] = {"load": [round(v) for v in g["load"]], "nyc": [round(v) for v in g["nyc"]]}
    if "actual" in e:
        e["score"] = {src: {tgt: err(e[src][tgt], e["actual"][tgt]) for tgt in TARGETS} for src in ("model", "operator") if e.get(src)}
ledger = sorted(by.values(), key=lambda e: e["date"])
json.dump(ledger, open(LEDGER, "w"), separators=(",", ":"))
with open(TRACK, "w") as f:
    f.write("date,kind,issued,area,model_error_pct,operator_error_pct,model_peak_mw,operator_peak_mw,actual_peak_mw\n")
    for e in ledger:
        if "score" not in e: continue
        for tgt in TARGETS:
            op = e.get("operator") or {}
            f.write(f'{e["date"]},{e["kind"]},{e.get("issued","")},{"state" if tgt == "load" else "nyc"},{e["score"]["model"][tgt]["mape"]},'
                    f'{e["score"].get("operator", {}).get(tgt, {}).get("mape", "")},{max(e["model"][tgt])},{max(op[tgt]) if op.get(tgt) else ""},{max(e["actual"][tgt])}\n')

# ---------- site file ----------
def summary(kind, days):
    rows = [e for e in ledger if e.get("kind") == kind and "score" in e][-days:]
    out = {"days": len(rows)}
    for src in ("model", "operator"):
        for tgt in TARGETS:
            v = [e["score"][src][tgt]["mape"] for e in rows if src in e["score"]]
            out[f"{src}_{tgt}"] = round(float(np.mean(v)), 2) if v else None
    return out
tw = W[W.date == TARGET]
lab = json.load(open(os.path.join(HERE, "lab_results.json"))) if os.path.exists(os.path.join(HERE, "lab_results.json")) else {}
site = {
    "issued": entry["issued"], "target": tday, "model": entry["model"], "operator": entry.get("operator"),
    "inputs": {"nyc_temp_max": round(float(tw["nyc_temperature_2m"].max()), 1), "nyc_temp_min": round(float(tw["nyc_temperature_2m"].min()), 1),
               "state_temp_max": round(float(tw["st_temperature_2m"].max()), 1), "rain_mm": round(float(tw["st_precipitation"].sum()), 1),
               "snow_cm": round(float(tw["st_snowfall"].sum()), 1), "cloud": round(float(tw["st_cloud_cover"].mean())),
               "holiday": hol.get(TARGET.date()), "nyc_events": int(ev.loc[ev.date == TARGET, "ev_total"].sum()) if len(ev) else 0,
               "nyc_parades": int(ev.loc[ev.date == TARGET, "ev_parade"].fillna(0).sum()) if len(ev) else 0},
    "trained_hours": int(len(df[df["load"].notna()])),
    "accuracy": {"live_30": summary("live", 30), "backtest": summary("backtest", 400)},
    "history": [{"date": e["date"], "kind": e["kind"], "issued": e.get("issued"), "score": e.get("score"), "model": e.get("model"), "operator": e.get("operator"), "actual": e.get("actual")} for e in ledger[-120:]],
    "importance": lab.get("importance_plain", []), "lab": lab.get("results"),
}
json.dump(site, open(SITE_OUT, "w"), separators=(",", ":"))
print("wrote", SITE_OUT, "and", LEDGER, "entries:", len(ledger), flush=True)
