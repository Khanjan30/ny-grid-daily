"""Daily forecast job, model version 3 (live from the forecast for 2026-12-06; version 2 ran from 2026-12-04).

Version 3 adds, on top of version 2 (described below): temperatures of the preceding hours and days, and
for the 10 areas outside New York City a rooftop solar step: forecast demand as if there were no rooftop
panels, then subtract a separate forecast of rooftop solar output (sunshine forecast x installed size,
learned from the grid operator's hourly rooftop solar estimates). See forecast/lab4.py.

Version 2 description:

Run once each morning (New York time), after build_data.py has written public/data.
1. Load hourly demand for each of New York's 11 pricing areas since January 2023 (NYISO, public).
2. Load weather forecasts as they stood a day ahead (three weather models averaged, 20 locations).
3. Train one model per pricing area, predict tomorrow hour by hour, add the areas up for the state.
4. Score every earlier prediction whose day has finished, against the grid operator's forecast too.
5. Write forecast/history/ledger.json (the permanent record) and public/forecast.json (what the site shows).

Why this setup: see forecast/lab3.py and forecast/lab3_summary.json. On June to November 2026, using
weather as it looked a day ahead, it missed by 2.46% statewide (grid operator 2.81%, version 1 2.92%).
Forecasts already saved are locked and never changed by this script.
"""
import re, io, json, os, time, zipfile, urllib.request, urllib.parse, datetime as dt
import numpy as np, pandas as pd, holidays
from sklearn.ensemble import HistGradientBoostingRegressor

MODEL_VERSION = 3
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "public", "data")
LEDGER = os.path.join(HERE, "history", "ledger.json")
SITE_OUT = os.path.join(ROOT, "public", "forecast.json")
CACHE = os.environ.get("WX_CACHE", os.path.join(HERE, "wx_cache")); os.makedirs(CACHE, exist_ok=True)
NY = "https://mis.nyiso.com/public/csv"
HIST_START = pd.Timestamp("2023-01-01")
TARGETS = {"load": "iso_load", "nyc": "iso_nyc"}
ZONES = ["WEST", "GENESE", "CENTRL", "NORTH", "MHK VL", "CAPITL", "HUD VL", "MILLWD", "DUNWOD", "N.Y.C.", "LONGIL"]
POINTS = {  # name: (lat, lon, pricing area)
    "buf": (42.89, -78.88, "WEST"), "jam": (42.10, -79.24, "WEST"), "roch": (43.16, -77.61, "GENESE"),
    "syr": (43.05, -76.15, "CENTRL"), "bing": (42.10, -75.91, "CENTRL"), "plat": (44.70, -73.45, "NORTH"),
    "utica": (43.10, -75.23, "MHK VL"), "alb": (42.65, -73.76, "CAPITL"), "sara": (43.08, -73.78, "CAPITL"),
    "pough": (41.70, -73.92, "HUD VL"), "wpl": (41.03, -73.76, "MILLWD"), "yonk": (40.93, -73.90, "DUNWOD"),
    "nyc": (40.71, -74.01, "N.Y.C."), "jfk": (40.64, -73.78, "N.Y.C."), "bronx": (40.84, -73.87, "N.Y.C."),
    "bk": (40.65, -73.95, "N.Y.C."), "si": (40.58, -74.15, "N.Y.C."),
    "li": (40.79, -73.10, "LONGIL"), "hemp": (40.71, -73.62, "LONGIL"), "river": (40.92, -72.66, "LONGIL"),
}
WVARS = ["temperature_2m", "dew_point_2m", "cloud_cover", "shortwave_radiation", "wind_speed_10m", "precipitation"]
MODELS = ["gfs_seamless", "ecmwf_ifs025", "icon_seamless"]
DAY1 = "_previous_day1"
P = dict(max_iter=600, learning_rate=0.05, max_leaf_nodes=48, l2_regularization=1.0, random_state=0)

def get(url, tries=8):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "grid-pulse-forecast"})
            with urllib.request.urlopen(req, timeout=300) as r: return r.read()
        except Exception as e:
            err = e; print("  retry", i + 1, str(e)[:100], flush=True)
            if "HTTP Error 400" in str(e) or "HTTP Error 404" in str(e): break  # a bad request will not fix itself
            time.sleep(70 if "429" in str(e) else 5 * (i + 1))
    raise err

TODAY = pd.Timestamp((dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=5)).date())
TARGET = pd.Timestamp(os.environ.get("TARGET_DATE") or (TODAY + pd.Timedelta(days=1)))
YEST = TODAY - pd.Timedelta(days=1)
print("forecasting", TARGET.date(), "model version", MODEL_VERSION, flush=True)

# ---------- statewide and NYC actuals for scoring (from build_data.py output, as before) ----------
rows = []
HAVE_GRID = os.path.exists(os.path.join(DATA, "index.json"))   # absent only when the lab reuses this file
if HAVE_GRID: S = json.load(open(os.path.join(DATA, "index.json")))["series"]
for f in (sorted(os.listdir(DATA)) if HAVE_GRID else []):
    if not re.fullmatch(r"\d{4}-\d{2}\.json", f): continue  # only the monthly demand files
    for d, H in json.load(open(os.path.join(DATA, f))).items():
        for h, r in enumerate(H): rows.append((d, h, r[S.index("load")], r[S.index("nyc")]))
grid = pd.DataFrame(rows, columns=["date", "hour", "load", "nyc"]); grid["date"] = pd.to_datetime(grid["date"])

# ---------- demand by pricing area since 2023 (NYISO integrated hourly load) ----------
def pal_month(m):
    f = os.path.join(CACHE, f"pal_{m:%Y%m}.csv")
    done = m + pd.DateOffset(months=1) <= YEST  # a finished month never changes, so it can be cached
    if done and os.path.exists(f): return pd.read_csv(f)
    try:
        z = zipfile.ZipFile(io.BytesIO(get(f"{NY}/palIntegrated/{m:%Y%m%d}palIntegrated_csv.zip", tries=3)))
        d = pd.concat([pd.read_csv(z.open(n)) for n in z.namelist()])
    except Exception:  # the current month's archive may lag: fall back to daily files
        parts = []
        for day in pd.date_range(m, min(YEST, m + pd.DateOffset(months=1) - pd.Timedelta(days=1))):
            try: parts.append(pd.read_csv(io.StringIO(get(f"{NY}/palIntegrated/{day:%Y%m%d}palIntegrated.csv", tries=3).decode())))
            except Exception as e: print("  no area demand for", day.date(), e)
        d = pd.concat(parts) if parts else pd.DataFrame(columns=["Time Stamp", "Name", "Integrated Load"])
    d = d[["Time Stamp", "Name", "Integrated Load"]]
    if done: d.to_csv(f, index=False)
    return d
pal = pd.concat([pal_month(m) for m in pd.date_range(HIST_START - pd.DateOffset(months=1), YEST, freq="MS")])
pal["ts"] = pd.to_datetime(pal["Time Stamp"]); pal["date"] = pal.ts.dt.normalize(); pal["hour"] = pal.ts.dt.hour
act = pal.pivot_table(index=["date", "hour"], columns="Name", values="Integrated Load", aggfunc="mean").reset_index()
act = act[["date", "hour"] + ZONES]; act = act[act.date <= YEST]
print("area demand", act.date.min().date(), "to", act.date.max().date(), flush=True)

# ---------- weather: day-ahead history (cached by month) plus the live forecast for today and tomorrow ----------
def wx_frame(j, names, model, suffix):
    j = j if isinstance(j, list) else [j]; parts = []
    for n, loc in zip(names, j):
        h = pd.DataFrame(loc["hourly"]); h["ts"] = pd.to_datetime(h.pop("time"))
        h.columns = [c.replace(f"_{model}", "").replace(suffix, "") if c != "ts" else c for c in h.columns]
        parts.append(h.set_index("ts").add_prefix(f"{n}_"))
    return pd.concat(parts, axis=1).reset_index()
def wx_request(model, start, end):
    q = {"latitude": ",".join(str(p[0]) for p in POINTS.values()), "longitude": ",".join(str(p[1]) for p in POINTS.values()),
         "hourly": ",".join(v + DAY1 for v in WVARS), "models": model, "timezone": "America/New_York",
         "start_date": f"{start:%Y-%m-%d}", "end_date": f"{end:%Y-%m-%d}"}
    t0 = time.time()
    w = wx_frame(json.loads(get("https://previous-runs-api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(q))), list(POINTS), model, DAY1)
    print(f"  weather {model} {start:%Y-%m-%d} to {end:%Y-%m-%d}: {len(w)} hours in {time.time()-t0:.0f}s", flush=True)
    return w
def wx_hist_month(model, m):
    end = min(m + pd.DateOffset(months=1) - pd.Timedelta(days=1), TODAY)
    f = os.path.join(CACHE, f"wx_{model}_{m:%Y%m}.parquet")
    done = m + pd.DateOffset(months=1) <= YEST
    if done and os.path.exists(f): return pd.read_parquet(f)
    y0 = pd.Timestamp(year=m.year, month=1, day=1); y1 = pd.Timestamp(year=m.year, month=12, day=31)
    if y1 < YEST:  # a finished year with gaps: fetch the whole year in one request, then file it month by month
        w = wx_request(model, y0, y1)
        for mm in pd.date_range(y0, y1, freq="MS"):
            part = w[(w.ts >= mm) & (w.ts < mm + pd.DateOffset(months=1))]
            part.to_parquet(os.path.join(CACHE, f"wx_{model}_{mm:%Y%m}.parquet"))
        return pd.read_parquet(f)
    q = {"latitude": ",".join(str(p[0]) for p in POINTS.values()), "longitude": ",".join(str(p[1]) for p in POINTS.values()),
         "hourly": ",".join(v + DAY1 for v in WVARS), "models": model, "timezone": "America/New_York",
         "start_date": f"{m:%Y-%m-%d}", "end_date": f"{end:%Y-%m-%d}"}
    w = wx_request(model, m, end)
    if done: w.to_parquet(f); time.sleep(3)
    return w
def wx_live(model):
    q = {"latitude": ",".join(str(p[0]) for p in POINTS.values()), "longitude": ",".join(str(p[1]) for p in POINTS.values()),
         "hourly": ",".join(WVARS + ["snowfall"]), "models": model, "timezone": "America/New_York",
         "start_date": f"{TODAY:%Y-%m-%d}", "end_date": f"{TARGET:%Y-%m-%d}"}
    return wx_frame(json.loads(get("https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(q))), list(POINTS), model, "@@")
def hourly(w):
    w = w.copy(); w["date"] = w.ts.dt.normalize(); w["hour"] = w.ts.dt.hour
    return w.drop(columns="ts").groupby(["date", "hour"], as_index=False).mean()
per_model = []
for model in MODELS:
    hist = hourly(pd.concat([wx_hist_month(model, m) for m in pd.date_range(HIST_START, TODAY, freq="MS")]))
    live = hourly(wx_live(model))
    # history up to yesterday from the day-ahead archive; today and tomorrow from the live forecast
    per_model.append(pd.concat([hist[hist.date < TODAY], live]).drop_duplicates(["date", "hour"], keep="last"))
    print("weather", model, "ok", flush=True)
key = ["date", "hour"]
base = per_model[0].set_index(key)
cols = [f"{n}_{v}" for n in POINTS for v in WVARS]
stack = np.stack([pm.set_index(key).reindex(base.index)[cols].to_numpy(float) for pm in per_model])
with np.errstate(all="ignore"):
    import warnings; warnings.simplefilter("ignore")
    W = pd.DataFrame(np.nanmean(stack, axis=0), columns=cols, index=base.index).reset_index()
    tcols = [cols.index(f"{n}_temperature_2m") for n in POINTS]
    W["temp_spread"] = np.nanstd(stack[:, :, tcols], axis=0).mean(axis=1)
snow = np.nanmean(np.stack([pm.set_index(key).reindex(base.index)[[f"{n}_snowfall" for n in POINTS]].to_numpy(float)
                            if f"{list(POINTS)[0]}_snowfall" in pm else np.full((len(base), len(POINTS)), np.nan) for pm in per_model]), axis=(0, 2))
W["snow_display"] = snow

# ---------- NYC permitted events per day (future events are scheduled in advance) ----------
def ev_q(ds, where_extra=""):
    q = urllib.parse.urlencode({"$select": "date_trunc_ymd(start_date_time) as d, count(*) as n",
        "$where": f"start_date_time between '{HIST_START:%Y-%m-%d}T00:00:00' and '{TARGET:%Y-%m-%d}T23:59:59'{where_extra}", "$group": "d", "$limit": "50000"})
    try: return pd.DataFrame(json.loads(get(f"https://data.cityofnewyork.us/resource/{ds}.json?{q}", tries=3)))
    except Exception as e: print("events miss", ds, e); return pd.DataFrame(columns=["d", "n"])
E = pd.concat([ev_q("bkfu-528j"), ev_q("tvpp-9vvx")])
Pd = pd.concat([ev_q(d, " and (upper(event_name) like '%PARADE%' or upper(event_name) like '%MARATHON%')") for d in ("bkfu-528j", "tvpp-9vvx")])
ev = pd.DataFrame(columns=["date", "ev_total", "ev_parade"])
if len(E):
    E["date"] = pd.to_datetime(E.d).dt.normalize(); ev = E.assign(n=E.n.astype(int)).groupby("date", as_index=False).n.max().rename(columns={"n": "ev_total"})
    if len(Pd):
        Pd["date"] = pd.to_datetime(Pd.d).dt.normalize()
        ev = ev.merge(Pd.assign(n=Pd.n.astype(int)).groupby("date", as_index=False).n.max().rename(columns={"n": "ev_parade"}), on="date", how="outer")
ev = ev.fillna(0)

# ---------- features (same recipe as forecast/lab3.py, setup F) ----------
frame = pd.DataFrame([(d, h) for d in pd.date_range(HIST_START, TARGET) for h in range(24)], columns=key)
df = frame.merge(act, on=key, how="left").merge(W, on=key, how="left").merge(ev, on="date", how="left").sort_values(key).reset_index(drop=True)
for c in ["ev_total", "ev_parade"]: df[c] = df[c].fillna(0).astype(float)
hol = holidays.country_holidays("US", subdiv="NY", years=range(HIST_START.year, TARGET.year + 2)); hd = pd.to_datetime(list(hol.keys()))
df["dow"] = df.date.dt.day_of_week; df["month"] = df.date.dt.month; doy = df.date.dt.day_of_year
df["doy_s"] = np.sin(2*np.pi*doy/365.25); df["doy_c"] = np.cos(2*np.pi*doy/365.25)
df["holiday"] = df.date.isin(hd).astype(int)
df["near_holiday"] = (df.date.isin(hd - pd.Timedelta(days=1)) | df.date.isin(hd + pd.Timedelta(days=1))).astype(int)
df["xmas_week"] = (((df.month == 12) & (df.date.dt.day >= 24)) | ((df.month == 1) & (df.date.dt.day <= 1))).astype(int)
CAL = ["hour", "dow", "month", "doy_s", "doy_c", "holiday", "near_holiday", "xmas_week"]
share = act[act.date >= act.date.max() - pd.Timedelta(days=730)][ZONES].mean(); share = share / share.sum()
new = {}
def derive(prefix, tcol, src):
    t = src[tcol]; new[f"{prefix}_cdd"] = (t - 18).clip(lower=0); new[f"{prefix}_hdd"] = (18 - t).clip(lower=0)
    new[f"{prefix}_tmax"] = src.groupby("date")[tcol].transform("max"); new[f"{prefix}_tmin"] = src.groupby("date")[tcol].transform("min")
    new[f"{prefix}_tprev"] = src.groupby("date")[tcol].transform("mean").shift(24)
ZW = {}
for z in ZONES:
    pts = [n for n, p in POINTS.items() if p[2] == z]; zk = z.replace(" ", "").replace(".", "")
    for v in WVARS: new[f"z_{zk}_{v}"] = df[[f"{n}_{v}" for n in pts]].mean(axis=1)
    derive(f"z_{zk}", f"z_{zk}_temperature_2m", df.assign(**{f"z_{zk}_temperature_2m": new[f"z_{zk}_temperature_2m"]}))
    ZW[z] = [f"z_{zk}_{v}" for v in WVARS] + [f"z_{zk}_{s}" for s in ("cdd", "hdd", "tmax", "tmin", "tprev")]
for v in WVARS: new[f"zs_{v}"] = sum(new[f"z_{z.replace(' ', '').replace('.', '')}_{v}"] * share[z] for z in ZONES)
derive("zs", "zs_temperature_2m", df.assign(zs_temperature_2m=new["zs_temperature_2m"]))
for z in ZONES:
    new[f"{z}_lag2"] = df[z].shift(48); new[f"{z}_lag7"] = df[z].shift(168); new[f"{z}_lag2dm"] = df.groupby("date")[z].transform("mean").shift(48)
df = pd.concat([df, pd.DataFrame(new)], axis=1)
STATE_W = [f"zs_{v}" for v in WVARS] + ["zs_cdd", "zs_hdd", "zs_tmax", "zs_tmin", "zs_tprev", "temp_spread"]
EVS = ["ev_total", "ev_parade"]
FEATS = {z: CAL + ZW[z] + STATE_W + [f"{z}_lag2", f"{z}_lag7", f"{z}_lag2dm"] + (EVS if z == "N.Y.C." else []) for z in ZONES}

# ---------- version 3: temperature history (the "recency effect") ----------
zk = lambda z: z.replace(" ", "").replace(".", "")
rec_new = {}
for p in [f"z_{zk(z)}" for z in ZONES] + ["zs"]:
    t = df[f"{p}_temperature_2m"]
    for k in (1, 2, 3, 6, 12, 24): rec_new[f"{p}_tl{k}"] = t.shift(k)
    dm = df.groupby("date")[f"{p}_temperature_2m"].transform("mean")
    rec_new[f"{p}_dm2"] = dm.shift(48); rec_new[f"{p}_dm3"] = dm.shift(72)
    rec_new[f"{p}_dchg"] = dm - dm.shift(48)          # warmer (+) or colder (-) than the reference day two days earlier
    rec_new[f"{p}_t24avg"] = t.rolling(24, min_periods=12).mean()
df = pd.concat([df, pd.DataFrame(rec_new, index=df.index)], axis=1)
REC = {z: [f"{p}_{x}" for p in (f"z_{zk(z)}", "zs") for x in ("tl1", "tl2", "tl3", "tl6", "tl12", "tl24", "dm2", "dm3", "dchg", "t24avg")] for z in ZONES}

# ---------- version 3: rooftop solar (grid operator's hourly estimate of actual behind-the-meter solar, by area) ----------
def btm_month(m):
    f = os.path.join(CACHE, f"btm_{m:%Y%m}.csv")
    done = m + pd.DateOffset(months=1) <= YEST
    if done and os.path.exists(f): return pd.read_csv(f)
    try:
        z = zipfile.ZipFile(io.BytesIO(get(f"{NY}/btmactualforecast/{m:%Y%m%d}BTMEstimatedActual_csv.zip", tries=3)))
        d = pd.concat([pd.read_csv(z.open(n)) for n in z.namelist()])
    except Exception:
        parts = []
        for day in pd.date_range(m, min(YEST, m + pd.DateOffset(months=1) - pd.Timedelta(days=1))):
            try: parts.append(pd.read_csv(io.StringIO(get(f"{NY}/btmactualforecast/{day:%Y%m%d}BTMEstimatedActual.csv", tries=2).decode())))
            except Exception: pass
        d = pd.concat(parts) if parts else pd.DataFrame(columns=["Time Stamp", "Zone Name", "MW Value"])
    if done: d.to_csv(f, index=False)
    return d
btm = pd.concat([btm_month(m) for m in pd.date_range(HIST_START, YEST, freq="MS")])
btm["ts"] = pd.to_datetime(btm["Time Stamp"]); btm["date"] = btm.ts.dt.normalize(); btm["hour"] = btm.ts.dt.hour
B = btm.pivot_table(index=["date", "hour"], columns="Zone Name", values="MW Value", aggfunc="mean").reset_index()
B = B.rename(columns={c: f"btm_{c}" for c in B.columns if c in ZONES})
df = df.merge(B[["date", "hour"] + [f"btm_{z}" for z in ZONES if f"btm_{z}" in B]], on=["date", "hour"], how="left")
SOLAR_ZONES = [z for z in ZONES if z != "N.Y.C."]   # New York City: too little rooftop solar for its size, the step added noise in testing
SOL, SF = {}, {}
for z in ZONES:
    b = f"btm_{z}"
    if b not in df: df[b] = np.nan
    df[f"cap_{zk(z)}"] = df[b].rolling(24 * 60, min_periods=24 * 10).max().shift(48).ffill()   # installed size, known two days ahead
    df[f"sol_{zk(z)}"] = df[f"cap_{zk(z)}"] * df[f"z_{zk(z)}_shortwave_radiation"] / 1000.0
    SF[z] = ["hour", "doy_s", "doy_c", f"z_{zk(z)}_shortwave_radiation", f"z_{zk(z)}_cloud_cover", f"z_{zk(z)}_temperature_2m", f"cap_{zk(z)}"]
df["sol_state"] = df[[f"sol_{zk(z)}" for z in ZONES]].sum(axis=1, min_count=1)
for z in ZONES: SOL[z] = [f"sol_{zk(z)}", "sol_state", f"cap_{zk(z)}"]
FEATS3 = {z: FEATS[z] + REC[z] + (SOL[z] if z in SOLAR_ZONES else []) for z in ZONES}
print("rooftop solar history rows", int(df[[f"btm_{z}" for z in ZONES]].notna().any(axis=1).sum()), flush=True)

def fit_zone(z, tr):
    """Returns a function that predicts the area's demand from a table of inputs."""
    feats, b = FEATS3[z], f"btm_{z}"
    if z in SOLAR_ZONES and tr[b].notna().sum() > 24 * 90:
        ok = tr[b].notna()
        gross = HistGradientBoostingRegressor(**P).fit(tr.loc[ok, feats], tr.loc[ok, z] + tr.loc[ok, b])   # demand before rooftop solar
        solar = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(tr.loc[ok, SF[z]], tr.loc[ok, b])
        return lambda X: gross.predict(X[feats]) - np.clip(solar.predict(X[SF[z]]), 0, None)
    m = HistGradientBoostingRegressor(**P).fit(tr[feats], tr[z])
    return lambda X: m.predict(X[feats])

# ---------- train one model per area on everything up to yesterday, predict tomorrow ----------
fut = df[df.date == TARGET]; recent = df[(df.date > YEST - pd.Timedelta(days=30)) & (df.date <= YEST)]
zp, models, trained = {}, {}, 0
for z in ZONES:
    tr = df[df[z].notna() & df[f"{z}_lag7"].notna() & (df.date <= YEST)]; trained = max(trained, len(tr))
    models[z] = fit_zone(z, tr)
    zp[z] = models[z](fut)
pred = {"load": [round(float(v)) for v in sum(zp[z] for z in ZONES)], "nyc": [round(float(v)) for v in zp["N.Y.C."]]}
print("tomorrow peak, state", max(pred["load"]), "nyc", max(pred["nyc"]), "| trained on", trained, "hours", flush=True)

# ---------- what drives the forecast: scramble each input group on the last 30 days, see how much worse it gets ----------
GROUPS = [("Recent demand (2 days and a week earlier)", lambda f: "_lag" in f), ("Hour of the day", lambda f: f == "hour"),
          ("Day of the week", lambda f: f == "dow"), ("Holidays", lambda f: f in ("holiday", "near_holiday", "xmas_week")),
          ("Time of year", lambda f: f in ("month", "doy_s", "doy_c")),
          ("Temperature forecast", lambda f: any(k in f for k in ("temperature", "_cdd", "_hdd", "_tmax", "_tmin", "_tprev"))),
          ("Humidity (dew point)", lambda f: "dew_point" in f), ("Cloud cover", lambda f: "cloud" in f), ("Sunshine", lambda f: "shortwave" in f),
          ("Wind", lambda f: "wind" in f), ("Rain", lambda f: "precip" in f), ("How much weather models disagree", lambda f: f == "temp_spread"),
          ("NYC events and parades", lambda f: f.startswith("ev_")),
          ("Temperature in recent hours and days", lambda f: any(k in f for k in ("_tl", "_dm2", "_dm3", "_dchg", "_t24avg"))),
          ("Rooftop solar estimate", lambda f: f.startswith(("sol_", "cap_")))]
rng = np.random.default_rng(0); gain = {g: 0.0 for g, _ in GROUPS}
rec = recent.dropna(subset=ZONES)
if len(rec):
    for z in ZONES:
        used = list(dict.fromkeys(FEATS3[z] + (SF[z] if z in SOLAR_ZONES else [])))
        X = rec.copy(); base_mae = np.mean(np.abs(models[z](X) - rec[z]))
        for g, test in GROUPS:
            cols_g = [c for c in used if test(c)]
            if not cols_g: continue
            Xs = X.copy(); perm = rng.permutation(len(X)); Xs[cols_g] = X[cols_g].to_numpy()[perm]
            gain[g] += max(0.0, float(np.mean(np.abs(models[z](Xs) - rec[z])) - base_mae))
tot = sum(gain.values()) or 1
importance = [{"name": g, "share": round(100 * v / tot, 1)} for g, v in sorted(gain.items(), key=lambda kv: -kv[1]) if v > 0]

# ---------- the grid operator's forecast for the target day (issued the day before) ----------
def iso_for(day):
    issue = day - pd.Timedelta(days=1)
    try:
        d = pd.read_csv(io.StringIO(get(f"{NY}/isolf/{issue:%Y%m%d}isolf.csv", tries=4).decode()))
    except Exception as e:
        print("no operator forecast for", day.date(), e); return None
    d["ts"] = pd.to_datetime(d["Time Stamp"]); d = d[d.ts.dt.normalize() == day]
    d = d.groupby(d.ts.dt.hour)[["NYISO", "N.Y.C."]].mean().reindex(range(24)).ffill().bfill()
    return {"load": [round(v) for v in d["NYISO"]], "nyc": [round(v) for v in d["N.Y.C."]]}

# ---------- ledger: record today's forecast (locked once saved), score finished days ----------
os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
ledger = json.load(open(LEDGER)) if os.path.exists(LEDGER) else []
by = {e["date"]: e for e in ledger}
tday = TARGET.strftime("%Y-%m-%d")

# ---------- one-off (BACKTEST=yes): replace the old test-run days with a fair test of this model ----------
# Retrain at the start of each month on data before it only, forecast every day of that month, June to November 2026.
# Weather is the forecast as it stood a day ahead, the same as the live model sees. Old test-run days are removed.
if os.environ.get("BACKTEST", "").strip().lower() == "yes":
    BT_FROM, BT_TO = pd.Timestamp("2026-06-01"), pd.Timestamp("2026-11-30")
    def iso_month(m):
        z = zipfile.ZipFile(io.BytesIO(get(f"{NY}/isolf/{m:%Y%m%d}isolf_csv.zip"))); out = []
        for n in z.namelist():
            d = pd.read_csv(z.open(n)); d["ts"] = pd.to_datetime(d["Time Stamp"])
            out.append(d[d.ts.dt.normalize() == pd.to_datetime(n[:8]) + pd.Timedelta(days=1)])
        return pd.concat(out)
    iso = pd.concat([iso_month(m) for m in pd.date_range(BT_FROM - pd.DateOffset(months=1), BT_TO, freq="MS")])
    iso = iso.groupby([iso.ts.dt.normalize(), iso.ts.dt.hour])[["NYISO", "N.Y.C."]].mean()
    bt = {}
    for m in pd.date_range(BT_FROM, BT_TO, freq="MS"):
        te = df[(df.date >= m) & (df.date < m + pd.DateOffset(months=1))]; parts = {}
        for z in ZONES:
            tr = df[df[z].notna() & df[f"{z}_lag7"].notna() & (df.date < m)]
            parts[z] = fit_zone(z, tr)(te)
        te = te.assign(p_load=sum(parts[z] for z in ZONES), p_nyc=parts["N.Y.C."])
        for d, g in te.groupby("date"):
            g = g.sort_values("hour")
            if len(g) != 24: continue
            try: op = iso.loc[d].reindex(range(24)).ffill().bfill()
            except KeyError: op = None
            bt[d.strftime("%Y-%m-%d")] = {"date": d.strftime("%Y-%m-%d"), "kind": "backtest", "version": MODEL_VERSION,
                "model": {"load": [round(float(v)) for v in g.p_load], "nyc": [round(float(v)) for v in g.p_nyc]},
                "operator": {"load": [round(float(v)) for v in op["NYISO"]], "nyc": [round(float(v)) for v in op["N.Y.C."]]} if op is not None else None}
        print("  fair test month", m.strftime("%Y-%m"), "done", flush=True)
    removed = [d for d, e in by.items() if e.get("kind") == "backtest"]
    for d in removed: del by[d]
    for d, e in bt.items():
        if d not in by: by[d] = e   # never touch a live forecast
    print("fair test: removed", len(removed), "old test-run days, added", len(bt), flush=True)
entry = by.get(tday, {"date": tday})
# this version's own record: its forecast for every day, even days when another version was the official one
OWN = os.path.join(HERE, "history", f"model_v{MODEL_VERSION}_ledger.json")
if os.environ.get("DRY_RUN", "").strip().lower() != "yes" and TARGET > TODAY:
    own = json.load(open(OWN)) if os.path.exists(OWN) else []
    if not any(e["date"] == tday for e in own):   # locked once saved, like the live record
        own.append({"date": tday, "kind": "live", "version": MODEL_VERSION, "issued": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
                    "model": pred, "operator": iso_for(TARGET)})
        json.dump(sorted(own, key=lambda e: e["date"]), open(OWN, "w"), separators=(",", ":"))
if os.environ.get("DRY_RUN", "").strip().lower() == "yes":
    print("dry run: nothing saved. tomorrow state", pred["load"], "nyc", pred["nyc"], flush=True); raise SystemExit
# A live forecast is locked once made: later runs never change it, so the record can't be rewritten with hindsight.
if entry.get("kind") != "live":
    entry.update({"kind": "live", "issued": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "model": pred,
                  "operator": iso_for(TARGET), "version": MODEL_VERSION})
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
with open(os.path.join(HERE, "history", "track_record.csv"), "w") as f:
    f.write("date,kind,model_version,issued,area,model_error_pct,operator_error_pct,model_peak_mw,operator_peak_mw,actual_peak_mw\n")
    for e in ledger:
        if "score" not in e: continue
        for tgt in TARGETS:
            op = e.get("operator") or {}
            f.write(f'{e["date"]},{e["kind"]},{e.get("version", 1)},{e.get("issued","")},{"state" if tgt == "load" else "nyc"},{e["score"]["model"][tgt]["mape"]},'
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
tw = df[df.date == TARGET]; nz = "z_NYC"
LABF = next((os.path.join(HERE, n) for n in ("lab_current.json", "lab3_summary.json") if os.path.exists(os.path.join(HERE, n))), None)
lab = json.load(open(LABF)) if LABF else {}
site = {
    "issued": entry["issued"], "target": tday, "version": entry.get("version", 1), "model": entry["model"], "operator": entry.get("operator"),
    "inputs": {"nyc_temp_max": round(float(tw[f"{nz}_temperature_2m"].max()), 1), "nyc_temp_min": round(float(tw[f"{nz}_temperature_2m"].min()), 1),
               "state_temp_max": round(float(tw["zs_temperature_2m"].max()), 1), "rain_mm": round(float(tw["zs_precipitation"].sum()), 1),
               "snow_cm": round(float(np.nan_to_num(tw["snow_display"]).sum()), 1), "cloud": round(float(tw["zs_cloud_cover"].mean())),
               "holiday": hol.get(TARGET.date()), "nyc_events": int(tw["ev_total"].max()), "nyc_parades": int(tw["ev_parade"].max())},
    "trained_hours": int(trained),
    "accuracy": {"live_30": summary("live", 30), "backtest": summary("backtest", 400)},
    "history": [{"date": e["date"], "kind": e["kind"], "version": e.get("version", 1), "issued": e.get("issued"), "score": e.get("score"),
                 "model": e.get("model"), "operator": e.get("operator"), "actual": e.get("actual")} for e in ledger[-120:]],
    "importance": importance, "lab": {k: lab[k] for k in ("load", "nyc", "test_from", "test_to", "weather") if k in lab},
    "upgrade": {"version": 3, "from": "2026-12-06", "why": lab.get("why", "Adds temperatures of recent hours and days, and a rooftop solar step for the areas outside New York City.")},
}
json.dump(site, open(SITE_OUT, "w"), separators=(",", ":"))
print("wrote", SITE_OUT, "and", LEDGER, "entries:", len(ledger), flush=True)
