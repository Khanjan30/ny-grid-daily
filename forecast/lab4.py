"""Forecast lab, round 4 (experiments only, never touches the live forecast).

Starts from the live model (version 2, built by daily.py) and tests:
  R   + temperature history: temperatures of the preceding hours and days, and how much warmer or colder
        the day is than the reference day two days earlier (the "recency effect" in the research literature)
  S1  + our own rooftop solar estimate: sunshine forecast x how much rooftop solar each area has
  S2  instead forecast demand before rooftop solar ("gross"), then subtract a separate rooftop solar forecast,
        which is how the grid operator handles it
Fair test: June to November 2026, retrain each month on earlier data only, weather as forecast a day ahead.
Rooftop solar history: the grid operator's hourly estimate of actual behind-the-meter solar, by area.
"""
import os, io, json, zipfile
os.environ.setdefault("WX_CACHE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "wx_cache"))
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "daily.py")).read().split("# ---------- train one model per area")[0]
exec(compile(src, "daily.py", "exec"))   # builds df, FEATS, ZONES, P, get(), the weather cache: identical to the live model

BT_FROM, BT_TO = pd.Timestamp("2026-06-01"), pd.Timestamp("2026-11-30")
zk = lambda z: z.replace(" ", "").replace(".", "")

# ---------- temperature history (R) ----------
new = {}
for p in [f"z_{zk(z)}" for z in ZONES] + ["zs"]:
    t = df[f"{p}_temperature_2m"]
    for k in (1, 2, 3, 6, 12, 24): new[f"{p}_tl{k}"] = t.shift(k)
    dm = df.groupby("date")[f"{p}_temperature_2m"].transform("mean")
    new[f"{p}_dm2"] = dm.shift(48); new[f"{p}_dm3"] = dm.shift(72)
    new[f"{p}_dchg"] = dm - dm.shift(48)          # warmer (+) or colder (-) than the reference day
    new[f"{p}_t24avg"] = t.rolling(24, min_periods=12).mean()
REC = {z: [f"{p}_{s}" for p in (f"z_{zk(z)}", "zs") for s in ("tl1", "tl2", "tl3", "tl6", "tl12", "tl24", "dm2", "dm3", "dchg", "t24avg")] for z in ZONES}

# ---------- rooftop solar history by area (grid operator's estimated actuals) ----------
def btm_month(m):
    f = os.path.join(CACHE, f"btm_{m:%Y%m}.csv")
    if os.path.exists(f) and m + pd.DateOffset(months=1) <= YEST: return pd.read_csv(f)
    try:
        z = zipfile.ZipFile(io.BytesIO(get(f"{NY}/btmactualforecast/{m:%Y%m%d}BTMEstimatedActual_csv.zip", tries=3)))
        d = pd.concat([pd.read_csv(z.open(n)) for n in z.namelist()])
    except Exception as e:
        print("  no rooftop solar file for", m.date(), str(e)[:80]); return pd.DataFrame()
    d.to_csv(f, index=False); return d
btm = pd.concat([btm_month(m) for m in pd.date_range(HIST_START, BT_TO, freq="MS")])
print("rooftop solar columns:", list(btm.columns)[:8], "rows", len(btm), flush=True)
tcol = [c for c in btm.columns if "time" in c.lower()][0]
zcol = [c for c in btm.columns if "zone" in c.lower() and "name" in c.lower()] or [c for c in btm.columns if c.lower() in ("name", "zone")]
vcol = [c for c in btm.columns if "mw" in c.lower()] or [c for c in btm.columns if btm[c].dtype.kind == "f"]
btm["ts"] = pd.to_datetime(btm[tcol]); btm["date"] = btm.ts.dt.normalize(); btm["hour"] = btm.ts.dt.hour
B = btm.pivot_table(index=["date", "hour"], columns=zcol[0], values=vcol[0], aggfunc="mean").reset_index()
print("rooftop solar areas:", [c for c in B.columns if c not in ("date", "hour")], flush=True)
name_map = {c: next((z for z in ZONES if zk(z).upper() in c.replace(" ", "").replace(".", "").upper()), None) for c in B.columns if c not in ("date", "hour")}
B = B.rename(columns={c: f"btm_{name_map[c]}" for c in name_map if name_map[c]})
df = df.merge(B[["date", "hour"] + [c for c in B.columns if c.startswith("btm_")]], on=["date", "hour"], how="left")
df = pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)
SOL = {}
for z in ZONES:
    b = f"btm_{z}"
    if b not in df: df[b] = np.nan
    # installed size proxy: the highest hourly output over the previous 60 days, known two days before
    cap = df[b].rolling(24 * 60, min_periods=24 * 10).max().shift(48)
    df[f"cap_{zk(z)}"] = cap.ffill()
    df[f"sol_{zk(z)}"] = df[f"cap_{zk(z)}"] * df[f"z_{zk(z)}_shortwave_radiation"] / 1000.0
df["sol_state"] = df[[f"sol_{zk(z)}" for z in ZONES]].sum(axis=1, min_count=1)
for z in ZONES: SOL[z] = [f"sol_{zk(z)}", "sol_state", f"cap_{zk(z)}"]

# ---------- operator forecast and actuals for scoring ----------
def iso_month(m):
    z = zipfile.ZipFile(io.BytesIO(get(f"{NY}/isolf/{m:%Y%m%d}isolf_csv.zip"))); out = []
    for n in z.namelist():
        d = pd.read_csv(z.open(n)); d["ts"] = pd.to_datetime(d["Time Stamp"])
        out.append(d[d.ts.dt.normalize() == pd.to_datetime(n[:8]) + pd.Timedelta(days=1)])
    return pd.concat(out)
iso = pd.concat([iso_month(m) for m in pd.date_range(BT_FROM - pd.DateOffset(months=1), BT_TO, freq="MS")])
iso = iso.groupby([iso.ts.dt.normalize().rename("date"), iso.ts.dt.hour.rename("hour")])[["NYISO", "N.Y.C."]].mean().reset_index().rename(columns={"NYISO": "iso_STATE", "N.Y.C.": "iso_NYC"})
df["STATE"] = df[ZONES].sum(axis=1, min_count=11)
test = df[(df.date >= BT_FROM) & (df.date <= BT_TO)].merge(iso, on=["date", "hour"], how="left")
test.index = df[(df.date >= BT_FROM) & (df.date <= BT_TO)].index

def run(extra, gross=False):
    preds = {z: [] for z in ZONES}
    for m in pd.date_range(BT_FROM, BT_TO, freq="MS"):
        te = df[(df.date >= m) & (df.date < m + pd.DateOffset(months=1))]
        for z in ZONES:
            feats = FEATS[z] + extra(z); b = f"btm_{z}"
            tr = df[df[z].notna() & df[f"{z}_lag7"].notna() & (df.date < m)]
            if gross:
                ok = tr[b].notna()
                g = HistGradientBoostingRegressor(**P).fit(tr.loc[ok, feats], tr.loc[ok, z] + tr.loc[ok, b])
                sf = ["hour", "doy_s", "doy_c", f"z_{zk(z)}_shortwave_radiation", f"z_{zk(z)}_cloud_cover", f"z_{zk(z)}_temperature_2m", f"cap_{zk(z)}"]
                s = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(tr.loc[ok, sf], tr.loc[ok, b])
                p = g.predict(te[feats]) - np.clip(s.predict(te[sf]), 0, None)
            else:
                p = HistGradientBoostingRegressor(**P).fit(tr[feats], tr[z]).predict(te[feats])
            preds[z].append(pd.Series(p, index=te.index))
        print("   month", m.strftime("%Y-%m"), "done", flush=True)
    return {z: pd.concat(v) for z, v in preds.items()}

def score(pred, actual_col, iso_col):
    t = test.assign(p=pred.reindex(test.index), a=test[actual_col], o=test[iso_col]).dropna(subset=["p", "a", "o"])
    ape = lambda c: abs(t[c] - t.a) / t.a * 100
    mid = t.hour.between(9, 15)
    d = t.groupby("date").agg(a=("a", "max"), p=("p", "max"), o=("o", "max"))
    daily = t.assign(ep=ape("p"), eo=ape("o")).groupby("date")[["ep", "eo"]].mean()
    return {"ours": round(float(ape("p").mean()), 2), "operator": round(float(ape("o").mean()), 2),
            "midday_bias_ours": round(float(((t.p - t.a) / t.a * 100)[mid].mean()), 2), "midday_bias_operator": round(float(((t.o - t.a) / t.a * 100)[mid].mean()), 2),
            "peak_ours": round(float((abs(d.p - d.a) / d.a).mean() * 100), 2), "peak_operator": round(float((abs(d.o - d.a) / d.a).mean() * 100), 2),
            "days_won": int((daily.ep < daily.eo).sum()), "days": int(len(daily))}

R = {}
for name, extra, gross in [("F live model (version 2)", lambda z: [], False),
                           ("R + temperature history", lambda z: REC[z], False),
                           ("R + S1 rooftop solar estimate", lambda z: REC[z] + SOL[z], False),
                           ("R + S2 forecast before solar, minus solar", lambda z: REC[z] + SOL[z], True)]:
    zp = run(extra, gross)
    R[name] = {"STATE": score(sum(zp[z] for z in ZONES), "STATE", "iso_STATE"), "N.Y.C.": score(zp["N.Y.C."], "N.Y.C.", "iso_NYC")}
    print(name, json.dumps(R[name]), flush=True)
json.dump(R, open(os.path.join(HERE, "lab4_results.json"), "w"), indent=1)
print("RESULTS", json.dumps(R), flush=True)
