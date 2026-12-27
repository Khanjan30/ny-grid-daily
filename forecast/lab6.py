"""Version 4 candidates (experiment only). Usage: lab6.py YEAR. Rules fixed beforehand in "Grid Pulse - Version 4 Test Rules"."""
import os, io, sys, json, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); os.environ.setdefault("WX_CACHE", os.path.join(HERE, "wx_cache"))
YEAR = int(sys.argv[1])
src = open(os.path.join(HERE, "daily.py")).read().split("# ---------- train one model per area")[0]
exec(compile(src, os.path.join(HERE, "daily.py"), "exec"))
END = pd.Timestamp("2026-11-30")
old, new_ = [], []
for m in pd.date_range(HIST_START - pd.DateOffset(months=1), END, freq="MS"):
    z = zipfile.ZipFile(io.BytesIO(get(f"{NY}/isolf/{m:%Y%m%d}isolf_csv.zip")))
    for n in z.namelist():
        d = pd.read_csv(z.open(n)); ts = pd.to_datetime(d["Time Stamp"]); d["date"] = ts.dt.normalize(); d["hour"] = ts.dt.hour; f = pd.to_datetime(n[:8])
        old.append(d[d.date == f + pd.Timedelta(days=1)]); new_.append(d[d.date == f])   # old: file named D-1, posted the morning of D-2, all we can see at 2 AM on D-1
names = {str(c).upper().strip(): c for c in old[0].columns}
g = pd.concat(old).groupby(["date", "hour"])[[names[z] for z in ZONES] + ["NYISO"]].mean().reset_index().rename(columns={names[z]: f"op_{z}" for z in ZONES} | {"NYISO": "op_state"})
late = pd.concat(new_).groupby(["date", "hour"])[["NYISO", names["N.Y.C."]]].mean().reset_index(); late.columns = ["date", "hour", "so_late", "no_late"]
df = df.merge(g, on=["date", "hour"], how="left"); OPF = {}
for z in ZONES + ["state"]:
    c = f"op_{z}"; by_ = df.groupby("date")[c]; df[c + "_max"] = by_.transform("max"); df[c + "_mean"] = by_.transform("mean")
for z in ZONES:
    c = f"op_{z}"; r = (df[z] / df[c]).where(df[c] > 0) - 1; df[f"r_{z}"] = r
    dm = r.groupby(df.date).mean(); df[f"rb7_{z}"] = df.date.map(dm.rolling(7, min_periods=3).mean().shift(2)); df[f"rb28_{z}"] = df.date.map(dm.rolling(28, min_periods=10).mean().shift(2))
    df[f"rl2_{z}"] = r.shift(48)
    OPF[z] = [c, c + "_max", c + "_mean", "op_state", "op_state_max", f"rb7_{z}", f"rb28_{z}", f"rl2_{z}"]
heat = abs(df.groupby("date")["zs_temperature_2m"].transform("mean") * 9 / 5 + 32 - 65)
G = lambda: HistGradientBoostingRegressor(**P)
out = []
for m in pd.date_range(f"{YEAR}-01-01", min(END, pd.Timestamp(f"{YEAR}-12-31")), freq="MS"):
    te = df[(df.date >= m) & (df.date < m + pd.DateOffset(months=1))]; p = {k: {} for k in "ABC"}
    past = df.date < m; cut = heat[past].quantile(.9)
    for z in ZONES:
        F = FEATS3[z] + OPF[z]; tr = df[past & df[z].notna() & df[f"{z}_lag7"].notna() & df[f"r_{z}"].notna()]; w = 1 + 2 * (heat.loc[tr.index] >= cut)
        p["A"][z] = G().fit(tr[F], tr[z]).predict(te[F])
        p["B"][z] = te[f"op_{z}"] * (1 + G().fit(tr[F], tr[f"r_{z}"]).predict(te[F]))
        p["C"][z] = te[f"op_{z}"] * (1 + G().fit(tr[F], tr[f"r_{z}"], sample_weight=w).predict(te[F]))
    o = {"date": te.date.dt.strftime("%Y-%m-%d"), "hour": te.hour}
    for k in "ABC": o[f"s{k}"] = sum(np.asarray(v, float) for v in p[k].values()); o[f"n{k}"] = np.asarray(p[k]["N.Y.C."], float)
    out.append(pd.DataFrame(o)); print("month", f"{m:%Y-%m}", "done", flush=True)
O = pd.concat(out); late["date"] = late.date.dt.strftime("%Y-%m-%d"); O = O.merge(late, on=["date", "hour"], how="left")
O.round(1).to_json(os.path.join(HERE, f"lab6_{YEAR}_results.json"), orient="records")
