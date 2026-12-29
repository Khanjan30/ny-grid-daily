"""Experiment only: hot-day fixes for New York City. Usage: lab7.py YEAR
RULES, fixed before running (December 29, 2026):
- Every month is forecast by models trained only on earlier months, with weather as forecast a day ahead.
- Candidates, each the average of 3 fits: V version 3 as is; H plus heat memory and humidity; S smooth heat curve first, trees on what is left; O = H plus the operator's forecast available at 2 AM; M = average of S and O.
- Hot day = forecast high of 85F or more in the city (known in advance).
- Choice uses 2024 and 2025 only: lowest average miss on hot days, provided the all-days miss is not more than 0.02 points worse than V.
- 2026 is then a single check: all-days miss, hot-day miss, and dollars. Dollars are reported, never used to choose."""
import os, io, sys, json, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); os.environ.setdefault("WX_CACHE", os.path.join(HERE, "wx_cache"))
YEAR = int(sys.argv[1]); Z = "N.Y.C."
src = open(os.path.join(HERE, "daily.py")).read().split("# ---------- train one model per area")[0]
exec(compile(src, os.path.join(HERE, "daily.py"), "exec"))
END = pd.Timestamp("2026-12-27")
op = []
for m in pd.date_range(HIST_START - pd.DateOffset(months=1), END, freq="MS"):
    z = zipfile.ZipFile(io.BytesIO(get(f"{NY}/isolf/{m:%Y%m%d}isolf_csv.zip")))
    for n in z.namelist():
        d = pd.read_csv(z.open(n)); ts = pd.to_datetime(d["Time Stamp"]); d["date"] = ts.dt.normalize(); d["hour"] = ts.dt.hour
        d.columns = [str(c).strip() for c in d.columns]
        op.append(d[d.date == pd.to_datetime(n[:8]) + pd.Timedelta(days=1)][["date", "hour", "N.Y.C."]])
g = pd.concat(op).groupby(["date", "hour"], as_index=False).mean().rename(columns={"N.Y.C.": "op"})
df = df.merge(g, on=["date", "hour"], how="left").sort_values(["date", "hour"]).reset_index(drop=True)
r = df[Z] / df.op - 1; dm = r.groupby(df.date).mean()
df["op_max"] = df.groupby("date").op.transform("max"); df["op_mean"] = df.groupby("date").op.transform("mean")
df["op_b7"] = df.date.map(dm.rolling(7, min_periods=3).mean().shift(2)); df["op_b28"] = df.date.map(dm.rolling(28, min_periods=10).mean().shift(2)); df["op_l2"] = r.shift(48)
OP = ["op", "op_max", "op_mean", "op_b7", "op_b28", "op_l2"]
T, Td = df.z_NYC_temperature_2m, df.z_NYC_dew_point_2m
hx = T + 0.5555 * (6.11 * np.exp(5417.753 * (1/273.16 - 1/(273.15 + Td))) - 10); hx = np.maximum(hx, T); cd = (hx - 20).clip(lower=0)
df["hx"] = hx; df["hx_cd"] = cd
for s in (12, 24, 48, 72): df[f"hx_e{s}"] = hx.ewm(span=s).mean(); df[f"cd_e{s}"] = cd.ewm(span=s).mean()
df["cd_72"] = cd.rolling(72, min_periods=36).mean(); df["hx_d48"] = hx - hx.shift(48); df["cd_d48"] = cd - cd.shift(48)
df["cde_d48"] = df.cd_e24 - df.cd_e24.shift(48); df["t_d168"] = T - T.shift(168)
df["hx_max"] = hx.groupby(df.date).transform("max"); df["hx_min"] = hx.groupby(df.date).transform("min"); df["hx_max_d2"] = df.hx_max - df.hx_max.shift(48)
HEAT = ["hx","hx_cd"] + [f"{a}_e{s}" for a in ("hx","cd") for s in (12,24,48,72)] + ["cd_72","hx_d48","cd_d48","cde_d48","t_d168","hx_max","hx_min","hx_max_d2"]
def lin(d):
    hd_ = (16 - d.z_NYC_temperature_2m).clip(lower=0); a = [np.ones(len(d)), (d.date - HIST_START).dt.days / 365.25, d.doy_s, d.doy_c, d.holiday, d.near_holiday, d.xmas_week, hd_, hd_.pow(1.5) / 5, d.z_NYC_shortwave_radiation / 500]
    a += [(d.dow == k).astype(float) for k in range(6)]
    for c in ("hx", "hx_e12", "hx_e48"): a += [((d[c] - k).clip(lower=0)) / 5 for k in (16, 22, 28, 34)]
    return np.nan_to_num(np.column_stack([np.asarray(x, float) for x in a]))
def fit_lin(tr):
    X, y, h = lin(tr), tr[Z].to_numpy(float), tr.hour.to_numpy(); C = {}
    R = np.eye(X.shape[1]) * 3.0; R[0, 0] = 0
    for k in range(24):
        i = np.abs((h - k + 12) % 24 - 12) <= 1; C[k] = np.linalg.solve(X[i].T @ X[i] + R, X[i].T @ y[i])
    return lambda d: np.einsum("ij,ij->i", lin(d), np.stack([C[k] for k in d.hour]))
def trees(F, tr, y, te): return np.mean([HistGradientBoostingRegressor(**{**P, "random_state": s}).fit(tr[F], y).predict(te[F]) for s in range(3)], axis=0)
F = FEATS3[Z]
for m in pd.date_range(f"{YEAR}-01-01", min(END, pd.Timestamp(f"{YEAR}-12-31")), freq="MS"):
    te = df[(df.date >= m) & (df.date < m + pd.DateOffset(months=1)) & (df.date <= END)]; tr = df[(df.date < m) & df[Z].notna() & df[f"{Z}_lag7"].notna() & df.op.notna()]
    p = {"V": trees(F, tr, tr[Z], te), "H": trees(F + HEAT, tr, tr[Z], te), "O": trees(F + HEAT + OP, tr, tr[Z], te)}
    L_ = fit_lin(tr); p["S"] = L_(te) + trees(F + HEAT, tr, tr[Z] - L_(tr), te); p["M"] = (p["S"] + p["O"]) / 2
    pr = {}
    for nm, fo, su in (("da", "damlbmp", "damlbmp_zone"), ("rt", "realtime", "realtime_zone")):
        z = zipfile.ZipFile(io.BytesIO(get(f"{NY}/{fo}/{m:%Y%m%d}{su}_csv.zip")))
        for n in z.namelist():
            q = pd.read_csv(z.open(n)); q = q[q.Name == Z]; t = pd.to_datetime(q["Time Stamp"]); v = q[[c for c in q.columns if c.startswith("LBMP")][0]].astype(float).to_numpy(); k = pd.to_datetime(n[:8])
            if nm == "da": pr[(k, nm)] = v if len(v) == 24 else None
            else:
                X = ((t - k).dt.total_seconds() / 3600).to_numpy(); o = np.argsort(X, kind="stable"); X, v = X[o], v[o]; s = np.r_[0, X[:-1]]; w = X - s; hr = np.minimum(np.floor((s + X) / 2), 23).astype(int)
                pr[(k, nm)] = [float(np.sum(v[hr == h] * w[hr == h]) / max(np.sum(w[hr == h]), 1e-9)) if (hr == h).any() else None for h in range(24)]
    te = te.assign(**{f"p_{k}": v for k, v in p.items()})
    for d, x in te.groupby("date"):
        x = x.sort_values("hour")
        if len(x) != 24 or x[Z].isna().any() or x.op.isna().any(): print("DROP", d.date()); continue
        da, rt = pr.get((d, "da")), pr.get((d, "rt"))
        print("DAY", json.dumps({"d": f"{d:%Y-%m-%d}", "tmax": round(float(x.z_NYC_temperature_2m.max()) * 9/5 + 32, 1), "a": [round(v) for v in x[Z]], "op": [round(v) for v in x.op],
              **{k: [round(float(v)) for v in x[f"p_{k}"]] for k in p}, "gap": None if da is None or rt is None or None in rt else [round(b - a, 2) for a, b in zip(da, rt)]}, separators=(",", ":")))
    print("month", m.date(), flush=True)
