"""Experiment only. Why were the costly New York City days missed? Same monthly retraining as the record; then the same models with the weather that actually happened."""
import os, io, sys, json, zipfile, glob
HERE = os.path.dirname(os.path.abspath(__file__)); os.environ.setdefault("WX_CACHE", os.path.join(HERE, "wx_cache"))
full = open(os.path.join(HERE, "daily.py")).read().split("# ---------- train one model per area")[0]
pre, post = full.split("# ---------- NYC permitted events per day"); post = "# " + post
G = {"__file__": os.path.join(HERE, "daily.py"), "__name__": "lab"}
exec(compile(pre, "pre", "exec"), G)
pd, np = G["pd"], G["np"]; Z = "N.Y.C."
import urllib.parse
def actual_wx(model):
    parts = []
    for a, b in [("2026-05-20", "2026-08-15"), ("2026-08-16", "2026-10-31"), ("2026-11-01", "2026-12-28")]:
        q = {"latitude": ",".join(str(p[0]) for p in G["POINTS"].values()), "longitude": ",".join(str(p[1]) for p in G["POINTS"].values()),
             "hourly": ",".join(G["WVARS"]), "models": model, "timezone": "America/New_York", "start_date": a, "end_date": b}
        parts.append(G["wx_frame"](json.loads(G["get"]("https://historical-forecast-api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(q))), list(G["POINTS"]), model, "@@"))
    return G["hourly"](pd.concat(parts))
key, cols = G["key"], G["cols"]; ac = [actual_wx(m).set_index(key) for m in G["MODELS"]]
idx = ac[0].index; m3 = np.nanmean(np.stack([x.reindex(idx).reindex(columns=cols).to_numpy(float) for x in ac]), axis=0)
W1 = G["W"]; W2 = W1.set_index(key).copy(); common = W2.index.intersection(idx)
W2.loc[common, cols] = pd.DataFrame(m3, index=idx, columns=cols).loc[common].to_numpy(); W2 = W2.reset_index()
def feats(W):
    g = dict(G); g["W"] = W; exec(compile(post, "post", "exec"), g); return g
A, B = feats(W1), feats(W2); dA, dB = A["df"], B["df"]; F = A["FEATS3"][Z]
out = {}
for m in pd.date_range("2026-06-01", "2026-12-01", freq="MS"):
    sel = (dA.date >= m) & (dA.date < m + pd.DateOffset(months=1)); tr = dA[dA[Z].notna() & dA[f"{Z}_lag7"].notna() & (dA.date < m)]
    f = A["fit_zone"](Z, tr); hi = tr[F]["z_NYC_tmax"].max()
    for tag, d in (("fc", dA), ("ac", dB)):
        te = d[sel.values]; p = np.asarray(f(te), float)
        for (day, h), v, t, dw, rn, sw in zip(zip(te.date, te.hour), p, te["z_NYC_temperature_2m"], te["z_NYC_dew_point_2m"], te["z_NYC_precipitation"], te["z_NYC_shortwave_radiation"]):
            o = out.setdefault(f"{day:%Y-%m-%d}", {}); o.setdefault(tag, [0]*24)[h] = round(float(v)) if v == v else None
            o.setdefault("T" + tag, [None]*24)[h] = round(float(t) * 9/5 + 32, 1); o.setdefault("D" + tag, [None]*24)[h] = round(float(dw) * 9/5 + 32, 1)
            o.setdefault("S" + tag, [None]*24)[h] = round(float(sw)); o["trainmaxT"] = round(float(hi) * 9/5 + 32, 1)
    print("month", m, "done", len(tr), flush=True)
for m in pd.date_range("2026-06-01", "2026-12-01", freq="MS"):
    for nm, fo, su in (("da", "damlbmp", "damlbmp_zone"), ("r5", "realtime", "realtime_zone")):
        z = zipfile.ZipFile(io.BytesIO(G["get"](f"{G['NY']}/{fo}/{m:%Y%m%d}{su}_csv.zip")))
        for n in z.namelist():
            q = pd.read_csv(z.open(n)); q = q[q.Name == Z]; k = f"{n[:4]}-{n[4:6]}-{n[6:8]}"
            if k not in out: continue
            t = pd.to_datetime(q["Time Stamp"]); v = q[[c for c in q.columns if c.startswith("LBMP")][0]].astype(float).to_numpy()
            if nm == "da" and len(v) == 24: out[k]["da"] = [round(x, 2) for x in v]
            if nm == "r5":
                T = ((t - pd.Timestamp(k)).dt.total_seconds() / 3600).to_numpy(); o = np.argsort(T); T, v = T[o], v[o]; s = np.r_[0, T[:-1]]; w = T - s; hr = np.minimum(np.floor((s + T) / 2), 23).astype(int)
                out[k]["rt"] = [round(float(np.sum(v[hr == h] * w[hr == h]) / np.sum(w[hr == h])), 2) if (hr == h).any() else None for h in range(24)]
for f in glob.glob(os.path.join(HERE, "prev", "**", "lab6_2026_results.json"), recursive=True):
    for r in json.load(open(f)):
        if r["date"] in out: out[r["date"]].setdefault("v4", [None]*24)[r["hour"]] = r["nA"]; out[r["date"]].setdefault("late", [None]*24)[r["hour"]] = r["no_late"]
for k, o in sorted(out.items()): print("HRS", k, json.dumps(o, separators=(",", ":")))
