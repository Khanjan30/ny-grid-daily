"""Experiment only. City cost of a forecast miss: hourly method vs five-minute method, plus what suppliers really bought and the published uplift."""
import io, json, zipfile, urllib.request, time, collections
import pandas as pd, numpy as np
B = "https://mis.nyiso.com/public/csv"
def get(u):
    for i in range(4):
        try:
            with urllib.request.urlopen(u, timeout=120) as r: return r.read()
        except Exception as e: err = e; time.sleep(3 * (i + 1))
    raise err
def month(folder, suffix, m):
    z = zipfile.ZipFile(io.BytesIO(get(f"{B}/{folder}/{m}{suffix}_csv.zip")))
    fr = {n[:8]: pd.read_csv(io.BytesIO(z.read(n))) for n in sorted(z.namelist())}
    miss = [k for k in fr if "N.Y.C." not in set(fr[k].get("Name", pd.Series(dtype=str)).astype(str))]
    want = [d.replace("-", "") for d in L if d.replace("-", "")[:6] == m[:6]]
    gone = [k for k in want if k not in fr]
    if miss or gone: print("GAP", folder, m, "no city rows:", miss, "not in bundle:", gone)
    if miss: print("SAMPLE", list(fr[miss[0]].columns), fr[miss[0]].head(3).to_string())
    for v in fr.values(): v.columns = [c.strip() for c in v.columns]
    out = pd.concat([v.assign(file=k) for k, v in fr.items()])
    out.columns = [c.strip() for c in out.columns]
    return out
L = {e["date"]: e for e in json.load(open("history/ledger.json")) if e.get("actual") and e.get("operator") and e.get("model")}
rows = []
for m in ["20260601","20260701","20260801","20260901","20261001","20261101","20261201"]:
    da, rt, r5 = month("damlbmp","damlbmp_zone",m), month("rtlbmp","rtlbmp_zone",m), month("realtime","realtime_zone",m)
    p5, bid = month("pal","pal",m), month("zonalBidLoad","zonalBidLoad",m)
    if m == "20260601":
        for n, d in [("da",da),("rt",rt),("r5",r5),("p5",p5),("bid",bid)]: print("COLS", n, list(d.columns)); print(d.head(2).to_string())
    pc = [c for c in da.columns if c.startswith("LBMP")][0]
    bn = [c for c in bid.columns if "Zone" in c or c == "Name"]; bn = [c for c in bn if c != "Time Zone"][0]
    for day, e in L.items():
        if day[:7].replace("-", "") != m[:6]: continue
        k = day.replace("-", "")
        try:
            D = da[(da.file == k) & (da.Name == "N.Y.C.")][pc].to_numpy(float)
            Rr = rt[(rt.file == k) & (rt.Name == "N.Y.C.")]
            R = Rr[pc].to_numpy(float)
            hourly_missing = len(R) == 0
            if hourly_missing: R = None
            if len(D) != 24 or (R is not None and len(R) != 24): print("SKIP", day, len(D), 0 if R is None else len(R)); continue
            q = r5[(r5.file == k) & (r5.Name == "N.Y.C.")].copy(); q["t"] = pd.to_datetime(q["Time Stamp"]); q = q.sort_values("t").drop_duplicates("t")
            l = p5[(p5.file == k) & (p5.Name == "N.Y.C.")].copy(); l["t"] = pd.to_datetime(l["Time Stamp"]); l = l.dropna(subset=["Load"]).sort_values("t")
            no5 = len(l) == 0
            if no5: l = pd.DataFrame({"t": pd.to_datetime([f"{day} {h:02d}:30" for h in range(24)]), "Load": np.array(e["actual"]["nyc"], float)})
            d0 = pd.Timestamp(day); T = (q.t - d0).dt.total_seconds().to_numpy() / 3600; P = q[pc].to_numpy(float)
            lt = (l.t - d0).dt.total_seconds().to_numpy() / 3600; lv = l.Load.to_numpy(float)
            start = np.r_[0, T[:-1]]; dt = T - start; hr = np.minimum(np.floor((start + T) / 2), 23).astype(int)
            a = np.array([lv[(lt > s + 1e-6) & (lt <= t + 1e-6)].mean() if ((lt > s + 1e-6) & (lt <= t + 1e-6)).any() else np.interp(t, lt, lv) for s, t in zip(start, T)])
            if no5: a = np.array(e["actual"]["nyc"], float)[hr]
            R5 = np.array([np.sum(P[hr == h] * dt[hr == h]) / np.sum(dt[hr == h]) for h in range(24)])
            A5 = np.array([np.sum(a[hr == h] * dt[hr == h]) / np.sum(dt[hr == h]) for h in range(24)])
            A = np.array(e["actual"]["nyc"], float)
            if R is None: R = R5
            b = bid[(bid.file == k) & (bid[bn] == "N.Y.C.")]
            num = {c: b[c].to_numpy(float) for c in b.columns if c not in ("Time Stamp","Time Zone",bn,"PTID","file")}
            r = {"d": day, "kind": e["kind"], "price_gap": round(float(np.abs(R5 - R).max()), 2), "load_gap": round(float(np.abs(A5 - A).mean()), 1), "cover": round(float(dt.sum()), 2), "bill": round(float(A @ D)), "rebuilt": hourly_missing, "no5": no5}
            for s in ("model", "operator"):
                F = np.array(e[s]["nyc"], float)
                r[s] = [round(float((A - F) @ (R - D))), round(float(np.sum((a - F[hr]) * P * dt) - (A5 - F) @ D)), round(float(np.maximum(A - F, 0).sum())), round(float(np.maximum(F - A, 0).sum()))]
            tot = num["Energy Bid Load"] + num["Bilateral Load"] + num["Price Cap Load"]
            net = tot + num["Virtual Load"] + num["Virtual Supply"]
            if len(tot) == 24:
                for nm, F in (("bought", tot), ("bought_net", net)): r[nm] = [round(float((A - F) @ (R - D))), 0, round(float(np.maximum(A - F, 0).sum())), round(float(np.maximum(F - A, 0).sum()))]
            r["bids"] = {c: round(float(v.sum())) for c, v in num.items()}
            r["act"] = round(float(A.sum()))
            rows.append(r); print("ROW", json.dumps(r, separators=(",", ":")))
        except Exception as x: print("ERR", day, repr(x)[:200])
for m in ["202606","202607","202608","202609","202610","202611"]:
    u = pd.read_csv(io.BytesIO(get(f"{B}/ZonalUplift/{m}15zonaluplift.csv"))); u.columns = [c.strip() for c in u.columns]
    u["Uplift Payment Amount"] = pd.to_numeric(u["Uplift Payment Amount"].astype(str).str.replace(",", ""), errors="coerce")
    g = u.groupby("Uplift Payment Category")["Uplift Payment Amount"].sum()
    for k, v in g.items(): print("UPL", m, round(v), "|", k)
    x = u[u["Uplift Payment Category"].str.contains("orecast")]
    for k, v in x.groupby(["Market Day", "Uplift Payment Category"])["Uplift Payment Amount"].sum().items():
        if v: print("UPLDAY", k, round(v))
