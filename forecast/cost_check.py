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
    out = pd.concat([pd.read_csv(io.BytesIO(z.read(n))).assign(file=n[:8]) for n in sorted(z.namelist())])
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
            if len(D) != 24 or len(R) != 24: print("SKIP", day, len(D), len(R)); continue
            q = r5[(r5.file == k) & (r5.Name == "N.Y.C.")].copy(); q["t"] = pd.to_datetime(q["Time Stamp"]); q = q.sort_values("t").drop_duplicates("t")
            l = p5[(p5.file == k) & (p5.Name == "N.Y.C.")].copy(); l["t"] = pd.to_datetime(l["Time Stamp"]); l = l.dropna(subset=["Load"]).sort_values("t")
            d0 = pd.Timestamp(day); T = (q.t - d0).dt.total_seconds().to_numpy() / 3600; P = q[pc].to_numpy(float)
            lt = (l.t - d0).dt.total_seconds().to_numpy() / 3600; lv = l.Load.to_numpy(float)
            start = np.r_[0, T[:-1]]; dt = T - start; hr = np.minimum(np.floor((start + T) / 2), 23).astype(int)
            a = np.array([lv[(lt > s + 1e-6) & (lt <= t + 1e-6)].mean() if ((lt > s + 1e-6) & (lt <= t + 1e-6)).any() else np.interp(t, lt, lv) for s, t in zip(start, T)])
            R5 = np.array([np.sum(P[hr == h] * dt[hr == h]) / np.sum(dt[hr == h]) for h in range(24)])
            A5 = np.array([np.sum(a[hr == h] * dt[hr == h]) / np.sum(dt[hr == h]) for h in range(24)])
            A = np.array(e["actual"]["nyc"], float)
            b = bid[(bid.file == k) & (bid[bn] == "N.Y.C.")]
            num = {c: b[c].to_numpy(float) for c in b.columns if c not in ("Time Stamp","Time Zone",bn,"PTID","file")}
            r = {"d": day, "kind": e["kind"], "price_gap": round(float(np.abs(R5 - R).max()), 2), "load_gap": round(float(np.abs(A5 - A).mean()), 1), "cover": round(float(dt.sum()), 2), "bill": round(float(A @ D))}
            for s in ("model", "operator"):
                F = np.array(e[s]["nyc"], float)
                r[s] = [round(float((A - F) @ (R - D))), round(float(np.sum((a - F[hr]) * P * dt) - (A5 - F) @ D)), round(float(np.maximum(A - F, 0).sum())), round(float(np.maximum(F - A, 0).sum()))]
            r["bids"] = {c: round(float(v.sum())) for c, v in num.items()}
            r["act"] = round(float(A.sum()))
            rows.append(r); print("ROW", json.dumps(r, separators=(",", ":")))
        except Exception as x: print("ERR", day, repr(x)[:200])
for m in ["202606","202607","202608","202609","202610","202611"]:
    try:
        u = pd.read_csv(io.BytesIO(get(f"{B}/ZonalUplift/{m}15zonaluplift.csv")))
        if m == "202606": print("COLS uplift", list(u.columns)); print(u.head(4).to_string())
        c = [x for x in u.columns if u[x].dtype == object and u[x].nunique() < 40]
        v = [x for x in u.columns if "pay" in x.lower() or "uplift" in x.lower() or "$" in x or "amount" in x.lower()]
        v = [x for x in v if u[x].dtype != object]
        print("UPLIFT", m, c, v); print(u.groupby([x for x in c if "ate" not in x or "ateg" in x])[v].sum().to_string())
    except Exception as x: print("ERR uplift", m, repr(x)[:200])
