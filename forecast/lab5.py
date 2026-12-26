"""Forecast lab, round 5: the stressed days test (experiment only, never touches the live forecast).
Model version 3 exactly as live, January 2024 to November 2026, retrained each month on earlier days only,
weather as forecast a day ahead. Scored by stressed_days.py, whose rules were fixed before this ran."""
import os, io, json, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); os.environ.setdefault("WX_CACHE", os.path.join(HERE, "wx_cache"))
src = open(os.path.join(HERE, "daily.py")).read().split("# ---------- train one model per area")[0]
exec(compile(src, os.path.join(HERE, "daily.py"), "exec"))
from stressed_days import analyse
FROM, TO = pd.Timestamp("2024-01-01"), pd.Timestamp("2026-11-30")

def months(folder, name, first=FROM, read=None):
    out = []
    for m in pd.date_range(first, TO, freq="MS"):
        z = zipfile.ZipFile(io.BytesIO(get(f"{NY}/{folder}/{m:%Y%m%d}{name}_csv.zip")))
        for n in z.namelist(): out.append(read(n, pd.read_csv(z.open(n))))
    return pd.concat(out)
def iso_read(n, d):
    d["ts"] = pd.to_datetime(d["Time Stamp"]); return d[d.ts.dt.normalize() == pd.to_datetime(n[:8]) + pd.Timedelta(days=1)]
iso = months("isolf", "isolf", FROM - pd.DateOffset(months=1), iso_read)
iso = iso.groupby([iso.ts.dt.normalize().rename("date"), iso.ts.dt.hour.rename("hour")])[["NYISO", "N.Y.C."]].mean().reset_index()
iso.columns = ["date", "hour", "so", "no"]
def price(folder, name):
    d = months(folder, name, read=lambda n, d: d[["Time Stamp", "Name", "LBMP ($/MWHr)"]])
    ts = pd.to_datetime(d["Time Stamp"]); 
    if folder == "realtime": ts = ts - pd.Timedelta(seconds=1)   # real-time stamps mark the END of each 5 minutes
    d = d.assign(date=ts.dt.normalize(), hour=ts.dt.hour)
    return d.pivot_table(index=["date", "hour"], columns="Name", values="LBMP ($/MWHr)", aggfunc="mean")[ZONES]
da, rt = price("damlbmp", "damlbmp_zone"), price("realtime", "realtime_zone"); print("prices ok", len(da), len(rt), flush=True)

parts = []
for m in pd.date_range(FROM, TO, freq="MS"):
    te = df[(df.date >= m) & (df.date < m + pd.DateOffset(months=1))]; p = {}
    for z in ZONES:
        tr = df[df[z].notna() & df[f"{z}_lag7"].notna() & (df.date < m)]
        p[z] = fit_zone(z, tr)(te)
    parts.append(pd.DataFrame({"date": te.date, "hour": te.hour, "sa": te[ZONES].sum(axis=1, min_count=11), "sp": sum(p.values()),
                               "na": te["N.Y.C."], "np": p["N.Y.C."], "temp": te["zs_temperature_2m"] * 9 / 5 + 32}))
    print("month", f"{m:%Y-%m}", "done, trained on", len(tr), "hours", flush=True)
h = pd.concat(parts).merge(iso, on=["date", "hour"], how="left").set_index(["date", "hour"])
w = df.set_index(["date", "hour"])[ZONES]
h["rt"] = (rt * w).sum(axis=1, min_count=11) / w.sum(axis=1)                  # list A: weighted by actual demand
h["da"] = (da * share[ZONES]).sum(axis=1, min_count=11)                       # list B: fixed weights, nothing from the day itself
h = h.reset_index(); h["date"] = h.date.dt.strftime("%Y-%m-%d")
R, D = analyse(h)
json.dump({"results": R, "days": D.round(3).to_dict("records")}, open(os.path.join(HERE, "lab5_results.json"), "w"))
json.dump({"hours": h.round(2).astype(object).where(h.notna(), None).to_dict("records")}, open(os.path.join(HERE, "lab5_hours_results.json"), "w"))
print("RESULTS", json.dumps(R), flush=True)
keep = sorted({d for y in R["picked"].values() for l in y.values() for d in l})
for r in D[D.date.isin(keep)].round(2).to_dict("records"): print("DAY", json.dumps(r), flush=True)
