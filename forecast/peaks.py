"""Experiment only. If a building cut use on alert days, how many alerts a year would it take to catch the hour that sets its capacity tag?
Rule fixed before running: weekdays in July and August except July 4. Alert when the day-ahead forecast of the state's peak is at least X% of the
highest reference so far = max(90% of the previous summer's July-August peak, highest actual peak so far this July-August). X = 100, 98, 96, 94, 92."""
import io, json, glob, zipfile, urllib.request, time, datetime as dt
import pandas as pd
B = "https://mis.nyiso.com/public/csv"
def get(u):
    for i in range(4):
        try: return urllib.request.urlopen(u, timeout=120).read()
        except Exception as e: err = e; time.sleep(3)
    raise err
def mon(folder, suf, m):
    z = zipfile.ZipFile(io.BytesIO(get(f"{B}/{folder}/{m}01{suf}_csv.zip"))); return {n[:8]: pd.read_csv(z.open(n)) for n in z.namelist()}
act, op = {}, {}
for y in (2023, 2024, 2025, 2026):
    for mm in ("06", "07", "08"):
        for k, d in mon("palIntegrated", "palIntegrated", f"{y}{mm}").items():
            s = d.groupby("Time Stamp")["Integrated Load"].sum(); act[k] = (round(float(s.max())), s.idxmax()[11:16])
        if y > 2023:
            for k, d in mon("isolf", "isolf", f"{y}{mm}").items():
                t = pd.to_datetime(d["Time Stamp"]); x = d[t.dt.strftime("%Y%m%d") == k]     # posted about 8 AM the day before
                if len(x): op[k] = (round(float(x["NYISO"].max())), f"{pd.to_datetime(x.loc[x['NYISO'].idxmax(), 'Time Stamp']):%H:%M}")
our = {}
for f in glob.glob("prev/**/*.json", recursive=True):
    j = json.load(open(f)); print("FILE", f, type(j).__name__, len(j), str(j[0] if isinstance(j, list) else list(j.items())[:1])[:300])
    if isinstance(j, list) and j and "sA" in j[0]:
        for r in j:
            k = r["date"].replace("-", ""); v = our.setdefault(k, [0, ""]); 
            if r["sA"] > v[0]: our[k] = [round(r["sA"]), f"{r['hour']:02d}:00"]
def ok(k):
    d = dt.date(int(k[:4]), int(k[4:6]), int(k[6:])); return d.month in (7, 8) and d.weekday() < 5 and (d.month, d.day) != (7, 4)
for y in (2024, 2025, 2026):
    days = sorted(k for k in act if k[:4] == str(y) and ok(k)); pk = max(days, key=lambda k: act[k][0]); prev = max(act[k][0] for k in act if k[:4] == str(y - 1) and ok(k))
    allpk = max((k for k in act if k[:4] == str(y)), key=lambda k: act[k][0])
    print("YEAR", y, "peak day", pk, act[pk], "ours", our.get(pk), "op", op.get(pk), "| any-day June-Aug peak", allpk, act[allpk], "top5", sorted(((act[k][0], k, act[k][1]) for k in days), reverse=True)[:5], "missing op", sum(k not in op for k in days), "missing ours", sum(k not in our for k in days))
    for nm, F in (("ours", our), ("operator", op)):
        for X in (100, 98, 96, 94, 92):
            ref = .9 * prev; al = []
            for k in days:
                if k in F and F[k][0] >= X / 100 * ref: al.append(k)
                if dt.date(int(k[:4]), int(k[4:6]), int(k[6:])): ref = max(ref, act[k][0])
            hr = int(F[pk][1][:2]) - int(act[pk][1][:2]) if pk in F else None
            print("RULE", y, nm, X, "alerts", len(al), "caught", pk in al, "hour off", hr)
