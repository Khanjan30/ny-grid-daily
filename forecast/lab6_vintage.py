"""Which issue of the grid operator's forecast are we comparing with? (diagnostic, experiment only)
For each day D, scores the forecast for D found in the file named D-1 (what the site uses) and in the file named D."""
import io, os, json, zipfile, urllib.request, email.utils
import pandas as pd
NY = "https://mis.nyiso.com/public/csv"; HERE = os.path.dirname(os.path.abspath(__file__))
g = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "grid-pulse-forecast"}), timeout=120)
A, B, ACT, ST = [], [], [], []
for m in pd.date_range("2023-12-01", "2026-12-01", freq="MS"):
    z = zipfile.ZipFile(io.BytesIO(g(f"{NY}/isolf/{m:%Y%m%d}isolf_csv.zip").read()))
    for i in z.infolist():
        d = pd.read_csv(z.open(i)); d["ts"] = pd.to_datetime(d["Time Stamp"]); f = pd.to_datetime(i.filename[:8])
        ST.append((f, pd.Timestamp(*i.date_time), d.ts.min(), d.ts.max()))
        A.append(d[d.ts.dt.normalize() == f + pd.Timedelta(days=1)]); B.append(d[d.ts.dt.normalize() == f])
    z = zipfile.ZipFile(io.BytesIO(g(f"{NY}/palIntegrated/{m:%Y%m%d}palIntegrated_csv.zip").read()))
    for n in z.namelist(): ACT.append(pd.read_csv(z.open(n)))
S = pd.DataFrame(ST, columns=["file", "zipped", "first", "last"]); print(S.tail(6).to_string()); print("first day in file minus file name:", (S["first"].dt.normalize() - S.file).value_counts().to_dict())
a = pd.concat(ACT); a["ts"] = pd.to_datetime(a["Time Stamp"]); a = a.pivot_table(index="ts", columns="Name", values="Integrated Load"); a["NYISO"] = a.sum(axis=1, min_count=11)
P, Q = [pd.concat(x).drop_duplicates("ts").set_index("ts") for x in (A, B)]
for c in ("NYISO", "N.Y.C."):
    t = pd.DataFrame({"a": a[c], "older": P[c], "newer": Q[c]}).dropna(); print(c, "hours", len(t), "hours where the two differ", int((t.older != t.newer).sum()))
    for y, G in list(t.groupby(t.index.year)) + [("Dec 2026", t[t.index >= "2026-12-01"])]:
        e = lambda k: round(float((abs(G[k] - G.a) / G.a).mean() * 100), 2); b = lambda k: round(float((G[k].sum() / G.a.sum() - 1) * 100), 2)
        print("VINTAGE", c, y, "older miss", e("older"), "bias", b("older"), "| newer miss", e("newer"), "bias", b("newer"))
for f in ("20261225", "20261226", "20261227"):
    try: r = g(f"{NY}/isolf/{f}isolf.csv"); print("FILE", f, "last changed", r.headers.get("Last-Modified"))
    except Exception as e: print("FILE", f, e)
