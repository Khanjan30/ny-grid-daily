"""Scores the version 4 candidates exactly as the rules say. Args: folder with everything."""
import glob, json, sys
import pandas as pd
from stressed_days import daily, pick, summary
f = lambda n: glob.glob(f"{sys.argv[1]}/**/{n}", recursive=True)
H = pd.DataFrame(json.load(open(f("lab5_hours_results.json")[0]))["hours"])
C = pd.concat([pd.DataFrame(json.load(open(x))) for x in f("lab6_*_results.json")]); H = H.merge(C, on=["date", "hour"], how="left")
base = daily(H[["date", "hour", "sa", "sp", "so", "na", "np", "no", "rt", "da", "temp"]]); base["y"] = base.date.str[:4]
L = {y: {"A": pick(Y, "demand", "rt", 20), "B": pick(Y, "wx", "da", 20)} for y, Y in base.groupby("y")}
H["s3"], H["n3"] = H.sp, H.np; H["sD"], H["nD"] = (H.sp + H.sB) / 2, (H.np + H.nB) / 2
H["sop"], H["nop"], H["slate"], H["nlate"] = H.so, H.no, H.so_late, H.no_late
for a, s in (("sa", "s"), ("na", "n")):
    for k in ("op", "late"):
        g = H.dropna(subset=[a, s + k]).groupby("date")[[a, s + k]].sum(); r = (g[a].rolling(28, min_periods=14).sum() / g[s + k].rolling(28, min_periods=14).sum()).shift(2)
        H[s + k + "fix"] = H[s + k].astype(float) * H.date.map(r)
T = {}
for k in ("3", "A", "B", "C", "D", "op", "opfix", "late", "latefix"):
    h = H[["date", "hour", "sa", "na", "rt", "da", "temp"]].copy(); h["sp"], h["np"] = H["s" + k], H["n" + k]; h["so"], h["no"] = H.sopfix, H.nopfix
    D = daily(h); D["y"] = D.date.str[:4]; T[k] = {}
    for y, Y in list(D.groupby("y")):
        T[k][y] = {a: {"all": summary(Y, a), "A": summary(Y[Y.date.isin(L[y]["A"])], a), "B": summary(Y[Y.date.isin(L[y]["B"])], a)} for a in ("state", "nyc")}
        for a in ("state", "nyc"):
            t = lambda c: set(Y.sort_values(c, ascending=False).date[:10]); T[k][y][a]["caught"] = len(t(f"{a}_max") & t(f"{a}_ours_max"))
def pts(k): return round(sum(T[k][y][a]["all"]["miss"][0] + T[k][y][a]["A"]["peak_miss"][0] + T[k][y][a]["B"]["peak_miss"][0] for y in ("2024", "2025") for a in ("state", "nyc")), 2)
S = {k: pts(k) for k in "ABCD"}; best = min(S, key=S.get); print("CHOICE", S, "version 3:", pts("3"), "opfix:", pts("opfix"), "->", best)
for y in ("2024", "2025", "2026"):
    for a in ("state", "nyc"):
        for k in T:
            q = T[k][y][a]; print("ROW", y, a, k.ljust(7), "all", q["all"]["miss"][0], q["all"]["peak_miss"][0], "n", q["all"]["days"], "| A", q["A"]["miss"][0], q["A"]["peak_miss"][0], "bias", q["A"]["peak_bias"][0], "| B", q["B"]["miss"][0], q["B"]["peak_miss"][0], "bias", q["B"]["peak_bias"][0], "| caught", q["caught"], "| vs opfix W/L", q["all"]["won"], q["all"]["lost"])
for a in ("state", "nyc"):
    for nm, i, j in (("all days miss", "all", "miss"), ("list A miss", "A", "miss"), ("list B miss", "B", "miss"), ("list A peak", "A", "peak_miss"), ("list B peak", "B", "peak_miss")):
        x, v, o = [T[k]["2026"][a][i][j][0] for k in (best, "3", "opfix")]; print("PASS" if x < v and x < o else "MISS", a, nm, "new", x, "v3", v, "opfix", o)
