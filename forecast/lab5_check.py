"""Stressed days test, reporting step: prints the locked results and the bias check recorded in the rules on
Dec 26, 2026 at 6:46 PM (each side's usual bias removed using the previous 28 known days). Same picked days."""
import json, sys
import pandas as pd
from stressed_days import analyse, summary, verdict
H = pd.DataFrame(json.load(open(sys.argv[1] + "/lab5_hours_results.json"))["hours"])
R, D = analyse(H.copy()); c = H.copy()
for x, cs in (("sa", ("sp", "so")), ("na", ("np", "no"))):
    for k in cs:
        g = c.dropna(subset=[x, k]).groupby("date")[[x, k]].sum()
        r = (g[x].rolling(28, min_periods=14).sum() / g[k].rolling(28, min_periods=14).sum()).shift(2)
        c[k] = c[k].astype(float) * c.date.map(r)
R3, D3 = analyse(c); F = {"20": {}}
for y, L in R["picked"].items(): F["20"][y] = {l: {a: summary(D3[D3.date.isin(v)], a) for a in ("state", "nyc")} for l, v in L.items()}
print("LOCKED", json.dumps(R["verdict"]), "days", R["finished_days"])
for n in ("20", "10", "30"):
    for y in R[n]:
        for l in ("A", "B"):
            for a in ("state", "nyc"): print("SET", n, y, l, a, json.dumps(R[n][y][l][a]))
for y in R["warnings"]:
    for a in ("state", "nyc"): print("PEAKDAYS", y, a, json.dumps(R["warnings"][y][a])); print("ALLDAYS", y, a, json.dumps(R["all_days"][y][a]))
print("BIASFREE verdict", {a: verdict(F, a) for a in ("state", "nyc")})
for y in F["20"]:
    for l in ("A", "B"):
        for a in ("state", "nyc"): print("BIASFREE", y, l, a, json.dumps(F["20"][y][l][a]))
