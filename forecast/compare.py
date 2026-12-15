"""Builds public/compare.json: every model version's saved forecast for each day since 2026-12-01, side by side.

Sources (each forecast was saved before its day started, and is never changed afterwards):
  history/ledger.json            the official live record (whichever version was live that day)
  history/shadow_v1_ledger.json  version 1, kept running as a check
  history/shadow_v2_ledger.json  version 2, kept running as a check
  history/model_v3_ledger.json   version 3's own record (includes days when another version was live)
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); H = os.path.join(HERE, "history")
OUT = os.path.join(os.path.dirname(HERE), "public", "compare.json")
FROM = "2026-12-01"
load = lambda n: json.load(open(os.path.join(H, n))) if os.path.exists(os.path.join(H, n)) else []

days = {}
def add(e, version, live=False):
    if e.get("kind") != "live" or e["date"] < FROM or not e.get("model"): return
    d = days.setdefault(e["date"], {"date": e["date"], "versions": {}})
    v = d["versions"].setdefault(str(version), {"issued": e.get("issued"), "load": e["model"]["load"], "nyc": e["model"]["nyc"]})
    if live: d["live_version"] = version
    if e.get("operator") and not d.get("operator"): d["operator"] = e["operator"]
    if e.get("actual") and min(min(e["actual"]["load"]), min(e["actual"]["nyc"])) > 0 and not d.get("actual"): d["actual"] = e["actual"]
for e in load("ledger.json"): add(e, e.get("version", 1), live=True)
for n, v in (("shadow_v1_ledger.json", 1), ("shadow_v2_ledger.json", 2), ("model_v3_ledger.json", 3)):
    for e in load(n): add(e, v)

def mape(p, a): p, a = np.array(p, float), np.array(a, float); return round(float(np.mean(np.abs(p - a) / a) * 100), 2)
summary = {}
for d in days.values():
    if not d.get("actual"): continue
    for area in ("load", "nyc"):
        if d.get("operator"):
            d.setdefault("score", {}).setdefault("operator", {})[area] = mape(d["operator"][area], d["actual"][area])
        for v, f in d["versions"].items():
            f.setdefault("score", {})[area] = mape(f[area], d["actual"][area])
# averages only over days where every version being compared has a forecast, so the comparison is like for like
for area in ("load", "nyc"):
    for v in ("1", "2", "3"):
        rows = [d for d in days.values() if d.get("actual") and v in d["versions"]]
        if rows:
            summary.setdefault(area, {})[v] = {"days": len(rows), "avg": round(float(np.mean([d["versions"][v]["score"][area] for d in rows])), 2),
                                               "operator_same_days": (lambda o: round(float(np.mean(o)), 2) if o else None)([d["score"]["operator"][area] for d in rows if d.get("score", {}).get("operator")])}
json.dump({"days": sorted(days.values(), key=lambda d: d["date"]), "summary": summary}, open(OUT, "w"), separators=(",", ":"))
print("compare.json:", len(days), "days", json.dumps(summary))
