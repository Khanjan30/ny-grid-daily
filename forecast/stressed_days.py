"""Stressed days test: the analysis. Written and committed BEFORE any results existed (Dec 26, 2026).
Rules: project doc "Grid Pulse - Stressed Days Test Rules". Input: one row per hour with
date, hour, sa/sp/so (state actual, ours, operator), na/np/no (New York City), rt, da (prices), temp (day-ahead weather, F)."""
import json, sys
import pandas as pd

def daily(h):
    out = []
    for d, g in h.groupby("date"):
        if len(g) < 24 or g[["sa", "sp", "so", "na", "np", "no", "rt", "da", "temp"]].isna().any().any(): continue
        r = {"date": d, "demand": g.sa.max(), "rt": g.rt.max(), "da": g.da.max(), "wx": abs(g.temp.mean() - 65)}
        for a, (x, p, o) in {"state": ("sa", "sp", "so"), "nyc": ("na", "np", "no")}.items():
            k = g[x].idxmax()
            for n, c in (("ours", p), ("op", o)):
                r[f"{a}_{n}"] = float((abs(g[c] - g[x]) / g[x]).mean() * 100)
                r[f"{a}_{n}_bias"] = float((g[c].sum() / g[x].sum() - 1) * 100)
                r[f"{a}_{n}_peak"] = float((g.loc[k, c] / g.loc[k, x] - 1) * 100)
                r[f"{a}_{n}_max"] = float(g[c].max())
            r[f"{a}_max"] = float(g[x].max())
        out.append(r)
    return pd.DataFrame(out)

def pick(y, first, second, n):
    a = list(y.sort_values(first, ascending=False).date[: n // 2])
    b = [d for d in y.sort_values(second, ascending=False).date if d not in a][: n - n // 2]
    return a + b

def summary(t, a):
    o, p = t[f"{a}_ours"], t[f"{a}_op"]; ro, rp = o.map("{:.1f}".format).astype(float), p.map("{:.1f}".format).astype(float)
    m = lambda s: round(float(s.mean()), 2)
    return {"days": len(t), "miss": [m(o), m(p)], "peak_miss": [m(t[f"{a}_ours_peak"].abs()), m(t[f"{a}_op_peak"].abs())],
            "bias": [m(t[f"{a}_ours_bias"]), m(t[f"{a}_op_bias"])], "peak_bias": [m(t[f"{a}_ours_peak"]), m(t[f"{a}_op_peak"])],
            "won": int((ro < rp).sum()), "lost": int((ro > rp).sum()), "tied": int((ro == rp).sum())}

def verdict(R, a):
    good = bad = 0
    for y in ("2024", "2025", "2026"):
        s = [R["20"][y][l][a] for l in ("A", "B")]
        g = all(x["miss"][0] < x["miss"][1] and x["peak_miss"][0] < x["peak_miss"][1] and x["won"] > x["lost"] for x in s)
        b = all(x["miss"][0] > x["miss"][1] and x["peak_miss"][0] > x["peak_miss"][1] and x["won"] < x["lost"] for x in s)
        good += g; bad += b
    return "clear win" if good >= 2 else "clear loss" if bad >= 2 else "not proven"

def analyse(h):
    D = daily(h); D["year"] = pd.to_datetime(D.date).dt.year.astype(str); R = {"finished_days": len(D), "picked": {}, "warnings": {}, "all_days": {}}
    for n in (10, 20, 30):
        R[str(n)] = {}
        for y, Y in list(D.groupby("year")):
            L = {"A": pick(Y, "demand", "rt", n), "B": pick(Y, "wx", "da", n)}
            R[str(n)][y] = {l: {a: summary(Y[Y.date.isin(v)], a) for a in ("state", "nyc")} for l, v in L.items()}
            if n == 20: R["picked"][y] = L
        for l in ("A", "B"):
            days = [d for y, Y in D.groupby("year") for d in (pick(Y, "demand", "rt", n) if l == "A" else pick(Y, "wx", "da", n))]
            R[str(n)].setdefault("all", {})[l] = {a: summary(D[D.date.isin(days)], a) for a in ("state", "nyc")}
    for y, Y in D.groupby("year"):
        R["all_days"][y] = {a: summary(Y, a) for a in ("state", "nyc")}; R["warnings"][y] = {}
        for a in ("state", "nyc"):
            top = lambda c: set(Y.sort_values(c, ascending=False).date[:10]); true = top(f"{a}_max"); best = Y.loc[Y[f"{a}_max"].idxmax()]
            R["warnings"][y][a] = {"ours_caught_of_10": len(true & top(f"{a}_ours_max")), "op_caught_of_10": len(true & top(f"{a}_op_max")), "peak_day": best.date,
                "peak_day_rank_ours": int((Y[f"{a}_ours_max"] > best[f"{a}_ours_max"]).sum() + 1), "peak_day_rank_op": int((Y[f"{a}_op_max"] > best[f"{a}_op_max"]).sum() + 1)}
    R["verdict"] = {a: verdict(R, a) for a in ("state", "nyc")}
    return R, D

if __name__ == "__main__":
    R, D = analyse(pd.DataFrame(json.load(open(sys.argv[1]))["hours"])); print(json.dumps(R, indent=1))
