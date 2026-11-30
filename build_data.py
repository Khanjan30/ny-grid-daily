"""Download two years of NYISO public data and aggregate to hourly per-day JSON.

Datasets (mis.nyiso.com/public/csv/...):
  rtfuelmix            5-min generation by fuel
  ExternalLimitsFlows  5-min scheduled flows on external interfaces (incl. HQ_CHPE)
  palIntegrated        hourly integrated actual load by zone
  btmactualforecast    hourly estimated behind-the-meter (rooftop) solar by zone
"""
import csv, io, json, os, sys, zipfile, urllib.request, datetime as dt
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

BASE = "https://mis.nyiso.com/public/csv"
# Last complete day in New York (UTC-5 is close enough to pick the date), two years back.
END = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=5)).date() - dt.timedelta(days=1)
START = END - dt.timedelta(days=729)
OUT = sys.argv[1] if len(sys.argv) > 1 else "out"

DATASETS = {
    "rtfuelmix": ("rtfuelmix", "{d}rtfuelmix.csv", "{m}rtfuelmix_csv.zip"),
    "flows": ("ExternalLimitsFlows", "{d}ExternalLimitsFlows.csv", "{m}ExternalLimitsFlows_csv.zip"),
    "pal": ("palIntegrated", "{d}palIntegrated.csv", "{m}palIntegrated_csv.zip"),
    "btm": ("btmactualforecast", "{d}BTMEstimatedActual.csv", "{m}BTMEstimatedActual_csv.zip"),
    "price": ("rtlbmp", "{d}rtlbmp_zone.csv", "{m}rtlbmp_zone_csv.zip"),
}
ZONES = ["WEST", "GENESE", "CENTRL", "NORTH", "MHK VL", "CAPITL", "HUD VL", "MILLWD", "DUNWOD", "N.Y.C.", "LONGIL"]
# weather stations for the temperature strip, weighted roughly by share of state demand
CITIES = {"nyc": (40.71, -74.01, 0.36), "li": (40.79, -73.10, 0.14), "west": (42.89, -78.88, 0.10),
          "roch": (43.16, -77.61, 0.07), "syr": (43.05, -76.15, 0.10), "alb": (42.65, -73.76, 0.23)}

# External interfaces that together make up New York's net interchange.
# SCH - HQ_IMPORT_EXPORT is left out: it is a subset of SCH - HQ - NY.
INTERFACES = {
    "SCH - HQ - NY": "hq_massena", "SCH - HQ_CEDARS": "hq_cedars", "SCH - HQ_CHPE": "chpe",
    "SCH - NE - NY": "ne_ac", "SCH - NPX_1385": "ne_1385", "SCH - NPX_CSC": "ne_csc",
    "SCH - OH - NY": "ontario", "SCH - PJ - NY": "pjm_ac", "SCH - PJM_HTP": "pjm_htp",
    "SCH - PJM_NEPTUNE": "pjm_neptune", "SCH - PJM_VFT": "pjm_vft",
}
FUEL = {"Nuclear": "nuclear", "Hydro": "hydro", "Wind": "wind", "Other Renewables": "otherren",
        "Natural Gas": "gas", "Dual Fuel": "gas", "Other Fossil Fuels": "oil"}


def get(url, tries=4):
    import time as _t
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return r.read()
        except Exception as e:
            err = e
            _t.sleep(10 * (i + 1) if "429" in str(e) else 1)
    raise err


def months():
    m = dt.date(START.year, START.month, 1)
    while m <= END:
        yield m
        m = dt.date(m.year + (m.month == 12), m.month % 12 + 1, 1)


def fetch_month(key, m):
    folder, daily, monthly = DATASETS[key]
    texts = {}
    try:
        z = zipfile.ZipFile(io.BytesIO(get(f"{BASE}/{folder}/{monthly.format(m=m.strftime('%Y%m%d'))}")))
        for n in z.namelist():
            texts[n[:8]] = z.read(n).decode("utf-8", "replace")
    except Exception as e:
        print("zip miss", key, m, e, flush=True)
    # fill any day missing from the zip with the daily file
    d = m
    while d.month == m.month:
        if START <= d <= END and d.strftime("%Y%m%d") not in texts:
            try:
                texts[d.strftime("%Y%m%d")] = get(f"{BASE}/{folder}/{daily.format(d=d.strftime('%Y%m%d'))}").decode("utf-8", "replace")
            except Exception as e:
                print("day miss", key, d, e, flush=True)
        d += dt.timedelta(days=1)
    return key, texts


def parse_ts(s):
    s = s.strip().strip('"')
    date, time = s.split(" ")
    mo, da, yr = date.split("/")
    return f"{yr}-{int(mo):02d}-{int(da):02d}", int(time.split(":")[0])


acc = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0.0, 0])))

jobs = [(k, m) for k in DATASETS for m in months()]
print("jobs", len(jobs), "from", START, "to", END, flush=True)
with ThreadPoolExecutor(8) as ex:
    results = list(ex.map(lambda a: fetch_month(*a), jobs))

# (dataset, raw ts) -> (series, raw category) -> [sum, count]. On the fall-back day the
# repeated 1 AM hour reuses the same timestamps, so duplicates are averaged, not summed.
inst = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
def put(key, ts, series, cat, v):
    c = inst[(key, ts)][(series, cat)]; c[0] += v; c[1] += 1
for key, texts in results:
    for text in texts.values():
        if not text.lstrip().startswith(('"', "T")):
            continue
        rows = csv.reader(io.StringIO(text))
        header = next(rows)
        for r in rows:
            if len(r) < 4:
                continue
            try:
                if key == "rtfuelmix":
                    s = FUEL.get(r[2]); v = float(r[3])
                    if s: put(key, r[0], s, r[2], v)
                elif key == "flows":
                    s = INTERFACES.get(r[1]); v = float(r[3])
                    if s: put(key, r[0], s, r[1], v)
                elif key == "pal":
                    v = float(r[4]); put(key, r[0], "load", r[2], v)
                    if r[2] == "N.Y.C.": put(key, r[0], "nyc", r[2], v)
                elif key == "btm":
                    v = float(r[3]); put(key, r[0], "solar", r[2], v)
                elif key == "price":
                    if r[1] in ZONES: put(key, r[0], "p_" + r[1], r[1], float(r[3]))
            except ValueError:
                pass

for (key, ts), cats in inst.items():
    date, hour = parse_ts(ts)
    vals = defaultdict(float)
    for (s, cat), (tot, cnt) in cats.items():
        vals[s] += tot / cnt
    for s, v in vals.items():
        a = acc[date][hour][s]; a[0] += v; a[1] += 1

SERIES = ["nuclear", "hydro", "wind", "otherren", "solar", "gas", "oil", "chpe", "imports",
          "load", "nyc", "hq_massena", "ne_total", "pjm_total", "ontario", "hq_cedars"]

os.makedirs(f"{OUT}/data", exist_ok=True)
index, by_month = [], defaultdict(dict)
d = START
while d <= END:
    ds = d.isoformat()
    hours = acc.get(ds, {})
    H = []
    for h in range(24):
        hv = hours.get(h) or hours.get(h - 1) or hours.get(h + 1) or {}
        avg = {s: (v[0] / v[1]) for s, v in hv.items() if v[1]}
        g = lambda k: avg.get(k, 0.0)
        net_other = sum(g(k) for k in INTERFACES.values()) - g("chpe")
        row = {
            "nuclear": g("nuclear"), "hydro": g("hydro"), "wind": g("wind"), "otherren": g("otherren"),
            "solar": g("solar"), "gas": g("gas"), "oil": g("oil"), "chpe": g("chpe"), "imports": net_other,
            "load": g("load"), "nyc": g("nyc"), "hq_massena": g("hq_massena"),
            "ne_total": g("ne_ac") + g("ne_1385") + g("ne_csc"),
            "pjm_total": g("pjm_ac") + g("pjm_htp") + g("pjm_neptune") + g("pjm_vft"),
            "ontario": g("ontario"), "hq_cedars": g("hq_cedars"),
        }
        H.append([round(row[s]) for s in SERIES])
    have = bool(hours) and sum(r[SERIES.index("load")] for r in H) > 0
    if have:
        by_month[ds[:7]][ds] = H
        col = lambda s: [r[SERIES.index(s)] for r in H]
        load = col("load")
        peak_h = max(range(24), key=lambda i: load[i])
        index.append({
            "d": ds,
            "load_gwh": round(sum(load) / 1000, 1),
            "peak_mw": max(load), "peak_h": peak_h,
            "nyc_gwh": round(sum(col("nyc")) / 1000, 1),
            "chpe_gwh": round(sum(col("chpe")) / 1000, 2),
            "chpe_avg": round(sum(col("chpe")) / 24),
            "chpe_full_hours": sum(1 for v in col("chpe") if v >= 1240),
            "massena_avg": round(sum(col("hq_massena")) / 24),
            "ne_avg": round(sum(col("ne_total")) / 24),
            "gen_check": round((sum(sum(r[i] for i in range(9)) for r in H) - sum(col("solar"))) / max(1, sum(load)), 3),
        })
    else:
        print("no data", ds, flush=True)
    d += dt.timedelta(days=1)

for m, days in by_month.items():
    with open(f"{OUT}/data/{m}.json", "w") as f:
        json.dump(days, f, separators=(",", ":"))

# ---------- daily totals by source, so the two-year overview loads without every month file ----------
SUM_KEYS = [("nuclear",), ("hydro",), ("wind",), ("otherren", "oil"), ("solar",), ("gas",), ("chpe",)]
for x in index:
    H = by_month[x["d"][:7]][x["d"]]
    x["t"] = [round(sum(max(0, sum(r[SERIES.index(k)] for k in ks)) for r in H)) for ks in SUM_KEYS] + [round(sum(max(0, r[SERIES.index("imports")]) for r in H))]

# ---------- extras: hourly price by zone and temperature ----------
def fetch_temps():
    import urllib.parse, time as _t
    frames = {}
    for c, (lat, lon, w) in CITIES.items():
        hourly = {}
        for base, extra in [("https://archive-api.open-meteo.com/v1/archive", {"start_date": START.isoformat(), "end_date": END.isoformat()}),
                            ("https://api.open-meteo.com/v1/forecast", {"past_days": 10, "forecast_days": 1})]:
            q = urllib.parse.urlencode({"latitude": lat, "longitude": lon, "hourly": "temperature_2m", "temperature_unit": "fahrenheit", "timezone": "America/New_York", **extra})
            try:
                j = json.loads(get(f"{base}?{q}"))
                for t, v in zip(j["hourly"]["time"], j["hourly"]["temperature_2m"]):
                    if v is not None and (base.startswith("https://archive") or t not in hourly): hourly[t] = v
            except Exception as e:
                print("weather miss", c, base, e, flush=True)
            _t.sleep(1)
        frames[c] = hourly
    return frames
try:
    temps = fetch_temps()
except Exception as e:
    print("temperature skipped", e); temps = {}
extras = defaultdict(dict)
for x in index:
    ds = x["d"]; hours = acc.get(ds, {})
    price = []
    for h in range(24):
        hv = hours.get(h) or hours.get(h - 1) or {}
        price.append([round(hv[f"p_{z}"][0] / hv[f"p_{z}"][1], 2) if f"p_{z}" in hv and hv[f"p_{z}"][1] else None for z in ZONES])
    tn, ts_ = [], []
    for h in range(24):
        key = f"{ds}T{h:02d}:00"
        vals = {c: temps.get(c, {}).get(key) for c in CITIES}
        tn.append(None if vals["nyc"] is None else round(vals["nyc"], 1))
        ok = [(v, CITIES[c][2]) for c, v in vals.items() if v is not None]
        ts_.append(round(sum(v * w for v, w in ok) / sum(w for _, w in ok), 1) if ok else None)
    extras[ds[:7]][ds] = {"price": price, "temp_nyc": tn, "temp_state": ts_}
for m, days in extras.items():
    with open(f"{OUT}/data/extra-{m}.json", "w") as f:
        json.dump({"zones": ZONES, "days": days}, f, separators=(",", ":"))
with open(f"{OUT}/data/index.json", "w") as f:
    json.dump({"series": SERIES, "totals": ["nuclear", "hydro", "wind", "other", "solar", "gas", "chpe", "imports"], "built": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "days": index}, f, separators=(",", ":"))
print("days", len(index), "months", len(by_month), flush=True)
chk = [x["gen_check"] for x in index]
print("gen/load ratio min/med/max", min(chk), sorted(chk)[len(chk)//2], max(chk))
for dd in ("2025-11-02", "2026-11-01"):
    for m_days in by_month.values():
        if dd in m_days: print("fall-back check", dd, [r[SERIES.index("load")] for r in m_days[dd][:4]], flush=True)
if len(index) < 700:
    sys.exit("too few days, refusing to publish")
