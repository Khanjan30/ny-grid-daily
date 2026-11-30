"""Measured hourly CO2 from New York power plants, from EPA's Clean Air Markets Program Data.

Source: EPA (Environmental Protection Agency) bulk files of hourly emissions that every fossil
power unit of about 25 MW or more reports under federal rules (40 CFR Part 75). Each unit's
CO2 comes from monitors on the plant: a stack gas monitor, or metered fuel flow plus a
fuel-specific formula. EPA publishes these quarterly, about 2 to 3 months behind.

The raw files are large (the national quarterly files are about 2 GB each), so this script
streams them, keeps only New York rows and writes small summaries to public/epa/:
  index.json      what is covered, file versions, daily totals for every day
  YYYY-MM.json    hourly totals for each day, the biggest plants, data-quality shares

EPA hours are local standard time all year. They are converted to New York clock time so they
line up with the grid operator's data (the repeated 1 AM in November is averaged, like the
grid data).

Usage: python epa_build.py [out_dir]       (needs EPA_API_KEY, falls back to DEMO_KEY)
"""
import csv, io, json, os, sys, urllib.request, datetime as dt
from collections import defaultdict
from zoneinfo import ZoneInfo

KEY = os.environ.get("EPA_API_KEY") or "DEMO_KEY"
API = "https://api.epa.gov/easey"
OUT = (sys.argv[1] if len(sys.argv) > 1 else "public") + "/epa"
NY = ZoneInfo("America/New_York")
EST = dt.timezone(dt.timedelta(hours=-5))
SHORT_TON = 0.90718474  # metric tonnes per US short ton
FIRST = (dt.date.today() - dt.timedelta(days=760)).replace(day=1)  # a bit before the site's two years


def open_url(url):
    req = urllib.request.Request(url, headers={"User-Agent": "grid-pulse (github.com/Khanjan30/ny-grid-daily)"})
    return urllib.request.urlopen(req, timeout=300)


def pick_files():
    """Choose the newest files that cover FIRST..today: the New York yearly file when EPA has
    one, otherwise the national quarterly files for that year."""
    with open_url(f"{API}/camd-services/bulk-files?api_key={KEY}") as r:
        items = json.load(r)
    items = items["items"] if isinstance(items, dict) else items
    hourly = [x for x in items if x["s3Path"].startswith("emissions/hourly/")]
    files = []
    for y in range(FIRST.year, dt.date.today().year + 1):
        state = [x for x in hourly if x["s3Path"] == f"emissions/hourly/state/emissions-hourly-{y}-ny.csv"]
        quarters = sorted((x for x in hourly if x["s3Path"].startswith(f"emissions/hourly/quarter/emissions-hourly-{y}-q")),
                          key=lambda x: x["s3Path"])
        if y == FIRST.year:  # skip quarters that end before the first month we need
            quarters = [x for x in quarters if int(x["s3Path"][-5]) * 3 >= FIRST.month]
        # the New York yearly file is much smaller than the national quarterly files
        files += state if state else quarters
    return [{"path": x["s3Path"], "updated": x["lastUpdated"], "mb": x["megaBytes"]} for x in files]


def stream_ny_rows(path):
    with open_url(f"{API}/bulk-files/{path}?api_key={KEY}") as r:
        text = io.TextIOWrapper(r, encoding="utf-8", errors="replace", newline="")
        rd = csv.reader(text)
        head = next(rd)
        col = {k: i for i, k in enumerate(head)}
        for row in rd:
            if row and row[0] == "NY":
                yield row, col


def num(s):
    try:
        return float(s) if s else 0.0
    except ValueError:
        return 0.0


def main():
    os.makedirs(OUT, exist_ok=True)
    old = {}
    try:
        old = json.load(open(f"{OUT}/index.json"))
    except Exception:
        pass
    files = pick_files()
    if old.get("files") == files and "--force" not in sys.argv:
        print("EPA files unchanged since last build, nothing to do")
        return

    # hour key (local date, local hour) -> [co2 tonnes, gross MWh, count of EST hours folded in]
    hours = defaultdict(lambda: [0.0, 0.0])
    folds = defaultdict(set)
    plants = defaultdict(lambda: [None, None, 0.0, 0.0])  # (month, facility id) -> name, fuel, co2, mwh
    quality = defaultdict(lambda: defaultdict(float))     # month -> indicator -> co2 tonnes
    rows = 0
    for f in files:
        print("reading", f["path"], f["mb"], "MB", flush=True)
        for row, c in stream_ny_rows(f["path"]):
            rows += 1
            co2 = num(row[c["CO2 Mass (short tons)"]]) * SHORT_TON
            op = num(row[c["Operating Time"]])
            mwh = num(row[c["Gross Load (MW)"]]) * op
            if co2 == 0 and mwh == 0:
                continue
            day = dt.date.fromisoformat(row[c["Date"]])
            if day < FIRST:
                continue
            t = dt.datetime(day.year, day.month, day.day, int(row[c["Hour"]]), tzinfo=EST).astimezone(NY)
            k = (t.date().isoformat(), t.hour)
            h = hours[k]; h[0] += co2; h[1] += mwh
            folds[k].add(t.utcoffset())
            m = k[0][:7]
            p = plants[(m, row[c["Facility ID"]])]
            p[0] = row[c["Facility Name"]]; p[1] = p[1] or row[c["Primary Fuel Type"]]
            p[2] += co2; p[3] += mwh
            quality[m][row[c["CO2 Mass Measure Indicator"]] or "Not reported"] += co2
        print("  New York rows so far:", rows, flush=True)

    # the November repeated hour holds two EST hours: average them like the grid data does
    for k, offs in folds.items():
        if len(offs) > 1:
            hours[k][0] /= len(offs); hours[k][1] /= len(offs)

    days = defaultdict(lambda: {"co2": [None] * 24, "mwh": [None] * 24})
    for (d, h), (co2, mwh) in hours.items():
        days[d]["co2"][h] = round(co2, 1); days[d]["mwh"][h] = round(mwh)
    # EPA's quarter ends at midnight standard time, which is 1 AM clock time in summer:
    # drop a last day that is only partly covered
    for d in [d for d, v in days.items() if sum(x is not None for x in v["co2"]) < 20]:
        if d == max(days):
            del days[d]
    months = sorted({d[:7] for d in days})
    monthly = {}
    for m in months:
        md = {d: v for d, v in sorted(days.items()) if d.startswith(m)}
        top = sorted(([v[0], v[1], round(v[2]), round(v[3])] for (mm, _), v in plants.items() if mm == m),
                     key=lambda x: -x[2])
        q = quality[m]; tq = sum(q.values()) or 1
        with open(f"{OUT}/{m}.json", "w") as fh:
            json.dump({"days": md, "plants": top[:15], "plant_count": len(top),
                       "quality": {k: round(v / tq, 4) for k, v in sorted(q.items(), key=lambda x: -x[1])}},
                      fh, separators=(",", ":"))
        monthly[m] = [round(sum(sum(x or 0 for x in v["co2"]) for v in md.values())),
                      round(sum(sum(x or 0 for x in v["mwh"]) for v in md.values())), len(top)]
    daily = {d: [round(sum(x or 0 for x in v["co2"])), round(sum(x or 0 for x in v["mwh"]))] for d, v in sorted(days.items())}
    index = {
        "built": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "first": min(days), "through": max(days), "months": months, "files": files,
        "monthly": monthly, "daily": daily,
        "units": {"co2": "metric tonnes of CO2", "mwh": "gross MWh at the plants"},
        "source": "https://campd.epa.gov/data/bulk-data-files",
    }
    with open(f"{OUT}/index.json", "w") as fh:
        json.dump(index, fh, separators=(",", ":"))
    print(f"EPA data {index['first']} to {index['through']}, {len(months)} months, {rows} New York rows")
    for m in months[-3:]:
        print(" ", m, "CO2 t", monthly[m][0], "MWh", monthly[m][1], "plants", monthly[m][2])


if __name__ == "__main__":
    main()
