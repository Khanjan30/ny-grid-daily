"""Experiment only. Which New York City building types could be buyers? City benchmarking data (Local Law 84), calendar 2024."""
import json, urllib.request, urllib.parse, time
import pandas as pd
rows, off = [], 0
sel = "property_id,property_name,parent_property_id,primary_property_type,year_built,occupancy,property_gfa_self_reported,electricity_use_grid_purchase_2,annual_maximum_demand_kw,electricity_use_generated_2,borough,metered_areas_energy"
def go(sel):
    global rows, off
    while True:
        q = urllib.parse.urlencode({"$select": sel, "$where": "year_ending='2024-12-31T00:00:00.000'", "$order": "property_id", "$limit": 20000, "$offset": off})
        b = json.loads(urllib.request.urlopen("https://data.cityofnewyork.us/resource/5zyy-y8am.json?" + q, timeout=180).read()); rows += b; off += 20000
        if len(b) < 20000: break
go(sel)
d = pd.DataFrame(rows); print("ROWS", len(d), d.property_id.nunique())
d["sf"] = pd.to_numeric(d.property_gfa_self_reported, errors="coerce"); d["kwh"] = pd.to_numeric(d.electricity_use_grid_purchase_2, errors="coerce"); d["kw"] = pd.to_numeric(d.annual_maximum_demand_kw, errors="coerce")
d = d.drop_duplicates("property_id"); d["i"] = d.kwh / d.sf
print("PARENTS", (d.parent_property_id.astype(str) == d.property_id.astype(str)).sum(), "with peak kW", (d.kw > 0).sum())
d = d[(d.parent_property_id.astype(str) != d.property_id.astype(str)) & (d.sf >= 25000) & (d.kwh > 50000) & d.i.between(1, 150)]
print("USABLE", len(d))
d["band"] = pd.cut(d.sf, [0, 5e4, 1e5, 3e5, 6e5, 1e9], labels=["25-50k", "50-100k", "100-300k", "300-600k", "600k+"], right=False)
g = d.groupby(["primary_property_type", "band"], observed=True).agg(n=("kwh", "size"), med_kwh=("kwh", "median"), kwh_sf=("i", "median"), tot=("kwh", "sum")).reset_index()
t = d.groupby("primary_property_type").kwh.agg(["size", "sum", "median"]).sort_values("sum", ascending=False)
for k, r in t.head(30).iterrows(): print("TYPE", k, "| n", int(r["size"]), "| GWh", round(r["sum"] / 1e6), "| median kWh", round(r["median"]))
for _, r in g[g.n >= 8].iterrows(): print("BAND", r.primary_property_type, "|", r.band, "| n", r.n, "| med MWh", round(r.med_kwh / 1e3), "| kWh/sf", round(r.kwh_sf, 1))
k = d[(d.kw > 20) & (d.kwh / d.kw / 8760).between(.1, .95)]; k = k.assign(lf=k.kwh / k.kw / 8760)
for a, r in k.groupby("primary_property_type").lf.agg(["size", "median"]).iterrows():
    if r["size"] >= 8: print("LF", a, int(r["size"]), round(r["median"], 2))
