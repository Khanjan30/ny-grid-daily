// Live grid snapshot for today, from NYISO (New York Independent System Operator) public files.
// Runs as a Vercel function; responses are cached for 2 minutes so NYISO is not hit on every visit.
const BASE = "https://mis.nyiso.com/public/csv";
const FUEL = { "Nuclear": "nuclear", "Hydro": "hydro", "Wind": "wind", "Other Renewables": "other", "Natural Gas": "gas", "Dual Fuel": "gas", "Other Fossil Fuels": "other" };
const IFACE = { "SCH - HQ - NY": "massena", "SCH - HQ_CEDARS": "cedars", "SCH - HQ_CHPE": "chpe", "SCH - NE - NY": "ne", "SCH - NPX_1385": "ne", "SCH - NPX_CSC": "ne",
  "SCH - OH - NY": "ontario", "SCH - PJ - NY": "pjm", "SCH - PJM_HTP": "pjm", "SCH - PJM_NEPTUNE": "pjm", "SCH - PJM_VFT": "pjm" };
const ZONES = ["WEST", "GENESE", "CENTRL", "NORTH", "MHK VL", "CAPITL", "HUD VL", "MILLWD", "DUNWOD", "N.Y.C.", "LONGIL"];

function nyDate(offsetDays = 0) {
  const d = new Date(Date.now() + offsetDays * 864e5);
  const p = new Intl.DateTimeFormat("en-CA", { timeZone: "America/New_York", year: "numeric", month: "2-digit", day: "2-digit" }).format(d);
  return p.replace(/-/g, ""); // YYYYMMDD
}
async function csv(path) {
  const r = await fetch(`${BASE}/${path}`, { headers: { "User-Agent": "grid-pulse" } });
  if (!r.ok) return [];
  const lines = (await r.text()).trim().split(/\r?\n/);
  if (!lines.length || lines[0].startsWith("<")) return [];
  return lines.slice(1).map(l => l.split(",").map(c => c.replace(/^"|"$/g, "")));
}
// "11/30/2026 16:50:00" -> minutes since midnight
const mins = ts => { const t = ts.split(" ")[1].split(":"); return +t[0] * 60 + +t[1]; };

module.exports = async (req, res) => {
  try {
    const today = nyDate(0), yday = nyDate(-1);
    const [fm, pal, fl, imer, lfToday, lfYday] = await Promise.all([
      csv(`rtfuelmix/${today}rtfuelmix.csv`), csv(`pal/${today}pal.csv`), csv(`ExternalLimitsFlows/${today}ExternalLimitsFlows.csv`),
      csv(`rtimer/${today}rt_imer.csv`), csv(`isolf/${today}isolf.csv`), csv(`isolf/${yday}isolf.csv`)]);
    const day = `${today.slice(0, 4)}-${today.slice(4, 6)}-${today.slice(6)}`;
    const onDay = ts => { const [m, d, y] = ts.split(" ")[0].split("/"); return `${y}-${m.padStart(2, "0")}-${d.padStart(2, "0")}` === day; };

    // The operator's files sometimes repeat a 5-minute row (a re-posted interval). Keep one value per
    // timestamp and category, the last one posted, so repeats are never added twice.
    const latest = (rows, keyOf, valOf) => { const o = {}; for (const r of rows) { if (!onDay(r[0])) continue; const k = keyOf(r); if (k == null) continue; o[mins(r[0]) + "|" + k] = valOf(r); } return o; };
    // 5-minute generation by fuel
    const gen = {};
    for (const [key, mw] of Object.entries(latest(fm, r => FUEL[r[2]] ? r[2] : null, r => +r[3]))) { const [m, cat] = key.split("|");
      (gen[m] = gen[m] || { nuclear: 0, hydro: 0, wind: 0, other: 0, gas: 0 })[FUEL[cat]] += mw; }
    // 5-minute demand
    const load = {};
    for (const [key, mw] of Object.entries(latest(pal, r => r[2], r => +r[4]))) { const [m, zone] = key.split("|");
      const o = (load[m] = load[m] || { state: 0, nyc: 0 }); o.state += mw; if (zone === "N.Y.C.") o.nyc += mw; }
    // 5-minute flows on lines into the state
    const flow = {};
    for (const [key, mw] of Object.entries(latest(fl, r => IFACE[r[1]] ? r[1] : null, r => +r[3]))) { const [m, name] = key.split("|");
      (flow[m] = flow[m] || { chpe: 0, massena: 0, cedars: 0, ne: 0, pjm: 0, ontario: 0 })[IFACE[name]] += mw; }
    // 5-minute price and marginal carbon by zone
    const price = {}, carbon = {};
    for (const r of imer) { const [ts, zone, lbmp] = r; if (!onDay(ts)) continue; const m = mins(ts);
      (price[m] = price[m] || {})[zone] = +lbmp; (carbon[m] = carbon[m] || {})[zone] = +r[7]; }

    // drop a 5-minute point if the fuel mix is clearly incomplete or doubled compared with its neighbours
    let times = Object.keys(gen).map(Number).sort((a, b) => a - b);
    const tot = m => Object.values(gen[m]).reduce((a, b) => a + b, 0);
    times = times.filter((m, i) => { const nb = [times[i-1], times[i+1]].filter(x => x != null).map(tot); if (!nb.length) return true;
      const ref = nb.reduce((a, b) => a + b, 0) / nb.length; return Math.abs(tot(m) - ref) / ref < 0.25; });
    const near = (obj, m) => { if (obj[m]) return obj[m]; const ks = Object.keys(obj).map(Number).filter(k => k <= m); return ks.length ? obj[Math.max(...ks)] : null; };
    const series = times.map(m => {
      const g = gen[m], f = near(flow, m) || {}, l = near(load, m) || {}, p = near(price, m) || {}, c = near(carbon, m) || {};
      const other = Object.entries(f).filter(([k]) => k !== "chpe").reduce((a, [, v]) => a + v, 0);
      return { m, ...Object.fromEntries(Object.entries(g).map(([k, v]) => [k, Math.round(v)])), chpe: Math.round(Math.max(0, f.chpe || 0)),
        imports: Math.round(Math.max(0, other)), netOther: Math.round(other), load: Math.round(l.state || 0), nyc: Math.round(l.nyc || 0),
        massena: Math.round(f.massena || 0), ne: Math.round(f.ne || 0), pjm: Math.round(f.pjm || 0), ontario: Math.round(f.ontario || 0),
        price: Object.fromEntries(ZONES.map(z => [z, p[z] ?? null])), co2: Object.fromEntries(ZONES.map(z => [z, c[z] ?? null])) };
    });
    // the grid operator's forecast for today, as published yesterday
    const opRows = lfYday.length ? lfYday : lfToday;
    const op = Array(24).fill(null), opNyc = Array(24).fill(null);
    for (const r of opRows) { if (!onDay(r[0])) continue; const h = +r[0].split(" ")[1].split(":")[0]; op[h] = +r[12]; opNyc[h] = +r[9]; }

    res.setHeader("Cache-Control", "public, s-maxage=120, stale-while-revalidate=600");
    res.setHeader("Content-Type", "application/json");
    res.status(200).send(JSON.stringify({ date: day, asof: times.length ? times[times.length - 1] : null, zones: ZONES, series, operator: { state: op, nyc: opNyc } }));
  } catch (e) {
    res.status(502).json({ error: String(e) });
  }
};
