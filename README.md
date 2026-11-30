# Grid Pulse

New York's power supply, hour by hour, over the last two years, plus a day-ahead demand forecast that checks itself every day.

- `build_data.py` pulls public NYISO (New York Independent System Operator) data and writes `public/data/*.json`. Vercel runs it on every deploy.
- `public/index.html` is the whole site.
- `forecast/` holds the demand forecast: the lab used to pick features and the daily job that predicts tomorrow, scores yesterday and retrains.
- `epa_build.py` pulls the EPA (Environmental Protection Agency) hourly emissions that every large New York fossil power plant reports, and writes small summaries to `public/epa/`. A weekly GitHub Action reruns it when EPA posts new files (about 2 to 3 months after each quarter). The site uses it to show measured carbon next to its own estimate.
