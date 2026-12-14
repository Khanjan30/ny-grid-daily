// Nightly alarm clock for the forecast. Vercel's scheduler calls this at about 1 AM New York time
// (see "crons" in vercel.json); it asks GitHub to start the "Daily demand forecast" workflow right away.
// GitHub's own scheduler on free accounts often starts runs hours late, which put forecasts past the
// 5 AM deadline for bids into the next day's power market.
//
// Needs two private settings in the Vercel project (Settings > Environment Variables):
//   CRON_SECRET             any long random text; Vercel sends it with each scheduled call, so no one else can trigger runs
//   GITHUB_DISPATCH_TOKEN   a GitHub fine-grained token limited to this repository, with "Actions: Read and write" only
const REPO = "Khanjan30/ny-grid-daily";
const WORKFLOW = "daily-forecast.yml";

module.exports = async (req, res) => {
  const secret = process.env.CRON_SECRET;
  if (!secret || req.headers.authorization !== `Bearer ${secret}`) {
    res.status(401).json({ ok: false, error: "not authorized" });
    return;
  }
  const token = process.env.GITHUB_DISPATCH_TOKEN;
  if (!token) {
    res.status(500).json({ ok: false, error: "GITHUB_DISPATCH_TOKEN is not set in Vercel" });
    return;
  }
  const r = await fetch(`https://api.github.com/repos/${REPO}/actions/workflows/${WORKFLOW}/dispatches`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
      Accept: "application/vnd.github+json",
      "X-GitHub-Api-Version": "2022-11-28",
      "User-Agent": "grid-pulse-cron",
    },
    body: JSON.stringify({ ref: "main" }),
  });
  const at = new Date().toISOString();
  if (r.status === 204) {
    console.log("forecast run requested", at);
    res.status(200).json({ ok: true, requested: at });
  } else {
    const text = await r.text();
    console.error("GitHub refused", r.status, text.slice(0, 300));
    res.status(502).json({ ok: false, status: r.status, error: text.slice(0, 300) });
  }
};
