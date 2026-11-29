// SPDX-License-Identifier: GPL-3.0-only
const {createHash} = require("node:crypto");
const {
  findMatches, historyRange, parseWeights, portfolioReport, symbols, validatePanel, validDate
} = require("../docs/scenarios/engine.js");

let panelPromise;
const rankings = new Map();

async function loadMarketPanel() {
  const url = new URL(process.env.SCENARIO_PANEL_URL);
  const digest = /^\/scenarios\/([a-f0-9]{64})\.json$/.exec(url.pathname)?.[1];
  if (!digest || url.protocol !== "https:" || !/^[a-z0-9-]+\.private\.blob\.vercel-storage\.com$/.test(url.hostname)
      || !process.env.BLOB_READ_WRITE_TOKEN) throw new Error("Invalid market snapshot configuration");
  const response = await fetch(url, {
    headers: {Authorization: "Bearer " + process.env.BLOB_READ_WRITE_TOKEN},
    redirect: "error", signal: AbortSignal.timeout(10000)
  });
  if (!response.ok) throw new Error("Market snapshot read failed");
  const bytes = Buffer.from(await response.arrayBuffer());
  if (createHash("sha256").update(bytes).digest("hex") !== digest) throw new Error("Market snapshot checksum mismatch");
  const panel = validatePanel(JSON.parse(bytes.toString("utf8")));
  if (panel.kind !== "market") throw new Error("Expected the ETF study snapshot");
  return panel;
}

module.exports = async function scenarios(req, res) {
  res.setHeader("Cache-Control", "no-store");
  if (req.method !== "GET" && req.method !== "POST") {
    res.setHeader("Allow", "GET, POST");
    return res.status(405).json({error: "Use GET or POST for scenario reports."});
  }
  let asOf = null, weights;
  try {
    if (req.method === "GET") {
      weights = symbols.map(() => 1 / symbols.length);
    } else {
      const body = typeof req.body === "string" ? JSON.parse(req.body) : req.body;
      if (!Array.isArray(body?.weights) || body.weights.length !== symbols.length || !body.weights.every(Number.isFinite))
        throw new Error("Enter five numeric portfolio weights in percent.");
      weights = parseWeights(body.weights);
      asOf = body.asOf;
      if (asOf !== null && !validDate(asOf)) throw new Error("Enter a valid as-of date.");
    }
  } catch (error) {
    return res.status(400).json({error: error instanceof SyntaxError ? "Invalid report request." : error.message});
  }
  try {
    panelPromise ??= loadMarketPanel().catch(error => { panelPromise = undefined; throw error; });
    const panel = await panelPromise;
    const history = historyRange(panel);
    const date = asOf ?? history.last;
    if (date < history.earliestAsOf || date > history.last)
      return res.status(400).json({error: "Choose an as-of date from " + history.earliestAsOf + " through " + history.last + "."});
    let scores = rankings.get(date);
    if (!scores) {
      scores = await findMatches(panel, date);
      if (rankings.size >= 32) rankings.delete(rankings.keys().next().value);
      rankings.set(date, scores);
    }
    const report = portfolioReport(panel, weights, scores);
    if (req.method === "GET") res.setHeader("Vercel-CDN-Cache-Control", "public, max-age=3600");
    return res.status(200).json({history, report});
  } catch {
    return res.status(503).json({error: "ETF history is temporarily unavailable. Try Compare periods again."});
  }
};
