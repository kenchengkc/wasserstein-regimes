// SPDX-License-Identifier: GPL-3.0-only
const {createHash} = require("node:crypto");
const {
  createReporter, firstEnd, historyRange, length, parseWeights, rankingVersion, symbols, validatePanel, validDate
} = require("../docs/scenarios/engine.js");

let studyPromise;

function validRankings(rows, panel) {
  if (!Array.isArray(rows) || rows.length !== panel.dates.length - firstEnd) return false;
  function validMatches(matches, end) {
    return Array.isArray(matches) && matches.length === 3 && matches.every((match, i) =>
      Number.isInteger(match?.end) && match.end >= length && match.end < end - length &&
      Number.isFinite(match.distance) && match.distance >= 0 &&
      matches.slice(0, i).every(prior => Math.abs(prior.end - match.end) > length && prior.distance <= match.distance));
  }
  return rows.every((row,i) => row?.end === i + firstEnd && row.count === row.end - 2 * length &&
    validMatches(row.wasserstein,row.end) && validMatches(row.covariance,row.end));
}

async function loadMarketStudy() {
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
  const snapshot = JSON.parse(bytes.toString("utf8"));
  const panel = validatePanel(snapshot.panel ?? snapshot);
  if (panel.kind !== "market") throw new Error("Expected the ETF study snapshot");
  let rankings;
  if (snapshot.rankingVersion === rankingVersion) {
    if (!validRankings(snapshot.rankings,panel)) throw new Error("Invalid market snapshot rankings");
    rankings = snapshot.rankings;
  }
  return {history: historyRange(panel), reportForDate: createReporter(panel, rankings)};
}

module.exports = async function scenarios(req, res) {
  res.setHeader("Cache-Control", "no-store");
  if (req.method !== "GET" && req.method !== "POST") {
    res.setHeader("Allow", "GET, POST");
    return res.status(405).json({error: "Use GET or POST for scenario reports."});
  }
  let asOf = null, includeRecent = false, weights;
  try {
    if (req.method === "GET") {
      weights = symbols.map(() => 1 / symbols.length);
    } else {
      const body = typeof req.body === "string" ? JSON.parse(req.body) : req.body;
      if (!Array.isArray(body?.weights) || body.weights.length !== symbols.length || !body.weights.every(Number.isFinite))
        throw new Error("Enter five numeric portfolio weights in percent.");
      weights = parseWeights(body.weights);
      if (body.includeRecent !== undefined && typeof body.includeRecent !== "boolean")
        throw new Error("includeRecent must be a boolean.");
      includeRecent = body.includeRecent === true;
      asOf = body.asOf;
      if (asOf !== null && !validDate(asOf)) throw new Error("Enter a valid as-of date.");
    }
  } catch (error) {
    return res.status(400).json({error: error instanceof SyntaxError ? "Invalid report request." : error.message});
  }
  try {
    studyPromise ??= loadMarketStudy().catch(error => { studyPromise = undefined; throw error; });
    const {history, reportForDate} = await studyPromise;
    const date = asOf ?? history.last;
    if (date < history.earliestAsOf || date > history.last)
      return res.status(400).json({error: "Choose an as-of date from " + history.earliestAsOf + " through " + history.last + "."});
    const result = await reportForDate(date, weights, includeRecent);
    if (req.method === "GET") res.setHeader("Vercel-CDN-Cache-Control", "public, max-age=3600");
    return res.status(200).json({history, ...result});
  } catch {
    return res.status(503).json({error: "ETF history is temporarily unavailable. Try Compare periods again."});
  }
};
