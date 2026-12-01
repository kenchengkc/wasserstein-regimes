// SPDX-License-Identifier: GPL-3.0-only
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {createReporter, rankingVersion, validatePanel} = require("../docs/scenarios/engine.js");

async function main() {
  const file = process.argv[2];
  if (!file) throw new Error("Usage: node scripts/benchmark_scenarios.cjs <indexed-panel.json>");
  const snapshot = JSON.parse(readFileSync(file, "utf8"));
  const panel = validatePanel(snapshot.panel);
  assert.equal(snapshot.rankingVersion, rankingVersion);
  assert.ok(Array.isArray(snapshot.rankings));
  const date = panel.dates.at(-1), weights = [.4,.15,.2,.1,.15];
  async function measure(rankings) {
    const run = createReporter(panel, rankings);
    const start = performance.now();
    const result = await run(date, weights, true);
    return {ms: performance.now() - start, result};
  }
  const exact = await measure(), indexed = await measure(snapshot.rankings);
  assert.deepEqual(indexed.result, exact.result);
  console.log("As of %s, %d sessions, identical results", date, exact.result.recent.length);
  console.log("Exact search %s ms | indexed replay %s ms | speedup %sx",
    exact.ms.toFixed(2), indexed.ms.toFixed(2), (exact.ms / indexed.ms).toFixed(1));
}
main().catch(error => { console.error(error.message); process.exitCode=1; });
