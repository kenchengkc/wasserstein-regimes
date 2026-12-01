// SPDX-License-Identifier: GPL-3.0-only
// Build the private deployment snapshot using the same exact matcher as the offline report.
const {readFileSync, writeFileSync, renameSync, mkdtempSync, rmSync} = require("node:fs");
const {join, dirname, resolve} = require("node:path");
const {availableParallelism} = require("node:os");
const {once} = require("node:events");
const {Worker, isMainThread, workerData, parentPort} = require("node:worker_threads");
const {findMatches, firstEnd, validatePanel, rankingVersion} = require("../docs/scenarios/engine.js");

async function main() {
  if (!isMainThread) {
    const {panel, offset, stride} = workerData;
    const rows = [];
    for (let end = firstEnd + offset; end < panel.dates.length; end += stride)
      rows.push(await findMatches(panel, panel.dates[end]));
    parentPort.postMessage(rows);
    return;
  }
  const [input, output] = process.argv.slice(2);
  if (!input || !output || resolve(input) === resolve(output))
    throw new Error("Usage: node scripts/index_scenarios.cjs <market-panel.json> <indexed-panel.json>");
  const panel = validatePanel(JSON.parse(readFileSync(input, "utf8")));
  if (panel.kind !== "market") throw new Error("A deployment snapshot requires the ETF study panel.");
  const count = panel.dates.length - firstEnd;
  const stride = Math.min(6, availableParallelism(), count);
  const workers = Array.from({length: stride}, (_, offset) =>
    new Worker(__filename, {workerData: {panel, offset, stride}}));
  const rankings = new Array(count);
  try {
    const batches = await Promise.all(workers.map(worker => once(worker, "message")));
    for (const [rows] of batches)
      for (const row of rows) rankings[row.end - firstEnd] = row;
  } finally {
    await Promise.all(workers.map(worker => worker.terminate()));
  }
  const dir = mkdtempSync(join(dirname(resolve(output)), ".scenario-"));
  try {
    const staged = join(dir, "snapshot.json");
    writeFileSync(staged, JSON.stringify({panel, rankingVersion, rankings}), {mode: 0o600});
    renameSync(staged, output);
  } finally {
    rmSync(dir, {recursive: true, force: true});
  }
  console.log("Indexed " + count + " trading sessions in " + output);
}

main().catch(error => {
  if (!isMainThread) throw error;
  console.error(error.message);
  process.exitCode = 1;
});
