// SPDX-License-Identifier: GPL-3.0-only
const ScenarioModel = (() => {
  "use strict";
  const rankingVersion = 1; // Bump when the matching or window-selection rules change.
  const length = 63;
  const symbols = ["SPY", "QQQ", "TLT", "GLD", "HYG"];
  const firstEnd = 4 * (length + 1) - 1;

  function validDate(date) {
    if (typeof date !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(date)) return false;
    const stamp = Date.parse(date);
    return Number.isFinite(stamp) && new Date(stamp).toISOString().startsWith(date);
  }

  function validatePanel(p) {
    const vector = row => Array.isArray(row) && row.length === symbols.length && row.every(Number.isFinite);
    if (p?.version !== 1 || !["market","custom","demo"].includes(p.kind) ||
        JSON.stringify(p.symbols) !== JSON.stringify(symbols) ||
        !Array.isArray(p.dates) || !Array.isArray(p.returns) || p.dates.length <= firstEnd ||
        p.dates.length !== p.returns.length + 1 || !validDate(p.scaleCutoff) ||
        p.dates.some((d,i) => !validDate(d) || (i > 0 && d <= p.dates[i-1])) ||
        !p.returns.every(vector) || !Array.isArray(p.directions) || p.directions.length !== 64 ||
        !p.directions.every(v => vector(v) && Math.abs(Math.hypot(...v) - 1) < 1e-9))
      throw new Error("Choose a five-ETF panel JSON exported by the scenario report script.");
    return p;
  }

  function parseWeights(fields) {
    const values = fields.map(x => String(x).trim() === "" ? NaN : Number(x));
    if (values.length !== symbols.length || values.some(x => !Number.isFinite(x) || x < 0 || x > 100))
      throw new Error("Enter a weight from 0 to 100 for every holding.");
    if (Math.abs(values.reduce((a,b) => a+b, 0) - 100) > 1e-7)
      throw new Error("Portfolio weights must add up to 100%.");
    return values.map(w => w / 100);
  }

  // Endpoints index closes. A window ending at e consumes all closes [e-L, e].
  function chooseThree(scores, windowLength, historicalCloses) {
    const ranked = Array.from(scores, (distance,i) => ({end:i+windowLength, distance}))
      .sort((a,b) => a.distance-b.distance || a.end-b.end);
    const chosen = [];
    const span = windowLength + 1;
    for (const candidate of ranked) {
      if (chosen.some(other => Math.abs(other.end-candidate.end) < span)) continue;
      const ends = [...chosen, candidate].map(m => m.end).sort((a,b) => a-b);
      let firstFree = 0, room = 0;
      for (const end of ends) {
        room += Math.floor((end-windowLength-firstFree) / span);
        firstFree = end+1;
      }
      room += Math.floor((historicalCloses-firstFree) / span);
      if (ends.length + room < 3) continue;
      chosen.push(candidate);
      if (chosen.length === 3) break;
    }
    if (chosen.length !== 3) throw new Error("Three disjoint historical periods are required.");
    return chosen;
  }

  function replay(panel, weights, start, end) {
    let wealth = 1, high = 1, highAt = start, peak = start, trough = start, drawdown = 0;
    for (let i=start; i<end; ++i) {
      const day = panel.returns[i].reduce((r,x,j) => r + weights[j]*Math.expm1(x), 0);
      wealth *= 1+day;
      if (!Number.isFinite(wealth) || wealth <= 0) throw new Error("Portfolio wealth is outside the supported range.");
      if (wealth >= high) { high = wealth; highAt = i+1; }
      const loss = wealth/high-1;
      if (loss < drawdown) { drawdown = loss; peak = highAt; trough = i+1; }
    }
    // Start with one unit of wealth at the peak. Each daily P&L uses that day's opening wealth.
    const contributions = weights.map(() => 0);
    let relativeWealth = 1;
    for (let i=peak; i<trough; ++i) {
      let change = 0;
      weights.forEach((w,j) => {
        const pnl = relativeWealth*w*Math.expm1(panel.returns[i][j]);
        contributions[j] += pnl; change += pnl;
      });
      relativeWealth += change;
    }
    return {drawdown, peak, trough, contributions};
  }

  function standardize(panel, end) {
    const referenceEnd = Math.min(end-length-1, lastClose(panel.dates,panel.scaleCutoff));
    if (referenceEnd < 2) throw new Error("Too little history to estimate asset scales.");
    const mean = symbols.map(() => 0), sumSquares = symbols.map(() => 0);
    for (let i=0; i<referenceEnd; ++i) {
      panel.returns[i].forEach((x,j) => {
        const delta = x-mean[j];
        mean[j] += delta/(i+1);
        sumSquares[j] += delta*(x-mean[j]);
      });
    }
    const scales = sumSquares.map(s => Math.sqrt(s/referenceEnd));
    if (scales.some(x => !(x > 0) || !Number.isFinite(x))) throw new Error("Every asset needs nonzero historical volatility.");
    return panel.returns.slice(0,end).map(row => row.map((v,j) => v/scales[j]));
  }

  function lastClose(dates, date) {
    let lo=0, hi=dates.length;
    while (lo<hi) {
      const mid = (lo+hi) >>> 1;
      if (dates[mid] <= date) lo=mid+1; else hi=mid;
    }
    return lo-1;
  }

  // Frobenius distance between population covariance matrices in the same scaled coordinates.
  function covariance(rows, start) {
    const dims = symbols.length, means = symbols.map(() => 0);
    for (let i=start; i<start+length; ++i)
      for (let j=0; j<dims; ++j) means[j] += rows[i][j]/length;
    const result = new Float64Array(dims*dims);
    for (let i=start; i<start+length; ++i)
      for (let j=0; j<dims; ++j)
        for (let k=0; k<=j; ++k)
          result[j*dims+k] += (rows[i][j]-means[j])*(rows[i][k]-means[k])/length;
    return result;
  }

  function reportEnd(panel, date) {
    if (!validDate(date) || date > panel.dates.at(-1)) throw new Error("Choose a date within the loaded history.");
    const end = lastClose(panel.dates,date);
    if (end < firstEnd) throw new Error("This date needs more history for three disjoint matches.");
    return end;
  }

  async function findMatches(panel, date, yieldBatch) {
    const end = reportEnd(panel,date);
    const queryStart = end-length;
    const rows = standardize(panel,end);
    const count = queryStart-length;
    const squared = new Float64Array(count);
    for (let d=0; d<panel.directions.length; ++d) {
      const dir = panel.directions[d];
      const projections = Float64Array.from(rows, row => row.reduce((s,x,j) => s+x*dir[j],0));
      const query = projections.slice(queryStart,end).sort();
      const sample = new Float64Array(length);
      for (let start=0; start<count; ++start) {
        sample.set(projections.subarray(start,start+length));
        sample.sort();
        let total = 0;
        for (let i=0; i<length; ++i) total += (sample[i]-query[i])**2;
        squared[start] += total;
      }
      if (yieldBatch && d%8 === 7) await yieldBatch();
    }
    const sw = squared.map(s => Math.sqrt(s/(panel.directions.length*length)));
    const reference = covariance(rows,queryStart);
    const cov = new Float64Array(count);
    for (let start=0; start<count; ++start) {
      const sample = covariance(rows,start);
      let sum = 0;
      for (let j=0; j<symbols.length; ++j)
        for (let k=0; k<=j; ++k) {
          const idx=j*symbols.length+k;
          sum += (j===k ? 1 : 2)*(sample[idx]-reference[idx])**2;
        }
      cov[start] = Math.sqrt(sum);
    }
    return {end, count, wasserstein:chooseThree(sw,length,queryStart), covariance:chooseThree(cov,length,queryStart)};
  }

  function historyRange(panel) {
    return {first: panel.dates[0], earliestAsOf: panel.dates[firstEnd], last: panel.dates.at(-1)};
  }

  function portfolioReport(panel, weights, scores) {
    function matchResult({end, distance}) {
      const start = end - length;
      const {drawdown, peak, trough, contributions} = replay(panel, weights, start, end);
      return {start: panel.dates[start], end: panel.dates[end], distance, drawdown,
        peak: panel.dates[peak], trough: panel.dates[trough], contributions};
    }
    const start = scores.end - length;
    return {
      query: {start: panel.dates[start], end: panel.dates[scores.end],
        drawdown: replay(panel, weights, start, scores.end).drawdown},
      count: scores.count,
      wasserstein: scores.wasserstein.map(matchResult),
      covariance: scores.covariance.map(matchResult)
    };
  }

  function createReporter(panel, rankings) {
    // Local exports and older snapshots compute matches on demand, keyed by trading close.
    const cache = new Map();
    async function reportAt(end, weights, yieldBatch) {
      let scores = rankings ? rankings[end - firstEnd] : cache.get(end);
      if (!scores) {
        scores = await findMatches(panel, panel.dates[end], yieldBatch);
        if (cache.size >= 32) cache.delete(cache.keys().next().value);
        cache.set(end, scores);
      }
      return portfolioReport(panel, weights, scores);
    }

    return async function reportForDate(date, weights, includeRecent = false, yieldBatch) {
      const end = reportEnd(panel, date);
      const report = await reportAt(end, weights, yieldBatch);
      if (!includeRecent) return {report};
      const recent = [];
      for (let i = end; i >= Math.max(firstEnd, end - 20); i--) {
        const day = i === end ? report : await reportAt(i, weights, yieldBatch);
        recent.push({
          date: day.query.end,
          reference: day.query.drawdown,
          wasserstein: Math.min(...day.wasserstein.map(match => match.drawdown)),
          covariance: Math.min(...day.covariance.map(match => match.drawdown))
        });
      }
      return {report, recent};
    };
  }

  // Deterministic synthetic history for model verification.
  function demoPanel() {
    let state=42;
    const uniform = () => { state=(Math.imul(1664525,state)+1013904223)>>>0; return (state+0.5)/4294967296; };
    const normal = () => Math.sqrt(-2*Math.log(uniform()))*Math.cos(2*Math.PI*uniform());
    const directions = Array.from({length:64}, () => {
      const row=symbols.map(normal), norm=Math.hypot(...row);
      return row.map(x=>x/norm);
    });
    const dates=[], returns=[];
    for (let t=Date.UTC(2021,0,4); t<=Date.UTC(2026,7,31); t+=86400000) {
      const date=new Date(t);
      if ([0,6].includes(date.getUTCDay())) continue;
      dates.push(date.toISOString().slice(0,10));
      if (dates.length===1) continue;
      const common=normal(), rates=normal(), stress=Math.floor(dates.length/117)%3===1;
      const load=[.8,1,.1,.05,.45];
      returns.push(load.map((b,j) => .00015+.008*(stress?1.7:1)*
        (b*common+(j===2 || j===3 ? .65*rates : 0)+.65*normal())));
    }
    return {version:1,kind:"demo",symbols,scaleCutoff:"2022-12-30",dates,returns,directions};
  }
  return {rankingVersion, length, symbols, firstEnd, createReporter, parseWeights, chooseThree, validatePanel, replay, findMatches, historyRange, portfolioReport, validDate, demoPanel};
})();
if (typeof module !== "undefined") module.exports = ScenarioModel;
