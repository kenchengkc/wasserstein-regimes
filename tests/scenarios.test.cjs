const { test } = require("node:test");
const assert = require("node:assert/strict");
const { replay, chooseThree, findMatches, validatePanel, parseWeights, demoPanel } = require("../docs/scenarios/engine.js");

test("attribution compounds each holding from the portfolio peak, including offsets", () => {
  const panel = {dates:["2020-01-01","2020-01-02","2020-01-03","2020-01-06"], returns:[
    [.2,.2],[-.3,.1],[0,-.2]
  ].map(row => row.map(Math.log1p))};
  const r = replay(panel, [0.5,0.5], 0, 3);
  assert.equal(r.peak, 1); assert.equal(r.trough, 3);
  assert.ok(Math.abs(r.drawdown + .19) < 1e-12);
  assert.ok(Math.abs(r.contributions[0] + .15) < 1e-12);
  assert.ok(Math.abs(r.contributions[1] + .04) < 1e-12);
  const flat = replay({returns:[[0,.2],[0,.3]]}, [1,0], 0, 2);
  assert.equal(flat.drawdown,0); assert.deepEqual(flat.contributions,[0,0]);
});

test("selection reserves enough disjoint prices for all three periods, including ties", () => {
  // 12 historical prices can fit exactly three 3-return periods.
  const scores = [1,0,2,3,1,2,3,4,1];
  assert.deepEqual(chooseThree(scores, 3, 12).map(x=>x.end), [3,7,11]);
});

test("as-of rankings are deterministic and insensitive to future observations", async () => {
  const p = demoPanel(), date = p.dates[530];
  const base = await findMatches(p, date);
  const prefix = {...p,dates:p.dates.slice(0,531),returns:p.returns.slice(0,530)};
  assert.deepEqual(await findMatches(prefix,date),base);
  for (const matches of [base.wasserstein,base.covariance]) {
    assert.equal(matches.length,3);
    for (const a of matches) {
      assert.ok(a.end<base.end-63);
      assert.ok(matches.every(b=>a===b || Math.abs(a.end-b.end)>63));
    }
  }
  assert.throws(()=>validatePanel({...p, dates:p.dates.slice(1)}));
  await assert.rejects(()=>findMatches(p,p.dates[253]));
  await assert.rejects(()=>findMatches(p,"2099-01-01"));
  assert.deepEqual(parseWeights(["0","10","20","30","40"]),[0,.1,.2,.3,.4]);
  for (const bad of [["","25","25","25","25"],["-1","21","20","20","40"],["1","2","3","4","5"]]) assert.throws(()=>parseWeights(bad));
});

test("one-axis transport matches a sorted-return oracle and covariance matches a matrix oracle", async () => {
  const p=demoPanel(), end=510, L=63;
  p.directions=Array.from({length:64},()=>[1,0,0,0,0]);
  const ranks=await findMatches(p,p.dates[end]);
  const history=p.returns.slice(0,end-L-1), dims=p.symbols.length;
  const mean=xs=>xs.reduce((a,b)=>a+b)/xs.length;
  const scale=p.symbols.map((_,j)=>{
    const series=history.map(row=>row[j]), center=mean(series);
    return Math.sqrt(mean(series.map(x=>(x-center)**2)));
  });
  function features(e) {
    const data=p.returns.slice(e-L,e);
    const columns=scale.map((s,j)=>data.map(r=>r[j]/s));
    const centers=columns.map(mean);
    const cov=columns.flatMap((a,j)=>columns.map((b,k)=>mean(a.map((x,i)=>(x-centers[j])*(b[i]-centers[k])))));
    return {sorted:columns[0].slice().sort((a,b)=>a-b),cov};
  }
  const q=features(end), sw=[], cov=[];
  for(let e=L; e<end-L; e++){
    const f=features(e);
    sw.push(Math.sqrt(mean(f.sorted.map((x,i)=>(x-q.sorted[i])**2))));
    cov.push(Math.hypot(...f.cov.map((x,i)=>x-q.cov[i])));
  }
  for(const [matches,distances] of [[ranks.wasserstein,sw],[ranks.covariance,cov]]){
    const expected=chooseThree(distances,L,end-L);
    assert.deepEqual(matches.map(m=>m.end), expected.map(m=>m.end));
    matches.forEach((m,i)=>assert.ok(Math.abs(m.distance-expected[i].distance)<1e-10));
  }
  const offset=replay({returns:[[Math.log(.8),Math.log(1.1)]]},[.5,.5],0,1);
  assert.ok(Math.abs(offset.contributions[1]-.05)<1e-12 && Math.abs(offset.drawdown+.05)<1e-12);
});

test("hosted reports use the pinned market panel and the same replay as a local export", async t => {
  const {createHash} = require("node:crypto");
  const {historyRange, portfolioReport} = require("../docs/scenarios/engine.js");
  const handler = require("../api/scenarios.js");
  const panel = {...demoPanel(), kind:"market"};
  const json = JSON.stringify(panel);
  const hash = createHash("sha256").update(json).digest("hex");
  const url = "https://fixture.private.blob.vercel-storage.com/scenarios/" + hash + ".json";
  const previous = {SCENARIO_PANEL_URL: process.env.SCENARIO_PANEL_URL, BLOB_READ_WRITE_TOKEN: process.env.BLOB_READ_WRITE_TOKEN};
  t.after(() => {
    for (const [key,value] of Object.entries(previous)) {
      if (value === undefined) delete process.env[key]; else process.env[key]=value;
    }
  });
  process.env.SCENARIO_PANEL_URL = url;
  process.env.BLOB_READ_WRITE_TOKEN = "test-credential";
  let serveCorrectBytes = false;
  const read = t.mock.method(globalThis, "fetch", async (input, options) => {
    assert.equal(input.href, url);
    assert.equal(options.headers.Authorization, "Bearer test-credential");
    return new Response(serveCorrectBytes ? json : "{}");
  });
  async function request(method, body) {
    const res = {headers:{}, setHeader(k,v){this.headers[k]=v;}, status(code){this.code=code;return this;},
      json(data){this.data=data;return this;}};
    return handler({method,body},res);
  }
  assert.equal((await request("PUT")).code,405);
  for (const body of [{weights:[100]}, {weights:[100,null,0,0,0],asOf:null},
      {weights:[20,20,20,20,20],asOf:"2026-02-30"}, {weights:[20,20,20,20,20],asOf:null,includeRecent:42}]) assert.equal((await request("POST",body)).code,400);
  assert.equal(read.mock.callCount(),0);
  assert.equal((await request("GET")).code,503);
  serveCorrectBytes = true;
  const latest = await request("GET");
  assert.equal(latest.code,200);
  assert.deepEqual(latest.data.history,historyRange(panel));
  const end = panel.dates.at(-1);
  assert.deepEqual(latest.data.report,portfolioReport(panel,[.2,.2,.2,.2,.2],await findMatches(panel,end)));
  assert.deepEqual(Object.keys(latest.data).sort(),["history","report"]);
  const date = "2023-05-07"; // Sunday
  const custom = await request("POST",{asOf:date,weights:[50,0,30,10,10]});
  assert.equal(custom.code,200);
  assert.equal(custom.data.report.query.end,"2023-05-05");
  assert.deepEqual(custom.data.report,portfolioReport(panel,[.5,0,.3,.1,.1],await findMatches(panel,date)));
  assert.equal(custom.headers["Cache-Control"],"no-store");
  assert.equal((await request("POST",{asOf:"2099-01-01",weights:[0,0,100,0,0]})).code,400);
  assert.equal(read.mock.callCount(),2);
});

test("a built snapshot serves the same session history as individual as-of searches", async t => {
  const fs = require("node:fs");
  const path = require("node:path");
  const {tmpdir} = require("node:os");
  const {createHash} = require("node:crypto");
  const {execFileSync} = require("node:child_process");
  const {firstEnd, createReporter, portfolioReport, rankingVersion} = require("../docs/scenarios/engine.js");
  const p = demoPanel(), n = firstEnd + 27;
  const panel = {...p, kind:"market", dates:p.dates.slice(0,n), returns:p.returns.slice(0,n-1)};
  const dir = fs.mkdtempSync(path.join(tmpdir(), "scenario-index-"));
  t.after(() => fs.rmSync(dir, {recursive:true,force:true}));
  const input = path.join(dir,"panel.json"), output = path.join(dir,"indexed.json");
  fs.writeFileSync(input, JSON.stringify(panel));
  execFileSync(process.execPath,[path.join(__dirname,"../scripts/index_scenarios.cjs"),input,output]);
  const snapshot = JSON.parse(fs.readFileSync(output));
  assert.equal(snapshot.rankingVersion,rankingVersion);
  assert.equal(snapshot.rankings.length,n-firstEnd);
  const weights = [.5,.3,0,.1,.1];
  const local = createReporter(panel);
  const expected = [];
  for (let end=n-1; end>=n-21; --end) {
    const score = await findMatches(panel,panel.dates[end]);
    assert.deepEqual(score,snapshot.rankings[end-firstEnd]);
    const day = portfolioReport(panel,weights,score);
    expected.push({date:panel.dates[end],reference:day.query.drawdown,
      wasserstein:Math.min(...day.wasserstein.map(m=>m.drawdown)),covariance:Math.min(...day.covariance.map(m=>m.drawdown))});
  }
  assert.deepEqual((await local(panel.dates.at(-1),weights,true)).recent,expected);

  const originalEnv = {url:process.env.SCENARIO_PANEL_URL,token:process.env.BLOB_READ_WRITE_TOKEN};
  t.after(() => {
    if (originalEnv.url === undefined) delete process.env.SCENARIO_PANEL_URL; else process.env.SCENARIO_PANEL_URL=originalEnv.url;
    if (originalEnv.token === undefined) delete process.env.BLOB_READ_WRITE_TOKEN; else process.env.BLOB_READ_WRITE_TOKEN=originalEnv.token;
  });
  let bytes;
  t.mock.method(globalThis,"fetch",async () => new Response(bytes));
  function serve(study) {
    bytes = JSON.stringify(study);
    const digest = createHash("sha256").update(bytes).digest("hex");
    process.env.SCENARIO_PANEL_URL="https://fixture.private.blob.vercel-storage.com/scenarios/"+digest+".json";
    process.env.BLOB_READ_WRITE_TOKEN="fixture";
    delete require.cache[require.resolve("../api/scenarios.js")];
    const handler = require("../api/scenarios.js");
    return asOf => handler({method:"POST",body:{asOf,weights:[50,30,0,10,10],includeRecent:true}},
      {setHeader(){},status(code){this.code=code;return this;},json(data){return {code:this.code,...data};}});
  }
  const hosted = serve(snapshot);
  const latest = await hosted(panel.dates.at(-1));
  assert.equal(latest.code,200);
  assert.deepEqual(latest.recent,expected);
  const first = await hosted(panel.dates[firstEnd]);
  assert.deepEqual(first.recent,(await local(panel.dates[firstEnd],weights,true)).recent);
  assert.equal(first.recent.length,1);
  assert.equal((await serve({...snapshot,rankings:[]})(null)).code,503);
  assert.deepEqual((await serve({...snapshot,rankingVersion:0,rankings:[]})(null)).recent,expected);
});
