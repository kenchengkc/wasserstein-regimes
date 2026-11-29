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
