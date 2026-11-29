// SPDX-License-Identifier: GPL-3.0-only
(() => {
  "use strict";
  const {symbols, findMatches, historyRange, parseWeights, portfolioReport, validatePanel} = ScenarioModel;
  const byId = id => document.getElementById(id);
  const asOf = byId("as-of"), status = byId("status"), results = byId("results");
  let panel, cached, revision=0;
  function node(tag, text, cls) {
    const el = document.createElement(tag);
    if (text !== undefined) el.textContent=text;
    if (cls) el.className=cls;
    return el;
  }
  const fields = symbols.map(symbol => {
    const label=node("label",symbol), input=node("input");
    input.type="number"; input.min="0"; input.max="100"; input.step="any"; input.required=true; input.value="20";
    label.append(input); byId("weights").append(label); return input;
  });
  const pct = n => (n*100).toFixed(2)+"%";
  const points = n => (n>0?"+":"")+(n*100).toFixed(2)+" pp";
  const interval = (first,last) => first+" – "+last;

  function message(text,error=false) { status.textContent=text; status.dataset.error=String(error); }
  function markEdited() {
    revision++;
    results.hidden=true;
    const total=fields.reduce((s,f)=>s+Number(f.value),0);
    byId("sum").textContent="Total "+Number(total.toFixed(4))+"%";
    byId("sum").dataset.error=String(Math.abs(total-100)>1e-7);
    message("Apply your inputs to compare periods.");
  }
  function setHistory(history) {
    byId("coverage").textContent="Daily closes "+interval(history.first,history.last)+" · First report date "+history.earliestAsOf;
    asOf.min=history.earliestAsOf;
    asOf.max=history.last;
    if (asOf.disabled) asOf.value=history.last;
    asOf.disabled=false;
  }
  function setPanel(data) {
    panel=validatePanel(data); cached=null;
    byId("source").textContent={
      demo:"Simulated example · five assets", market:"ETF study · adjusted-close snapshot", custom:"Your ETF data · adjusted closes"
    }[panel.kind];
    setHistory(historyRange(panel));
    asOf.value=asOf.max;
    markEdited();
  }
  function addMetric(container,label,value) {
    const group=node("div"); group.append(node("small",label),node("strong",value)); container.append(group);
  }
  function card(method,rank,r) {
    const el=node("article",undefined,"match "+method);
    const heading=node("div",undefined,"card-head");
    heading.append(node("h3",(method==="wasserstein"?"Wasserstein":"Covariance")+" · "+rank),
      node("span","Distance "+r.distance.toPrecision(4),"distance"));
    const metric=node("div",undefined,"metric");
    metric.append(node("span","Maximum drawdown"),node("strong",pct(r.drawdown),r.drawdown<0?"loss":""));
    el.append(heading,node("p",interval(r.start,r.end),"dates"),metric,
      node("p",r.drawdown<0 ? "Peak to trough  "+interval(r.peak,r.trough) : "No decline from a prior peak.","dates"));
    const table=node("table"), tr=table.createTHead().insertRow();
    tr.append(node("th","Holding"),node("th",""),node("th","Contribution"));
    const body=table.createTBody(), max=Math.max(...r.contributions.map(Math.abs));
    for (const i of symbols.map((_,j)=>j).sort((a,b)=>r.contributions[a]-r.contributions[b])) {
      const value=r.contributions[i], row=body.insertRow(), bar=node("td",undefined,"bar"), fill=node("i");
      fill.style.width=(max ? 100*Math.abs(value)/max : 0)+"%";
      if (value>0) fill.className="positive";
      bar.setAttribute("aria-hidden","true"); bar.append(fill);
      row.append(node("td",symbols[i]),bar,node("td",points(value),value<0?"loss":value>0?"gain":""));
    }
    el.append(table); return el;
  }
  async function hostedReport(date, percentages) {
    const useDefault = date === null && percentages.every(w => w === 20);
    const options = useDefault ? {} : {
      method: "POST", headers: {"Content-Type":"application/json"},
      body: JSON.stringify({asOf:date, weights:percentages})
    };
    let response, payload;
    try {
      response = await fetch("/api/scenarios", options);
      payload = await response.json();
    } catch {
      throw new Error("Could not reach the ETF history service. Try Compare periods again.");
    }
    if (!response.ok) throw new Error(payload.error || "ETF history is temporarily unavailable. Try Compare periods again.");
    return payload;
  }
  async function localReport(date,weights,version) {
    if (!cached || cached.date!==date) {
      const scores=await findMatches(panel,date,async () => {
        await new Promise(resolve=>setTimeout(resolve,0));
        if (revision!==version) throw new Error("Superseded input");
      });
      if (version!==revision) return;
      cached={date,scores};
    }
    return portfolioReport(panel,weights,cached.scores);
  }
  async function compare() {
    const version=++revision, date=asOf.disabled ? null : asOf.value;
    results.hidden=true;
    try {
      const values=fields.map(f=>f.value), weights=parseWeights(values);
      message(panel ? "Searching earlier periods…" : "Comparing historical ETF periods…");
      let report;
      if (panel) {
        report=await localReport(date,weights,version);
      } else {
        const response=await hostedReport(date,values.map(Number));
        if (version!==revision) return;
        setHistory(response.history);
        report=response.report;
      }
      if (version!==revision) return;
      const {query, count, wasserstein, covariance}=report;
      const reference=byId("query"); reference.replaceChildren();
      addMetric(reference,"Window (opening close to final close)",interval(query.start,query.end));
      addMetric(reference,"Portfolio drawdown",pct(query.drawdown));
      addMetric(reference,"Earlier windows searched",count.toLocaleString());
      const matches=byId("matches"); matches.replaceChildren();
      wasserstein.forEach((w,i)=>{
        const row=node("div",undefined,"rank");
        row.append(card("wasserstein",i+1,w),card("covariance",i+1,covariance[i])); matches.append(row);
      });
      results.hidden=false;
      message("Using the close on "+query.end+".");
    } catch (e) { if (version===revision) message(e.message,true); }
  }
  byId("inputs").addEventListener("input",markEdited);
  byId("inputs").addEventListener("submit",e=>{e.preventDefault(); compare();});
  byId("file").addEventListener("change",async e=>{
    const file=e.target.files[0]; if (!file) return;
    const version=++revision; results.hidden=true;
    try {
      const data=JSON.parse(await file.text());
      if (version!==revision) return;
      setPanel(data); await compare();
    } catch (err) {
      if (version===revision) message("Could not open that panel. "+err.message,true);
    } finally { e.target.value=""; }
  });
  try {
    const initial=JSON.parse(byId("initial-panel").textContent);
    if (initial) setPanel(initial);
    else markEdited();
    compare();
  }
  catch (e) { message(e.message,true); }
})();
