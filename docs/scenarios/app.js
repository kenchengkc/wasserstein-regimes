// SPDX-License-Identifier: GPL-3.0-only
(() => {
  "use strict";
  const {symbols, createReporter, historyRange, parseWeights, validatePanel} = ScenarioModel;
  const byId = id => document.getElementById(id);
  const asOf = byId("as-of"), status = byId("status"), results = byId("results");
  const includeRecent = byId("include-recent");
  const methods = [["wasserstein","Wasserstein"],["covariance","Covariance"]];
  let localReport, history, revision=0;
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
  const signed = (n,sign="") => {
    const text=Math.abs(n*100).toFixed(2);
    return Number(text) ? (n<0 ? "−" : sign)+text : text;
  };
  const pct = n => signed(n)+"%";
  const day = (date,year) => new Intl.DateTimeFormat("en-US",{month:"short",day:"numeric",timeZone:"UTC",
    ...(year && {year:"numeric"})}).format(new Date(date+"T00:00:00Z"));
  const interval = (first,last) => day(first,first.slice(0,4)!==last.slice(0,4))+" to "+day(last,true);

  function message(text,error=false) { status.textContent=text; status.dataset.error=String(error); }
  function markEdited() {
    revision++;
    results.hidden=true;
    const total=fields.reduce((s,f)=>s+Number(f.value),0);
    byId("sum").textContent="Total "+Number(total.toFixed(4))+"%";
    byId("sum").dataset.error=String(Math.abs(total-100)>1e-7);
    message("Apply your inputs to compare periods.");
  }
  function setHistory(range) {
    history=range;
    byId("coverage").textContent="Daily closes "+interval(history.first,history.last)+" · First report date "+day(history.earliestAsOf,true);
    asOf.min=history.earliestAsOf;
    asOf.max=history.last;
    if (asOf.disabled) asOf.value=history.last;
    asOf.disabled=false;
  }
  function setPanel(data) {
    const panel=validatePanel(data);
    localReport=createReporter(panel);
    byId("source").textContent={
      demo:"Simulated example · five assets", market:"ETF study · adjusted-close snapshot", custom:"Your ETF data · adjusted closes"
    }[panel.kind];
    setHistory(historyRange(panel));
    asOf.value=asOf.max;
    markEdited();
  }
  // Every row uses the same axis, from the first loaded close to the reference window's final close.
  function renderTimeline(query, report) {
    const start=Date.parse(history.first), span=Date.parse(query.end)-start;
    const at=date=>100*(Date.parse(date)-start)/span;
    function mark(period,cls) {
      const bar=node("i",undefined,cls);
      bar.style.left=at(period.start)+"%"; bar.style.width=at(period.end)-at(period.start)+"%";
      return bar;
    }
    function row(tag,rank,period,cls,...marks) {
      const el=node(tag,undefined,"row "+cls), track=node("span",undefined,"track");
      track.append(...marks);
      el.append(node("span",rank),node("span",interval(period.start,period.end)),track,node("span",pct(period.drawdown),"loss"));
      return el;
    }
    const head=node("div",undefined,"head");
    head.append(node("p","Reference window","method"),node("span","Largest loss"));
    const parts=[head,row("div","",query,"reference",mark(query,"now"))];
    for (const [key,name] of methods) {
      const list=node("ol",undefined,key);
      list.append(...report[key].map((m,i)=>row("li",i+1,m,"",mark(query,"now"),mark(m))));
      parts.push(node("p",name,"method"),list);
    }
    const years=node("div",undefined,"row years"), track=node("span",undefined,"track");
    const first=Number(history.first.slice(0,4))+1, last=Number(query.end.slice(0,4));
    const step=Math.ceil((last-first+1)/10);
    for (let year=first; year<=last; year+=step) {
      const tick=node("span",year,(year-first)/step%2 ? "minor" : "");
      tick.style.left=at(year+"-01-01")+"%"; track.append(tick);
    }
    years.setAttribute("aria-hidden","true"); years.append(node("span"),node("span"),track);
    byId("matches").replaceChildren(...parts,years);
  }
  function renderContributions(report) {
    const table=byId("contributions"), values=methods.flatMap(([key])=>report[key].flatMap(m=>m.contributions));
    const low=Math.min(0,...values), range=(Math.max(0,...values)-low) || 1, zero=-100*low/range;
    table.replaceChildren();
    const head=table.createTHead().insertRow();
    for (const label of ["Peak to trough","Distance",...symbols,"Loss"]) {
      const th=node("th",label,label==="Loss" ? "total" : ""); th.scope="col"; head.append(th);
    }
    for (const [key,name] of methods) {
      const body=table.createTBody(), group=body.insertRow(), title=node("th",name);
      group.className="group"; title.colSpan=symbols.length+3; title.scope="rowgroup"; group.append(title);
      report[key].forEach((m,i)=>{
        const row=body.insertRow(), match=node("th",undefined,"match");
        match.scope="row";
        match.append(node("b",i+1),m.drawdown<0 ? interval(m.peak,m.trough) : "No decline from a prior peak.");
        row.append(match,node("td",m.distance.toPrecision(4),"distance"));
        m.contributions.forEach((value,j)=>{
          const cell=node("td",signed(value,"+"),"holding"), bar=node("span",undefined,"bar"), fill=node("i",undefined,value>0 ? "offset" : "");
          cell.dataset.symbol=symbols[j];
          const width=100*Math.abs(value)/range;
          fill.style.left=(value<0 ? zero-width : zero)+"%"; fill.style.width=width+"%";
          bar.style.setProperty("--zero",zero+"%"); bar.setAttribute("aria-hidden","true"); bar.append(fill);
          cell.append(bar); row.append(cell);
        });
        row.append(node("td",pct(m.drawdown),"total"));
      });
    }
  }
  async function hostedReport(date, percentages) {
    const useDefault = date === null && !includeRecent.checked && percentages.every(w => w === 20);
    const options = useDefault ? {} : {
      method: "POST", headers: {"Content-Type":"application/json"},
      body: JSON.stringify({asOf:date, weights:percentages, includeRecent:includeRecent.checked})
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
  function renderSessions(recent) {
    byId("recent").hidden=!recent;
    const body=byId("sessions");
    body.replaceChildren();
    if (!recent) return;
    for (const session of recent) {
      const row=body.insertRow(), date=row.insertCell(), open=node("button");
      open.append(day(session.date)," ",node("span",session.date.slice(0,4),"session-year"));
      open.type="button";
      open.setAttribute("aria-label","Open report for "+day(session.date,true));
      open.addEventListener("click",async () => {
        asOf.value=session.date;
        includeRecent.checked=false;
        await compare();
        if (!results.hidden) byId("reference-heading").focus();
      });
      date.append(open);
      for (const value of [session.reference,session.wasserstein,session.covariance])
        row.append(node("td",pct(value)));
    }
  }
  async function compare() {
    const version=++revision, date=asOf.disabled ? null : asOf.value;
    results.hidden=true;
    try {
      const values=fields.map(f=>f.value), weights=parseWeights(values);
      message(includeRecent.checked ? "Comparing recent trading sessions…" : "Comparing historical periods…");
      let response;
      if (localReport) {
        response=await localReport(date,weights,includeRecent.checked,async () => {
          await new Promise(resolve=>setTimeout(resolve,0));
          if (revision!==version) throw new Error("Superseded input");
        });
      } else {
        response=await hostedReport(date,values.map(Number));
      }
      if (version!==revision) return;
      if (response.history) setHistory(response.history);
      const {query, count}=response.report;
      renderSessions(response.recent);
      byId("query").textContent="The reference window was compared with "+count.toLocaleString("en-US")+" earlier windows.";
      renderTimeline(query,response.report);
      renderContributions(response.report);
      results.hidden=false;
      message("Using the close on "+day(query.end,true)+".");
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
