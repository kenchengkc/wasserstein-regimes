# SPDX-License-Identifier: GPL-3.0-only
"""Draw the overview figures from saved aggregates during the MkDocs build.

Horizontal positions are percentages, so each figure fills its container
without scaling the type. Replaces ``<!-- figure:NAME -->`` markers in a page.
"""
import json
import math
import re
from datetime import date
from html import escape
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
MARKER = re.compile(r"<!-- figure:([\w-]+) -->")
BASELINES = (
    ("ewma", "Moving average (EWMA), primary"),
    ("expanding", "Expanding history"),
    ("volatility_state", "Volatility-only states"),
    ("rolling", "Rolling 63 sessions"),
)


def load(study):
    return json.loads((RESULTS / study / "aggregate.json").read_text())


def signed(value, digits):
    text = f"{abs(value):.{digits}f}"
    if not float(text):
        return text
    return ("−" if value < 0 else "+") + text


def date_range(start, end):
    start, end = date.fromisoformat(start), date.fromisoformat(end)
    first = f"{start:%b} {start.day}"
    if start.year != end.year:
        first += f", {start.year}"
    return f"{first} to {end:%b} {end.day}, {end.year}"


def axis(low, high):
    """Return a value's horizontal position, with a margin for end labels."""
    return lambda value: f"{4 + 92 * (value - low) / (high - low):.2f}%"


def shares(pair):
    total = sum(pair["squared_parts"].values())
    return {name: 100 * part / total for name, part in pair["squared_parts"].items()}


def pair_menu():
    options = "".join(
        f'<option value="{i}">{escape(pair["name"])}</option>'
        for i, pair in enumerate(load("overview")["transport"]["pairs"])
    )
    return ('<label class="pair-menu" for="window-pair">Windows'
            f'<select id="window-pair">{options}</select></label>')


def transport_plot(pair, levels):
    first, second = pair["first"]["quantiles"], pair["second"]["quantiles"]
    limit = math.ceil(2 * max(map(abs, first + second))) / 2
    step = next(s for s in (0.5, 1, 2, 3, 4, 5, 10) if limit / s <= 3.5)
    x = axis(-limit, limit)
    top, bottom, height = 10, 230, 266
    marks = []
    for i in range(-int(limit / step), int(limit / step) + 1):
        at = x(i * step)
        marks.append(f'<line class="{"grid" if i else "zero"}" x1="{at}" x2="{at}" y1="0" y2="240"/>'
                     f'<text x="{at}" y="{height - 4}">{signed(i * step, 1 if step < 1 else 0)}%</text>')
    marks += [f'<line class="move" x1="{x(a)}" y1="{top}" x2="{x(b)}" y2="{bottom}"/>'
              for a, b in zip(first, second)]
    marks += [f'<circle class="{name}" cx="{x(value)}" cy="{y}" r="3.5"/>'
              for name, y, values in (("first", top, first), ("second", bottom, second))
              for value in values]
    label = (f"Lines join {len(levels)} matching quantiles of daily SPY returns. "
             f"The first window runs from {first[0]:.2f}% to {first[-1]:.2f}% and the second from "
             f"{second[0]:.2f}% to {second[-1]:.2f}%. All values are in the table below.")
    return (f'<svg class="transport" height="{height}" role="img" aria-label="{escape(label)}">'
            + "".join(marks) + "</svg>")


def transport():
    study = load("overview")["transport"]
    levels = study["quantile_levels"]
    panels = []
    for i, pair in enumerate(study["pairs"]):
        first, second, share = pair["first"], pair["second"], shares(pair)
        heads = [f'<p class="window {name}"><b>{date_range(w["start"], w["end"])}</b> '
                 f'Daily volatility {w["volatility"]:.2f}%</p>'
                 for name, w in (("first", first), ("second", second))]
        parts = (("location", "Average"), ("scale", "Volatility"), ("shape", "Shape"))
        bar = "".join(f'<i class="{key}" style="flex-grow:{share[key]:.2f}"></i>' for key, _ in parts)
        keys = "".join(f'<li class="{key}">{name} <b>{share[key]:.1f}%</b></li>' for key, name in parts)
        reading = ("The lines fan out, which is a change in volatility." if share["scale"] > 50 else
                   "Volatility is similar here, so the distance is small and most of it is shape.")
        rows = "".join(f"<tr><th scope=\"row\">{100 * level:.1f}</th><td>{signed(a, 2)}</td><td>{signed(b, 2)}</td></tr>"
                       for level, a, b in zip(levels, first["quantiles"], second["quantiles"]))
        panels.append(
            f'<div data-pair="{i}"{" hidden" if i else ""}>{heads[0]}{transport_plot(pair, levels)}{heads[1]}'
            f'<div class="split"><span>W<sub>2</sub> = <b>{pair["w2"]:.2f} pp</b></span>'
            f'<div class="stack" aria-hidden="true">{bar}</div><ul>{keys}</ul></div>'
            f'<p class="reading">{reading}</p>'
            f'<details><summary>Quantiles as a table</summary><table><thead><tr><th scope="col">Percentile</th>'
            f'<th scope="col">{date_range(first["start"], first["end"])}</th>'
            f'<th scope="col">{date_range(second["start"], second["end"])}</th></tr></thead>'
            f"<tbody>{rows}</tbody></table></details></div>")
    return '<div class="plot" data-search-exclude>' + "".join(panels) + "</div>"


def forecasts():
    summary = load("risk_forecasting")["summary"]
    rows = {row["baseline"]: row for row in summary["comparisons"]
            if row["loss"] == "qlike" and row["mean_block"] == 63}
    if set(rows) != {key for key, _ in BASELINES}:
        raise ValueError("Figure 2 must show every baseline")
    x = axis(-0.15, 0.55)
    ticks = [i / 10 for i in range(-1, 6)]
    grid = "".join(f'<line class="{"grid" if t else "zero"}" x1="{x(t)}" x2="{x(t)}" y1="0" y2="100%"/>'
                   for t in ticks)
    items = []
    for key, name in BASELINES:
        low, mean, high = (rows[key][field] for field in ("lower", "mean_difference", "upper"))
        ends = "".join(f'<line x1="{x(v)}" x2="{x(v)}" y1="16" y2="28"/>' for v in (low, high))
        items.append(
            f'<li class="forecast"><span class="name">{name}</span>'
            f'<svg height="44" aria-hidden="true">{grid}<g class="interval">'
            f'<line x1="{x(low)}" x2="{x(high)}" y1="22" y2="22"/>{ends}'
            f'<circle cx="{x(mean)}" cy="22" r="5.5"/></g></svg>'
            f'<span class="value"><b>{signed(mean, 4)}</b> <span>[{signed(low, 4)}, {signed(high, 4)}]</span></span></li>')
    labels = "".join(f'<text x="{x(t)}" y="16">{signed(t, 1)}</text>' for t in ticks)
    zero = x(0)
    return ('<div class="plot" data-search-exclude><div class="forecast directions" aria-hidden="true">'
            f'<svg height="24"><text class="left" x="{zero}" dx="-9" y="15">← Regimes<tspan class="wide"> better</tspan></text>'
            f'<text class="right" x="{zero}" dx="9" y="15">Baseline better →</text></svg></div>'
            f'<ol>{"".join(items)}</ol><div class="forecast" aria-hidden="true"><svg height="22">{labels}</svg></div></div>')


def matches():
    report = load("overview")["scenario"]
    start, end = (date.fromisoformat(report[a][b]).toordinal()
                  for a, b in (("history", "first"), ("query", "end")))
    span = end - start

    def at(day):
        return 100 * (day.toordinal() - start) / span

    def bar(window, name=""):
        left, right = (at(date.fromisoformat(window[key])) for key in ("start", "end"))
        return f'<i class="{name}" style="left:{left:.2f}%;width:{right - left:.2f}%"></i>'

    def row(rank, window, marks):
        return (f"<span>{rank}</span><span>{date_range(window['start'], window['end'])}</span>"
                f'<span class="track">{marks}</span>'
                f'<span class="loss">{signed(100 * window["drawdown"], 2)}%</span>')

    now = bar(report["query"], "now")
    years = "".join(
        f'<span{"" if year % 4 == 0 else " class=minor"} style="left:{at(date(year, 1, 1)):.2f}%">{year}</span>'
        for year in range(2008, 2027, 2))
    groups = "".join(
        f'<p class="method">{method}</p><ol class="{method.lower()}">'
        + "".join(f'<li class="row">{row(rank, match, now + bar(match))}</li>'
                  for rank, match in enumerate(report[method.lower()], 1)) + "</ol>"
        for method in ("Wasserstein", "Covariance"))
    return ('<div class="plot timeline" data-search-exclude><div class="head"><p class="method">Reference window</p><span>Largest loss</span></div>'
            f'<div class="row reference">{row("", report["query"], now)}</div>{groups}'
            f'<div class="row years" aria-hidden="true"><span></span><span></span><span class="track">{years}</span></div></div>')


FIGURES = {"pair-menu": pair_menu, "transport": transport, "forecasts": forecasts, "matches": matches}


def on_page_content(html, **_):
    """MkDocs hook: replace the figure markers left in the rendered page."""
    return MARKER.sub(lambda marker: FIGURES[marker[1]](), html)
