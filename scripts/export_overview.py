# SPDX-License-Identifier: GPL-3.0-only
"""Write the aggregates behind the overview figures. Daily returns stay local.

Run from the repository root as ``python -m scripts.export_overview``. It needs
Node and the five study snapshots named in ``configs/joint_market.yaml``.
"""
import hashlib
import json
import subprocess
from importlib.metadata import version

import numpy as np

from scripts.export_scenarios import ROOT, panel_json, study_config
from wasserstein_regimes.experiments import seal_artifact, write_json
from wasserstein_regimes.joint_market import load_panel
from wasserstein_regimes.transport import w2_decomposition
from wasserstein_regimes.windows import make_windows

OUTPUT = ROOT / "results/overview"
ASSET = "SPY"
PAIRS = (
    ("Late 2017 to early 2020", "2017-12-29", "2020-04-30"),
    ("Late 2024 to spring 2025", "2024-12-31", "2025-05-30"),
    ("Late 2009 to summer 2026", "2010-01-25", "2026-08-31"),
)
# Midpoints of 20 equal bins. With 63 returns and linear interpolation, every
# level falls between two observations, so no published value is a daily return.
LEVELS = (np.arange(20) + 0.5) / 20
SOURCES = (
    "scripts/export_overview.py",
    "src/wasserstein_regimes/data.py",
    "src/wasserstein_regimes/transport.py",
    "src/wasserstein_regimes/windows.py",
    "docs/scenarios/engine.js",
)
DEFAULT_REPORT = """
const model = require(process.argv[1]);
const panel = model.validatePanel(JSON.parse(require("node:fs").readFileSync(0, "utf8")));
const weights = model.symbols.map(() => 1 / model.symbols.length);
model.createReporter(panel)(panel.dates.at(-1), weights).then(({report}) =>
  console.log(JSON.stringify({history: model.historyRange(panel), report})));
"""


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare_windows(first, second):
    """Aggregate two equal-length samples of log returns, in percentage points."""
    parts = w2_decomposition(100 * first[None], 100 * second[None])

    def summary(sample):
        return {
            "mean": round(100 * sample.mean(), 5),
            "volatility": round(100 * sample.std(), 5),
            "quantiles": np.round(100 * np.quantile(sample, LEVELS), 2).tolist(),
        }

    return {
        "first": summary(first),
        "second": summary(second),
        "w2": round(float(np.sqrt(parts["total"][0, 0])), 5),
        "squared_parts": {
            name: round(float(parts[name][0, 0]), 6) for name in ("location", "scale", "shape")
        },
    }


def transport_pairs(series, length):
    batch = make_windows(series, length)
    row = {date.date().isoformat(): i for i, date in enumerate(batch.dates)}
    pairs = []
    for name, *ends in PAIRS:
        first, second = (row[end] for end in ends)
        pair = {"name": name, **compare_windows(batch.samples[first], batch.samples[second])}
        for key, i in (("first", first), ("second", second)):
            pair[key]["start"] = batch.price_start[i].date().isoformat()
            pair[key]["end"] = batch.price_end[i].date().isoformat()
        pairs.append(pair)
    return pairs


def default_report(payload):
    run = subprocess.run(
        ["node", "-e", DEFAULT_REPORT, str(ROOT / "docs/scenarios/engine.js")],
        input=payload, text=True, capture_output=True, check=True,
    )
    result = json.loads(run.stdout)
    report = result["report"]
    for method in ("wasserstein", "covariance"):
        for match in report[method]:
            del match["contributions"]
            match["distance"] = round(match["distance"], 6)
            match["drawdown"] = round(match["drawdown"], 6)
    report["query"]["drawdown"] = round(report["query"]["drawdown"], 6)
    return {"history": result["history"], **report}


def main():
    config = study_config()
    panel, _, _, _ = load_panel(config, config["assessment_end"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "aggregate.json", {
        "schema_version": 1,
        "study": "overview_figures",
        "publication": "Aggregate evidence only; prices and daily returns retained locally.",
        "provenance": {
            "snapshots": [{
                "symbol": asset["symbol"],
                "sha256": asset["sha256"],
                "sidecar_sha256": sha256((ROOT / asset["dataset"]).with_suffix(".json")),
            } for asset in config["assets"]],
            "sources": {name: sha256(ROOT / name) for name in SOURCES},
            "dependencies": {name: version(name) for name in ("numpy", "pandas", "exchange-calendars")},
        },
        "transport": {
            "asset": ASSET,
            "returns": "log returns of adjusted closes, percentage points",
            "window_length": config["window_length"],
            "quantile_levels": LEVELS.tolist(),
            "pairs": transport_pairs(panel[ASSET], config["window_length"]),
        },
        "scenario": default_report(panel_json(config, panel)),
    })
    seal_artifact(OUTPUT)
    print(OUTPUT / "aggregate.json")


if __name__ == "__main__":
    main()
