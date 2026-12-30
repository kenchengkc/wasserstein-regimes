# SPDX-License-Identifier: GPL-3.0-only
"""The overview must keep matching the saved evidence and must not publish daily returns."""

import csv
import json
import re
from pathlib import Path
from statistics import fmean

import numpy as np
import pytest
import yaml

from scripts.docs_figures import FIGURES, on_page_content
from scripts.export_overview import LEVELS, compare_windows
from wasserstein_regimes.experiments import verify_artifact

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
README = (ROOT / "README.md").read_text()
OVERVIEW = (ROOT / "docs/index.md").read_text()


def saved(path):
    return json.loads((RESULTS / path).read_text())


def test_squared_distance_splits_into_mean_volatility_and_shape():
    first, second = np.random.default_rng(7).standard_t(4, (2, 63)) * [[0.004], [0.02]]
    result = compare_windows(first, second)
    squared = 100**2 * np.mean((np.sort(first) - np.sort(second)) ** 2)
    location = 100**2 * (first.mean() - second.mean()) ** 2
    scale = 100**2 * (first.std() - second.std()) ** 2
    assert result["w2"] ** 2 == pytest.approx(squared, rel=1e-4)
    assert result["squared_parts"] == pytest.approx(
        {"location": location, "scale": scale, "shape": squared - location - scale}, abs=1e-5)


def test_published_windows_satisfy_the_decomposition():
    verify_artifact(RESULTS / "overview")
    study = saved("overview/aggregate.json")
    config = yaml.safe_load((ROOT / "configs/joint_market.yaml").read_text())
    assert ([(s["symbol"], s["sha256"]) for s in study["provenance"]["snapshots"]]
            == [(a["symbol"], a["sha256"]) for a in config["assets"]])
    for pair in study["transport"]["pairs"]:
        first, second, parts = pair["first"], pair["second"], pair["squared_parts"]
        assert sum(parts.values()) == pytest.approx(pair["w2"] ** 2, abs=2e-4)
        assert parts["location"] == pytest.approx((first["mean"] - second["mean"]) ** 2, abs=1e-4)
        assert parts["scale"] == pytest.approx((first["volatility"] - second["volatility"]) ** 2, abs=1e-4)


def test_only_interpolated_quantiles_are_published():
    study = saved("overview/aggregate.json")["transport"]
    assert study["quantile_levels"] == LEVELS.tolist()
    # Linear interpolation returns an observation only at a whole-number position.
    positions = LEVELS * (study["window_length"] - 1)
    assert np.abs(positions - np.round(positions)).min() > 0.01
    for pair in study["pairs"]:
        for window in (pair["first"], pair["second"]):
            assert set(window) == {"start", "end", "mean", "volatility", "quantiles"}
            assert len(window["quantiles"]) == len(LEVELS) < study["window_length"] / 3
            assert all(round(value, 2) == value for value in window["quantiles"])


def test_figure_two_shows_every_baseline_and_every_interval_includes_zero():
    rows = [row for row in saved("risk_forecasting/aggregate.json")["summary"]["comparisons"]
            if row["loss"] == "qlike" and row["mean_block"] == 63]
    assert len(rows) == 4 and all(row["lower"] < 0 < row["upper"] for row in rows)
    drawn = FIGURES["forecasts"]().replace("−", "-")
    for row in rows:
        assert all(f"{row[key]:+.4f}" in drawn for key in ("mean_difference", "lower", "upper"))


def test_every_figure_marker_is_drawn():
    names = re.findall(r"<!-- figure:([\w-]+) -->", OVERVIEW)
    assert sorted(names) == sorted(FIGURES)
    assert "<!-- figure:" not in on_page_content(OVERVIEW)


def test_headline_numbers_match_saved_results():
    fold = saved("holdout-summary.json")["metrics"]["folds"][0]
    spy = fold["models"]["w2"]["strict"]
    with (RESULTS / "cross_asset/comparison.csv").open() as handle:
        assets = {row["asset"]: row for row in csv.DictReader(handle)}
    scale = [100 * float(row["scale_share"]) for row in assets.values()]
    risk = saved("risk_forecasting/aggregate.json")["summary"]
    ewma = next(row for row in risk["comparisons"]
                if (row["baseline"], row["loss"], row["mean_block"]) == ("ewma", "qlike", 63))
    refits = [row["ari"] for row in saved("joint_validation/aggregate.json")["metrics"]["market"]
              if row["kind"] == "return_bootstrap"]
    interval = f"[{ewma['lower']:+.4f}, {ewma['upper']:+.4f}]".replace("-", "−")

    shared = (f"{100 * spy['centroid_decomposition']['scale']:.2f}%",
              f"{fold['ari_against_raw_w2']['volatility']:.3f}",
              f"{spy['n']}", f"{risk['scored_origins']}", f"{fmean(refits):.3f}",
              f"{ewma['mean_difference']:.4f}", interval)
    for number in shared:
        assert number in README and number in OVERVIEW, number
    for number in (f"between {min(scale):.2f}% and {max(scale):.2f}%",
                   f"for GLD the ARI is {float(assets['GLD']['raw_volatility_ARI']):.3f}",
                   f"for HYG it is {float(assets['HYG']['raw_volatility_ARI']):.3f}"):
        assert number in OVERVIEW, number
