# SPDX-License-Identifier: GPL-3.0-only
"""Snapshot publication with a local provider fixture."""

import hashlib
import json
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from scripts.download_etf import main


def test_snapshot_includes_matching_provenance(tmp_path, monkeypatch):
    csv = tmp_path / "gld.csv"
    manifest = csv.with_suffix(".json")
    prices = pd.DataFrame({"Adj Close": [10.5]}, index=pd.to_datetime(["2022-01-03"]))

    def download(symbol, **kwargs):
        assert symbol == "GLD" and not kwargs["auto_adjust"]
        return prices

    monkeypatch.setitem(
        sys.modules, "yfinance", SimpleNamespace(download=download, __version__="test")
    )
    monkeypatch.setattr(
        sys, "argv", ["download_etf", "--symbol", "GLD", "--output", str(csv)]
    )
    main()
    info = json.loads(manifest.read_text())
    assert info["symbol"] == "GLD" and info["rows"] == 1
    assert info["sha256"] == hashlib.sha256(csv.read_bytes()).hexdigest()
    with pytest.raises(SystemExit, match="overwrite"):
        main()


def test_existing_metadata_wins_race(tmp_path, monkeypatch):
    csv = tmp_path / "spy.csv"
    manifest = csv.with_suffix(".json")

    def download(*args, **kwargs):
        manifest.write_text("other writer")
        return pd.DataFrame({"Adj Close": [10.5]}, index=pd.to_datetime(["2022-01-03"]))

    monkeypatch.setitem(
        sys.modules, "yfinance", SimpleNamespace(download=download, __version__="test")
    )
    monkeypatch.setattr(sys, "argv", ["download_etf", "--output", str(csv)])
    with pytest.raises(FileExistsError):
        main()
    assert manifest.read_text() == "other writer"
    assert not csv.exists()
