# SPDX-License-Identifier: GPL-3.0-only
"""Generate a private, offline portfolio scenario report from the five study snapshots."""
import argparse
import base64
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from wasserstein_regimes.data import from_prices
from wasserstein_regimes.joint_market import _directions, load_panel, validate_config


ROOT = Path(__file__).resolve().parents[1]
SITE = "https://wasserstein-regimes.vercel.app/"


def write_private(path, text):
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        staged.touch(mode=0o600)
        staged.write_text(text, encoding="utf-8")
        staged.replace(path)


def custom_panel(path, symbols):
    frame = pd.read_csv(path)
    if set(frame) != {"Date", *symbols}:
        raise ValueError("Expected columns Date,SPY,QQQ,TLT,GLD,HYG with daily adjusted closes.")
    panel = {s: from_prices(frame, price_column=s, provider="Portfolio CSV") for s in symbols}
    for s, series in panel.items():
        if series.quality["missing_session_count"] or not np.isfinite(series.returns).all():
            raise ValueError(f"{s}: missing exchange sessions or invalid daily returns.")
        if len(series.returns) < 255:
            raise ValueError("At least 256 consecutive exchange-session closes are needed.")
    return panel


def study_config():
    config = yaml.safe_load((ROOT / "configs/joint_market.yaml").read_text())
    for asset in config["assets"]:
        asset["dataset"] = str(ROOT / asset["dataset"])
    validate_config(config)
    return config


def panel_json(config, panel, kind="market"):
    """Serialize a synchronized panel for the scenario engine."""
    first = next(iter(panel.values()))
    dates = [first.price_start[0], *first.dates]
    return json.dumps({
        "version": 1, "kind": kind, "symbols": list(panel),
        "scaleCutoff": dates[252].date().isoformat() if kind == "custom" else config["train_end"],
        "dates": [date.date().isoformat() for date in dates],
        "returns": np.column_stack([series.returns for series in panel.values()]).tolist(),
        "directions": _directions(len(panel), config["n_projections"], config["seed"]).tolist(),
    }, allow_nan=False, separators=(",", ":"))


def inline_styles(html, assets):
    """Embed the linked stylesheets and their fonts so the report works offline."""
    def embed(match):
        sheet = (assets / match[1]).resolve()
        return "<style>\n" + re.sub(
            r'url\("([^"]+\.woff2)"\)',
            lambda font: 'url("data:font/woff2;base64,%s")' % base64.b64encode(
                (sheet.parent / font[1]).read_bytes()).decode(),
            sheet.read_text(),
        ) + "\n</style>"
    return re.sub(r'<link rel="stylesheet" href="([^"]+)">', embed, html)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, help="Daily adjusted closes in Date,SPY,QQQ,TLT,GLD,HYG columns")
    args = parser.parse_args()
    config = study_config()
    if args.prices:
        panel = custom_panel(args.prices, [a["symbol"] for a in config["assets"]])
    else:
        panel, _, _, _ = load_panel(config, config["assessment_end"])
    payload = panel_json(config, panel, "custom" if args.prices else "market")

    assets = ROOT / "docs/scenarios"
    html = (assets / "index.html").read_text()
    html = html.replace('type="application/json">null</script>',
                        'type="application/json">' + payload.replace("<", r"\u003c") + "</script>")
    for name in ("engine.js", "app.js"):
        html = html.replace(f'<script src="{name}"></script>',
                            "<script>\n" + (assets / name).read_text() + "\n</script>")
    html = inline_styles(html, assets)
    logo = base64.b64encode((ROOT / "docs/assets/brand/wasserstein-regimes-mark.png").read_bytes()).decode()
    html = html.replace("../assets/brand/wasserstein-regimes-mark.png", "data:image/png;base64," + logo)
    html = html.replace('href="../', f'href="{SITE}')

    out = ROOT / "artifacts/scenarios"
    if args.prices:
        out = out / "custom"
    out.mkdir(parents=True, exist_ok=True)
    write_private(out / "etf-panel.json", payload)
    write_private(out / "portfolio-report.html", html)
    print(f"Open {out / 'portfolio-report.html'}\nBrowser import: {out / 'etf-panel.json'}")


if __name__ == "__main__":
    main()
