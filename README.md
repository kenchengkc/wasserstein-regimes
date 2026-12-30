# Wasserstein Regimes

How much does a full distribution of returns tell us beyond volatility?

On SPY, **97.87% of the separation between fitted W2 centers came from scale**.
Clustering by volatility alone produced almost the same holdout assignments
(adjusted Rand index **0.990** across 605 windows). On a five-ETF portfolio,
using joint distributions to forecast risk did worse on average than all four
baselines. The uncertainty intervals include zero.

[Read the study](https://wasserstein-regimes.vercel.app/) · [Try the portfolio scenario report](https://wasserstein-regimes.vercel.app/scenarios/) · [Inspect the results](results/) · [Methods](docs/methods.md)

## What the distances capture

Each observation in the SPY study is a window of 63 daily log returns.
For equally weighted windows of the same length, sort the returns and compare
them rank by rank. The [clustering implementation](src/wasserstein_regimes/clustering.py)
uses every rank.

| Objective | Cost for sorted windows `x` and `y` | Center at each rank |
| --- | --- | --- |
| Sum of W1 distances | `mean(abs(x - y))` | Median |
| Sum of squared W2 distances | `mean((x - y)**2)` | Mean |

For multiple assets, [sliced W2](src/wasserstein_regimes/sliced.py) projects
each day's return vector onto fixed directions and averages squared W2
distances across them. The model chooses observed windows as centers from
a sample of candidates. Both methods discard the order of days within a window.

## Try it without market data

You need Python 3.11 or newer. The estimators depend only on NumPy.

```sh
git clone https://github.com/kenchengkc/wasserstein-regimes.git
cd wasserstein-regimes
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -e .
python examples/synthetic.py
```

The [example](examples/synthetic.py) simulates returns that alternate between a
daily volatility of 0.007 and 0.025, then fits two states. Look for
`centroid_std` in the output: the fitted centers land close to those two values.

In the next example, two assets have the same individual returns in both windows.
Only their pairing changes. Two diagonal projections distinguish the windows.

```python
import numpy as np
from wasserstein_regimes import sliced_w2

together = np.array([[-1., -1.], [1., 1.]])
opposite = np.array([[-1., 1.], [1., -1.]])
assert np.array_equal(np.sort(together, axis=0), np.sort(opposite, axis=0))

directions = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)
distance = sliced_w2(together[None], opposite[None], directions)
assert np.isclose(distance[0, 0], np.sqrt(2))
```

Covariance also catches this switch. In a [three-asset control](docs/joint-results.md)
with identical marginals **and** covariance, the sign of the product of the three
returns changed. Sliced W2 recovered the two groups in all nine runs.

## What held up on market data

| Study | Finding |
| --- | --- |
| [SPY](docs/research-results.md) and [four other ETFs](docs/cross-asset-results.md) | Scale dominated the training centers for every ETF. Only two of the three SPY states appeared in the holdout. |
| [Joint study](docs/joint-market-results.md) and [robustness checks](docs/joint-validation-results.md) | After refitting on resampled blocks of returns, mean agreement with the original validation labels fell to an adjusted Rand index of 0.518. |
| [Frozen scoring](docs/execution-results.md) | Reloading the model reproduced all 690 validation labels. A repeat run reused all 11 jobs after verifying their artifacts. |

The [forecast study](docs/risk-results.md) used an equal-weight basket of SPY,
QQQ, TLT, GLD and HYG. Each forecast targeted the average daily squared simple
return over the next five sessions. Only fully observed outcomes updated
the risk estimate for each state.

Across **600 forecasts**, mean QLIKE loss was **0.1715 higher** than the
exponentially weighted moving average. Lower is better. The paired 95%
block-bootstrap interval was **[−0.0217, +0.4816]**.
The joint and risk studies are exploratory. They reused a previously examined
2024–August 2026 period, and the provider can revise adjusted prices.

![Differences in forecast loss with paired bootstrap intervals](docs/assets/risk-comparison.png)

## Reproduce a study

Start with the [data requirements](docs/data.md), then follow the
[SPY workflow](docs/research-workflow.md), [joint protocol](docs/joint-market-protocol.md),
[frozen scoring guide](docs/execution-workflow.md) or [risk workflow](docs/risk-workflow.md).
The repository includes [configurations](configs/) and aggregate results.
Market CSVs, daily returns, fitted medoids and per-forecast records stay local.
A different snapshot hash identifies a new study.

```sh
python -m pip install -e '.[research,dev]'
python -m pytest
node --test tests/scenarios.test.cjs
```

To preview the site, install `requirements-docs.txt` and run `python -m mkdocs serve`.
The build draws the overview figures from saved aggregates in `results/`.

Inspired by Horvath, Issa and Muguruza's [hourly study](docs/paper-review.md).
This implementation uses daily data. [Research questions](docs/research-roadmap.md) ·
[GPL-3.0-only](LICENSE). Third-party data and papers retain their own terms.
