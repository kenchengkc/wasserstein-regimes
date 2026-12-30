---
template: paper.html
description: A study of what full return distributions add to volatility, with saved results, protocols and an interactive scenario report.
hide:
  - navigation
  - toc
---

<div class="title" markdown>
<div markdown>

# What does volatility miss about a market? {#wasserstein-regimes}

Ken Cheng, Columbia University
{: .by }

</div>
<div class="meta" markdown>

Working study, September to December 2026  
SPY, QQQ, TLT, GLD and HYG daily returns  
GPL-3.0 code and saved aggregates

</div>
</div>

<div class="columns" markdown>
<div class="abstract" markdown>

**Abstract.** I compare 63-day windows of returns as whole distributions and ask what this adds to volatility alone. The comparison uses Wasserstein distance, the least effort needed to move one distribution into another. For the S&P 500 fund SPY it adds very little: **97.87%** of the squared distance between the fitted market states is a difference in volatility. States fitted to five funds at once can also register changes in how the funds move together, but they are fragile. In 600 five-day risk forecasts they showed **no demonstrated advantage** over four simpler baselines.

</div>
<aside markdown>

**Why publish a null result?**  
The [protocol](risk-protocol.md) set the target, model and primary comparison. It was [committed](https://github.com/kenchengkc/wasserstein-regimes/commits/main/docs/risk-protocol.md) before the forecasting code and the results. All four comparisons are reported. The 2024 to 2026 prices had been viewed in earlier studies, so the forecasts are exploratory.

</aside>
</div>

<figure class="wide" id="figure-1" markdown>
<div class="figure-head" markdown>

## Figure 1. Moving one market into another

<!-- figure:pair-menu -->

</div>

<!-- figure:transport -->

<figcaption markdown>

**Each line joins matching quantiles of the two windows.** In one dimension, the cheapest way to turn one set of returns into another is to match them in sorted order. Parallel lines would mean a shift in the average. The bar splits the squared distance W<sub>2</sub><sup>2</sup> into average, volatility and shape. W<sub>2</sub> is in percentage points (pp). The lines show 20 quantiles, from the 2.5th to the 97.5th percentile. The distance, split and volatility use all 63 daily log returns of SPY adjusted closes. Dates run from the opening close to the final close. The three pairs are examples chosen by hand.

</figcaption>
</figure>

<div class="columns" markdown>
<div markdown>

## 1. Scale does most of the work {#marginal-clusters-mostly-reflect-scale}

For equally sized samples, the distance has a closed form. Sort both windows and average the squared gaps:

\[
W_2^2(x, y) = \frac{1}{n} \sum_{i=1}^{n} \left(x_{(i)} - y_{(i)}\right)^2
\]

The result splits exactly into the squared difference in averages, the squared difference in standard deviations (scale) and a remainder (shape). Between the three states fitted to SPY, scale is 97.87% of the total.

States fitted to volatility alone give almost the same answer on 605 held-out windows (ARI 0.990). Separate studies of QQQ, TLT, GLD and HYG put the scale share between 95.27% and 97.53%. A high share does not guarantee the same states: for GLD the ARI is 0.727, and for HYG it is 0.000, because the Wasserstein model puts every held-out window in one state.

</div>
<aside class="beside-text" markdown>

**ARI**, the adjusted Rand index, measures how well two groupings agree. A value of 1 means identical groups, and 0 is about what chance gives. It does not measure accuracy.

Only two of the three SPY states appear in the held-out period.

</aside>
</div>

<div class="columns" markdown>
<div markdown>

## 2. Joint states are fragile {#joint-information-is-detectable-empirical-partitions-remain-fragile}

One fund's volatility says nothing about how funds move together. Sliced Wasserstein distance compares five funds at once by averaging the one-dimensional distance over many directions. In a [synthetic control](joint-results.md) with identical averages, volatilities and covariances, it still separated the two groups.

On market data the states are unstable. [Refitting on resampled returns](joint-validation-results.md) gives a mean ARI of 0.518 against the original labels. Adding extreme shocks to 1% of the training days puts every validation window into one state.

</div>
<aside class="beside-text" markdown>

**Long-lived states are weak evidence.** Synthetic data with no change in regime also produced persistent clusters.

</aside>
</div>

<div class="columns" markdown>
<div markdown>

## 3. The forecasts did not beat simpler ones {#risk-forecasting-shows-no-demonstrated-advantage}

Each forecast targets the average daily squared return of an equally weighted basket of the five funds over the next five sessions. The joint states had a higher average loss than all four baselines. Against the primary baseline, an exponentially weighted moving average, the difference is +0.1715 with a 95% interval of [−0.0217, +0.4816].

</div>
<aside class="beside-text" markdown>

**QLIKE** is a loss for risk forecasts that compares each forecast with what followed. Lower is better.

</aside>
</div>

<figure class="wide" id="figure-2" markdown>
<div class="figure-head" markdown>

## Figure 2. Regime forecasts against four baselines

</div>

<!-- figure:forecasts -->

<figcaption markdown>

Difference in mean QLIKE loss, regime forecast minus baseline, with paired 95% bootstrap intervals at the 63-session block length. 600 forecasts, April 3, 2024 to August 24, 2026. Values right of zero favor the baseline. **Every interval includes zero, so the study shows neither an advantage nor equivalence.** The intervals are pointwise and do not cover the choice of model. [Full results](risk-results.md).

</figcaption>
</figure>

<figure class="wide" id="figure-3" markdown>
<div class="figure-head" markdown>

## Figure 3. When has the market looked like this before?

[Enter your own weights](scenarios/index.html)

</div>

<!-- figure:matches -->

<figcaption markdown>

The three closest earlier windows to June 1 to August 31, 2026 under each method, with the largest peak-to-trough loss an equally weighted portfolio took in each. The covariance method compares volatilities and correlations only. The two methods land on nearly the same dates twice. They disagree on the second match: late 2009 or late 2025. A close match describes the past and does not predict a loss.

</figcaption>
</figure>

<div class="columns" markdown>
<div markdown>

## 4. Scope and data {#scope-and-data-rights}

The joint market and risk studies reuse a 2024 to August 2026 period that had already been inspected, so both are **exploratory**. Prices are adjusted closes that the provider can revise, not a record of what was known on each day. Overlapping windows, related funds and rarely visited states limit what can be inferred. Nothing here shows a trading profit.

</div>
<aside class="beside-text" markdown>

**What is published.** Code, configurations and aggregates. Market prices, daily returns, fitted windows and individual forecasts stay local.

</aside>
</div>

<div class="studies" markdown>

## Studies and protocols {#published-studies}

- [Univariate market regimes](research-results.md) <span>SPY</span>
- [Cross-asset replication](cross-asset-results.md) <span>QQQ, TLT, GLD, HYG</span>
- [Joint dependence controls](joint-results.md) <span>Synthetic</span>
- [Joint market panel](joint-market-results.md) <span>605 windows</span>
- [Robustness and failure modes](joint-validation-results.md) <span>Refit ARI 0.518</span>
- [Risk forecasting](risk-results.md) <span>600 forecasts</span>
- [Frozen inference and execution](execution-results.md) <span>690 labels reproduced</span>
- [Research agenda](research-roadmap.md) <span>Open questions</span>

**Methods.** [Definitions and algorithms](methods.md), [review of the motivating paper](paper-review.md), and the protocols for the [joint market](joint-market-protocol.md), [robustness](joint-validation-protocol.md) and [risk](risk-protocol.md) studies.
{: #methods-and-research-context }

**Reproduce.** [Data sources](data.md) and the workflows for the [univariate study](research-workflow.md), [frozen scoring](execution-workflow.md) and [risk forecasts](risk-workflow.md).
{: #reproduce-the-evidence }

Motivated by Horvath, Issa and Muguruza, [Clustering Market Regimes using the Wasserstein Distance](https://arxiv.org/abs/2110.11848v1). These daily studies do not reproduce the paper's hourly experiment. Code and documentation are [GPL-3.0-only](https://github.com/kenchengkc/wasserstein-regimes/blob/main/LICENSE). Third-party data and papers keep their own terms.

</div>
