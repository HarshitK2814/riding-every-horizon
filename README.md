# Riding Every Horizon

### A historical research study of multi-horizon trend following

![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![Data](https://img.shields.io/badge/data-100%25%20free-2ea44f)
![Pre-registered](https://img.shields.io/badge/hypotheses-pre--registered-8250df)
![Test](https://img.shields.io/badge/test%20period-locked%20in%20code-cf222e)
![Markets](https://img.shields.io/badge/markets-37%20futures%2C%206%20sectors-0969da)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

> **TL;DR.** This study approximates a disclosed multi-horizon trend design using free data. The original v1
> hypotheses and results are preserved below, but the 2018–24 test has since been seen and is not a new
> out-of-sample test. The 2026 rigor audit found future-dependent historical cleaning, unverified TimesFM
> checkpoint provenance, and post-buffer leverage above the intended cap. These limit causal and execution claims.

## Rigor audit (2026-12-01)

### Opt-in corrections and exploratory sensitivity

The original defaults, frozen inputs and result files remain unchanged for reproduction. For new research,
`data.clean_returns(causal=True)` disables the next-observation reversal rule; it does not remove suspected
financial bad prints. `data.build(causal=True)` writes a new processed panel, so point `TREND_DATA_DIR` at a
separate copy before calling it. Set `TrendConfig(enforce_buffered_cap=True)` to enforce the configured gross
cap after buffering. When the buffer breaches the cap, all holdings are scaled proportionally; those actual
holdings become the next day's buffer state and determine turnover costs. This applies to `model.backtest`,
not the separate browser/lite implementation or scripts that call `apply_buffer` directly. The default remains
the historical, uncapped-after-buffer behavior. No automatic migration of frozen results is implied.

An exploratory v1 rerun, `python scripts/v3/correction_sensitivity.py`, rebuilds the 27 downloaded series
from frozen raw prices, checks their legacy values against the saved panel, and keeps the other 12 series
unchanged. Disabling the reversal rule changes **zero** return cells: both platinum observations are also
independently zeroed by the same-day commodity roll rule. Thus the frozen panel's two logged reversal rows
do not by themselves establish a numerical look-ahead effect in this particular snapshot; the legacy rule
remains future-dependent for other data. The cap-only and combined runs reduce maximum v1 gross exposure
from 6.523× to 6× (28 to zero dates above 6×, tolerance 1e-10). They change net returns on 137 dates, with
the un-compounded sum of daily net-return differences equal to -5.65 bp versus legacy. This is a sensitivity
diagnostic, not a Sharpe, trade count, capacity estimate, or new out-of-sample result. It uses the original
lag-1 close convention and configured transaction and roll costs; slippage is included only insofar as those
cost estimates represent it, and market impact and capacity constraints are omitted. Same-date peer closes,
vendor revisions, non-point-in-time inputs and cross-market timing remain unresolved.

The frozen performance numbers describe the legacy implementation. The historical claim of a **hard 6×
post-buffer cap is invalid** for those runs, and their causal interpretation remains limited by the issues
above. The v1 sensitivity does not repair or rerun TimesFM, the browser, other model variants, or the forward
record. Historical TimesFM checkpoint identity and pretraining independence remain unverified. A local
candidate checkpoint is now hashed; its presence cannot establish the original run
([evidence manifest](research/checkpoint_evidence.json)). Any corrected performance requires a separately labeled
rerun, and any prospective claim requires a genuinely untouched sample.

The frozen registrations and result files are unchanged. This is an audit of the existing research, not a
new preregistered experiment. The original v1 test was locked before its first reported read; it is now
**seen**. For TimesFM, history before 2025-10-01 is **contaminated** by possible pretraining overlap, and
history from 2018 through the pre-forward period is also **seen**. The cutoff is a conservative label, not
proof that later observations were excluded from training. H2 remains not supported; H1 remains pending under
the original forward protocol. No new out-of-sample result is claimed.

**Data and provenance.** The v3 snapshot comprises 39 series, not the 37 markets stated in the original
preregistration. All seven snapshot files match the SHA-256 values in
[`results/v3/DATA_VINTAGE.md`](results/v3/DATA_VINTAGE.md). The recorded v3 registration hash begins
`6451a846e036`; the frozen TimesFM signal cache hashes to
`80eb8190aa036a35d9dd8dfb6a224f0f88282d6137e0094b806509619a523274` in this checkout. A cache hash identifies
the artifact; it does not identify its training data or model weights. The original run used
`google/timesfm-2.5-200m-pytorch` and `timesfm==3.0.2` but did not record a checkpoint revision or weights
hash ([experiment log](research/experiment_log_v3.md)). Targeted recovery found local snapshot
`1d952420fba87f3c6dee4f240de0f1a0fbc790e3`, with filesystem times on 2026-11-21, matching the current API
revision. The [manifest](research/checkpoint_evidence.json) records checkpoint and forecast SHA256 values,
UTC filesystem times and current API observations. This is a **candidate, not a proven historical checkpoint**:
no contemporaneous record binds those weights to the forecasts. See [scope and reproduction](research/checkpoint_provenance.md).
Prospective `TimesFMForecaster` loads now pass that full SHA as `revision=`; explicit overrides must also be
full immutable commit SHAs. Frozen forecasts are unchanged, and extending a cache does not authenticate its old rows.
Training-data disclosure and input-vintage hashes are still needed;
these cannot be reconstructed from the cached predictions. The current inference context uses only data through
the signal date, but that test alone cannot establish pretraining independence.

**Data leakage.** `clean_returns` flags a pair of extreme reversals using the *next* observation and then
sets both returns to zero. The frozen cleaning log contains two such rows. This can change a return and hence
a signal before the confirming observation is available; the new mutation test demonstrates it. The existing
look-ahead tests start from already-cleaned returns and do not cover this upstream step. Vendor revisions,
non-point-in-time data, cross-market closing times and holiday fills add further uncertainty. A fresh causal,
timestamped cleaning pipeline and an untouched prospective sample are needed before causal claims.

**Timing and accounting.** Signals, volatility and covariance at close t include return t. The historical
backtest shifts weights and modeled turnover/roll charges by one row, so weight t earns the t-to-t+1
close-to-close return. That assumes execution at close t despite requiring its final close; it is an optimistic
daily-bar convention, not proof of an executable next-close fill. The forward tracker uses lag 2, approximating
entry at the next close and return thereafter; it still has no timestamped fills or bid/ask quotes. The new
hand-calculated test reconciles a daily return, turnover and roll charge; it does not validate market execution.

**Exposure and costs.** The 6× gross cap is applied to the target *before* the no-trade buffer. On the frozen
snapshot, buffered v1 weights reach 6.523× and exceed 6× on 28 of 7,194 panel dates; TimesFM reaches 7.145×
and exceeds it on 402 dates. These are historical weight diagnostics, not a hard-cap guarantee; counts include
warm-up dates and are not trade counts. Equal sector risk is an allocation rule, not guaranteed realized risk
parity. Original PnL uses estimated per-contract transaction and roll charges, without market impact; separate
capacity estimates rely on proxies and assumptions, not observed fills. Yahoo continuous series, inferred roll
gaps, synthetic FRED bonds/FX and cash-index proxies are not a held-contract futures ledger. See
[`research/limitations.md`](research/limitations.md) and [`research/results_v3.md`](research/results_v3.md).

**Reproduce without overwriting results.** From this directory with the existing environment:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_rigor_p7.py -q
.\.venv\Scripts\python.exe scripts/v3/rigor_audit.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m trend.cli quick
```

On a fresh setup, install the local `qcore` and `qengine` packages and project dependencies using
`pip install -c constraints.txt -e qcore -e qengine -e ".[dev]"`; the quick run also needs PyTorch, while
TimesFM generation needs the optional v3 dependencies and its weights. `quick` copies the snapshot to a
temporary directory and compares regenerated tables to committed Git `HEAD`; it uses cached forecasts and
does not prove the model can be reconstructed. `full` downloads revised data, retrains and **overwrites**
reference results and caches; use an isolated checkout if attempting it. The audit script is read-only.

**Sources and scope.** [Moskowitz, Ooi and Pedersen (2012)](https://www.aqr.com/Insights/Research/Journal-Article/Time-Series-Momentum)
describe own-market 12-month excess-return momentum across futures; the existing long sign signal is a useful
control but this project is not a matched replication. [Das et al. (2024)](https://arxiv.org/abs/2310.10688)
describe TimesFM pretraining and zero-shot forecasting; their paper does not certify the later checkpoint's
data cutoff. [CME's roll overview](https://www.cmegroup.com/education/courses/introduction-to-futures/understanding-futures-expiration-contract-roll)
explains actual contract rolls, which a continuous price series does not reconstruct. These references motivate
the checks and limitations; they do not validate the strategy or its profitability.

![Growth of $1](results/figures/growth.png)

---

## 1. The research: what the filing says

Source: Form N-CSR (annual report) of a managed-futures mutual fund whose futures book is run by a systematic
manager with a decades-long trend-following record (fiscal year to 30 Sep 2019). Quotes are verbatim; the full
table and citation are in [`research/institutional_methodology.md`](research/institutional_methodology.md).

| | Quote |
|---|---|
| Style | *"a diversified intermediate to long-term multi-strategy (but predominantly trend-following) approach"* |
| Universe | *"market exposure continues to be diversified across six sectors"*: currencies 37.7%, interest rates 24.6%, equity indices 20.9%, agriculturals 7.6%, metals 6.1%, energy 3.1% |
| Horizons | *"medium- and long-term trend models"* and *"short-term momentum (<30-day holding period)"* |

The filing is the **only** information we use about the manager. Everything else comes from public research.

## 2. The gap

Trend following is sold on two promises, *crisis alpha* and *diversification across horizons*. Testing them openly is
harder than it looks:

| What is missing | Why it matters |
|---|---|
| **Free-data replications that keep carry.** Continuous front-month futures (Yahoo) jump at every roll by the calendar spread. For bond and currency futures that spread *is* the carry, so naive backtests silently delete it. | Our first run lost money on bonds during the 2001-12 bond bull market. That was the bug, not the strategy. |
| **Realistic, per-contract costs.** Flat "x bp per trade" assumptions charge a 2-year Treasury future, which needs ~25x notional to reach 40% vol, about 10x its real cost. | The cost model decides whether fast signals survive. |
| **A test against the real manager.** Academic studies (Moskowitz, Ooi & Pedersen 2012; Hurst, Ooi & Pedersen 2017) use generic trend factors; few compare a disclosed design with the manager's own NAV. | Without it you cannot tell a replication from a story. |
| **A locked out-of-sample test.** Most trend backtests are tuned on the same history they report. | Over-fitting horizons and weights is the default failure mode. |

## 3. Our solution

```mermaid
flowchart LR
    A["SEC N-CSR<br/>6 sectors, 3 horizon types"] --> B["Free data<br/>Yahoo futures, FRED yields + FX + rates"]
    B --> C["Clean + carry-correct<br/>roll-gap filter, synthetic bond and FX excess returns"]
    C --> D["Signals<br/>tanh(t-stat) of 21 / 63 / 252-day returns"]
    D --> E["Risk<br/>40% vol per market, equal risk per sector, 10% portfolio target"]
    E --> F["Execution<br/>10% no-trade band, half-tick + commission, roll costs"]
    F --> G["Pre-register + freeze<br/>hash 2cca1fec34d9"]
    G --> H["Locked test 2018-24<br/>bootstrap, convexity, fund comparison"]
```

| Design choice | What we did | Why |
|---|---|---|
| Carry-correct bonds | Constant-maturity par Treasuries from FRED yields, repriced daily, minus the T-bill | A rolled bond future earns this; Yahoo front-month series do not |
| Carry-correct FX | FRED spot + OECD 3-month rate differential (covered interest parity), rates lagged one month | Same reason, for currency futures |
| Data cleaning | 35 values changed, all logged: non-positive prices, one-day bad prints, unconfirmed commodity roll gaps. Real shocks (SNB 2015, Brexit, Feb 2018, oil Mar 2020) are kept | A first, cruder filter deleted real crashes and was rejected |
| Signal | tanh of the trailing-return t-statistic, not its sign | Sign signals flip on noise near zero; this cut turnover by about 4x |
| Costs | Half a tick + $2 per contract at 2024 prices, x1.5 slippage, plus two trades per roll | Cost drag 1.4%/yr for the blend |
| Timing | Signal at close t, close-to-close return t to t+1 | Assumes execution at the signal close; see rigor audit above |

## 4. Original results (2018–24, now seen; estimated costs)

| | Pre-registered claim | Result | Verdict |
|---|---|---|---|
| **H1** | The three-horizon blend has a positive Sharpe | 0.22, 95% CI [-0.40, 0.75], p = 0.23 | Not supported |
| **H2** | The blend beats the best single horizon | -0.31 vs the 12-month horizon, p = 0.91 | Not supported (predicted from dev data) |
| **H3** | Crisis convexity (returns smile against the S&P 500) | t = 3.60, p = 0.0002 | **Supported** |
| Gate | Correlation with the manager's own fund >= 0.50 | **0.52** | Passed |

| ![Crisis returns](results/figures/crisis.png) | ![The trend smile](results/figures/smile.png) |
|---|---|

**Crisis returns (total return):** 2008 +38.5% (development period), Q4 2018 +3.0%, 19 Feb-23 Mar 2020 +22.9%,
2022 +13.2%. The 2020 gain came from long Treasuries (+8.6 pp) and short energy (+6.5 pp).

| Book (test) | Return/yr | Vol | Sharpe [95% CI] | Max DD |
|---|---|---|---|---|
| Three-horizon blend | 2.6% | 11.7% | 0.22 [-0.52, 0.96] | -18.6% |
| 12-month horizon only | 6.1% | 11.6% | 0.53 [-0.22, 1.27] | -18.0% |
| Disclosed sector mix | 5.4% | 11.7% | 0.46 [-0.28, 1.21] | -12.7% |

![Sharpe by book](results/figures/sharpe_by_book.png)

**Does it look like the real thing?** Monthly correlation with real fund NAVs over the test: the manager's own fund
0.52, three other large managed-futures funds 0.68-0.73, and the S&P 500 -0.37.

## 5. What we learned

1. **The historical crisis windows were positive under the model.** The later audit limits execution and point-in-time claims; the history is now seen.
2. **The average premium is modest and noisy.** Seven years is not enough to prove a 0.2-0.5 Sharpe.
3. **Horizon diversification did not help.** The 12-month signal carried the premium in every period; fast signals
   paid 2.5%/yr in costs and earned it back only in crashes.
4. **Data engineering is half the result.** Restoring bond and FX carry turned the rates book from -0.15 to +0.28 Sharpe
   in development. Free-data backtests that skip this step are wrong, not just noisy.

## 6. How we kept it honest

* **Pre-registration** ([`research/preregistration.md`](research/preregistration.md)) frozen with SHA-256 prefix
  `2cca1fec34d9`; the code (`qcore.splits.guard`) refuses to load 2018+ data until `PREREG_HASH` matches it.
* **Experiment log** ([`research/experiment_log.md`](research/experiment_log.md)) lists every design change made on
  2001-17 data, including the ones that failed and the one (carry) that a poor result prompted.
* **Look-ahead test** ([`tests/test_lookahead.py`](tests/test_lookahead.py)): shocking all data after a date must
  leave every earlier weight unchanged.
* **Negative results are reported in full.** Two of three hypotheses failed.

## 7. Reproduce

```bash
pip install -e ./qcore -e .
python scripts/run.py download && python scripts/run.py build    # free: Yahoo + FRED
python scripts/run.py dev                                        # development + validation only
PREREG_HASH=2cca1fec34d9 python scripts/run.py test              # the locked test
PREREG_HASH=2cca1fec34d9 python scripts/figures.py
pytest
```

## 8. Repository map

```
configs/        universe (37 markets is the v1 wording; the panel has 39 series; per-contract costs), strategy (frozen parameters), period splits
src/trend/      data.py (download, cleaning), macro.py (carry-correct bonds + FX), model.py, analysis.py
scripts/        run.py (download / build / dev / test), figures.py
research/       institutional_methodology, preregistration, experiment_log, results, limitations, sources/
results/        figures/, tables/ (summaries, fund correlations, crisis returns)
qcore/          shared helpers: period splits with the test lock, metrics, stationary bootstrap
tests/          look-ahead and signal tests
```

**Limitations** ([full list](research/limitations.md)): commodity series still miss roll yield; bonds are US-only
synthetic; costs are estimated, not measured; one 84-month test window; not the manager's actual model.

**References:** Moskowitz, Ooi & Pedersen (2012) *Time Series Momentum*, JFE · Hurst, Ooi & Pedersen (2017) *A Century
of Evidence on Trend-Following Investing*, JPM · Baltas & Kosowski (2013) *Momentum Strategies in Futures Markets and
Trend-Following Funds* · Politis & Romano (1994) *The Stationary Bootstrap*.

*Research artifact, not investment advice.*

## v2 (industry-grade upgrade)

v2 asks a harder question of the same system: does the v1 result survive an overfitting audit, realistic execution
and a test on data nobody has seen? Full numbers, all generated from files: [`research/results_v2.md`](research/results_v2.md).
v1 above is unchanged. Pre-registration v2 hash `2d7828df5093` ([`research/preregistration_v2.md`](research/preregistration_v2.md)).

**Timing.** Every signal is computed at the close of day t from data up to and including t. v1 trades at that close
(`lag=1`); v2 also reports the realistic `lag=2` (trade at the next close).

**Forward log.** The v2 forward tracker started 2026-11-01 but had not run since; its first 15 forward days (to 2026-11-20) were written in one batch on 2026-11-21. Only fully settled dates are appended (the bot runs 06:00 UTC, Tue-Sat).

### Research -> gap -> solution

| Research | Gap in v1 | v2 solution |
|---|---|---|
| Bailey & Lopez de Prado on backtest overfitting; Kupiec/Christoffersen VaR tests; Hawkes (1971) clustering | v1 tuned on 2001-17 with no trial-count correction; no execution or capacity model; test period used once and now seen | PBO + deflated Sharpe over a 96-config family, CPCV, GARCH vs EWMA, Hawkes test, impact/capacity, forward tracker |

```mermaid
flowchart LR
    A["v1 blend<br/>2001-2017"] --> B["Roll-gap audit<br/>D2"]
    A --> C["96-config family<br/>PBO, DSR, CPCV (H2)"]
    A --> D["GARCH vs EWMA<br/>H1"]
    A --> E["Hawkes crash clustering<br/>H3"]
    A --> F["Lag 2 + sqrt impact<br/>capacity (D1)"]
    A --> G["E1 conformal, E2 PySR<br/>exploratory"]
    C & D & E & F --> H["Verdicts (prereg v2)"]
    H --> I["Seen period 2018-2026<br/>labelled, descriptive"]
    H --> J["Forward tracker<br/>from 2026-11"]
```

### Results (read the honest version)

| Question | Verdict |
|---|---|
| H1: GARCH tracks the 40% risk target better than EWMA | NOT SUPPORTED |
| H2: v1 passes PBO < 0.5 and deflated Sharpe > 0.90 | NOT SUPPORTED (PBO passes, deflated Sharpe fails) |
| H3: crisis alpha follows crash clustering | NOT SUPPORTED |
| E1 conformal filter, E2 PySR signal (exploratory) | no value |
| Forward test | 0 days tracked until data exists on or after 2026-11-01; first read 2027-11 |

The audit reports PBO, CPCV selection paths, assumed costs, proxy-based capacity and roll-gap sensitivity. These do not
establish executable capacity. Every Sharpe, CI, rebalance count and cost assumption is in
`research/results_v2.md`. Every 2018-2026 number there is labelled `seen period (v1 reported it)`.

### Lessons

* A pre-registered hypothesis failing three times in a row is the system working, not breaking.
* GARCH on futures needs fit guards (a few instruments blow up); even guarded it does not beat EWMA here.
* A low PBO is not evidence of an edge; it says picking within the family was stable.
* Impact, not the 1-day lag, is what limits size.

### Honesty

Prereg v2 frozen before any v2 result and never edited. Choices used 2001-2017 only. The 2018-2026 re-run is
descriptive. E1/E2 are exploratory and never headline. The ManifoldBT parity check of our engine is in
[`qengine/PARITY.md`](../qengine/PARITY.md) and `results/v2/manifoldbt/`. Research artifact, not investment advice.

### Reproduce v2

```bash
"$PY" scripts/v2/audit.py && "$PY" scripts/v2/execution.py && "$PY" scripts/v2/overfit_audit.py  && PREREG_HASH=2d7828df5093 "$PY" scripts/v2/risk_h1.py && "$PY" scripts/v2/hawkes_h3.py  && "$PY" scripts/v2/e1_conformal.py && "$PY" scripts/v2/e2_pysr.py && "$PY" scripts/v2/seen_period.py  && "$PY" scripts/v2/forward.py && "$PY" scripts/v2/make_results_v2.py
```

## v3: a foundation model as a trend signal

[![tests](https://github.com/HarshitK2814/riding-every-horizon/actions/workflows/tests.yml/badge.svg)](https://github.com/HarshitK2814/riding-every-horizon/actions/workflows/tests.yml)
[![forward tracking](https://github.com/HarshitK2814/riding-every-horizon/actions/workflows/forward.yml/badge.svg)](https://github.com/HarshitK2814/riding-every-horizon/actions/workflows/forward.yml)
[![site](https://img.shields.io/badge/site-rerun%20in%20browser-0969da)](https://harshitk2814.github.io/riding-every-horizon/)

**[Rerun the backtest in your browser](https://harshitk2814.github.io/riding-every-horizon/)** (live after the first push; static page, no server).

**Question.** Does a pretrained time-series model (TimesFM 2.5, 200M parameters, zero-shot, no tuning) add anything
to trend following? Full numbers, all generated from files: [`research/results_v3.md`](research/results_v3.md).
Pre-registration v3 hash `6451a846e036` ([`research/preregistration_v3.md`](research/preregistration_v3.md), never edited).

**Gap.** TimesFM may have seen these years during pretraining, so any historical number for it is `contaminated`.
Only data after the cutoff, and then only the forward period, can confirm it. The panel has 39 instruments; the
preregistration says 37 (logged deviation, no rule changed). Reconciling: the panel holds 39 series including cash indices, Treasury and FX series; "37 markets" is the v1 wording.

**Timing.** Signal computed at the close of day t; position held over day t+1 (lag 1); the forward tracker trades one day later (lag 2). Costs are v1 `cost_bp` plus roll costs in every PnL
number below; no market impact except in the capacity table.

```mermaid
flowchart LR
    A["TimesFM 2.5<br/>zero-shot, weekly refresh"] --> B["tsfm_blend<br/>short / medium / long"]
    C["v1 blend"] --> D["v1_weekly control<br/>same 5-day refresh"]
    E["Clean MLP<br/>trained on pre-2018 only"] --> F["H2: CPCV 2001-2017<br/>vs v1"]
    B --> G["H1: forward test<br/>from 2026-12-01"]
    F --> H["Descriptive 2018-2026<br/>labelled contaminated / seen"]
    B --> I["E2 memorisation check"]
```

### Results (read the honest version)

| Question | Verdict | Label |
|---|---|---|
| H1: TimesFM adds value (forward, confirmatory) | **Pending**: tracking from 2026-12-01, first read 2027-11-30 | forward, no data yet |
| H2: a clean (pre-2018) MLP beats v1 under CPCV 2001-2017 | **NOT SUPPORTED**: mean path difference 0.39, 95% CI [-0.30, 1.08] spans zero; deflated Sharpe 0.69 < 0.90 | seen, not out-of-sample; 4128 days |
| E2 memorisation check (exploratory) | Not flagged: the hit-rate drop after 2025-10 is shared by all signals | exploratory |

Descriptive 2018-2024 (1807 days, net of v1 costs, Sharpe with 95% stationary-bootstrap CI). All of it is `contaminated+seen`, none
is out-of-sample:

| Book | Sharpe [95% CI] |
|---|---|
| v1 blend | 0.23 [-0.52, 0.96] |
| TimesFM blend | 0.21 [-0.42, 0.90] |
| Clean MLP (trained on pre-2018 data, applied from 2018) | 0.78 [0.13, 1.46] |

The clean MLP's 2018+ number is the most tempting and the least trustworthy: it was trained before 2018, but the
researcher had already seen v1's 2018-2026 results, and H2 (its fair test) failed. In the 2020 crash the TimesFM blend lost
22.1% while v1 gained 22.8% (24 days, same labels). Sharpe differences between books are inside their CIs. Cost x2
cuts 2018+ Sharpe to 0.13 (TimesFM) and 0.10 (v1). Capacity at a 0.10 Sharpe drop is small with Yahoo volume
(USD 10-50m for TimesFM, 10-25m for v1 at the 0.25-1.0 impact range, primary ADV; seen period, lag 2).

### Lessons

* The clean control (same inputs, trained pre-2018) is what stops a contaminated result being read as skill.
* A weekly-refresh v1 control separates "refreshes slowly" from "uses a foundation model".
* Yahoo revised its history mid-project; the data are frozen in `snapshot/` (vintage 2026-11-21, see
  `results/v3/DATA_VINTAGE.md`) and the old-vs-new table is in `research/results_v3.md`. The H2 verdict did not change.

### Honesty

Prereg v3 frozen before any v3 statistic. H2 failed and stays in. H1 is untested until a year of forward data exists.
Nothing here is out-of-sample before the forward period. Research artifact, not investment advice, not a live-trading
instruction.

### Reproduce v3

```bash
pip install -c constraints.txt -e qcore -e qengine -e ".[dev,v3]"
python -m trend.cli quick     # about 2 min, runs from snapshot/, prints QUICK OK   (or: make quick)
python -m trend.cli full      # re-downloads and rebuilds; NVIDIA GPU recommended for TimesFM;
                              # overwrites committed artefacts, numbers drift with vendor revisions
                              # (git checkout -- results restores). PySR step is skipped unless installed.
```

## Industry and timing audit (2026-12-01)

**Source access and mapping.** The local [N-CSR document](research/sources/equinox_campbell_ncsr_2019.htm) was inspected directly (strategy near line 266; sector exposures near lines 394–445). It describes predominantly intermediate/long-term trend and six sectors; the cited exposure mix is a fiscal-year-end snapshot, not a permanent risk budget. The [SEC accession directory](https://www.sec.gov/Archives/edgar/data/1498272/000158064219005370/) was inaccessible during this review, so the local copy's identity and completeness have not been independently authenticated against EDGAR. The separate Campbell 10-K accession 0000910467-16-000020 was also inaccessible and is not evidence here. The 21/63/252-day rules, 10% volatility target, equal-sector allocation, costs and execution are project choices, not disclosed Campbell parameters. Short-term mean reversion is outside this trend-only model. The historical `disclosed_mix` uses period-specific gross exposure as a proxy budget, not disclosed target risk weights.

[AQR's Century of Evidence author page](https://www.aqr.com/insights/research/journal-article/a-century-of-evidence-on-trend-following-investing) was available as a summary; underlying historical proxies, implementability and paper details were not independently verified for this review. The [Trends Everywhere paper](https://images.aqr.com/-/media/AQR/Documents/Insights/Journal-Article/AQR-Trends-Everywhere_JOIM.pdf) was accessible: its abstract studies additional assets and horizons. Its out-of-sample claim does not make P7's already-seen panel out of sample. [AQR monthly factors](https://www.aqr.com/insights/datasets/time-series-momentum-factors-monthly) are a comparison series, not contract fills; no new data were downloaded. The linked [Man Group skew paper](https://www.man.com/documents/download/b2fc3-cefc9-bb353-30094/Man_AHL_Analysis_Trend-Following%3A_A_Different_Point_of_Skew_English_%28United_States%29_12-07-2023.pdf) redirected to a region/role gate in this review; earlier plan notes are not independent verification of its pages or results.

**Release and execution.** [CME's settlement FAQ](https://www.cmegroup.com/articles/faqs/access-to-cme-group-settlement-data-faq.html), accessed 2026-12-01, says product-page settlement data is delayed until midnight Central and is then free to view; earlier licensed feeds have different publication and delay rules. This current policy does not establish historical availability or when a vendor supplied a particular value. Settlement calculation time, trade date, dissemination, vendor receipt, decision and actual fill are different events. Use actual timestamped release and venue schedules, including holidays, DST and revisions; do not assume midnight means an immediately executable price. `trend.v3.rigor.map_events` maps each supplied release to a strictly later decision and then execution; `asof_inputs` selects only available, non-stale observations per instrument. They do not supply or certify timestamps, trading calendars, prices or fills and are not wired into the frozen backtest.

**Risk and causality.** `sector_risk` attributes ex-post portfolio variance to sectors including cross-sector covariance; a hedging sector can have a negative share. It requires aligned held-position contributions, complete inputs and verified sector labels. `volatility_regimes` measures volatility from returns strictly before each row. These diagnostics are research tools, not a prediction of future risk. The snapshot has neither verified point-in-time vendor vintages nor per-market observation/release times; its additional synthetic series and same-date cross-market closes have not been proven causal. Therefore no new historical cross-sector exposure or risk figures are presented as look-ahead-free. Existing exposure numbers above remain seen and exploratory. The causal-cleaning and post-buffer cap fixes remain opt-in, and the TimesFM checkpoint/training overlap remains unresolved. Do not assume the checked-in qcore/qengine copies match other projects or installed packages.

Tests: `python -m pytest tests/test_rigor_round2.py -q` checks strict release ordering, DST, missing/stale data, future-data mutation and covariance/hedging reconciliation. For the whole suite in this checkout, set `PYTHONPATH=src;qcore/src;qengine/src` in PowerShell before `python -m pytest -q`. Proposed horizon, leave-one-sector-out, sudden-reversal and overlapping 5-day/3-month block-bootstrap comparisons require a timestamped, point-in-time dataset; they remain unrun and exploratory, not evidence of performance or capacity. Frozen results and registrations are unchanged.
