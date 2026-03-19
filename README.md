# Private Equity NAV Nowcasting — State-Space Model Engine

## What this does

Private funds report their value (NAV) only every quarter. Between reports,
investors have no visibility into actual performance. This tool estimates
**weekly "true" returns** by combining three data sources through a Kalman
filter state-space model:

1. **Quarterly fund NAV** — sparse ground truth (reported every ~13 weeks)
2. **Liquid ETP proxy** — a daily-traded ETF with similar economic exposure
3. **Broad market index** — systematic risk factor (SPY, AGG, etc.)

The output is a weekly time series of de-smoothed returns (`r*`) that
reflects the fund's actual economic risk rather than the artificially smooth
reported NAV.

Based on: Brown, G. W., Ghysels, E., & Gredil, O. R. (2023). *Nowcasting net
asset values: The case of private equity.* Review of Financial Studies, 36(3), 945–986.

See **METHODOLOGY.md** for full model description and mathematical details.

---

## Quick start

```bash
# 1. Build
go build -o ssm .

# 2. Input CSVs should be in inputs/ (included in the zip)

# 3. Production run — one date, minimal output
./ssm --mode prod --asof 2025-11-30

# 4. Research run — monthly rolling back-test, all 4 regimes
./ssm --mode both --regime 5 --fix-alpha --fix-beta
```

---

## Command-line flags

### `--mode` — what to compute

| Mode | What it does | When to use |
|------|-------------|-------------|
| `prod` | One as-of date → 104 weekly r\* per asset | **Production** — regular nowcasting |
| `asof` | One as-of date + full diagnostics | Investigating a specific date |
| `rolling` | Monthly rolling windows from 2006 onward | **Back-testing** — model validation |
| `full` | Single run using all available history | Quick sanity check |
| `both` | `full` + `rolling` combined | Comprehensive research run |

Requires `--asof YYYY-MM-DD` for `prod` and `asof` modes.

### `--regime` — volatility model × smoother

| Regime | Volatility | Smoother | Speed | Description |
|--------|-----------|----------|-------|-------------|
| 1 | GARCH(1,1) | RTS backward | Slowest | Time-varying vol + retrospective smoothing |
| 2 | Constant | RTS backward | Slow | Fixed vol + retrospective smoothing |
| 3 | GARCH(1,1) | Forward only | Medium | Time-varying vol, causal |
| **4** | **Constant** | **Forward only** | **Fastest** | **Default — recommended for production** |
| 5 | All four | — | 4× | Run all regimes, each in its own folder |

See METHODOLOGY.md §3 and §4 for detailed comparison of regimes.

### `--fix-alpha`, `--fix-beta` — coefficient source

The state equation is: `r*_t = α + β · r_market_t + F · η_t`

| Setting | α source | β source | Free MLE params |
|---------|----------|----------|----------------|
| *(default)* | MLE | OLS | 7 |
| `--fix-alpha` | OLS | OLS | 6 |
| `--fix-beta=false` | MLE | MLE | 8 |
| `--fix-alpha --fix-beta=false` | OLS | MLE | 7 |

See METHODOLOGY.md §5 for discussion of when and why to fix these
coefficients.

### `--kalman` — NLL computation engine

| Mode | Description | Speed |
|------|------------|-------|
| `fast` | Unrolled scalar arithmetic | 3–5× faster |
| `core` | Reference 3×3 matrix filter | Baseline |

Both produce **identical numerical results**. The `fast` engine supports all
regimes including GARCH. Use `core` only for verification.

### `--workers` — parallelism

Defaults to auto-detection: `CPU cores / 3` (each worker spawns 6 internal
optimizer goroutines). Override with e.g. `--workers 8`.

### `--rolling-start` — rolling window start date

Default: `2006-01-01`. Only relevant for `rolling` and `both` modes.

---

## Output structure

### Self-documenting folder names

Each run creates a folder whose name encodes the full configuration:

```
outputs/{mode}_{regime}_{alpha}_{beta}_{kalman}[_{date}]/
```

Examples:
```
outputs/prod_std_filter_alphaMLE_betaOLS_fast_2025-11-30/
outputs/rolling_std_filter_alphaOLS_betaOLS_fast/
outputs/both_garch_rts_alphaMLE_betaOLS_core/
```

### Subfolder layout

```
outputs/rolling_std_filter_alphaMLE_betaOLS_fast/
│
├── returns/
│   ├── weekly/                      Weekly SSM return series
│   │   └── {asset}_desmoothed.csv   (date, r_star, s_t, m_t, r_proxy, r_market, log_nav)
│   ├── daily/                       Interpolated daily returns (full history)
│   │   └── {asset}_daily.csv        (date, r_star, weekly_r_star, r_proxy, r_market)
│   └── combined/                    Weekly + daily on same date grid
│       └── {asset}_combined.csv     (date, weekly_r_star, daily_r_star, r_proxy, r_market)
│
├── params/                          Estimated model parameters
│   ├── parameters_all_assets.csv    (full/asof: one row per asset)
│   └── rolling_params_by_asset.csv  (rolling: per asset x date)
│
├── stats/                           Risk and performance statistics
│   ├── summary_all_assets.csv       (wk/dy vol and corr side by side)
│   └── rolling_stats_by_asset.csv   (wk/dy vol and corr interleaved)
│
└── charts/                          SVG visualisations
    ├── aggregate/                   Cross-asset summaries (3 sets)
    │   ├── vol_compare.svg          Weekly: SSM vs market vs proxy vol
    │   ├── corr_dynamics.svg        Weekly: correlation evolution
    │   ├── vol_daily.svg            Daily: SSM vs market vs proxy vol
    │   ├── corr_daily_dynamics.svg  Daily: correlation evolution
    │   ├── vol_weekly_vs_daily.svg  Combined: weekly vs daily vol overlay
    │   ├── corr_weekly_vs_daily.svg Combined: weekly vs daily corr overlay
    │   ├── corr_heatmap.svg         Correlation heatmap (weekly + daily)
    │   ├── vol_heatmap.svg          Volatility heatmap (weekly + daily)
    │   └── betas_lambda_alpha.svg   Parameter dynamics
    │
    └── per_asset/                   Individual asset rolling detail
        ├── {asset}_vol.svg          Rolling vol: SSM vs market vs proxy
        └── {asset}_betas.svg        Rolling beta, lambda, alpha

outputs/aggregated/                  Cross-run comparison (all configs)
├── all_runs_summary.csv             Summary stats with config column
├── all_runs_rolling_stats.csv       Rolling stats with config column
├── all_runs_parameters.csv          Parameters with config column
└── all_runs_rolling_params.csv      Rolling params with config column
```

---

## Input data

Place these four CSV files in the `inputs/` directory:

| File | Content |
|------|---------|
| `etp_and_index_mapping_table.csv` | Asset definitions: proxy ticker, index ticker, bounds, initial values |
| `etp_proxy_idio_daily.csv` | Daily ETP proxy prices (wide format: Date, SRLN, VNQ, IYR, ...) |
| `index_prices_daily.csv` | Daily broad index prices (wide format: Date, SPY, AGG, ...) |
| `private_assets_prices_quarterly_wide.csv` | Quarterly NAV prices per fund (wide format) |

---

## Project structure

### For production developers — read these 3 files:

| File | What it contains |
|------|-----------------|
| **`pipeline.go`** | `RunSSM(asset, date) → SSMResult` — the complete production pipeline |
| **`config.go`** | All tuneable constants and runtime switches |
| **`types.go`** | Data structures: `SSMResult`, `RawAsset`, `AssetMapping` |

### Full file inventory

```
├── main.go              CLI flags, regime dispatch, output folder creation
├── pipeline.go          ★ PRODUCTION: RunSSM() — one asset, one date → r*
├── config.go            All tuneable constants and mode switches
├── types.go             Every data structure
├── interfaces.go        Component interfaces for plug-and-play assembly
├── engine.go            Concrete wrappers + BuildEngine() wiring
├── ols.go               OLS regression → alpha + beta
├── loader.go            CSV parsing, weekly return grid, NAV alignment
├── kalman.go            Reference Kalman filter (state extraction)
├── kalman_fast.go       Unrolled NLL engine (MLE hot path)
├── rts.go               Rauch-Tung-Striebel backward smoother
├── garch.go             GARCH(1,1) conditional volatility
├── mle.go               Nelder-Mead optimizer + multi-start MLE
├── model.go             RunModel orchestration + diagnostics
├── interp.go            Daily interpolation of weekly r* (post-SSM step)
├── rolling.go           Monthly rolling-window runner
├── output_csv.go        CSV writers (weekly + daily)
├── output_svg.go        SVG chart generators (including weekly vs daily)
├── stats.go             Statistical utilities
├── go.mod               Go module file
├── README.md            This file
└── METHODOLOGY.md       Model description and mathematical details
```

### Dependency flow

```
                    config.go  types.go  stats.go
                        │         │         │
                    ┌───┴─────────┴─────────┴───┐
                    │                             │
   ols.go ──────────┤                             │
                    │                             │
   loader.go ───────┤      kalman.go              │
                    │      kalman_fast.go          │
   garch.go ────────┤      rts.go                 │
                    │         │                   │
                    ├─── mle.go ──── model.go     │
                    │                   │         │
                    ├── pipeline.go ────┘         │
                    │                             │
                    ├── rolling.go                │
                    │                             │
                    ├── output_csv.go ────────────┘
                    ├── output_svg.go
                    │
                    └── main.go
```

---

## Daily interpolation of weekly r*

The SSM produces weekly r\* returns. Each weekly return is distributed
across the business days in its segment (typically 5 days between
consecutive weekly grid dates).

### Algorithm

Two modes available via `--interp` flag:

**Proxy-only (default, --interp proxy):**
```
daily_r_star[d] = r*_w / N  +  c × (r_proxy[d] − mean(r_proxy in segment))
```

**Model-based (--interp model):**
```
systematic_d = α/N + β × r_market,d
idio_w       = r*_w − (α + β × r_market,w)
daily_r_star[d] = systematic_d + idio_w/N + c × (r_proxy[d] − mean)
```

Model mode uses the state equation coefficients (α, β) to provide
systematic daily dynamics from the market, and the proxy for
idiosyncratic texture. Both modes preserve Σ daily = weekly exactly.

### Verification

The combined CSV (`returns/combined/`) has two verification columns:
- `sum_daily_in_week` at each anchor = sum of daily returns since
  previous anchor. Equals `ssm_weekly_return` exactly.
- `cum_daily` at each anchor = `cum_weekly`. Cumulative paths match.

### Output

Full daily history per asset. Statistics from trailing 500 business days.
Three sets of aggregate charts (weekly / daily / combined overlay).

See **METHODOLOGY.md §11** for full derivation and properties.

---

## Configuration reference (config.go)

| Constant | Default | Meaning |
|----------|---------|---------|
| `CalibWindowDays` | 10,000 | MLE calibration lookback (~27 years) |
| `OLSBetaWindowWeeks` | = CalibWindowWeeks | OLS α+β lookback (same as MLE) |
| `BetaOLSWindowWeeks` | 104 | Output vol/corr window (~2 years) |
| `minNavObsForFit` | 16 | Minimum quarterly NAV observations |
| `minWeeksForFit` | 156 | Minimum data length (~3 years) |

---

## Example commands

```bash
# Single config: std vol, OLS alpha+beta, full + rolling
./ssm --mode both --regime 4 --fix-alpha --fix-beta

# GARCH with MLE alpha, OLS beta
./ssm --mode both --regime 3 --fix-beta

# Comprehensive run: all 8 combinations (std/garch × alpha × beta)
chmod +x run_all.sh && ./run_all.sh

# Production: one date
./ssm --mode prod --asof 2025-11-30 --fix-alpha --fix-beta
```

### Cross-run aggregation

After multiple runs, `outputs/aggregated/` contains merged CSV files
with a `config` column identifying each configuration. This is
generated automatically whenever multiple regimes are run, or when
`run_all.sh` is used. The config label is derived from the output
folder name (e.g. `std_filter_alphaMLE_betaOLS`).

---

## References

- Brown, G. W., Ghysels, E., & Gredil, O. R. (2023). Nowcasting net asset values: The case of private equity. *Review of Financial Studies*, 36(3), 945–986.
- Ang, A., Chen, B., Goetzmann, W. N., & Phalippou, L. (2018). Estimating private equity returns from limited partner cash flows. *Journal of Finance*, 73(4), 1751–1783.
- Geltner, D. M. (1991). Smoothing in appraisal-based returns. *Journal of Real Estate Finance and Economics*, 4(3), 327–345.
- Engle, R. F. (1982). Autoregressive conditional heteroskedasticity with estimates of the variance of U.K. inflation. *Econometrica*, 50(4), 987–1007.
- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307–327.
- Kalman, R. E. (1960). A new approach to linear filtering and prediction problems. *Journal of Basic Engineering*, 82(1), 35–45.
- Durbin, J., & Koopman, S. J. (2012). *Time Series Analysis by State Space Methods* (2nd ed.). Oxford University Press.
- Denton, F. T. (1971). Adjustment of monthly or quarterly series to annual totals: An approach based on quadratic minimization. *Journal of the American Statistical Association*, 66(333), 99–102.
- Chow, G. C., & Lin, A.-L. (1971). Best linear unbiased interpolation, distribution, and extrapolation of time series by related series. *The Review of Economics and Statistics*, 53(4), 372–375.
