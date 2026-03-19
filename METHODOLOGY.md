# Methodology: Private Equity NAV Nowcasting via State-Space Model

## Table of contents

1. [The problem: appraisal smoothing](#1-the-problem-appraisal-smoothing)
2. [The state-space model](#2-the-state-space-model)
3. [Volatility regimes: constant F vs GARCH](#3-volatility-regimes-constant-f-vs-garch)
4. [Smoother options: forward filter vs RTS](#4-smoother-options-forward-filter-vs-rts)
5. [Coefficient source: OLS-fixed vs MLE-free](#5-coefficient-source-ols-fixed-vs-mle-free)
6. [Estimation: MLE via Nelder-Mead](#6-estimation-mle-via-nelder-mead)
7. [Departures from Brown, Ghysels & Gredil (2023)](#7-departures-from-brown-ghysels--gredil-2023)
8. [Parameter bounds and their rationale](#8-parameter-bounds-and-their-rationale)
9. [Rolling window design](#9-rolling-window-design)
10. [Output statistics](#10-output-statistics)
11. [Daily interpolation of weekly r*](#11-daily-interpolation-of-weekly-r)
    - 11.1 Motivation
    - 11.2 Mathematical foundation (additivity, formula, sum preservation, cumulative equivalence)
    - 11.3 Vol-matching scale c (problem, calibration, interpretation)
    - 11.4 Worked example
    - 11.5 Model-based interpolation mode — Chow-Lin multi-indicator (--interp model)
    - 11.6 Segment independence
    - 11.7 Role of the proxy
    - 11.8 Scaling for daily statistics
    - 11.9 Output
    - 11.10 Relationship to temporal disaggregation
    - 11.11 Limitations
12. [References](#12-references)

---

## 1. The problem: appraisal smoothing

Private asset funds (private equity, real estate, infrastructure, credit)
report net asset values (NAVs) quarterly. These NAVs are based on appraisals
rather than market transactions. The appraisal process introduces two
distortions:

**Staleness.** The appraised value reflects information that is weeks or
months old by the time it is reported.

**Smoothing.** Appraisers anchor to prior valuations, producing a time series
of NAV returns that understates true economic volatility. Geltner (1991)
showed that this can reduce measured volatility by 40–60% relative to the
underlying asset's true risk.

The consequences for portfolio construction are severe. An investor who uses
reported NAV volatility to set portfolio weights will systematically
over-allocate to private assets, because they appear much less risky than
they actually are. The Sharpe ratios of private assets computed from reported
NAVs are artificially inflated.

The goal of this model is to recover the unobserved weekly "true" return
series r\* that, when smoothed by the appraisal process, would produce the
observed quarterly NAVs — while also being consistent with the behaviour of
a liquid proxy ETF that tracks similar economic exposures.

---

## 2. The state-space model

The model follows Brown, Ghysels & Gredil (2023) with a 3-state linear
Gaussian state-space structure estimated by maximum likelihood via the
Kalman filter.

### 2.1 State vector

The latent state at each weekly time step t is:

```
x_t = [r*_t, s_t, m_t]'
```

where:
- `r*_t` is the unobserved true weekly log-return
- `s_t` is the cumulative true log-return (sum of all past r\*)
- `m_t` is the appraised (smoothed) log-NAV as the market would report it

### 2.2 State (transition) equation

```
x_t = A · x_{t-1} + b_t + B · η_t
```

where:

```
        ┌ 0    0      0   ┐         ┌ α + β·r_m,t ┐         ┌ F  0  0 ┐
A   =   │ 1    1      0   │   b_t = │ 0            │   B  =  │ 0  0  0 │
        └ 0   1-λ     λ   ┘         └ 0            ┘         └ 0  0  0 ┘
```

and `η_t ~ N(0, I)`.

**Line by line:**

**Row 1:** `r*_t = α + β · r_m,t + F · η_t`. The true return is driven by
the broad market return `r_m,t` (e.g., SPY) scaled by market loading β,
plus an intercept α and idiosyncratic noise with scale F. This is the core
economic content: the private asset has systematic exposure to the public
market plus its own private-market-specific shocks.

**Row 2:** `s_t = r*_t + s_{t-1}`. The cumulative log-return is simply the
running sum. This is a bookkeeping identity, not an economic assumption.

**Row 3:** `m_t = (1-λ) · s_{t-1} + λ · m_{t-1}`. The appraised NAV is an
exponentially weighted moving average of the true cumulative return and the
previous appraisal. When λ is close to 1 (e.g., 0.98), the appraiser barely
updates — strong smoothing. When λ = 0, the appraised NAV equals the true
value — no smoothing. This is the Geltner (1991) desmoothing model embedded
in state-space form.

### 2.3 Observation equation

At each weekly time step t, we observe either one or two things:

**When NAV is observed** (quarterly dates):

```
┌ logNAV_t ┐   ┌ 0    0   1 ┐           ┌  0  ┐   ┌ σ_nav  0  ┐
│           │ = │            │ · x_t  +   │     │ + │            │ · ε_t
└ r_c,t    ┘   └ βc   0   0 ┘           └  ψ  ┘   └ 0      Fc ┘
```

The first equation says: the reported logNAV equals the appraised state m_t
plus observation noise σ_nav. The second says: the proxy return r_c,t (e.g.,
VNQ) is proportional to the true return r\*_t via loading βc, plus a bias ψ,
plus proxy-specific noise Fc.

**When NAV is not observed** (most weeks):

Only the second row is active. The filter updates from the proxy alone.

### 2.4 Process noise covariance

```
Q = B · B' = diag(F², 0, 0)
```

Only the first state (r\*) has process noise. The cumulative sum s_t and
appraisal m_t are deterministic functions of r\* — they have no independent
shocks. This is by construction: all uncertainty in the private asset comes
through the single idiosyncratic shock F·η_t.

### 2.5 Observation noise covariance

```
R = D · D' = diag(σ_nav², Fc²)
```

The NAV observation noise σ_nav captures measurement error in the reported
NAV (rounding, timing, methodology differences). The proxy noise Fc captures
the component of the proxy return that is unrelated to r\*.

### 2.6 Parameter summary

| Symbol | Name | Role |
|--------|------|------|
| α | Intercept | Weekly drift in the true return |
| β | Market beta | Systematic exposure to the broad index |
| λ | Smoothing coefficient | Appraisal persistence (higher = more smoothing) |
| F | Idiosyncratic scale | Magnitude of private-market-specific shocks |
| σ_nav | NAV noise | Measurement error in reported NAV |
| Fc | Proxy noise | Proxy-specific observation noise |
| ψ | Proxy bias | Systematic difference between proxy and r\* |
| βc | Proxy loading | How strongly the proxy reflects r\* |

---

## 3. Volatility regimes: constant F vs GARCH

### 3.1 Constant F (regimes 2, 4)

The baseline model assumes the idiosyncratic shock scale F is constant over
time. The process noise is:

```
Q_t = diag(F², 0, 0)    for all t
```

This is the specification in Brown, Ghysels & Gredil (2023). It assumes
that the private asset's idiosyncratic risk does not vary with market
conditions. For many private asset classes over long horizons, this is a
reasonable first approximation.

**Advantages:** Simplest model, fewest assumptions, fastest to estimate,
most stable in small samples. The Kalman filter has an exact closed-form
likelihood.

**Disadvantages:** Cannot capture the well-documented clustering of
volatility in asset returns. During crises (2008, 2020), idiosyncratic risk
almost certainly increases. The constant-F model will underestimate risk
during stress and overestimate it during calm periods.

### 3.2 GARCH(1,1) time-varying F (regimes 1, 3)

The GARCH extension replaces the constant F with a time-varying scale:

```
Q_t = diag((F · σ_t)², 0, 0)       — process noise
R_t = diag(σ²_nav, (Fc · σ_t)²)    — observation noise (proxy equation)
```

where σ_t is estimated from a GARCH(1,1) model on the proxy residuals.
Critically, **both** the process noise (F) **and** the proxy observation
noise (Fc) are scaled by the same conditional volatility σ_t. This
matches the MATLAB reference implementation where:

```matlab
B{t} = [F*vol(t) 0 0 0 ; zeros(3,4)];     % process noise
D{t} = diag([sigd sign Fc*vol(t)]);         % observation noise
```

Scaling both maintains the signal-to-noise ratio between the state and
observation equations across volatility regimes. Without scaling Fc, high
GARCH sigma inflates Q relative to fixed R, causing the Kalman gain to
approach 1 — the filter collapses to simply inverting the proxy and
correlation with the proxy approaches 1.

**Step 1.** Compute proxy residuals: `ε_t = r_c,t - β_OLS · r_m,t`

**Step 2.** Fit GARCH(1,1): `σ²_t = ω + a · ε²_{t-1} + b · σ²_{t-1}`

This follows Engle (1982) and Bollerslev (1986). The GARCH parameters
(ω, a, b) are estimated by MLE on the proxy residuals before the Kalman
filter runs.

**Step 3.** Normalise: `σ_t ← σ_t / mean(σ_t)` so the GARCH series has
mean 1 and F retains its interpretation as the average scale.

**Rationale:** The proxy ETF (e.g., VNQ for real estate) is publicly traded
and its residuals exhibit well-documented volatility clustering. If the
private asset has similar economic exposure, its idiosyncratic volatility
likely clusters in the same way. Using the proxy's conditional volatility
as a scaling factor for the private asset's shock is a practical way to
import this information.

**Advantages:** Captures time-varying risk. Produces wider confidence
intervals during crises (when they should be wider). Better calibrated VaR
and ES estimates.

**Disadvantages:** Introduces an additional estimation step. The GARCH
model is fit on proxy residuals, not on the unobserved r\* — this is an
approximation. With short samples or illiquid proxies, GARCH estimation
can be unstable.

---

## 4. Smoother options: forward filter vs RTS

### 4.1 Forward Kalman filter only (regimes 3, 4)

The standard Kalman filter is a forward recursion:

```
Predict:  x̂_{t|t-1} = A · x̂_{t-1|t-1} + b_t
          P_{t|t-1}  = A · P_{t-1|t-1} · A' + Q_t

Update:   K_t = P_{t|t-1} · C' · (C · P_{t|t-1} · C' + R)⁻¹
          x̂_{t|t}   = x̂_{t|t-1} + K_t · (y_t - C · x̂_{t|t-1} - d)
          P_{t|t}    = P_{t|t-1} - K_t · C · P_{t|t-1}
```

At each time step, the state estimate uses only data up to and including
time t. This is **causal**: the estimate at time t does not depend on future
observations.

**Advantages:** Causal — suitable for real-time production nowcasting.
At any point in time, r\*_t reflects only what was known at that moment.
This is the appropriate choice for computing returns that feed into
portfolio construction, risk budgeting, or performance attribution where
look-ahead bias must be avoided.

**Disadvantages:** The filter's estimate at time t can be revised
(improved) if we allow it to use data from t+1, t+2, .... In particular,
when a quarterly NAV arrives, it contains information that could refine
the r\* estimates for the preceding 12 weeks.

### 4.2 Rauch-Tung-Striebel (RTS) backward smoother (regimes 1, 2)

The RTS smoother runs a second pass, backward from T to 1:

```
L_t = P_{t|t} · A' · P⁻¹_{t+1|t}
x̂_{t|T} = x̂_{t|t} + L_t · (x̂_{t+1|T} - x̂_{t+1|t})
P_{t|T}  = P_{t|t} + L_t · (P_{t+1|T} - P_{t+1|t}) · L_t'
```

This refines each state estimate using all T observations — both past and
future. The result is the minimum-variance estimate of the state given the
entire dataset.

Following Durbin & Koopman (2012, Ch. 4), the RTS smoother is the optimal
linear estimator for the state given all data.

**Advantages:** Best possible in-sample fit. When a quarterly NAV arrives,
the smoother propagates that information backward, producing more accurate
r\* estimates for the intervening weeks. Lower estimation uncertainty
(narrower confidence intervals).

**Disadvantages:** Not causal — the estimate at time t uses future data.
This makes it unsuitable for real-time production use. It is
retrospective: the entire r\* series changes every time a new NAV is
observed. Appropriate for historical analysis, model validation, and
research, but not for live nowcasting.

### 4.3 When to use which

| Use case | Recommended | Reason |
|----------|-------------|--------|
| Production nowcasting | Forward only (regime 4) | Causal, no look-ahead |
| Historical back-test | Forward only (regime 4) | Avoids look-ahead bias |
| Model validation | RTS (regime 2) | Best in-sample fit for diagnostics |
| Academic research | Both, compare | Quantify the value of future NAVs |
| Risk attribution (retrospective) | RTS (regime 2) | Most accurate historical decomposition |

---

## 5. Coefficient source: OLS-fixed vs MLE-free

The state equation's first row is:

```
r*_t = α + β · r_m,t + F · η_t
```

The coefficients α and β can be estimated in two ways, controlled by the
`--fix-alpha` and `--fix-beta` flags.

### 5.1 OLS-fixed (the `--fix-alpha` and `--fix-beta` approach)

Before the Kalman filter runs, a simple OLS regression is performed:

```
r_proxy,t = α_OLS + β_OLS · r_market,t + ε_t
```

The intercept α_OLS and slope β_OLS are then fixed in the state equation.
The Kalman filter MLE optimises only the remaining parameters (λ, F,
σ_nav, Fc, ψ, βc).

**Rationale for fixing β (default).** The market loading β describes how
much the asset moves with the broad market. The proxy ETF and the private
asset have similar economic exposure — they invest in the same sectors,
geographies, and risk factors. The OLS regression of the proxy on the
market index gives a reliable estimate of this systematic loading from
thousands of liquid weekly observations. Estimating β inside the MLE would
use the same information less efficiently, since the likelihood surface is
often flat in the β direction (β interacts with F and βc, creating
parameter identification challenges).

This is the approach in the original MATLAB and Python reference
implementations.

**Rationale for fixing α.** The intercept α is the weekly excess drift of
the proxy over the market-explained component. For most ETP proxies this
is economically small (a few basis points per week) and statistically
noisy. Fixing it from OLS provides a stable starting point. When α is
left free in MLE, the optimizer can sometimes trade off α against ψ (the
proxy bias), since both act as level shifts in different parts of the
model.

**When to leave coefficients free.** If the private asset's market
exposure differs substantially from the proxy (e.g., a timber fund proxied
by a broad commodity ETF), fixing β from the proxy-on-market OLS may
impose the wrong loading. In such cases, `--fix-beta=false` lets the MLE
find the β that best explains the quarterly NAV observations. Similarly,
if the proxy has a known tracking error or structural bias relative to the
private asset, freeing α can help.

### 5.2 Summary of combinations

| Config | Free params | Stability | Flexibility | Recommended for |
|--------|-----------|-----------|-------------|----------------|
| `--fix-alpha --fix-beta` | 6 | Highest | Lowest | Production, large panels |
| `--fix-beta` (default) | 7 | High | Moderate | Standard research |
| `--fix-alpha=false --fix-beta=false` | 8 | Lower | Highest | Exploratory, mismatched proxies |

### 5.3 OLS window consistency

Both α and β are estimated over the same trailing window as the MLE
calibration (controlled by `CalibWindowDays` in config.go, default 10,000
days ≈ 27 years). This ensures that OLS and MLE see identical data. In a
rolling setting, the window slides forward by one month at each step, and
both OLS and MLE are re-estimated.

---

## 6. Estimation: MLE via Nelder-Mead

### 6.1 Likelihood

The Kalman filter produces the exact Gaussian log-likelihood as a byproduct
of its forward pass. At each time step, the innovation (prediction error)
and its variance are computed. The total log-likelihood is:

```
log L = -½ · yn · (T-1) · log(2π)  -  ½ · Σ_{t=1}^{T-1} [log |F_t| + v'_t · F_t⁻¹ · v_t]
```

where:
- yn = 2 (number of observation equations)
- v_t is the innovation vector
- F_t is the innovation covariance
- t = 0 is excluded (diffuse initialisation)

The negative log-likelihood is minimised to find the MLE parameter
estimates.

### 6.2 Optimiser: Nelder-Mead simplex

The Nelder-Mead derivative-free simplex method is used because:

1. The likelihood surface is non-smooth due to the switching observation
   dimension (1 when NAV is missing, 2 when NAV is observed).
2. Gradient-based methods (L-BFGS-B) can get trapped on ridges where the
   likelihood is flat in one parameter direction.
3. The function is cheap to evaluate with the unrolled fast engine.

**Multi-start strategy.** The likelihood surface has multiple local optima,
particularly in the λ direction. The optimiser is run from 6 starting
points spanning λ ∈ {asset-specific, 0.60, 0.80, 0.90, 0.965, 0.990},
plus a 7th warm-start from the previous rolling window when available. Each
start runs 15,000 iterations followed by a 5,000-iteration refinement pass.
The best result across all starts is selected.

**Bounded → unconstrained transform.** Each bounded parameter x ∈ [lb, ub]
is mapped to unconstrained space via the logit transform:

```
u = logit((x - lb) / (ub - lb))
x = lb + (ub - lb) · sigmoid(u)
```

The optimiser works in u-space, guaranteeing that all evaluations respect
the bounds without needing a constrained solver.

### 6.3 Fast NLL engine

The standard Kalman filter uses 3×3 matrix operations at each time step.
The `kalman_fast.go` implementation exploits the known sparsity of A, C,
and Q:
- Only one element of Q is nonzero (Q[0][0] = F²)
- A has exactly 5 nonzero elements
- C has exactly 2 nonzero elements

This allows the 3×3 predict-update recursion to be unrolled into scalar
arithmetic, eliminating all matrix allocations and multiplications. The
result is 3–5× faster per evaluation with numerically identical output.

---

## 7. Departures from Brown, Ghysels & Gredil (2023)

This implementation is based on the methodology in Brown, Ghysels & Gredil
(2022) but includes several adaptations for production use across a diverse
panel of 90 private asset funds. The key differences and their rationale
are documented below.

### 7.1 Nelder-Mead multi-start vs L-BFGS-B

**Paper/reference code:** L-BFGS-B (gradient-based, single start).

**This implementation:** Nelder-Mead simplex, 6–7 parallel starting points.

**Rationale:** The original paper works with individual funds where the
likelihood surface is typically well-behaved. When running across 90 diverse
assets (equity, credit, real estate, infrastructure, timber) with varying
data quality and history lengths, the likelihood surface is often multimodal
or has flat ridges. L-BFGS-B from a single starting point frequently finds
poor local optima, particularly for the smoothing coefficient λ. Multi-start
Nelder-Mead is more robust to these pathologies at the cost of ~6× more
function evaluations, which is offset by the fast NLL engine.

### 7.2 α fixed from OLS (optional)

**Paper/reference code:** α is a free MLE parameter.

**This implementation:** α can optionally be fixed from OLS (`--fix-alpha`).
The default matches the paper (α free).

**Rationale:** For a panel of 90 assets, fixing α from OLS reduces the free
parameter count from 7 to 6, improving estimation stability. The weekly
intercept α is typically very small (< 5 bps/week) and interacts with the
proxy bias ψ, creating partial identification. Fixing it from OLS resolves
this without materially affecting the r\* series. This is offered as an
option, not a default, to maintain compatibility with the reference
implementation.

### 7.3 β clamped to mapping-specific bounds

**Paper/reference code:** β fixed from a single full-sample OLS.

**This implementation:** β fixed from OLS, then clamped to asset-type-specific
bounds from the mapping table (e.g., β ∈ [0.3, ∞) for debt, β ∈ [0.6, ∞)
for equity).

**Rationale:** Some proxy–market pairs yield very low OLS slopes (e.g.,
SRLN on AGG gives β ≈ 0.001 for senior debt). Without clamping, the state
equation would predict near-zero market sensitivity, forcing all variation
into the idiosyncratic term F·η_t. This distorts the economic decomposition.
The lower bounds are set conservatively based on the asset class: debt funds
have genuine but low market beta, equity funds have higher market beta. The
clamping ensures economically meaningful decompositions.

### 7.4 βc upper bound = 1.51

**Paper/reference code (MATLAB line 300):** `ubFull = [... 1.51]`

**This implementation:** Matches the MATLAB/Python bound exactly.

**Rationale:** βc is the proxy loading on r\*. When βc > 1, the observation
equation says the proxy is "more volatile than" the true return. The upper
bound of 1.51 prevents the model from compressing r\* to explain a volatile
proxy — without this bound, βc can drift to 2–3 for real estate assets,
suppressing vol(r\*) by 1/βc. This was identified as the single largest
source of systematic vol suppression in the original Go implementation and
corrected to match the reference code.

### 7.5 GARCH(1,1) pre-step on proxy residuals

**Paper/reference code:** GARCH is not part of the original BGG (2022)
specification.

**This implementation:** Optional GARCH(1,1) on proxy idiosyncratic
residuals to produce time-varying F.

**Rationale:** The constant-F assumption is a simplification. Asset return
volatility clusters (Engle, 1982; Bollerslev, 1986). For private assets
that experienced sharp drawdowns in 2008–2009 and 2020, a constant F
underestimates risk during crises. The GARCH extension uses the proxy's
publicly observed volatility dynamics as a signal for the private asset's
conditional risk. The GARCH parameters are estimated on proxy residuals
(observable) rather than on r\* (latent), making this a feasible
approximation.

### 7.6 RTS backward smoother

**Paper/reference code:** The paper discusses both filtered and smoothed
estimates.

**This implementation:** RTS is optional, controlled by `--regime`.

**Rationale:** See §4 above. The forward filter is appropriate for causal
production use. The RTS smoother provides the best retrospective estimates
and is useful for model validation and research. Both are available.

### 7.7 Rolling window with fixed-length calibration

**Paper/reference code:** Single full-sample estimation.

**This implementation:** Monthly rolling windows with a configurable
calibration lookback (default 10,000 days ≈ 27 years).

**Rationale:** A single full-sample estimate assumes parameter stationarity
over the entire history. For assets with 20+ years of data spanning
multiple economic regimes, this is unlikely to hold. The rolling window
allows parameters to evolve over time: β may shift as the asset class
matures, λ may change as reporting practices improve, and F may trend as
the asset class grows. The 10,000-day lookback provides sufficient data
for stable estimation while allowing gradual adaptation. The output vol
and correlations are computed from the last 104 weeks (2 years) of each
window to provide comparable, timely risk measures.

---

## 8. Parameter bounds and their rationale

All bounds are aligned with the MATLAB reference implementation (line 300)
and Python notebook (Cell 30).

| Parameter | Lower | Upper | Rationale |
|-----------|-------|-------|-----------|
| α | -0.030 | +0.030 | ±3% weekly drift is extreme (±156% annualised). Tighter than any plausible real value. |
| β | 0.00 | 4.00 | Only active when β is free in MLE. Allows leveraged exposure up to 4×. |
| λ | 0.01 | 0.999 | λ = 0.01 means almost no smoothing; λ = 0.999 means extreme smoothing (half-life ≈ 693 weeks). The paper uses [0.01, 0.999]; private real estate funds typically have λ ≈ 0.97–0.99. |
| F | 0.001 | 10.0 | F is weekly std dev scale. F = 0.001 ≈ 0.7% annualised; F = 10 ≈ 7200% annualised. Extremely wide bounds; typical values are F ≈ 0.01–0.03 (7–22% annualised). |
| σ_nav | 0.001 | 0.200 | NAV observation noise. σ = 0.200 means the quarterly NAV has a 20% log-space standard error, which is very large. Typical values are 0.01–0.05. |
| Fc | 0.001 | 5.000 | Proxy observation noise. Wide upper bound because some proxy–asset pairs are loosely related. |
| ψ | -0.030 | +0.030 | Proxy bias. Same logic as α. |
| βc | 0.01 | 1.51 | Proxy loading on r\*. Lower bound prevents sign flip. Upper bound of 1.51 prevents vol suppression (see §7.4). |

---

## 9. Rolling window design

### 9.1 Window structure

For each monthly as-of date D:

```
|← OLSBetaWindowWeeks (= CalibWindowWeeks) ──────→|
|← CalibWindowWeeks (MLE Kalman) ─────────────────→|← 104 weeks →|
^                                                    ^              ^
olsStart = calibStart                           outputStart        D
```

All three windows (OLS, MLE, output) are anchored to the same as-of date D.
OLS and MLE share the same lookback to ensure consistent coefficient
estimation.

### 9.2 NAV re-anchoring

Within each calibration window, log-NAV is re-anchored so that the first
observed NAV in the window has logNAV = 0. This ensures that the state
s_t represents cumulative return within the window, not from some arbitrary
historical base. Without re-anchoring, s_t values would grow unboundedly
and cause numerical issues in the Kalman filter.

### 9.3 Warm-starting

Each rolling step uses the previous window's MLE solution as an additional
(7th) starting point for Nelder-Mead. This provides continuity: if the
optimum hasn't moved much, the warm start finds it immediately, and the
other 6 starts provide insurance against shifts. The warm start never
replaces the full multi-start search — it is additive.

---

## 10. Output statistics

### 10.1 Annualised volatility

```
vol = std(r*, ddof=1) × √52
```

where std uses Bessel's correction (dividing by n-1). Computed over the
trailing 104 weeks of filtered r\*. This matches the convention in
numpy's `np.std(ddof=1)`.

### 10.2 Correlations

Pearson correlation between r\* and the market return (r_m) and between r\*
and the proxy return (r_c), computed over the same 104-week trailing window.

### 10.3 VaR and Expected Shortfall

Historical (non-parametric) VaR at 95% and Expected Shortfall (average of
losses beyond VaR), computed from the 104-week trailing window of r\*.

### 10.4 Degenerate flag

An asset-window is flagged as degenerate if βc hits its lower bound. This
means the model found no meaningful relationship between the proxy and r\*,
which can happen when the proxy–asset pair is poorly matched or when the
NAV series is too short or sparse.

---

## 11. Daily interpolation of weekly r*

### 11.1 Motivation

The SSM produces de-smoothed returns r\*_w at weekly frequency. For
downstream applications — daily risk reporting, intra-week P&L attribution,
daily VaR, portfolio construction with daily rebalancing — a daily return
series is needed.

Re-estimating the SSM at daily frequency is not possible because the NAV
observations that anchor the model arrive only quarterly. The weekly grid
is the highest frequency at which the Kalman filter can operate.

The solution is to **disaggregate** each weekly return into daily returns
using observed daily proxy data as a shaping signal. The weekly returns
are the model's output and are treated as given. The daily interpolation
is a post-processing step that does not modify the model in any way.

### 11.2 Mathematical foundation

#### 11.2.1 Log-return additivity

For log returns, the weekly return is the exact sum of the constituent
daily returns. This is not an approximation — it follows from the
definition of log returns:

```
r_weekly = log(P_Friday / P_prev_Friday)
         = log(P_Mon / P_prev_Fri)
         + log(P_Tue / P_Mon)
         + log(P_Wed / P_Tue)
         + log(P_Thu / P_Wed)
         + log(P_Fri / P_Thu)
         = r_Mon + r_Tue + r_Wed + r_Thu + r_Fri
```

Therefore, any set of daily returns that sums to the weekly return is
consistent with the weekly model output. The interpolation problem is
to choose such daily returns in a way that reflects realistic intra-week
dynamics.

#### 11.2.2 The disaggregation formula

The timeline is divided into non-overlapping segments. Each segment spans
from one weekly grid date (exclusive) to the next (inclusive). Segment w
contains N_w business days (typically 5) and owns the weekly return r\*_w.

For each day d in segment w:

```
r*_daily[d] = r*_w / N_w  +  c × (r_proxy[d] − r̄_proxy,w)
```

where:
- r\*_w is the weekly SSM return (the model output, fixed and given)
- N_w is the number of business days in the segment
- r_proxy[d] is the observed daily proxy (ETP) log-return on day d
- r̄_proxy,w = (1/N_w) × Σ r_proxy[d] is the proxy's mean return
  within the segment
- c is a vol-matching scale factor (derived in §11.3)

The formula has two components:
1. **Flat base** (r\*_w / N_w): distributes the weekly return equally
   across all days in the segment.
2. **Proxy texture** (c × deviation): redistributes a portion of the
   weekly return toward days when the proxy moved more, and away from
   quiet days.

#### 11.2.3 Why the weekly return is preserved exactly

The proxy deviations from their segment mean always sum to zero:

```
Σ_{d=1}^{N} (r_proxy[d] − r̄_proxy) = Σ r_proxy[d] − N × r̄_proxy
                                      = Σ r_proxy[d] − Σ r_proxy[d]
                                      = 0
```

Therefore:

```
Σ_{d=1}^{N} r*_daily[d] = Σ (r*_w / N + c × (r_proxy[d] − r̄_proxy))
                         = N × (r*_w / N)  +  c × 0
                         = r*_w
```

This holds for any value of c. The weekly SSM return is preserved
exactly as the sum of the daily returns, regardless of the proxy data
or the choice of c. Any floating-point residual is corrected on the
last day of each segment.

#### 11.2.4 Equivalence of cumulative returns

Because the daily returns sum to the weekly returns within each segment,
the cumulative daily return series passes through every weekly cumulative
point exactly:

```
Σ_{w=1}^{W} r*_w = Σ_{d=1}^{D} r*_daily[d]
```

This means that if you compute the running cumulative sum of the daily
returns and compare it to the running cumulative sum of the weekly
returns, they coincide at every weekly grid date. The daily series is
a finer-grained version of the same cumulative path.

### 11.3 Vol-matching scale c

#### 11.3.1 The problem

The parameter c controls how aggressively the proxy shapes the intra-week
distribution. Two extremes are problematic:

- **c = 0 (flat split):** every day gets r\*_w / N. The daily series has
  zero intra-week variation. Annualised daily vol (std × √252) is much
  lower than annualised weekly vol (std × √52) because the flat split
  eliminates variation within weeks while preserving variation between
  weeks.

- **c = 1/βc (naive proxy inversion):** the proxy deviations are scaled
  by 1/βc ≈ 1.0, adding the full proxy intra-week variation. This
  overstates daily volatility because the proxy ETF is typically more
  volatile than the de-smoothed private asset return.

#### 11.3.2 The calibration

We choose c so that the annualised daily volatility matches the
annualised weekly volatility. The target is:

```
daily_var × 252 = weekly_var × 52
```

i.e. `daily_var = weekly_var × 52 / 252`.

The daily variance decomposes into two independent terms (the flat base
and the proxy texture are uncorrelated because the flat base is constant
within each segment):

```
daily_var = var(r*_w / N) + c² × var(r_proxy − r̄_proxy)
          = weekly_var / N²   + c² × proxy_dev_var
```

Setting this equal to the target and solving for c:

```
weekly_var × 52/252 = weekly_var / N² + c² × proxy_dev_var

c² = (weekly_var × 52/252 − weekly_var / N²) / proxy_dev_var

c = sqrt( (weekly_var × (52/252 − 1/N²)) / proxy_dev_var )
```

where:
- weekly_var is computed from the trailing 104 weekly SSM returns
- proxy_dev_var is computed from the corresponding daily proxy deviations
- N is the average number of business days per segment (≈ 5)

Typical values: c = 0.3 to 0.6.

#### 11.3.3 Interpretation

c ≈ 0.4 means that 40% of the proxy's intra-week deviation is used to
shape the daily SSM returns. The remaining 60% is noise in the proxy
that is not reflected in the private asset. This is consistent with the
model's view: the proxy is a noisy indicator of the private asset, not
a perfect replica.

### 11.4 Worked example

A concrete example with one segment (5 business days):

```
Weekly SSM return: r*_w = +1.00%
Proxy daily returns:   +0.50%, −0.30%, +0.10%, +0.80%, −0.10%
Proxy segment mean:    r̄ = (+0.50 − 0.30 + 0.10 + 0.80 − 0.10) / 5 = +0.20%
Proxy deviations:      +0.30%, −0.50%, −0.10%, +0.60%, −0.30%
                       (sum = 0, always)
Scale factor: c = 0.40
```

Daily SSM returns:

```
Mon: 1.00/5 + 0.40 × (+0.30) = 0.200 + 0.120 = +0.320%
Tue: 1.00/5 + 0.40 × (−0.50) = 0.200 − 0.200 = +0.000%
Wed: 1.00/5 + 0.40 × (−0.10) = 0.200 − 0.040 = +0.160%
Thu: 1.00/5 + 0.40 × (+0.60) = 0.200 + 0.240 = +0.440%
Fri: 1.00/5 + 0.40 × (−0.30) = 0.200 − 0.120 = +0.080%
                                                  ──────
                                          Sum  = +1.000%  ✓
```

The weekly return of +1.00% is preserved exactly. Thursday got the
largest share (0.44%) because the proxy had its strongest up-day.
Tuesday got zero because the proxy dropped while the overall week was
positive. The flat split (0.20% per day) provides the level; the proxy
texture provides the shape.

### 11.5 Model-based interpolation mode (--interp model)

An alternative interpolation mode uses the Chow-Lin (1971) multi-indicator
regression framework. Instead of a heuristic vol-matching parameter c, it
estimates the relationship between weekly r\* and the daily indicators
(market index and proxy) from the data, then applies the same coefficients
at daily frequency. This naturally preserves both volatility and
correlation structure.

#### 11.5.1 Weekly regression (Step 1)

From the trailing 104 weeks, estimate by OLS:

```
r*_w = w0 + w_mkt × r_market,w + w_prx × r_proxy,w + ε_w
```

where r_market,w and r_proxy,w are the weekly sums of daily market and
proxy returns within each segment. The coefficients w_mkt and w_prx
capture the exact linear relationship between r\* and the two indicators
at weekly frequency.

#### 11.5.2 Daily application (Step 2)

For each segment of N days:

```
preliminary_d = w0/N + w_mkt × r_market,d + w_prx × r_proxy,d
residual_w    = r*_w − Σ preliminary_d
r*_d          = preliminary_d + residual_w / N
```

The preliminary daily value uses the regression coefficients applied
directly to daily indicator returns. The residual (what the regression
did not explain) is distributed uniformly across the N days.

#### 11.5.3 Sum preservation proof

```
Σ preliminary_d = Σ (w0/N + w_mkt × r_mkt,d + w_prx × r_prx,d)
                = w0 + w_mkt × r_mkt,w + w_prx × r_prx,w
                = fitted_w

Σ residual_w/N  = residual_w = r*_w − fitted_w

Σ r*_d = fitted_w + r*_w − fitted_w = r*_w  ✓
```

#### 11.5.4 Why this preserves correlation and volatility

The key property of the Chow-Lin approach is that the regression
coefficients estimated from weekly data are the correct coefficients for
daily data. This follows from log-return additivity:

If `r*_w = w0 + w_mkt × r_mkt,w + w_prx × r_prx,w + ε_w` holds at
weekly frequency, and weekly returns are sums of daily returns, then
the same linear relationship holds at daily frequency (up to the
residual distribution).

The coefficients w_mkt and w_prx capture both the scale (how much
volatility to transfer from each indicator) and the direction (how
correlated r\* is with each indicator). When applied at daily frequency:

- **Market correlation is preserved** because w_mkt × r_market,d
  provides exactly the right amount of market covariance.
- **Proxy correlation is preserved** because w_prx × r_proxy,d
  provides exactly the right amount of proxy covariance.
- **Volatility is preserved** because the total daily variance is
  determined by the same regression weights that explain the weekly
  variance.

No separate vol-matching parameter is needed. The regression
coefficients are the vol-matching and corr-matching simultaneously.

#### 11.5.5 Relationship to the SSM state equation

The SSM state equation is: `r* = α + β_mkt × r_market + F × η`

The Chow-Lin regression uses a different specification:
`r* = w0 + w_mkt × r_market + w_prx × r_proxy + ε`

These are not the same model. The Chow-Lin regression includes the
proxy as a second indicator, which captures additional variance that
the market alone cannot explain. The coefficients w_mkt and w_prx
are jointly estimated and may differ from the SSM parameters α and β.

This is intentional: the interpolation regression is a statistical tool
for distributing weekly returns across days, not a re-estimation of the
SSM. The SSM parameters are used for the weekly de-smoothing; the
Chow-Lin coefficients are used for the daily interpolation.

#### 11.5.6 When to use which mode

- **Proxy-only (--interp proxy):** simpler, one heuristic parameter c,
  suitable when the proxy is the primary daily signal. May slightly
  overstate or understate daily vol depending on the asset.

- **Model-based (--interp model):** Chow-Lin multi-indicator regression,
  no tuning parameters, preserves weekly vol and correlation structure
  by construction. Preferred when both market and proxy daily data are
  available and when matching the weekly risk profile is important.

#### 11.5.7 References

Chow, G. C., & Lin, A.-L. (1971). Best linear unbiased interpolation,
distribution, and extrapolation of time series by related series.
*The Review of Economics and Statistics*, 53(4), 372-375.

### 11.6 Segment independence

Each segment is processed independently. Segment w distributes r\*_w
across its own days. Segment w+1 distributes r\*_{w+1} across its own
days. There is no smoothing, blending, or transition between segments.

This means there can be a discontinuity at segment boundaries: the last
day of segment w and the first day of segment w+1 may have different
return magnitudes if the two weekly returns are very different. This is
intentional — the weekly returns are the model's output, and the daily
series faithfully reflects their week-to-week variation.

### 11.7 Role of the proxy

The proxy ETF is chosen by the model as the best available daily
indicator for the private asset's market exposure. It is the same proxy
used in the SSM observation equation (r_c = βc × r\* + ψ + noise).

In the interpolation, the proxy serves a different but related role:
it provides information about WHEN within the week the private asset
likely moved. Days when the proxy had large moves are days when the
underlying market conditions changed significantly, and the private
asset likely experienced proportionally larger returns.

The proxy does not determine the MAGNITUDE of the weekly return — that
comes from the SSM. It only determines how the weekly return is
distributed across the 5 days.

### 11.8 Scaling for daily statistics

Weekly annualised volatility: `std(r*_weekly, ddof=1) × √52`
Daily annualised volatility:  `std(r*_daily, ddof=1) × √252`

Because c is calibrated to match these (§11.3), the two should be
close. Small discrepancies arise because:
- c is computed from trailing 104 weeks but applied to all history
- Segments may have 4 or 6 days (holidays), not exactly 5
- The proxy deviation variance varies across segments

Correlations are computed independently at each frequency: weekly r\*
vs weekly market returns, daily r\* vs daily market returns. Daily
correlations reflect the proxy texture and are expected to be similar
to weekly correlations.

Statistics are computed from the trailing 500 business days (≈ 2 years),
comparable to the 104-week window used for weekly statistics.

### 11.9 Output

The daily series covers the full history (same span as weekly).

Three sets of aggregate charts are produced:

1. **Weekly only** — `vol_compare.svg`, `corr_dynamics.svg`
   (original SSM output, annualised with √52)
2. **Daily only** — `vol_daily.svg`, `corr_daily_dynamics.svg`
   (interpolated, annualised with √252)
3. **Combined overlay** — `vol_weekly_vs_daily.svg`, `corr_weekly_vs_daily.svg`
   (both frequencies on one chart for comparison)

The combined CSV (`returns/combined/`) contains verification columns:
- `sum_daily_in_week`: sum of daily returns in each segment
  (equals `ssm_weekly_return` at every anchor row)
- `cum_daily` and `cum_weekly`: running cumulative sums
  (match at every anchor row)

### 11.10 Relationship to temporal disaggregation

The problem of distributing low-frequency aggregates to high-frequency
observations using a related indicator is known as temporal disaggregation
in econometrics. Classical methods include Denton (1971), which minimises
the change in the ratio of the disaggregated series to the indicator, and
Chow & Lin (1971), which uses a GLS regression approach.

The implementation offers two modes:

- **Proxy-only mode (--interp proxy):** a practical heuristic inspired by
  the temporal disaggregation literature but not a direct implementation
  of any published method. The vol-matching calibration of c is specific
  to this implementation.

- **Model-based mode (--interp model):** a direct application of the
  Chow-Lin (1971) multi-indicator regression framework with ρ = 0
  (no residual autocorrelation). The regression coefficients are estimated
  from the trailing 104 weekly observations and applied at daily frequency.
  The residual is distributed uniformly across the segment days.

### 11.11 Limitations

The daily interpolated returns are not de-smoothed at daily frequency by
the Kalman filter. The SSM operates on the weekly grid and produces weekly
de-smoothed returns. The daily returns are a post-processing decomposition
of these weekly values using daily indicator data.

This means:
- The daily returns should not be interpreted as independent daily
  estimates from the model.
- Intra-week dynamics are borrowed from the daily indicators (proxy in
  proxy-only mode; market and proxy in model mode), not estimated from
  the private asset's own data.
- In model mode, the Chow-Lin regression coefficients are re-estimated
  from the trailing 104 weeks and may differ from the SSM state equation
  parameters. They are a statistical tool for interpolation, not a
  re-estimation of the SSM.
- The daily series is useful for P&L attribution, risk reporting, and
  visualisation, but the weekly series remains the authoritative output
  of the SSM.

## 12. References

- Brown, G. W., Ghysels, E., & Gredil, O. R. (2023). Nowcasting net asset
  values: The case of private equity. *The Review of Financial Studies*,
  36(3), 945–986.

- Ang, A., Chen, B., Goetzmann, W. N., & Phalippou, L. (2018). Estimating
  private equity returns from limited partner cash flows. *Journal of
  Finance*, 73(4), 1751–1783.

- Geltner, D. M. (1991). Smoothing in appraisal-based returns. *Journal of
  Real Estate Finance and Economics*, 4(3), 327–345.

- Engle, R. F. (1982). Autoregressive conditional heteroskedasticity with
  estimates of the variance of U.K. inflation. *Econometrica*, 50(4),
  987–1007.

- Bollerslev, T. (1986). Generalized autoregressive conditional
  heteroskedasticity. *Journal of Econometrics*, 31(3), 307–327.

- Kalman, R. E. (1960). A new approach to linear filtering and prediction
  problems. *Journal of Basic Engineering*, 82(1), 35–45.

- Durbin, J., & Koopman, S. J. (2012). *Time Series Analysis by State
  Space Methods* (2nd ed.). Oxford University Press.

- Denton, F. T. (1971). Adjustment of monthly or quarterly series to
  annual totals: An approach based on quadratic minimization. *Journal of
  the American Statistical Association*, 66(333), 99–102.

- Chow, G. C., & Lin, A.-L. (1971). Best linear unbiased interpolation,
  distribution, and extrapolation of time series by related series. *The
  Review of Economics and Statistics*, 53(4), 372–375.
