package main

import (
	"fmt"
	"math"
	"time"
)

// ══════════════════════════════════════════════════════════════════════════════
// pipeline.go — Production pipeline: one asset, one as-of date → 104 r* returns
//
// This is the ONLY file a production developer needs to understand.
// Everything else (rolling.go, output_svg.go, etc.) is research tooling.
//
// Usage:
//     result, err := RunSSM(rawAsset, asOfDate)
//     // result.Dates   — 104 weekly dates
//     // result.RStar   — 104 weekly de-smoothed returns
//     // result.Params  — estimated [8]float64 parameters
//
// The pipeline:
//     ┌─────────┐     ┌───────────┐     ┌───────────┐     ┌───────────┐
//     │ 1. Slice │ ──→ │ 2. OLS    │ ──→ │ 3. MLE    │ ──→ │ 4. Filter │
//     │ to asOf  │     │ α, β      │     │ 6 params  │     │ → r*      │
//     └─────────┘     └───────────┘     └───────────┘     └───────────┘
//
// Data windows:
//     |← OLSBetaWindowWeeks (= CalibWindowWeeks ≈ 1428w) →|
//     |← CalibWindowWeeks ────────────────────────────────→|← 104w →|
//     ^                                                     ^        ^
//     calibStart                                      outputStart   asOf
//
// ══════════════════════════════════════════════════════════════════════════════

// SSMResult is the production output for a single asset at a single as-of date.
type SSMResult struct {
	AssetLabel string
	AsOfDate   time.Time

	// Output returns: last BetaOLSWindowWeeks weeks of filtered r*
	Dates []time.Time // len = BetaOLSWindowWeeks (or less if data is short)
	RStar []float64   // weekly de-smoothed log-returns

	// Estimated parameters [alpha, beta, lambda, F, sigma_nav, Fc, psi, betaC]
	Params    [8]float64
	AlphaOLS  float64 // OLS intercept (may differ from Params[0] if alpha is free in MLE)
	BetaOLS   float64 // OLS slope (may differ from Params[1] if beta is free in MLE)
	NegLogLik float64
}

// RunSSM is the production entry point.
// Given one asset and one as-of date, returns BetaOLSWindowWeeks r* values.
func RunSSM(ra RawAsset, asOf time.Time) (SSMResult, error) {
	// ── Step 0: Find cutoff index ────────────────────────────────────────
	cutIdx := len(ra.allDates)
	for i, d := range ra.allDates {
		if d.After(asOf) { cutIdx = i; break }
	}
	if cutIdx < minWeeksForFit {
		return SSMResult{}, fmt.Errorf("only %d weeks before %s (need %d)",
			cutIdx, asOf.Format("2006-01-02"), minWeeksForFit)
	}

	// ── Step 1: Slice data to calibration window ─────────────────────────
	calibStart := cutIdx - CalibWindowWeeks
	if calibStart < 0 { calibStart = 0 }

	rctA   := ra.allRct[calibStart:cutIdx]
	rmtA   := ra.allRmt[calibStart:cutIdx]
	rawNav := ra.allLogNav[calibStart:cutIdx]
	T      := cutIdx - calibStart

	// Re-anchor logNAV to first observed NAV in this window
	var navBaseShift float64
	for _, v := range rawNav {
		if !math.IsNaN(v) { navBaseShift = v; break }
	}
	logNav := make([]float64, T)
	for i, v := range rawNav {
		if math.IsNaN(v) { logNav[i] = math.NaN() } else { logNav[i] = v - navBaseShift }
	}

	// Count NAV observations
	navCnt := 0
	for _, v := range logNav { if !math.IsNaN(v) { navCnt++ } }
	if navCnt < minNavObsForFit {
		return SSMResult{}, fmt.Errorf("only %d NAV obs (need %d)", navCnt, minNavObsForFit)
	}

	// Build observation matrix: [logNAV, proxy_return]
	yy := make([][2]float64, T)
	for t := 0; t < T; t++ { yy[t] = [2]float64{logNav[t], rctA[t]} }

	// ── Step 2: OLS → alpha, beta ────────────────────────────────────────
	olsStart := cutIdx - OLSBetaWindowWeeks
	if olsStart < 0 { olsStart = 0 }
	alphaOLS, betaOLS := Engine.Coeff.Estimate(ra.allRct[olsStart:cutIdx], ra.allRmt[olsStart:cutIdx])

	// Clamp beta to mapping bounds
	if ra.asset.BetaBounds[0] > 0   { betaOLS = math.Max(ra.asset.BetaBounds[0], betaOLS) }
	if ra.asset.BetaBounds[1] < 100 { betaOLS = math.Min(ra.asset.BetaBounds[1], betaOLS) }

	// ── Step 3: MLE → remaining params ───────────────────────────────────
	params, negLL := FitSSM(ra.asset, yy, rmtA, rctA, alphaOLS, betaOLS)
	if negLL >= 1e9 {
		return SSMResult{}, fmt.Errorf("MLE failed (negLL=%.0f)", negLL)
	}

	// ── Step 4: Run filter → extract states ──────────────────────────────
	states := RunModel(params, yy, rmtA, rctA)
	rStar := states[0]
	if len(rStar) < T {
		return SSMResult{}, fmt.Errorf("filter returned %d states (expected %d)", len(rStar), T)
	}

	// ── Step 5: Take last BetaOLSWindowWeeks of output ───────────────────
	outLen := BetaOLSWindowWeeks
	if outLen > T { outLen = T }
	outStart := T - outLen
	dates := ra.allDates[calibStart+outStart : calibStart+outStart+outLen]

	return SSMResult{
		AssetLabel: ra.asset.Label,
		AsOfDate:   asOf,
		Dates:      dates,
		RStar:      rStar[outStart : outStart+outLen],
		Params:     params,
		AlphaOLS:   alphaOLS,
		BetaOLS:    betaOLS,
		NegLogLik:  negLL,
	}, nil
}

// RunSSMAll runs the production pipeline for all assets at a single as-of date.
// Returns one SSMResult per asset (skipping failures).
func RunSSMAll(rawAssets []RawAsset, asOf time.Time) []SSMResult {
	var results []SSMResult
	for _, ra := range rawAssets {
		res, err := RunSSM(ra, asOf)
		if err != nil {
			fmt.Printf("  [SKIP] %-50s %v\n", trunc(ra.asset.Label, 50), err)
			continue
		}
		results = append(results, res)
	}
	return results
}
