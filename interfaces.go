package main

// ══════════════════════════════════════════════════════════════════════════════
// interfaces.go — Component interfaces for plug-and-play model assembly
//
// Each model component implements a small interface. The model engine
// (model.go, mle.go, pipeline.go) depends ONLY on these interfaces,
// never on concrete implementations. To add, remove, or swap a component:
//
//   1. Write a new file implementing the relevant interface
//   2. Register it in engine.go (ModelEngine constructor)
//   3. No changes to model.go, mle.go, or pipeline.go
//
// Components:
//   VolModel      — time-varying volatility (garch.go, or ConstantVol)
//   NLLEvaluator  — negative log-likelihood (kalman_fast.go, kalman.go)
//   StateFilter   — forward Kalman filter for state extraction (kalman.go)
//   StateSmoother — backward RTS smoother (rts.go, or nil = disabled)
//   CoeffEstimator— OLS alpha+beta (ols.go, or fixed values)
// ══════════════════════════════════════════════════════════════════════════════

// VolModel estimates conditional volatility from proxy residuals.
// Returns normalized sigmaT (mean ≈ 1.0) or nil for constant volatility.
type VolModel interface {
	// Fit estimates the conditional volatility series.
	// rct: proxy returns, rmt: market returns, beta: OLS slope.
	// Returns sigmaT (len = len(rct), normalized, clamped) or nil.
	Fit(rct, rmt []float64, beta float64) []float64
}

// NLLEvaluator computes the Kalman filter negative log-likelihood.
// Used in the MLE hot path (~120K calls per asset).
type NLLEvaluator interface {
	// NLL returns the negative log-likelihood for the given parameters.
	// sigmaT may be nil (constant vol) or len(yy) (time-varying).
	NLL(params [8]float64, yy [][2]float64, rmt []float64, sigmaT []float64) float64
}

// StateFilter runs the forward Kalman filter and returns filtered states.
// Returns [3][]float64 = [r*, s, m] each of length T.
type StateFilter interface {
	Filter(params [8]float64, yy [][2]float64, rmt []float64, sigmaT []float64) [3][]float64
}

// StateSmoother runs a backward smoothing pass (e.g., RTS) on top of
// the forward filter. Returns smoothed [r*, s, m].
// A nil StateSmoother means no smoothing (forward filter only).
type StateSmoother interface {
	Smooth(params [8]float64, yy [][2]float64, rmt []float64, sigmaT []float64) [3][]float64
}

// CoeffEstimator estimates alpha and beta from proxy and market returns.
type CoeffEstimator interface {
	// Estimate returns (alpha, beta) from proxy and market return series.
	Estimate(rct, rmt []float64) (alpha, beta float64)
}
