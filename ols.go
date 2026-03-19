package main

import "math"

// ══════════════════════════════════════════════════════════════════════════════
// ols.go — Ordinary Least Squares regression
//
// Estimates alpha (intercept) and beta (slope) from:
//     rct = alpha + beta * rmt + epsilon
//
// Both coefficients are fixed in the Kalman state equation:
//     r*_t = alpha + beta * rmt_t + F * eta_t
// ══════════════════════════════════════════════════════════════════════════════

func olsSlope(x, y []float64) float64 {
	_, slope := olsReg(x, y)
	return slope
}

func olsReg(x, y []float64) (intercept, slope float64) {
	n := float64(len(x)); if n < 2 { return 0, 1.0 }
	var sx, sy, sxx, sxy float64
	for i := range x { sx += x[i]; sy += y[i]; sxx += x[i]*x[i]; sxy += x[i]*y[i] }
	denom := sxx - sx*sx/n
	if math.Abs(denom) < 1e-20 { return sy/n, 1.0 }
	slope = (sxy - sx*sy/n) / denom
	intercept = sy/n - slope*sx/n
	return
}

// ─────────────────────────────────────────────────────────────────────────────
// Date parser
