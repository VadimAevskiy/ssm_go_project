package main

import "math"

// ══════════════════════════════════════════════════════════════════════════════
// garch.go — GARCH(1,1) conditional volatility estimation
//
// Model: σ²_t = ω + α·ε²_{t-1} + β·σ²_{t-1}
// where ε_t = r_ct - beta_OLS * r_mt  (proxy idiosyncratic residual)
//
// Used when ResidVolMode == "garch" to produce time-varying F scale.
// ══════════════════════════════════════════════════════════════════════════════

func GARCHSigma(resids []float64) []float64 {
	T := len(resids)
	if T < 30 {
		// Too short — fall back to constant vol
		s := stddev(resids)
		out := make([]float64, T)
		for i := range out { out[i] = s }
		return out
	}

	// Unconditional variance as starting point
	var sumSq float64
	for _, r := range resids { sumSq += r * r }
	uncondVar := sumSq / float64(T)

	// Negative log-likelihood of GARCH(1,1)
	// params = [omega, alpha, beta] — all in natural (positive) space
	garchNLL := func(omega, alpha, beta float64) float64 {
		if omega <= 0 || alpha < 0 || beta < 0 || alpha+beta >= 0.9999 {
			return 1e10
		}
		sig2 := uncondVar
		var nll float64
		for _, e := range resids {
			sig2 = omega + alpha*e*e + beta*sig2
			if sig2 <= 0 { return 1e10 }
			nll += 0.5 * (math.Log(sig2) + e*e/sig2)
		}
		return nll
	}

	// Transform to unconstrained space for optimisation
	// omega  > 0   → log(omega)
	// alpha  ∈ [0, 0.5) → logit(alpha/0.5)
	// beta   ∈ [0, 0.95) → logit(beta/0.95)
	encode := func(omega, alpha, beta float64) []float64 {
		lOmega := math.Log(omega)
		lAlpha := logit(alpha / 0.50)
		lBeta  := logit(beta  / 0.95)
		return []float64{lOmega, lAlpha, lBeta}
	}
	decode := func(u []float64) (float64, float64, float64) {
		omega := math.Exp(u[0])
		alpha := 0.50 * sigmoid(u[1])
		beta  := 0.95 * sigmoid(u[2])
		return omega, alpha, beta
	}

	obj := func(u []float64) float64 {
		omega, alpha, beta := decode(u)
		return garchNLL(omega, alpha, beta)
	}

	// Initial guess: omega = uncond*(1-0.05-0.90), alpha=0.05, beta=0.90
	a0, b0 := 0.05, 0.85
	o0 := uncondVar * (1 - a0 - b0)
	if o0 <= 0 { o0 = uncondVar * 0.05 }
	u0 := encode(o0, a0, b0)

	uOpt, _ := nelderMead(obj, u0, 10000, 1e-9)
	omega, alpha, beta := decode(uOpt)

	// Compute conditional σ_t series
	sig2 := uncondVar
	out  := make([]float64, T)
	for t, e := range resids {
		sig2     = omega + alpha*e*e + beta*sig2
		if sig2 <= 0 || math.IsNaN(sig2) || math.IsInf(sig2, 0) { sig2 = uncondVar }
		out[t]   = math.Sqrt(sig2)
	}
	// Final safety: ensure no NaN/Inf in output
	for i, v := range out {
		if math.IsNaN(v) || math.IsInf(v, 0) || v <= 0 { out[i] = math.Sqrt(uncondVar) }
	}
	return out
}

// NormalizeSigmaT normalizes and clamps a GARCH sigma series.
// After normalization, mean(sigmaT) ≈ 1.0.
// Clamped to [floor, cap] to prevent numerical issues in the Kalman filter:
//   - floor prevents observation noise Fc*σ_t from collapsing to ~0
//   - cap prevents process noise F*σ_t from exploding
// MATLAB equivalent: uses raw sqrt_ht directly; when unavailable, falls back to ones(T,1).
func NormalizeSigmaT(sigmaT []float64) []float64 {
	if len(sigmaT) == 0 { return nil }
	m := mean(sigmaT)
	if m <= 0 { return nil }
	const floor, cap = 0.2, 5.0
	out := make([]float64, len(sigmaT))
	for i, v := range sigmaT {
		s := v / m
		if s < floor { s = floor }
		if s > cap   { s = cap }
		out[i] = s
	}
	return out
}

// ProxyResiduals computes r_ct - betaOLS * r_mt (idiosyncratic proxy residuals).
func ProxyResiduals(rct, rmt []float64, betaOLS float64) []float64 {
	out := make([]float64, len(rct))
	for i := range rct { out[i] = rct[i] - betaOLS*rmt[i] }
	return out
}


