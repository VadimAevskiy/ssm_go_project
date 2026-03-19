package main

// ══════════════════════════════════════════════════════════════════════════════
// engine.go — Model engine: assembles components via interfaces
//
// The engine holds references to the active VolModel, NLLEvaluator,
// StateFilter, StateSmoother, and CoeffEstimator. All model logic in
// model.go, mle.go, and pipeline.go calls engine methods instead of
// checking global flags.
//
// To change behaviour, swap the component — no if-branches needed.
// ══════════════════════════════════════════════════════════════════════════════

// Engine holds the active model components.
var Engine ModelEngine

// ModelEngine is the assembled set of pluggable components.
type ModelEngine struct {
	Vol      VolModel       // nil-safe: ConstantVol returns nil sigmaT
	NLL      NLLEvaluator   // hot path for MLE
	Filter   StateFilter    // forward Kalman filter
	Smoother StateSmoother  // nil = forward-only (no RTS)
	Coeff    CoeffEstimator // OLS or fixed
}

// BuildEngine constructs the engine from the current config flags.
// Called once at startup after parsing CLI flags.
func BuildEngine() ModelEngine {
	var e ModelEngine

	// ── Volatility model ──────────────────────────────────────────────
	if ResidVolMode == "garch" {
		e.Vol = GARCHVol{}
	} else {
		e.Vol = ConstantVol{}
	}

	// ── NLL evaluator ─────────────────────────────────────────────────
	if KalmanMode == "fast" {
		e.NLL = FastNLL{}
	} else {
		e.NLL = CoreNLL{}
	}

	// ── State filter (always the reference implementation) ────────────
	e.Filter = KalmanFilter{}

	// ── Smoother ──────────────────────────────────────────────────────
	if UseRTSSmoother {
		e.Smoother = RTSSmoother{}
	}
	// nil = no smoothing

	// ── Coefficient estimator ─────────────────────────────────────────
	e.Coeff = OLSEstimator{}

	return e
}

// ─────────────────────────────────────────────────────────────────────────────
// Concrete implementations — VolModel
// ─────────────────────────────────────────────────────────────────────────────

// ConstantVol returns nil (constant F, no time-varying scale).
type ConstantVol struct{}

func (ConstantVol) Fit(rct, rmt []float64, beta float64) []float64 {
	return nil
}

// GARCHVol estimates GARCH(1,1) on proxy residuals.
type GARCHVol struct{}

func (GARCHVol) Fit(rct, rmt []float64, beta float64) []float64 {
	resids := ProxyResiduals(rct, rmt, beta)
	return NormalizeSigmaT(GARCHSigma(resids))
}

// ─────────────────────────────────────────────────────────────────────────────
// Concrete implementations — NLLEvaluator
// ─────────────────────────────────────────────────────────────────────────────

// FastNLL uses the unrolled scalar Kalman NLL (kalman_fast.go).
type FastNLL struct{}

func (FastNLL) NLL(params [8]float64, yy [][2]float64, rmt []float64, sigmaT []float64) float64 {
	return nllFastGARCH(params, yy, rmt, sigmaT)
}

// CoreNLL uses the reference 3×3 matrix Kalman filter (kalman.go).
type CoreNLL struct{}

func (CoreNLL) NLL(params [8]float64, yy [][2]float64, rmt []float64, sigmaT []float64) float64 {
	if len(sigmaT) > 0 {
		return RunKalmanGARCH(params, yy, rmt, sigmaT, false).NegLogLik
	}
	return RunKalman(params, yy, rmt, false).NegLogLik
}

// ─────────────────────────────────────────────────────────────────────────────
// Concrete implementations — StateFilter
// ─────────────────────────────────────────────────────────────────────────────

// KalmanFilter runs the reference forward filter with state storage.
type KalmanFilter struct{}

func (KalmanFilter) Filter(params [8]float64, yy [][2]float64, rmt []float64, sigmaT []float64) [3][]float64 {
	if len(sigmaT) > 0 {
		return RunKalmanGARCH(params, yy, rmt, sigmaT, true).States
	}
	return RunKalman(params, yy, rmt, true).States
}

// ─────────────────────────────────────────────────────────────────────────────
// Concrete implementations — StateSmoother
// ─────────────────────────────────────────────────────────────────────────────

// RTSSmoother runs the Rauch-Tung-Striebel backward smoother.
type RTSSmoother struct{}

func (RTSSmoother) Smooth(params [8]float64, yy [][2]float64, rmt []float64, sigmaT []float64) [3][]float64 {
	return RunRTS(params, yy, rmt, sigmaT).States
}

// ─────────────────────────────────────────────────────────────────────────────
// Concrete implementations — CoeffEstimator
// ─────────────────────────────────────────────────────────────────────────────

// OLSEstimator estimates alpha+beta via ordinary least squares.
type OLSEstimator struct{}

func (OLSEstimator) Estimate(rct, rmt []float64) (float64, float64) {
	return olsReg(rmt, rct)
}
