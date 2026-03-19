package main

import "math"

// ══════════════════════════════════════════════════════════════════════════════
// mle.go — Maximum Likelihood Estimation
//
// The number of free MLE parameters depends on FixAlphaOLS / FixBetaOLS:
//   both fixed  → 6 free  [lambda, F, sigma_nav, Fc, psi, betaC]
//   alpha free  → 7 free  (matches Python notebook default)
//   beta free   → 7 free
//   both free   → 8 free
//
// Full 8-param order: [alpha, beta, lambda, F, sigma_nav, Fc, psi, betaC]
// ══════════════════════════════════════════════════════════════════════════════

// ─────────────────────────────────────────────────────────────────────────────
// Nelder-Mead simplex optimiser
// ─────────────────────────────────────────────────────────────────────────────

func nelderMead(f func([]float64) float64, x0 []float64, maxIter int, tol float64) ([]float64, float64) {
	n := len(x0)
	simplex := make([][]float64, n+1)
	simplex[0] = cpSlice(x0)
	for i := 1; i <= n; i++ {
		p := cpSlice(x0)
		if math.Abs(p[i-1]) > 1e-10 { p[i-1] *= 1.05 } else { p[i-1] = 0.00025 }
		simplex[i] = p
	}
	fval := make([]float64, n+1)
	for i := range simplex { fval[i] = f(simplex[i]) }
	order := make([]int, n+1)
	for i := range order { order[i] = i }
	sortOrd := func() {
		for i := 1; i <= n; i++ {
			key := order[i]; j := i - 1
			for j >= 0 && fval[order[j]] > fval[key] { order[j+1] = order[j]; j-- }
			order[j+1] = key
		}
	}
	cen := make([]float64, n); xr := make([]float64, n)
	xe := make([]float64, n); xc := make([]float64, n)
	for iter := 0; iter < maxIter; iter++ {
		sortOrd()
		best := order[0]; worst := order[n]; sw := order[n-1]
		if math.Abs(fval[worst]-fval[best]) < tol && iter > 50 { break }
		for j := range cen { cen[j] = 0 }
		for i := 0; i < n; i++ { for j := 0; j < n; j++ { cen[j] += simplex[order[i]][j] } }
		for j := range cen { cen[j] /= float64(n) }
		for j := 0; j < n; j++ { xr[j] = cen[j] + (cen[j] - simplex[worst][j]) }
		fr := f(xr)
		doShrink := false
		if fr < fval[best] {
			for j := 0; j < n; j++ { xe[j] = cen[j] + 2*(xr[j]-cen[j]) }
			if fe := f(xe); fe < fr { copy(simplex[worst], xe); fval[worst] = fe } else { copy(simplex[worst], xr); fval[worst] = fr }
		} else if fr < fval[sw] {
			copy(simplex[worst], xr); fval[worst] = fr
		} else {
			if fr < fval[worst] {
				for j := 0; j < n; j++ { xc[j] = cen[j] + 0.5*(xr[j]-cen[j]) }
				if fc := f(xc); fc <= fr { copy(simplex[worst], xc); fval[worst] = fc } else { doShrink = true }
			} else {
				for j := 0; j < n; j++ { xc[j] = cen[j] - 0.5*(cen[j]-simplex[worst][j]) }
				if fc := f(xc); fc < fval[worst] { copy(simplex[worst], xc); fval[worst] = fc } else { doShrink = true }
			}
		}
		if doShrink {
			for i := 1; i <= n; i++ {
				for j := 0; j < n; j++ { simplex[order[i]][j] = simplex[best][j] + 0.5*(simplex[order[i]][j]-simplex[best][j]) }
				fval[order[i]] = f(simplex[order[i]])
			}
		}
	}
	sortOrd()
	return cpSlice(simplex[order[0]]), fval[order[0]]
}

func cpSlice(s []float64) []float64 { c := make([]float64, len(s)); copy(c, s); return c }

// ─────────────────────────────────────────────────────────────────────────────
// Bounded ↔ unconstrained transforms
// ─────────────────────────────────────────────────────────────────────────────

func sigmoid(u float64) float64     { return 1.0 / (1.0 + math.Exp(-u)) }
func logit(p float64) float64       { p = math.Max(1e-8, math.Min(1-1e-8, p)); return math.Log(p / (1 - p)) }
func toU(x, lb, ub float64) float64 { return logit((x - lb) / (ub - lb)) }
func toB(u, lb, ub float64) float64 { return lb + (ub-lb)*sigmoid(u) }
func clamp(v, lo, hi float64) float64 {
	if v < lo { return lo }; if v > hi { return hi }; return v
}

// ─────────────────────────────────────────────────────────────────────────────
// Parameter bounds — aligned to Python notebook (Cell 30) and MATLAB (line 300)
//
// Full 8-param order: [alpha, beta, lambda, F, sigma_nav, Fc, psi, betaC]
// ─────────────────────────────────────────────────────────────────────────────

var (
	fullLB = [8]float64{-0.030, 0.00,  0.01,  0.001, 0.001, 0.001, -0.030, 0.01}
	fullUB = [8]float64{ 0.030, 4.00,  0.999, 10.00, 0.200, 5.000,  0.030, 1.51}
)

// freeIndices returns which of the 8 params are free for MLE,
// along with their lower and upper bounds.
func freeIndices(asset AssetMapping) (idx []int, lb, ub []float64) {
	lo := fullLB
	hi := fullUB
	// betaC bounds from mapping (tighten, never widen beyond fullUB)
	if asset.BetaCBounds[0] > lo[7] { lo[7] = math.Min(asset.BetaCBounds[0], hi[7]-0.01) }
	if asset.BetaCBounds[1] < hi[7] && asset.BetaCBounds[1] > lo[7] { hi[7] = asset.BetaCBounds[1] }

	for i := 0; i < 8; i++ {
		if i == 0 && FixAlphaOLS { continue }
		if i == 1 && FixBetaOLS  { continue }
		idx = append(idx, i)
		lb = append(lb, lo[i])
		ub = append(ub, hi[i])
	}
	return
}

// freeToFull maps free-param values back into a full [8]float64,
// filling fixed slots with alphaOLS / betaOLS.
func freeToFull(free []float64, idx []int, alphaOLS, betaOLS float64) [8]float64 {
	var full [8]float64
	full[0] = alphaOLS
	full[1] = betaOLS
	for i, fi := range idx {
		full[fi] = free[i]
	}
	return full
}

// ─────────────────────────────────────────────────────────────────────────────
// FitSSM — multi-start MLE with parallel Nelder-Mead
// ─────────────────────────────────────────────────────────────────────────────

func FitSSM(asset AssetMapping, yy [][2]float64, rmt, rct []float64, alphaOLS, betaOLS float64) ([8]float64, float64) {
	return FitSSMWarm(asset, yy, rmt, rct, alphaOLS, betaOLS, [8]float64{})
}

func FitSSMWarm(asset AssetMapping, yy [][2]float64, rmt, rct []float64, alphaOLS, betaOLS float64, warmParams [8]float64) ([8]float64, float64) {
	freeIdx, lb, ub := freeIndices(asset)
	nFree := len(freeIdx)

	// Pre-compute sigmaT once when beta is fixed (the common case).
	// When beta is free AND GARCH is on, recompute per NLL call (original behavior).
	sigmaT := Engine.Vol.Fit(rct, rmt, betaOLS)
	betaFreeGARCH := !FixBetaOLS && sigmaT != nil

	obj := func(u []float64) float64 {
		var full [8]float64
		full[0] = alphaOLS; full[1] = betaOLS
		for i, fi := range freeIdx { full[fi] = toB(u[i], lb[i], ub[i]) }
		st := sigmaT
		if betaFreeGARCH {
			// Beta is free — recompute sigmaT with current beta
			st = Engine.Vol.Fit(rct, rmt, full[1])
		}
		return Engine.NLL.NLL(full, yy, rmt, st)
	}

	// Default initial values for all 8 params
	defaultInit := [8]float64{
		clamp(asset.AlphaInit, fullLB[0]+1e-5, fullUB[0]-1e-5),
		clamp(1.0, fullLB[1]+1e-5, fullUB[1]-1e-5),
		clamp(asset.LambdaInit, fullLB[2]+1e-5, fullUB[2]-1e-5),
		0.015,
		0.010,
		0.015,
		clamp(asset.PsiInit, fullLB[6]+1e-5, fullUB[6]-1e-5),
		1.0,
	}

	makeStart := func(lambdaVal float64) []float64 {
		init := defaultInit
		init[2] = clamp(lambdaVal, fullLB[2]+1e-5, fullUB[2]-1e-5)
		u0 := make([]float64, nFree)
		for i, fi := range freeIdx {
			u0[i] = toU(clamp(init[fi], lb[i]+1e-5, ub[i]-1e-5), lb[i], ub[i])
		}
		return u0
	}

	lambdaStarts := []float64{asset.LambdaInit, 0.60, 0.80, 0.90, 0.965, 0.990}
	if warmParams[1] != 0 {
		lambdaStarts = append(lambdaStarts, warmParams[2])
	}

	type nmResult struct { u []float64; f float64 }
	ch := make(chan nmResult, len(lambdaStarts))
	for _, lInit := range lambdaStarts {
		lInit := lInit
		go func() {
			u0 := makeStart(lInit)
			uOpt, fOpt := nelderMead(obj, u0, 15000, 1e-10)
			uOpt2, fOpt2 := nelderMead(obj, uOpt, 5000, 1e-12)
			if fOpt2 < fOpt { uOpt, fOpt = uOpt2, fOpt2 }
			ch <- nmResult{uOpt, fOpt}
		}()
	}

	var bestU []float64; var bestF float64 = 1e10
	for range lambdaStarts { r := <-ch; if r.f < bestF { bestF = r.f; bestU = r.u } }

	// Safety: if all starts failed, use defaults
	if bestU == nil {
		bestU = makeStart(asset.LambdaInit)
	}

	bestFree := make([]float64, nFree)
	for i := 0; i < nFree; i++ { bestFree[i] = toB(bestU[i], lb[i], ub[i]) }
	return freeToFull(bestFree, freeIdx, alphaOLS, betaOLS), bestF
}
