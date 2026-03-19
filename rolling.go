package main

import (
	"math"
	"sort"
	"time"
)

// ══════════════════════════════════════════════════════════════════════════════
// rolling.go — Rolling-window estimation
//
// For each monthly as-of date:
//   1. OLS alpha+beta from trailing OLSBetaWindowWeeks
//   2. MLE on trailing CalibWindowWeeks (Kalman filter warm-up is implicit)
//   3. Extract last BetaOLSWindowWeeks of r* for vol/corr output
// ══════════════════════════════════════════════════════════════════════════════

func monthlyAsOfDates(start, end time.Time) []time.Time {
	var dates []time.Time
	cur := lastDayOfMonth(start)
	for !cur.After(end) {
		dates = append(dates, cur)
		cur = lastDayOfMonth(time.Date(cur.Year(), cur.Month()+1, 1, 0, 0, 0, 0, time.UTC))
	}
	return dates
}

func lastDayOfMonth(t time.Time) time.Time {
	return time.Date(t.Year(), t.Month()+1, 1, 0, 0, 0, 0, time.UTC).AddDate(0, 0, -1)
}

// ─────────────────────────────────────────────────────────────────────────────
// FAST rolling runner — slices pre-built arrays, no grid rebuild
// KEY SPEED OPTIMISATION: expanding window → navBase never changes → 
// allLogNav already correctly anchored → just slice directly
// ─────────────────────────────────────────────────────────────────────────────

func RunRollingForAsset(ra RawAsset, rollingStart time.Time) ([]RollingStatsRow, []RollingParamsRow) {
	if len(ra.allDates) == 0 { return nil, nil }

	dataEnd   := ra.allDates[len(ra.allDates)-1]
	asOfDates := monthlyAsOfDates(rollingStart, dataEnd)

	// Get bounds for diagnostic checks (lambda=idx2, betaC=idx7)
	_, flb, fub := freeIndices(ra.asset)
	// Find lambda and betaC bounds from the full bounds
	lamLB, lamUB := fullLB[2], fullUB[2]
	bcLB, bcUB := fullLB[7], fullUB[7]
	if ra.asset.BetaCBounds[0] > bcLB { bcLB = math.Min(ra.asset.BetaCBounds[0], bcUB-0.01) }
	if ra.asset.BetaCBounds[1] < bcUB && ra.asset.BetaCBounds[1] > bcLB { bcUB = ra.asset.BetaCBounds[1] }
	_ = flb; _ = fub

	var statsRows  []RollingStatsRow
	var paramsRows []RollingParamsRow
	var lastParams [8]float64 // warm-start: updated after each successful fit

	for _, asOf := range asOfDates {
		// Binary search for cutoff index
		cutIdx := sort.Search(len(ra.allDates), func(i int) bool {
			return ra.allDates[i].After(asOf)
		})
		if cutIdx < minWeeksForFit { continue }

		// Count NAV obs in this window
		navCnt := 0
		for _, v := range ra.allLogNav[:cutIdx] {
			if !math.IsNaN(v) { navCnt++ }
		}

		sr := RollingStatsRow{
			AsOfDate: asOf, WindowStart: ra.allDates[0],
			AssetID: ra.asset.Label, FundType: ra.asset.FundType,
			CalibNavCnt: navCnt, NWeeks: cutIdx,
		}
		pr := RollingParamsRow{
			AsOfDate: asOf, WindowStart: ra.allDates[0],
			AssetID: ra.asset.Label, FundType: ra.asset.FundType,
			CalibNavCnt: navCnt, CalibDays: cutIdx * 7,
			LambdaLo: lamLB, LambdaHi: lamUB,
			BetaCLo: bcLB, BetaCHi: bcUB,
			T0Est: ra.allDates[0], T1Est: asOf,
		}

		// ── OLS alpha and beta: fixed trailing window (OLSBetaWindowWeeks) ──
		olsStart := cutIdx - OLSBetaWindowWeeks
		if olsStart < 0 { olsStart = 0 }
		alphaOLS, betaOLS := Engine.Coeff.Estimate(ra.allRct[olsStart:cutIdx], ra.allRmt[olsStart:cutIdx])
		// Clamp beta to beta_bounds from mapping
		if ra.asset.BetaBounds[0] > 0 { betaOLS = math.Max(ra.asset.BetaBounds[0], betaOLS) }
		if ra.asset.BetaBounds[1] < 100 { betaOLS = math.Min(ra.asset.BetaBounds[1], betaOLS) }

		// MLE calibration: last CalibWindowWeeks weeks before as-of
		calibStart := cutIdx - CalibWindowWeeks
		if calibStart < 0 { calibStart = 0 }

		rctA   := ra.allRct[calibStart:cutIdx]
		rmtA   := ra.allRmt[calibStart:cutIdx]

		rawNav := ra.allLogNav[calibStart:cutIdx]
		T      := cutIdx - calibStart

		// Re-anchor logNav: base = first NAV within this calibration window
		// (critical for comparability — navBase must not shift between steps)
		var navBaseShift float64 // = log(NAV_window_start / NAV_original_base)
		for _, v := range rawNav {
			if !math.IsNaN(v) { navBaseShift = v; break }
		}
		logNav := make([]float64, T)
		for i, v := range rawNav {
			if math.IsNaN(v) { logNav[i] = math.NaN() } else { logNav[i] = v - navBaseShift }
		}

		// Recount NAV obs in calibration window
		navCnt = 0
		for _, v := range logNav { if !math.IsNaN(v) { navCnt++ } }
		sr.NNavObs = navCnt; sr.NWeeks = T
		sr.WindowStart = ra.allDates[calibStart]
		pr.WindowStart = ra.allDates[calibStart]
		pr.CalibDays   = T * 7
		pr.T0Est       = ra.allDates[calibStart]

		if navCnt < minNavObsForFit {
			sr.FlagWarmup = 1; pr.FlagWarmup = 1
			statsRows = append(statsRows, sr); paramsRows = append(paramsRows, pr)
			continue
		}

		yy := make([][2]float64, T)
		for t := 0; t < T; t++ { yy[t] = [2]float64{logNav[t], rctA[t]} }

		params, negLL := FitSSMWarm(ra.asset, yy, rmtA, rctA, alphaOLS, betaOLS, lastParams)
		if negLL >= 1e9 {
			sr.FlagWarmup = 1; pr.FlagWarmup = 1
			statsRows = append(statsRows, sr); paramsRows = append(paramsRows, pr)
			continue
		}
		lastParams = params // warm-start next window from this solution
		modelStates := RunModel(params, yy, rmtA, rctA)
		rStar  := modelStates[0]
		dates := ra.allDates[calibStart:cutIdx]

		// Vol/corr from last 104 weeks of filtered output
		volWin := BetaOLSWindowWeeks
		if volWin > T { volWin = T }
		rStarOut := rStar[T-volWin:]
		rmtOut   := rmtA[T-volWin:]
		rctOut   := rctA[T-volWin:]

		av := annVol(rStarOut); mv := annVol(rmtOut); pv := annVol(rctOut)

		eps := 1e-3
		degenerate := params[7] <= bcLB+eps

		sr.AnnVol = av; sr.ACF1 = acf1(rStarOut)
		sr.VaR95, sr.ES95 = varES(rStarOut, 0.05)
		sr.MktAnnVol = mv; sr.MktACF1 = acf1(rmtOut)
		sr.PrxAnnVol = pv; sr.PrxACF1 = acf1(rctOut)
		if mv > 0 { sr.VolRatioSSMToMkt = av / mv }
		if pv > 0 { sr.VolRatioSSMToPrx = av / pv }
		if mv > 0 { sr.VolRatioPrxToMkt = pv / mv }
		if !math.IsNaN(av) && av < 0.01 { sr.FlagLowSSMVol = 1 }
		if !math.IsNaN(sr.VolRatioSSMToMkt) && sr.VolRatioSSMToMkt < 0.3 { sr.FlagLowVolRatio = 1 }
		if degenerate { sr.FlagDegenerate = 1 }
		sr.CorrNavMkt = correlation(rStarOut, rmtOut)
		sr.CorrNavPrx = correlation(rStarOut, rctOut)
		sr.CorrPrxMkt = correlation(rctOut, rmtOut)
		sr.CorrGap    = math.Abs(sr.CorrNavMkt) - math.Abs(sr.CorrNavPrx)
		sr.Alpha = params[0]; sr.BetaOLS = params[1]; sr.BetaC = params[7]
		sr.Psi = params[6]; sr.Lambda = params[2]; sr.SigmaEta = params[3]
		sr.SigmaNav = params[4]; sr.Fc = params[5]; sr.FinalNLL = negLL

		beti := params[7]
		fittedOut := make([]float64, volWin)
		for i := 0; i < volWin; i++ { fittedOut[i] = beti*rStarOut[i] + params[6] }
		sr.CorrFittedPrx = correlation(fittedOut, rctOut)
		sr.RMSEFittedPrx = rmse(fittedOut, rctOut)
		// Compute sigmaT for diagnostics via active vol model
		diagSigmaT := Engine.Vol.Fit(rctA, rmtA, betaOLS)
		sr.StdInnovNav, sr.StdInnovPrx = innovStds(params, yy, rmtA, diagSigmaT)
		sr.KNavMedian, sr.KPrxMedian   = kalmanGainMedians(params, yy, rmtA, diagSigmaT)
		varRS := variance(rStarOut); varMkt := betaOLS * betaOLS * variance(rmtOut)
		if varRS > 0 {
			sr.ShareMktRStar  = math.Min(1, varMkt/varRS)
			sr.ShareIdioRStar = math.Max(0, 1-sr.ShareMktRStar)
		}

		// Daily interpolation stats
		daily := InterpolateDailyReturns(dates, rStar, params, ra.daily)
		ds := ComputeDailyStats(daily, DailyStatsWindowDays)
		sr.DailyNDays = ds.NDays
		sr.DailyAnnVol = ds.AnnVol; sr.DailyAnnVolMkt = ds.AnnVolMkt; sr.DailyAnnVolPrx = ds.AnnVolPrx
		sr.DailyCorrMkt = ds.CorrMkt; sr.DailyCorrPrx = ds.CorrPrx
		sr.DailyCorrPrxMkt = ds.CorrPrxMkt
		sr.DailyVolRatioMkt = ds.VolRatioToMkt; sr.DailyVolRatioPrx = ds.VolRatioToPrx

		epsBound := 1e-4
		if math.Abs(params[2]-lamLB) < epsBound { pr.FlagLambdaAtLo = 1 }
		if math.Abs(params[2]-lamUB) < epsBound { pr.FlagLambdaAtHi = 1 }
		if math.Abs(params[7]-bcLB) < epsBound { pr.FlagBetaCAtLo  = 1 }
		if math.Abs(params[7]-bcUB) < epsBound { pr.FlagBetaCAtHi  = 1 }
		pr.BoundHitsTotal = pr.FlagLambdaAtLo + pr.FlagLambdaAtHi + pr.FlagBetaCAtLo + pr.FlagBetaCAtHi
		pr.Alpha = params[0]; pr.BetaOLS = params[1]; pr.BetaC = params[7]
		pr.Psi = params[6]; pr.Lambda = params[2]; pr.SigmaEta = params[3]
		pr.SigmaNav = params[4]; pr.Fc = params[5]; pr.FinalNLL = negLL

		statsRows  = append(statsRows, sr)
		paramsRows = append(paramsRows, pr)
	}
	return statsRows, paramsRows
}

