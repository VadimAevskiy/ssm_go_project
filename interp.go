package main

import (
	"fmt"
	"math"
	"time"
)

// ══════════════════════════════════════════════════════════════════════════════
// interp.go — Daily interpolation of weekly SSM returns
//
// MODE "proxy" (default):
//   r*_d = r*_w / N  +  c × (r_proxy,d − mean_proxy)
//   Flat split + proxy texture with vol-matching c.
//
// MODE "model" (Chow-Lin multi-indicator):
//   Step 1: Estimate weekly regression from trailing 104 weeks:
//     r*_w = w0 + w_mkt × r_market,w + w_prx × r_proxy,w + ε_w
//   Step 2: For each segment (N days):
//     preliminary_d = w0/N + w_mkt × r_market,d + w_prx × r_proxy,d
//     residual_w = r*_w − Σ preliminary_d
//     r*_d = preliminary_d + residual_w / N
//
//   The regression coefficients from weekly data naturally preserve
//   both volatility and correlation structure at daily frequency.
//   No separate vol-matching parameter needed.
//   Based on: Chow & Lin (1971) with multiple indicators and ρ=0.
//
// Both modes preserve Σ r*_d = r*_w exactly.
// ══════════════════════════════════════════════════════════════════════════════

type DailyInterpResult struct {
	Dates       []time.Time
	RStar       []float64
	WeeklyRStar []float64
	RMarket     []float64
	RProxy      []float64
}

func InterpolateDailyReturns(
	weeklyDates []time.Time,
	weeklyRStar []float64,
	params [8]float64,
	dc DailyCache,
) DailyInterpResult {

	T := len(weeklyDates)
	if T < 2 || len(weeklyRStar) < T || len(dc.Grid) < 2 {
		return DailyInterpResult{}
	}

	nD := len(dc.Grid)

	// ── Init ─────────────────────────────────────────────────────────
	dailyRStar := make([]float64, nD)
	weeklyCol := make([]float64, nD)
	for i := range dailyRStar {
		dailyRStar[i] = math.NaN()
		weeklyCol[i] = math.NaN()
	}

	// ── Map weekly dates to daily grid ───────────────────────────────
	anchors := make([]int, T)
	for w, wd := range weeklyDates {
		if idx, ok := dc.DateIdx[wd.Unix()]; ok {
			anchors[w] = idx
		} else {
			for delta := 1; delta <= 5; delta++ {
				if idx, ok := dc.DateIdx[wd.AddDate(0, 0, -delta).Unix()]; ok {
					anchors[w] = idx; break
				}
			}
		}
		weeklyCol[anchors[w]] = weeklyRStar[w]
	}

	// ── Dispatch to mode ─────────────────────────────────────────────
	if InterpMode == "model" {
		interpModel(T, weeklyRStar, anchors, dc, dailyRStar)
	} else {
		interpProxy(T, weeklyRStar, anchors, dc, dailyRStar)
	}

	// ── Verify ───────────────────────────────────────────────────────
	mismatches := 0
	for w := 1; w < T; w++ {
		a0, a1 := anchors[w-1], anchors[w]
		if a1 <= a0 { continue }
		var segSum float64
		for i := a0 + 1; i <= a1; i++ { segSum += dailyRStar[i] }
		diff := math.Abs(segSum - weeklyRStar[w])
		if diff > 1e-10 {
			mismatches++
			if mismatches <= 3 {
				fmt.Printf("  [FAIL] segment w=%d: sum=%.12f weekly=%.12f diff=%.2e\n",
					w, segSum, weeklyRStar[w], diff)
			}
		}
	}
	if mismatches > 0 {
		fmt.Printf("  [FAIL] %d segment sum mismatches!\n", mismatches)
	}

	s := anchors[0] + 1
	return DailyInterpResult{
		Dates:       dc.Grid[s:],
		RStar:       dailyRStar[s:],
		WeeklyRStar: weeklyCol[s:],
		RMarket:     dc.RMkt[s:],
		RProxy:      dc.RPrx[s:],
	}
}

// ─────────────────────────────────────────────────────────────────────────────
// MODE "proxy": flat split + vol-matched proxy texture
// ─────────────────────────────────────────────────────────────────────────────

func interpProxy(T int, weeklyRStar []float64, anchors []int, dc DailyCache, dailyRStar []float64) {
	// Vol-matching scale c
	nTrail := T; if nTrail > 104 { nTrail = 104 }
	trailStart := T - nTrail

	wkVals := make([]float64, 0, nTrail)
	var allPDev []float64
	for w := trailStart + 1; w < T; w++ {
		wkVals = append(wkVals, weeklyRStar[w])
		a0, a1 := anchors[w-1], anchors[w]
		segLen := a1 - a0
		if segLen < 1 { continue }
		var sp float64
		for i := a0 + 1; i <= a1; i++ { sp += dc.RPrx[i] }
		mp := sp / float64(segLen)
		for i := a0 + 1; i <= a1; i++ {
			allPDev = append(allPDev, dc.RPrx[i]-mp)
		}
	}

	wkVar := variance(wkVals)
	pdVar := variance(allPDev)
	c := 0.0
	if pdVar > 1e-20 && wkVar > 1e-20 && len(allPDev) > 0 {
		avgN := float64(len(allPDev)) / float64(len(wkVals))
		if avgN < 1 { avgN = 5 }
		target := wkVar * 52.0 / 252.0
		flat := wkVar / (avgN * avgN)
		cSq := (target - flat) / pdVar
		if cSq > 0 { c = math.Sqrt(cSq) }
	}

	// Distribute
	for w := 1; w < T; w++ {
		a0, a1 := anchors[w-1], anchors[w]
		segLen := a1 - a0
		if segLen < 1 { continue }
		fN := float64(segLen)

		var sp float64
		for i := a0 + 1; i <= a1; i++ { sp += dc.RPrx[i] }
		mp := sp / fN
		flat := weeklyRStar[w] / fN

		var sumCheck float64
		for i := a0 + 1; i <= a1; i++ {
			dailyRStar[i] = flat + c*(dc.RPrx[i]-mp)
			sumCheck += dailyRStar[i]
		}
		dailyRStar[a1] += weeklyRStar[w] - sumCheck
	}
}

// ─────────────────────────────────────────────────────────────────────────────
// MODE "model": Chow-Lin multi-indicator (market + proxy)
//
// Regression at weekly frequency:
//   r*_w = w0 + w_mkt × r_market,w + w_prx × r_proxy,w + ε_w
//
// Applied at daily frequency:
//   preliminary_d = w0/N + w_mkt × r_market,d + w_prx × r_proxy,d
//   residual_w = r*_w − Σ preliminary_d
//   r*_d = preliminary_d + residual_w / N
//
// The regression coefficients preserve correlation structure because
// they capture the exact linear relationship between r* and the
// indicators at weekly frequency. Log-return additivity ensures the
// same relationship holds when applied at daily frequency.
// ─────────────────────────────────────────────────────────────────────────────

func interpModel(T int, weeklyRStar []float64, anchors []int, dc DailyCache, dailyRStar []float64) {
	// Step 1: Build weekly indicator sums for regression
	nTrail := T; if nTrail > 104 { nTrail = 104 }
	trailStart := T - nTrail

	type weekObs struct{ rs, mk, px float64 }
	var obs []weekObs
	for w := trailStart + 1; w < T; w++ {
		a0, a1 := anchors[w-1], anchors[w]
		if a1 <= a0 { continue }
		var sm, sp float64
		for i := a0 + 1; i <= a1; i++ {
			sm += dc.RMkt[i]
			sp += dc.RPrx[i]
		}
		obs = append(obs, weekObs{weeklyRStar[w], sm, sp})
	}

	if len(obs) < 10 {
		// Fallback to proxy mode
		interpProxy(T, weeklyRStar, anchors, dc, dailyRStar)
		return
	}

	// Step 2: OLS regression r*_w = w0 + w_mkt × mkt_w + w_prx × prx_w
	n := float64(len(obs))
	var sy, sm, sp, smm, spp, smp, sym, syp float64
	for _, o := range obs {
		sy += o.rs; sm += o.mk; sp += o.px
		smm += o.mk * o.mk; spp += o.px * o.px; smp += o.mk * o.px
		sym += o.rs * o.mk; syp += o.rs * o.px
	}

	// Center variables for numerical stability
	my := sy / n; mm := sm / n; mp := sp / n

	var cMM, cPP, cMP, cYM, cYP float64
	for _, o := range obs {
		dm := o.mk - mm; dp := o.px - mp; dy := o.rs - my
		cMM += dm * dm; cPP += dp * dp; cMP += dm * dp
		cYM += dy * dm; cYP += dy * dp
	}

	// Solve 2×2 system: [cMM cMP] [wMkt]   [cYM]
	//                    [cMP cPP] [wPrx] = [cYP]
	det := cMM*cPP - cMP*cMP
	wMkt := 0.0
	wPrx := 0.0
	w0 := my

	if math.Abs(det) > 1e-30 {
		wMkt = (cPP*cYM - cMP*cYP) / det
		wPrx = (cMM*cYP - cMP*cYM) / det
		w0 = my - wMkt*mm - wPrx*mp
	}

	// Step 3: Apply at daily frequency
	for w := 1; w < T; w++ {
		a0, a1 := anchors[w-1], anchors[w]
		segLen := a1 - a0
		if segLen < 1 { continue }
		fN := float64(segLen)

		// Preliminary daily values
		prelim := make([]float64, segLen)
		var sumPrelim float64
		j := 0
		for i := a0 + 1; i <= a1; i++ {
			prelim[j] = w0/fN + wMkt*dc.RMkt[i] + wPrx*dc.RPrx[i]
			sumPrelim += prelim[j]
			j++
		}

		// Residual: what the regression didn't explain
		residW := weeklyRStar[w] - sumPrelim

		// Distribute residual uniformly
		j = 0
		for i := a0 + 1; i <= a1; i++ {
			dailyRStar[i] = prelim[j] + residW/fN
			j++
		}
	}
}

// ─────────────────────────────────────────────────────────────────────────────
// Daily statistics (annualised with √252)
// ─────────────────────────────────────────────────────────────────────────────

func annVolDaily(r []float64) float64 {
	if len(r) < 2 { return math.NaN() }
	var sum, sum2, n float64
	for _, v := range r {
		if math.IsNaN(v) { continue }
		sum += v; sum2 += v * v; n++
	}
	if n < 2 { return math.NaN() }
	m := sum / n
	vari := (sum2/n - m*m) * n / (n - 1)
	if vari < 0 { vari = 0 }
	return math.Sqrt(vari) * math.Sqrt(252)
}

type DailyStats struct {
	NDays         int
	AnnVol        float64
	AnnVolMkt     float64
	AnnVolPrx     float64
	CorrMkt       float64
	CorrPrx       float64
	CorrPrxMkt    float64
	VolRatioToMkt float64
	VolRatioToPrx float64
}

func ComputeDailyStats(d DailyInterpResult, nDays int) DailyStats {
	total := len(d.RStar)
	if total < 10 { return DailyStats{} }
	start := 0
	if total > nDays { start = total - nDays }
	var rs, rm, rp []float64
	for i := start; i < total; i++ {
		if !math.IsNaN(d.RStar[i]) {
			rs = append(rs, d.RStar[i])
			rm = append(rm, d.RMarket[i])
			rp = append(rp, d.RProxy[i])
		}
	}
	ds := DailyStats{NDays: len(rs)}
	if ds.NDays < 10 { return ds }
	ds.AnnVol = annVolDaily(rs)
	ds.AnnVolMkt = annVolDaily(rm)
	ds.AnnVolPrx = annVolDaily(rp)
	ds.CorrMkt = correlation(rs, rm)
	ds.CorrPrx = correlation(rs, rp)
	ds.CorrPrxMkt = correlation(rp, rm)
	if ds.AnnVolMkt > 0 { ds.VolRatioToMkt = ds.AnnVol / ds.AnnVolMkt }
	if ds.AnnVolPrx > 0 { ds.VolRatioToPrx = ds.AnnVol / ds.AnnVolPrx }
	return ds
}
