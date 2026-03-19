package main

import (
	"math"
	"time"
)

// ══════════════════════════════════════════════════════════════════════════════
// types.go — All data structures used across the project
// ══════════════════════════════════════════════════════════════════════════════

// ─────────────────────────────────────────────────────────────────────────────
// Types
// ─────────────────────────────────────────────────────────────────────────────

type TimeSeries struct {
	Dates  []time.Time
	Values []float64
}

type AssetMapping struct {
	Label        string
	AssetName    string
	Currency     string
	BaseName     string
	Region       string
	ETPTicker    string
	IndexTicker  string
	FundType     string
	LambdaInit   float64
	AlphaInit    float64
	PsiInit      float64
	BetaCBounds  [2]float64
	BetaBounds   [2]float64
}

// ─────────────────────────────────────────────────────────────────────────────
// Daily price lookup helper
// ─────────────────────────────────────────────────────────────────────────────

// PriceMap is a fast date->price lookup built from a daily TimeSeries.
type PriceMap struct {
	m map[int64]float64
}

func NewPriceMap(ts TimeSeries) PriceMap {
	pm := PriceMap{m: make(map[int64]float64, len(ts.Dates))}
	for i, d := range ts.Dates {
		if !math.IsNaN(ts.Values[i]) {
			pm.m[d.Unix()] = ts.Values[i]
		}
	}
	return pm
}

// PriceOnOrBefore returns the last available price on or before d,
// looking back at most maxLookback calendar days.
func (pm PriceMap) PriceOnOrBefore(d time.Time, maxLookback int) (float64, bool) {
	for delta := 0; delta <= maxLookback; delta++ {
		t := d.AddDate(0, 0, -delta)
		if v, ok := pm.m[t.Unix()]; ok {
			return v, true
		}
	}
	return 0, false
}

// ─────────────────────────────────────────────────────────────────────────────
// BGG (2022) 3-state Kalman filter
// ─────────────────────────────────────────────────────────────────────────────

type KalmanResult struct {
	NegLogLik float64
	States    [3][]float64
}

// RunKalman runs the forward Kalman filter.

// Used when UseRTSSmoother == true.
// ─────────────────────────────────────────────────────────────────────────────

// RTSResult holds the smoothed states (shape [3][T]).
type RTSResult struct {
	States [3][]float64
}

// RunRTS runs the full forward Kalman filter, stores all intermediate
// quantities, then applies the RTS backward smoother.



// ══════════════════════════════════════════════════════════════════════════════
// output.go
// ══════════════════════════════════════════════════════════════════════════════

type AssetSummary struct {
	Label       string
	ETPTicker   string
	IndexTicker string
	Dates     []time.Time
	RStar     []float64
	STrend    []float64
	MSmooth   []float64
	RProxy    []float64
	RMarket   []float64
	LogNav    []float64
	Params    [8]float64
	BetaOLS   float64
	NegLogLik float64
	T         int
	NavObs    int
	// Daily interpolation (full history, stats from trailing DailyStatsWindowDays)
	Daily      DailyInterpResult
	DailyStats DailyStats
}

// ══════════════════════════════════════════════════════════════════════════════
// ─────────────────────────────────────────────────────────────────────────────
// Row types for rolling output
// ─────────────────────────────────────────────────────────────────────────────

type RollingStatsRow struct {
	AsOfDate    time.Time
	WindowStart time.Time
	AssetID     string
	FundType    string
	FlagWarmup  int
	CalibNavCnt int
	NWeeks      int
	NNavObs     int
	AnnVol      float64
	ACF1        float64
	VaR95       float64
	ES95        float64
	MktAnnVol   float64
	MktACF1     float64
	PrxAnnVol   float64
	PrxACF1     float64
	VolRatioSSMToMkt float64
	VolRatioSSMToPrx float64
	VolRatioPrxToMkt float64
	FlagLowSSMVol    int
	FlagLowVolRatio  int
	CorrNavMkt  float64
	CorrNavPrx  float64
	CorrPrxMkt  float64
	CorrGap     float64
	Alpha       float64
	BetaOLS     float64
	BetaC       float64
	Psi         float64
	Lambda      float64
	SigmaEta    float64
	SigmaNav    float64
	Fc          float64
	FinalNLL    float64
	CorrFittedPrx float64
	RMSEFittedPrx float64
	StdInnovNav   float64
	StdInnovPrx   float64
	KNavMedian    float64
	KPrxMedian    float64
	ShareMktRStar   float64
	ShareIdioRStar  float64
	FlagDegenerate  int // 1 if beta_c at lower bound → proxy carries zero weight
	// Daily interpolation stats (trailing DailyStatsWindowDays, annualised √252)
	DailyNDays        int
	DailyAnnVol       float64
	DailyAnnVolMkt    float64
	DailyAnnVolPrx    float64
	DailyCorrMkt      float64
	DailyCorrPrx      float64
	DailyCorrPrxMkt   float64
	DailyVolRatioMkt  float64
	DailyVolRatioPrx  float64
}

type RollingParamsRow struct {
	AsOfDate    time.Time
	WindowStart time.Time
	AssetID     string
	FundType    string
	FlagWarmup  int
	CalibNavCnt int
	Alpha    float64; BetaOLS  float64; BetaC    float64
	Psi      float64; Lambda   float64; SigmaEta float64
	SigmaNav float64; Fc       float64
	LambdaLo float64; LambdaHi float64
	BetaCLo  float64; BetaCHi  float64
	FlagLambdaAtLo int; FlagLambdaAtHi int
	FlagBetaCAtLo  int; FlagBetaCAtHi  int
	BoundHitsTotal int
	FinalNLL   float64
	CalibDays  int
	T0Est time.Time; T1Est time.Time
}

// ─────────────────────────────────────────────────────────────────────────────
// Raw asset data (loaded once, sliced per rolling window)
// ─────────────────────────────────────────────────────────────────────────────

type RawAsset struct {
	asset     AssetMapping
	allDates  []time.Time
	allRct    []float64
	allRmt    []float64
	allLogNav []float64
	navDates  []time.Time
	navVals   []float64
	etpMap    PriceMap
	idxMap    PriceMap
	daily     DailyCache // pre-computed daily grid + returns (built once)
}

// DailyCache holds a pre-computed daily business-day grid with market/proxy
// returns. Built once per asset, reused across all rolling windows.
type DailyCache struct {
	Grid     []time.Time        // full Mon-Fri grid
	RMkt     []float64          // daily market log-returns
	RPrx     []float64          // daily proxy log-returns
	DateIdx  map[int64]int      // date → grid index lookup
}

// BuildDailyCache pre-computes the daily grid and returns for an asset.
func BuildDailyCache(etpMap, idxMap PriceMap, minDate, maxDate time.Time) DailyCache {
	var grid []time.Time
	for d := minDate; !d.After(maxDate); d = d.AddDate(0, 0, 1) {
		wd := d.Weekday()
		if wd != time.Saturday && wd != time.Sunday {
			grid = append(grid, d)
		}
	}
	nD := len(grid)
	rMkt := make([]float64, nD)
	rPrx := make([]float64, nD)

	// Pre-fetch prices at each grid date (direct lookup, no backward walk)
	mktP := make([]float64, nD)
	prxP := make([]float64, nD)
	mktOk := make([]bool, nD)
	prxOk := make([]bool, nD)
	for i, d := range grid {
		if v, ok := idxMap.m[d.Unix()]; ok {
			mktP[i] = v; mktOk[i] = true
		}
		if v, ok := etpMap.m[d.Unix()]; ok {
			prxP[i] = v; prxOk[i] = true
		}
	}

	for i := 1; i < nD; i++ {
		if mktOk[i] && mktOk[i-1] && mktP[i-1] > 0 {
			rMkt[i] = math.Log(mktP[i] / mktP[i-1])
		}
		if prxOk[i] && prxOk[i-1] && prxP[i-1] > 0 {
			rPrx[i] = math.Log(prxP[i] / prxP[i-1])
		}
	}

	idx := make(map[int64]int, nD)
	for i, d := range grid {
		idx[d.Unix()] = i
	}
	return DailyCache{Grid: grid, RMkt: rMkt, RPrx: rPrx, DateIdx: idx}
}

