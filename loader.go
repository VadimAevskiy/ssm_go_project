package main

import (
	"encoding/csv"
	"sort"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"time"
)

// ══════════════════════════════════════════════════════════════════════════════
// loader.go — Data loading: CSV parsing, return series construction,
//             NAV alignment, and parallel asset loading
// ══════════════════════════════════════════════════════════════════════════════

func LoadMappingTable(path string) ([]AssetMapping, error) {
	f, err := os.Open(path); if err != nil { return nil, err }
	defer f.Close()
	r := csv.NewReader(f)
	rows, err := r.ReadAll(); if err != nil { return nil, err }
	if len(rows) < 2 { return nil, fmt.Errorf("mapping table empty") }
	hdr := make(map[string]int)
	for i, h := range rows[0] { hdr[h] = i }
	parseBounds := func(s string) [2]float64 {
		var b [2]float64
		if json.Unmarshal([]byte(strings.TrimSpace(s)), &b) != nil { return [2]float64{0.001, 5.0} }
		return b
	}
	var out []AssetMapping
	for _, row := range rows[1:] {
		if len(row) < len(rows[0]) { continue }
		m := AssetMapping{
			Label: strings.TrimSpace(row[hdr["asset_label"]]),
			AssetName: strings.TrimSpace(row[hdr["asset_name"]]),
			Currency: strings.TrimSpace(row[hdr["currency"]]),
			BaseName: strings.TrimSpace(row[hdr["base_name"]]),
			Region: strings.TrimSpace(row[hdr["region"]]),
			ETPTicker: strings.TrimSpace(row[hdr["etp_ticker"]]),
			IndexTicker: strings.TrimSpace(row[hdr["broad_index_ticker"]]),
			FundType: strings.TrimSpace(row[hdr["fund_type"]]),
		}
		m.LambdaInit, _ = strconv.ParseFloat(strings.TrimSpace(row[hdr["lambda_init"]]), 64)
		m.AlphaInit, _  = strconv.ParseFloat(strings.TrimSpace(row[hdr["alpha_init"]]), 64)
		m.PsiInit, _    = strconv.ParseFloat(strings.TrimSpace(row[hdr["psi_init"]]), 64)
		m.BetaCBounds = parseBounds(row[hdr["beta_c_bounds"]])
		m.BetaBounds  = parseBounds(row[hdr["beta_bounds"]])
		out = append(out, m)
	}
	return out, nil
}

// LoadWideCSV loads a wide-format price CSV (Date, ticker1, ticker2, ...).
// Returns map[ticker]TimeSeries; missing values become NaN.
func LoadWideCSV(path string) (map[string]TimeSeries, error) {
	f, err := os.Open(path); if err != nil { return nil, err }
	defer f.Close()
	r := csv.NewReader(f)
	rows, err := r.ReadAll(); if err != nil { return nil, err }
	if len(rows) < 2 { return nil, fmt.Errorf("%s: no data rows", path) }
	header := rows[0]
	n := len(header) - 1
	allDates := make([]time.Time, 0, len(rows)-1)
	allVals := make([][]float64, n)
	for i := range allVals { allVals[i] = make([]float64, 0, len(rows)-1) }
	for _, row := range rows[1:] {
		if len(row) < len(header) { continue }
		d, err := parseDate(row[0]); if err != nil { continue }
		allDates = append(allDates, d)
		for i := 0; i < n; i++ {
			v, err := strconv.ParseFloat(strings.TrimSpace(row[i+1]), 64)
			if err != nil { v = math.NaN() }
			allVals[i] = append(allVals[i], v)
		}
	}
	out := make(map[string]TimeSeries, n)
	for i, ticker := range header[1:] {
		out[strings.TrimSpace(ticker)] = TimeSeries{Dates: allDates, Values: allVals[i]}
	}
	return out, nil
}

func parseDate(s string) (time.Time, error) {
	s = strings.TrimSpace(s)
	for _, layout := range []string{"2006-01-02", "01/02/2006", "2006/01/02", "1/2/2006", "2/1/2006"} {
		if t, err := time.ParseInLocation(layout, s, time.UTC); err == nil {
			return t, nil
		}
	}
	return time.Time{}, fmt.Errorf("cannot parse date %q", s)
}


// ─────────────────────────────────────────────────────────────────────────────
// Return grid construction from daily data
// ─────────────────────────────────────────────────────────────────────────────

// BuildDailyReturnSeries constructs a weekly log-return series from daily prices.
//
// The grid is built as:
//   1. Standard weekly dates (every 7 calendar days from the first date)
//   2. PLUS the NAV quarter-end dates (so they fall naturally in the grid)
//
// Returns for each date: log(P_t / P_{t-1_grid}) using actual daily prices.
// No row insertion needed — NAV dates are first-class grid points.
func BuildDailyReturnSeries(
	etpDaily, idxDaily TimeSeries,
	navDates []time.Time, navVals []float64,
) (
	dates []time.Time,
	rct []float64, // proxy (ETP) log-returns
	rmt []float64, // market (index) log-returns
	logNav []float64, // log(NAV/NAV_base), NaN except at NAV dates
	err error,
) {
	if len(etpDaily.Dates) == 0 || len(idxDaily.Dates) == 0 {
		return nil, nil, nil, nil, fmt.Errorf("empty price series")
	}

	etpMap := NewPriceMap(etpDaily)
	idxMap := NewPriceMap(idxDaily)

	// Determine data range
	dataStart := etpDaily.Dates[0]
	dataEnd := etpDaily.Dates[len(etpDaily.Dates)-1]
	for _, d := range idxDaily.Dates {
		if d.Before(dataStart) { dataStart = d }
		if d.After(dataEnd) { dataEnd = d }
	}

	// Build sorted set of grid dates: weekly Mondays + NAV quarter-ends
	gridSet := make(map[int64]time.Time)

	// Weekly: every 7 days from dataStart, anchored to Monday
	anchor := dataStart
	for anchor.Weekday() != time.Monday {
		anchor = anchor.AddDate(0, 0, 1)
	}
	for d := anchor; !d.After(dataEnd); d = d.AddDate(0, 0, 7) {
		gridSet[d.Unix()] = d
	}

	// Add NAV quarter-end dates
	for _, d := range navDates {
		gridSet[d.Unix()] = d
	}

	// Sort grid dates
	var grid []time.Time
	for _, d := range gridSet {
		grid = append(grid, d)
	}
	sort.Slice(grid, func(i, j int) bool { return grid[i].Before(grid[j]) })

	// Build NAV map
	navMap := make(map[int64]float64, len(navDates))
	for i, d := range navDates {
		navMap[d.Unix()] = navVals[i]
	}

	// For each consecutive grid pair, compute returns
	var navBase float64

	// Find first grid point where both prices are available
	firstValid := -1
	for i, d := range grid {
		_, hasETP := etpMap.PriceOnOrBefore(d, 5)
		_, hasIDX := idxMap.PriceOnOrBefore(d, 5)
		if hasETP && hasIDX {
			firstValid = i
			break
		}
	}
	if firstValid < 0 {
		return nil, nil, nil, nil, fmt.Errorf("no valid price data in date range")
	}

	// KEY FIX: navBase must be the FIRST NAV that lands on the return grid
	// (not navVals[0] which may predate the ETP data by decades).
	// Exactly mirrors the Python notebook: nav_base is set on the first
	// nav date that matches a weekly return date (within 7 days).
	// If navBase = NAV_1983 but ETP starts 2005, logNAV at the first grid
	// point = log(NAV_2005/NAV_1983) ≈ +4-9, completely breaking the SSM
	// (m_t initialises at 0 but first observation is +4 → huge innovation).
	for _, nv := range navVals {
		// find this NAV's index to get its date
		navBase = nv // will be overridden by first on-grid NAV below
		break
	}
	// Scan the grid to find the first NAV that actually appears on it
	for i := firstValid; i < len(grid); i++ {
		if nv, ok := navMap[grid[i].Unix()]; ok {
			navBase = nv
			break
		}
	}
	if navBase == 0 {
		return nil, nil, nil, nil, fmt.Errorf("no NAV base found on return grid")
	}

	for i := firstValid + 1; i < len(grid); i++ {
		d := grid[i]
		dPrev := grid[i-1]

		pETP, okE := etpMap.PriceOnOrBefore(d, 5)
		pETPprev, okEp := etpMap.PriceOnOrBefore(dPrev, 5)
		pIDX, okI := idxMap.PriceOnOrBefore(d, 5)
		pIDXprev, okIp := idxMap.PriceOnOrBefore(dPrev, 5)

		if !okE || !okEp || !okI || !okIp {
			continue
		}
		if pETPprev <= 0 || pIDXprev <= 0 {
			continue
		}

		rc := math.Log(pETP / pETPprev)
		rm := math.Log(pIDX / pIDXprev)

		var lnav float64 = math.NaN()
		if nv, ok := navMap[d.Unix()]; ok {
			lnav = math.Log(nv / navBase)
		}

		dates = append(dates, d)
		rct = append(rct, rc)
		rmt = append(rmt, rm)
		logNav = append(logNav, lnav)
	}

	if len(dates) < 52 {
		return nil, nil, nil, nil, fmt.Errorf("only %d return obs computed", len(dates))
	}

	navCnt := 0
	for _, v := range logNav {
		if !math.IsNaN(v) { navCnt++ }
	}
	if navCnt < 8 {
		return nil, nil, nil, nil, fmt.Errorf("only %d NAV obs in return grid", navCnt)
	}

	return dates, rct, rmt, logNav, nil
}

// ─────────────────────────────────────────────────────────────────────────────
// OLS beta
// ─────────────────────────────────────────────────────────────────────────────

// up to a specific cutoff date. Used by the rolling runner to re-anchor navBase
// per window without re-loading price files.
func BuildDailyReturnSeriesUpTo(
	etpMap, idxMap PriceMap,
	navDates []time.Time, navVals []float64,
	cutoff time.Time,
) (
	dates []time.Time,
	rct []float64,
	rmt []float64,
	logNav []float64,
	err error,
) {
	if len(navDates) == 0 {
		return nil, nil, nil, nil, fmt.Errorf("no NAV dates")
	}

	// Determine data start from first available price
	dataStart := navDates[0].AddDate(-2, 0, 0) // start looking 2 years before first NAV
	anchor := dataStart
	for anchor.Weekday() != time.Monday {
		anchor = anchor.AddDate(0, 0, 1)
	}

	// Build grid: weekly Mondays + NAV dates, up to cutoff
	gridSet := make(map[int64]time.Time)
	for d := anchor; !d.After(cutoff); d = d.AddDate(0, 0, 7) {
		gridSet[d.Unix()] = d
	}
	for _, d := range navDates {
		if !d.After(cutoff) {
			gridSet[d.Unix()] = d
		}
	}

	var grid []time.Time
	for _, d := range gridSet {
		grid = append(grid, d)
	}
	sort.Slice(grid, func(i, j int) bool { return grid[i].Before(grid[j]) })

	navMap := make(map[int64]float64, len(navDates))
	for i, d := range navDates {
		navMap[d.Unix()] = navVals[i]
	}

	// Find first valid grid point
	firstValid := -1
	for i, d := range grid {
		_, hasE := etpMap.PriceOnOrBefore(d, 5)
		_, hasI := idxMap.PriceOnOrBefore(d, 5)
		if hasE && hasI {
			firstValid = i
			break
		}
	}
	if firstValid < 0 {
		return nil, nil, nil, nil, fmt.Errorf("no valid prices in grid")
	}
	// KEY FIX: navBase = first NAV on the grid (not navVals[0] which may be decades earlier)
	var navBase float64
	for i := firstValid; i < len(grid); i++ {
		if nv, ok := navMap[grid[i].Unix()]; ok {
			navBase = nv
			break
		}
	}
	if navBase == 0 {
		return nil, nil, nil, nil, fmt.Errorf("no NAV found on return grid")
	}

	for i := firstValid + 1; i < len(grid); i++ {
		d := grid[i]
		dPrev := grid[i-1]

		pE, okE   := etpMap.PriceOnOrBefore(d, 5)
		pEp, okEp := etpMap.PriceOnOrBefore(dPrev, 5)
		pI, okI   := idxMap.PriceOnOrBefore(d, 5)
		pIp, okIp := idxMap.PriceOnOrBefore(dPrev, 5)

		if !okE || !okEp || !okI || !okIp || pEp <= 0 || pIp <= 0 {
			continue
		}

		var lnav float64 = math.NaN()
		if nv, ok := navMap[d.Unix()]; ok {
			lnav = math.Log(nv / navBase)
		}

		dates  = append(dates, d)
		rct    = append(rct, math.Log(pE/pEp))
		rmt    = append(rmt, math.Log(pI/pIp))
		logNav = append(logNav, lnav)
	}

	if len(dates) < 52 {
		return nil, nil, nil, nil, fmt.Errorf("only %d return obs", len(dates))
	}
	navCnt := 0
	for _, v := range logNav {
		if !math.IsNaN(v) { navCnt++ }
	}
	if navCnt < minNavObsForFit {
		return nil, nil, nil, nil, fmt.Errorf("only %d NAV obs", navCnt)
	}
	return dates, rct, rmt, logNav, nil
}


// ══════════════════════════════════════════════════════════════════════════════
// ssm.go
// ══════════════════════════════════════════════════════════════════════════════

// ─────────────────────────────────────────────────────────────────────────────
// BGG (2022) 3-state Kalman filter
// ─────────────────────────────────────────────────────────────────────────────



func loadAllAssets(mapping []AssetMapping, etpDaily, idxDaily, navPrices map[string]TimeSeries) []RawAsset {
	type res struct {
		ra  RawAsset
		err error
		idx int
	}
	ch := make(chan res, len(mapping))
	for i, asset := range mapping {
		i, asset := i, asset
		go func() {
			ra, err := loadRawAsset(asset, etpDaily, idxDaily, navPrices)
			ch <- res{ra, err, i}
		}()
	}
	results := make([]res, len(mapping))
	for range mapping { r := <-ch; results[r.idx] = r }
	var out []RawAsset
	for _, r := range results {
		if r.err != nil { fmt.Printf("  [SKIP] %-50s %v\n", trunc(r.ra.asset.Label,50), r.err); continue }
		out = append(out, r.ra)
	}
	return out
}

func loadRawAsset(asset AssetMapping, etpDaily, idxDaily, navPrices map[string]TimeSeries) (RawAsset, error) {
	etpTS, ok := etpDaily[asset.ETPTicker]
	if !ok { return RawAsset{}, fmt.Errorf("ETP %q not found", asset.ETPTicker) }
	idxTS, ok := idxDaily[asset.IndexTicker]
	if !ok { return RawAsset{}, fmt.Errorf("index %q not found", asset.IndexTicker) }
	navTS, ok := navPrices[asset.Label]
	if !ok { return RawAsset{}, fmt.Errorf("NAV %q not found", asset.Label) }

	var navDates []time.Time; var navVals []float64
	for i, v := range navTS.Values {
		if !math.IsNaN(v) { navDates = append(navDates, navTS.Dates[i]); navVals = append(navVals, v) }
	}
	if len(navVals) < 10 { return RawAsset{}, fmt.Errorf("only %d NAV obs", len(navVals)) }

	dates, rct, rmt, logNav, err := BuildDailyReturnSeries(etpTS, idxTS, navDates, navVals)
	if err != nil { return RawAsset{}, err }

	em := NewPriceMap(etpTS)
	im := NewPriceMap(idxTS)

	// Pre-compute daily grid + returns (used by interpolation)
	gridStart := etpTS.Dates[0]
	gridEnd := etpTS.Dates[len(etpTS.Dates)-1]
	if idxTS.Dates[0].Before(gridStart) { gridStart = idxTS.Dates[0] }
	if idxTS.Dates[len(idxTS.Dates)-1].After(gridEnd) { gridEnd = idxTS.Dates[len(idxTS.Dates)-1] }
	dc := BuildDailyCache(em, im, gridStart, gridEnd)

	return RawAsset{
		asset: asset, allDates: dates, allRct: rct, allRmt: rmt, allLogNav: logNav,
		navDates: navDates, navVals: navVals,
		etpMap: em, idxMap: im, daily: dc,
	}, nil
}

// ─────────────────────────────────────────────────────────────────────────────
// Fit SSM up to cutoff
// ─────────────────────────────────────────────────────────────────────────────
