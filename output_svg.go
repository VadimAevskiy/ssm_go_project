package main

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// ══════════════════════════════════════════════════════════════════════════════
// output_svg.go — SVG chart generators for per-asset and aggregate plots
// ══════════════════════════════════════════════════════════════════════════════

func WritePerAssetCharts(outDir string, rows []RollingStatsRow) error {
	if err := os.MkdirAll(outDir, 0o755); err != nil { return err }

	// Group by asset
	byAsset := make(map[string][]RollingStatsRow)
	for _, r := range rows { byAsset[r.AssetID] = append(byAsset[r.AssetID], r) }

	for assetID, assetRows := range byAsset {
		// Sort by date
		sort.Slice(assetRows, func(i, j int) bool { return assetRows[i].AsOfDate.Before(assetRows[j].AsOfDate) })

		// Filter warmup
		var active []RollingStatsRow
		for _, r := range assetRows { if r.FlagWarmup == 0 { active = append(active, r) } }
		if len(active) < 3 { continue }

		dates := make([]time.Time, len(active))
		annVolS  := make([]float64, len(active))
		mktVolS  := make([]float64, len(active))
		prxVolS  := make([]float64, len(active))
		betaOLSS := make([]float64, len(active))
		betaCS   := make([]float64, len(active))
		lambdaS  := make([]float64, len(active))
		alphaS   := make([]float64, len(active))

		for i, r := range active {
			dates[i]    = r.AsOfDate
			annVolS[i]  = r.AnnVol
			mktVolS[i]  = r.MktAnnVol
			prxVolS[i]  = r.PrxAnnVol
			betaOLSS[i] = r.BetaOLS
			betaCS[i]   = r.BetaC
			lambdaS[i]  = r.Lambda
			alphaS[i]   = r.Alpha
		}

		slug := sanitize(assetID)

		// Vol chart
		svgLineChart(
			filepath.Join(outDir, "asset_"+slug+"_vol.svg"),
			assetID+" | rolling annualized volatility",
			"Annualized vol", "AS-OF date",
			[]string{"SSM r* vol", "Market vol", "Proxy vol"},
			[]string{"#1f77b4", "#ff7f0e", "#2ca02c"},
			dates, [][]float64{annVolS, mktVolS, prxVolS},
		)

		// Betas + lambda + alpha chart (three panels)
		writeAssetBetaLambdaAlphaSVG(
			filepath.Join(outDir, "asset_"+slug+"_betas.svg"),
			assetID+" | rolling SSM parameters",
			dates, betaOLSS, betaCS, lambdaS, alphaS,
		)
	}
	return nil
}

func writeAssetBetaLambdaAlphaSVG(path, title string, dates []time.Time, betaOLS, betaC, lambda, alpha []float64) error {
	const W, H = 1100, 580
	const pX, pW = 80, 840
	const p1Y, p1H = 40, 140
	const p2Y, p2H = 210, 140
	const p3Y, p3H = 380, 140

	if len(dates) == 0 { return nil }
	xMin := dates[0]; xMax := dates[len(dates)-1]
	xSpan := xMax.Sub(xMin).Seconds()
	if xSpan <= 0 { return nil }

	toX := func(d time.Time) float64 { return float64(pX) + float64(pW)*d.Sub(xMin).Seconds()/xSpan }

	yRng := func(vals ...[]float64) (float64, float64) {
		lo, hi := math.Inf(1), math.Inf(-1)
		for _, s := range vals { for _, v := range s { if !math.IsNaN(v) && !math.IsInf(v, 0) { if v < lo { lo = v }; if v > hi { hi = v } } } }
		if math.IsInf(lo, 1) { return 0, 1 }
		pad := (hi - lo) * 0.1; if pad == 0 { pad = 0.05 }
		return lo - pad, hi + pad
	}
	toY := func(v, lo, hi float64, pY, pH int) float64 {
		return float64(pY+pH) - float64(pH)*(v-lo)/(hi-lo)
	}
	mkPath := func(vals []float64, lo, hi float64, pY, pH int) string {
		var sb strings.Builder; first := true
		for i, d := range dates {
			v := vals[i]; if math.IsNaN(v) || math.IsInf(v, 0) { first = true; continue }
			x := toX(d); y := toY(v, lo, hi, pY, pH)
			if first { fmt.Fprintf(&sb, "M%.1f,%.1f", x, y); first = false } else { fmt.Fprintf(&sb, "L%.1f,%.1f", x, y) }
		}
		return sb.String()
	}

	var sb strings.Builder
	fmt.Fprintf(&sb, `<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" font-family="Arial,sans-serif">`, W, H)
	fmt.Fprintf(&sb, "\n<rect width=\"%d\" height=\"%d\" fill=\"white\"/>", W, H)
	fmt.Fprintf(&sb, "\n<text x=\"%d\" y=\"22\" font-size=\"13\" font-weight=\"bold\" text-anchor=\"middle\">%s</text>", W/2, title)

	writeP := func(seriesVals [][]float64, labels, colors []string, pY, pH int, yLabel string, isBottom bool) {
		lo, hi := yRng(seriesVals...)
		fmt.Fprintf(&sb, "\n<text x=\"18\" y=\"%d\" font-size=\"10\" text-anchor=\"middle\" transform=\"rotate(-90,18,%d)\">%s</text>", pY+pH/2, pY+pH/2, yLabel)
		fmt.Fprintf(&sb, "\n<rect x=\"%d\" y=\"%d\" width=\"%d\" height=\"%d\" fill=\"none\" stroke=\"#ccc\" stroke-width=\"1\"/>", pX, pY, pW, pH)
		fmt.Fprintf(&sb, "\n<defs><clipPath id=\"cp%d\"><rect x=\"%d\" y=\"%d\" width=\"%d\" height=\"%d\"/></clipPath></defs>", pY, pX, pY, pW, pH)
		for i := 0; i <= 3; i++ {
			v := lo + float64(i)*(hi-lo)/3; yt := toY(v, lo, hi, pY, pH)
			fmt.Fprintf(&sb, "\n<line x1=\"%d\" y1=\"%.1f\" x2=\"%d\" y2=\"%.1f\" stroke=\"#eee\" stroke-width=\"1\"/>", pX, yt, pX+pW, yt)
			fmt.Fprintf(&sb, "\n<text x=\"%d\" y=\"%.1f\" font-size=\"9\" text-anchor=\"end\" dominant-baseline=\"middle\">%.4f</text>", pX-3, yt, v)
		}
		startYear := xMin.Year(); if xMin.Month() > 1 { startYear++ }
		for yr := startYear; yr <= xMax.Year(); yr++ {
			xt := toX(time.Date(yr, 1, 1, 0, 0, 0, 0, time.UTC))
			if xt < float64(pX) || xt > float64(pX+pW) { continue }
			fmt.Fprintf(&sb, "\n<line x1=\"%.1f\" y1=\"%d\" x2=\"%.1f\" y2=\"%d\" stroke=\"#eee\" stroke-width=\"1\"/>", xt, pY, xt, pY+pH)
			if isBottom { fmt.Fprintf(&sb, "\n<text x=\"%.1f\" y=\"%d\" font-size=\"9\" text-anchor=\"middle\">%d</text>", xt, pY+pH+12, yr) }
		}
		for si, s := range seriesVals {
			p := mkPath(s, lo, hi, pY, pH); if p == "" { continue }
			fmt.Fprintf(&sb, "\n<path d=\"%s\" fill=\"none\" stroke=\"%s\" stroke-width=\"1.5\" clip-path=\"url(#cp%d)\"/>", p, colors[si], pY)
		}
		lx := pX + pW + 8
		for si, label := range labels {
			ly := pY + 12 + si*16
			fmt.Fprintf(&sb, "\n<line x1=\"%d\" y1=\"%d\" x2=\"%d\" y2=\"%d\" stroke=\"%s\" stroke-width=\"2\"/>", lx, ly, lx+14, ly, colors[si])
			fmt.Fprintf(&sb, "<text x=\"%d\" y=\"%d\" font-size=\"9\" dominant-baseline=\"middle\">%s</text>", lx+17, ly, label)
		}
	}

	writeP([][]float64{betaOLS, betaC}, []string{"β_OLS market", "β_c proxy"}, []string{"#1f77b4", "#2ca02c"}, p1Y, p1H, "Beta", false)
	writeP([][]float64{lambda}, []string{"λ smoothing"}, []string{"#d62728"}, p2Y, p2H, "Lambda", false)
	writeP([][]float64{alpha}, []string{"α (OLS intercept)"}, []string{"#9467bd"}, p3Y, p3H, "Alpha (weekly)", true)
	fmt.Fprintf(&sb, "\n<text x=\"%d\" y=\"%d\" font-size=\"10\" text-anchor=\"middle\">AS-OF date</text>", pX+pW/2, H-3)
	sb.WriteString("\n</svg>")
	return os.WriteFile(path, []byte(sb.String()), 0o644)
}

// ─────────────────────────────────────────────────────────────────────────────
// AGGREGATE charts — median + mean + IQR shaded band
// ─────────────────────────────────────────────────────────────────────────────


func aggregateByDate(rows []RollingStatsRow, extract func(RollingStatsRow) float64) (
	dates []time.Time, medians, means, q1s, q3s []float64,
) {
	byDate := make(map[time.Time][]float64)
	for _, r := range rows {
		if r.FlagWarmup == 1 { continue }
		v := extract(r)
		if !math.IsNaN(v) && !math.IsInf(v, 0) && v > 0 {
			byDate[r.AsOfDate] = append(byDate[r.AsOfDate], v)
		}
	}
	for d := range byDate { dates = append(dates, d) }
	sort.Slice(dates, func(i, j int) bool { return dates[i].Before(dates[j]) })
	for _, d := range dates {
		s := byDate[d]
		medians = append(medians, median(s))
		means   = append(means, mean(s))
		q1s     = append(q1s, quantile(s, 0.25))
		q3s     = append(q3s, quantile(s, 0.75))
	}
	return
}

func WriteRollingVolSVG(path string, rows []RollingStatsRow) error {
	dates, med, mn, q1, q3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.AnnVol })
	_, mktMed, mktMn, mktQ1, mktQ3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.MktAnnVol })
	_, prxMed, prxMn, prxQ1, prxQ3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.PrxAnnVol })
	if len(dates) == 0 { return nil }
	return svgBandChart(path,
		"Rolling annualized volatility — cross-asset median ± IQR",
		"Annualized vol", "AS-OF date",
		[]string{"SSM r* vol", "Market vol", "Proxy vol"},
		[]string{"#1f77b4", "#ff7f0e", "#2ca02c"},
		dates,
		[][]float64{med, mktMed, prxMed},
		[][]float64{mn, mktMn, prxMn},
		[][]float64{q1, mktQ1, prxQ1},
		[][]float64{q3, mktQ3, prxQ3},
	)
}

func WriteRollingBetaLambdaSVG(path string, rows []RollingStatsRow) error {
	dates, betaMed, betaMn, betaQ1, betaQ3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.BetaOLS })
	_, betaCMed, betaCMn, betaCQ1, betaCQ3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.BetaC })
	_, lamMed, lamMn, lamQ1, lamQ3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.Lambda })
	_, alphMed, alphMn, alphQ1, alphQ3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.Alpha })
	if len(dates) == 0 { return nil }

	// Three-panel SVG
	const W, H = 1100, 820
	const pX, pW = 80, 840
	const p1Y, p1H = 40, 200; const p2Y, p2H = 280, 200; const p3Y, p3H = 520, 200

	xMin := dates[0]; xMax := dates[len(dates)-1]
	xSpan := xMax.Sub(xMin).Seconds()
	if xSpan <= 0 { return nil }
	toX := func(d time.Time) float64 { return float64(pX) + float64(pW)*d.Sub(xMin).Seconds()/xSpan }

	var sb strings.Builder
	fmt.Fprintf(&sb, `<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" font-family="Arial,sans-serif">`, W, H)
	fmt.Fprintf(&sb, "\n<rect width=\"%d\" height=\"%d\" fill=\"white\"/>", W, H)

	writeAggPanel := func(title string,
		allMed, allMn, allQ1, allQ3 [][]float64,
		labels, colors []string, pY, pH int) {

		// Collect all values for y range
		var allVals []float64
		for _, s := range allMed { allVals = append(allVals, s...) }
		for _, s := range allQ3  { allVals = append(allVals, s...) }
		lo, hi := rangeWithPad(allVals, 0.05)

		toY := func(v float64) float64 { return float64(pY+pH) - float64(pH)*(v-lo)/(hi-lo) }

		fmt.Fprintf(&sb, "\n<text x=\"%d\" y=\"%d\" font-size=\"12\" font-weight=\"bold\" text-anchor=\"middle\">%s</text>", pX+pW/2, pY-6, title)
		fmt.Fprintf(&sb, "\n<rect x=\"%d\" y=\"%d\" width=\"%d\" height=\"%d\" fill=\"none\" stroke=\"#ccc\" stroke-width=\"1\"/>", pX, pY, pW, pH)
		fmt.Fprintf(&sb, "\n<defs><clipPath id=\"acp%d\"><rect x=\"%d\" y=\"%d\" width=\"%d\" height=\"%d\"/></clipPath></defs>", pY, pX, pY, pW, pH)
		for i := 0; i <= 4; i++ {
			v := lo + float64(i)*(hi-lo)/4; yt := toY(v)
			fmt.Fprintf(&sb, "\n<line x1=\"%d\" y1=\"%.1f\" x2=\"%d\" y2=\"%.1f\" stroke=\"#eee\" stroke-width=\"1\"/>", pX, yt, pX+pW, yt)
			fmt.Fprintf(&sb, "\n<text x=\"%d\" y=\"%.1f\" font-size=\"9\" text-anchor=\"end\" dominant-baseline=\"middle\">%.3f</text>", pX-3, yt, v)
		}
		startYear := xMin.Year(); if xMin.Month() > 1 { startYear++ }
		for yr := startYear; yr <= xMax.Year(); yr++ {
			xt := toX(time.Date(yr, 1, 1, 0, 0, 0, 0, time.UTC))
			if xt < float64(pX) || xt > float64(pX+pW) { continue }
			fmt.Fprintf(&sb, "\n<line x1=\"%.1f\" y1=\"%d\" x2=\"%.1f\" y2=\"%d\" stroke=\"#eee\" stroke-width=\"1\"/>", xt, pY, xt, pY+pH)
			if pY == p3Y { fmt.Fprintf(&sb, "\n<text x=\"%.1f\" y=\"%d\" font-size=\"9\" text-anchor=\"middle\">%d</text>", xt, pY+pH+13, yr) }
		}

		for si := range allMed {
			color := colors[si]
			r, g, b := hexToRGB(color)
			// IQR shaded band
			var bandSB strings.Builder
			first := true
			for i, d := range dates {
				if i >= len(allQ3[si]) { break }
				v := allQ3[si][i]; if math.IsNaN(v) { first = true; continue }
				x := toX(d); y := toY(v)
				if first { fmt.Fprintf(&bandSB, "M%.1f,%.1f", x, y); first = false } else { fmt.Fprintf(&bandSB, "L%.1f,%.1f", x, y) }
			}
			for i := len(dates) - 1; i >= 0; i-- {
				if i >= len(allQ1[si]) { continue }
				v := allQ1[si][i]; if math.IsNaN(v) { continue }
				fmt.Fprintf(&bandSB, "L%.1f,%.1f", toX(dates[i]), toY(v))
			}
			bandSB.WriteString("Z")
			fmt.Fprintf(&sb, "\n<path d=\"%s\" fill=\"rgba(%d,%d,%d,0.15)\" clip-path=\"url(#acp%d)\"/>", bandSB.String(), r, g, b, pY)

			// Mean line (dashed)
			var meanSB strings.Builder; mFirst := true
			for i, d := range dates {
				if i >= len(allMn[si]) { break }
				v := allMn[si][i]; if math.IsNaN(v) || math.IsInf(v, 0) { mFirst = true; continue }
				x := toX(d); y := toY(v)
				if mFirst { fmt.Fprintf(&meanSB, "M%.1f,%.1f", x, y); mFirst = false } else { fmt.Fprintf(&meanSB, "L%.1f,%.1f", x, y) }
			}
			fmt.Fprintf(&sb, "\n<path d=\"%s\" fill=\"none\" stroke=\"%s\" stroke-width=\"1\" stroke-dasharray=\"4,3\" clip-path=\"url(#acp%d)\"/>", meanSB.String(), color, pY)

			// Median line (solid)
			var medSB strings.Builder; medFirst := true
			for i, d := range dates {
				if i >= len(allMed[si]) { break }
				v := allMed[si][i]; if math.IsNaN(v) || math.IsInf(v, 0) { medFirst = true; continue }
				x := toX(d); y := toY(v)
				if medFirst { fmt.Fprintf(&medSB, "M%.1f,%.1f", x, y); medFirst = false } else { fmt.Fprintf(&medSB, "L%.1f,%.1f", x, y) }
			}
			fmt.Fprintf(&sb, "\n<path d=\"%s\" fill=\"none\" stroke=\"%s\" stroke-width=\"2\" clip-path=\"url(#acp%d)\"/>", medSB.String(), color, pY)
		}

		lx := pX + pW + 8
		for si, label := range labels {
			ly := pY + 12 + si*22
			color := colors[si]; r, g, b := hexToRGB(color)
			fmt.Fprintf(&sb, "\n<rect x=\"%d\" y=\"%d\" width=\"14\" height=\"10\" fill=\"rgba(%d,%d,%d,0.2)\"/>", lx, ly-5, r, g, b)
			fmt.Fprintf(&sb, "\n<line x1=\"%d\" y1=\"%d\" x2=\"%d\" y2=\"%d\" stroke=\"%s\" stroke-width=\"2\"/>", lx, ly, lx+14, ly, color)
			fmt.Fprintf(&sb, "<text x=\"%d\" y=\"%d\" font-size=\"9\" dominant-baseline=\"middle\">%s</text>", lx+17, ly, label)
		}
		fmt.Fprintf(&sb, "\n<text x=\"%d\" y=\"%d\" font-size=\"8\" fill=\"#888\">solid=median  dashed=mean  band=IQR</text>", lx, pY+pH-5)
	}

	writeAggPanel("β_OLS (market) and β_c (proxy sensitivity) — cross-asset",
		[][]float64{betaMed, betaCMed}, [][]float64{betaMn, betaCMn},
		[][]float64{betaQ1, betaCQ1},   [][]float64{betaQ3, betaCQ3},
		[]string{"β_OLS market", "β_c proxy"}, []string{"#1f77b4", "#2ca02c"}, p1Y, p1H)
	writeAggPanel("λ (smoothing coefficient) — cross-asset",
		[][]float64{lamMed}, [][]float64{lamMn},
		[][]float64{lamQ1},   [][]float64{lamQ3},
		[]string{"λ smoothing"}, []string{"#d62728"}, p2Y, p2H)
	writeAggPanel("α (OLS intercept, weekly) — cross-asset",
		[][]float64{alphMed}, [][]float64{alphMn},
		[][]float64{alphQ1},   [][]float64{alphQ3},
		[]string{"α OLS"}, []string{"#9467bd"}, p3Y, p3H)

	fmt.Fprintf(&sb, "\n<text x=\"%d\" y=\"%d\" font-size=\"10\" text-anchor=\"middle\">AS-OF date</text>", pX+pW/2, H-3)
	sb.WriteString("\n</svg>")
	return os.WriteFile(path, []byte(sb.String()), 0o644)
}

// ─────────────────────────────────────────────────────────────────────────────
// CORRELATION DYNAMICS — mean ± std over time
// ─────────────────────────────────────────────────────────────────────────────

func WriteRollingCorrDynamicsSVG(path string, rows []RollingStatsRow) error {
	dates, cmMed, cmMn, cmQ1, cmQ3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.CorrNavMkt })
	_, cpMed, cpMn, cpQ1, cpQ3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.CorrNavPrx })
	_, cpmMed, cpmMn, cpmQ1, cpmQ3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.CorrPrxMkt })
	if len(dates) == 0 { return nil }
	return svgBandChart(path,
		"Rolling correlations (weekly) — cross-asset median ± IQR",
		"Correlation", "AS-OF date",
		[]string{"corr(r*,Mkt)", "corr(r*,Prx)", "corr(Prx,Mkt)"},
		[]string{"#1f77b4", "#2ca02c", "#d62728"},
		dates,
		[][]float64{cmMed, cpMed, cpmMed},
		[][]float64{cmMn, cpMn, cpmMn},
		[][]float64{cmQ1, cpQ1, cpmQ1},
		[][]float64{cmQ3, cpQ3, cpmQ3},
	)
}

// ─────────────────────────────────────────────────────────────────────────────
// CORRELATION HEATMAP
// ─────────────────────────────────────────────────────────────────────────────

func WriteCorrelationHeatmapSVG(path string, rows []RollingStatsRow) error {
	var lastDate time.Time
	for _, r := range rows {
		if r.FlagWarmup == 0 && r.AsOfDate.After(lastDate) { lastDate = r.AsOfDate }
	}
	if lastDate.IsZero() { return nil }

	type entry struct {
		label, fundType string
		wkCm, wkCp, wkCpm float64
		dyCm, dyCp, dyCpm float64
	}
	var entries []entry
	for _, r := range rows {
		if r.AsOfDate != lastDate || r.FlagWarmup == 1 { continue }
		entries = append(entries, entry{r.AssetID, r.FundType,
			r.CorrNavMkt, r.CorrNavPrx, r.CorrPrxMkt,
			r.DailyCorrMkt, r.DailyCorrPrx, r.DailyCorrPrxMkt})
	}
	if len(entries) == 0 { return nil }
	sort.Slice(entries, func(i, j int) bool {
		if entries[i].fundType != entries[j].fundType { return entries[i].fundType < entries[j].fundType }
		return entries[i].label < entries[j].label
	})

	colW := 72; labelW := 250; gap := 20
	blockW := 3 * colW // 3 columns per block
	w := labelW + blockW + gap + blockW + 20
	rowH := 20; headerH := 60
	statsRows := 5 // avg, median, min, max, std
	statsGap := 6
	h := headerH + len(entries)*rowH + statsGap + statsRows*rowH + 10

	var sb strings.Builder
	fmt.Fprintf(&sb, `<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" font-family="Arial,sans-serif">`, w, h)
	fmt.Fprintf(&sb, "\n<rect width=\"%d\" height=\"%d\" fill=\"white\"/>", w, h)
	fmt.Fprintf(&sb, "\n<text x=\"%d\" y=\"18\" font-size=\"12\" font-weight=\"bold\" text-anchor=\"middle\">Correlation Heatmap — as of %s</text>", w/2, lastDate.Format("2006-01-02"))

	// Block headers
	wkX := labelW; dyX := labelW + blockW + gap
	fmt.Fprintf(&sb, "\n<text x=\"%d\" y=\"32\" font-size=\"10\" font-weight=\"bold\" text-anchor=\"middle\">WEEKLY (√52)</text>", wkX+blockW/2)
	fmt.Fprintf(&sb, "\n<text x=\"%d\" y=\"32\" font-size=\"10\" font-weight=\"bold\" text-anchor=\"middle\">DAILY (√252)</text>", dyX+blockW/2)

	// Column headers
	cols := []string{"r*,MKT", "r*,PRX", "PRX,MKT"}
	for ci, c := range cols {
		fmt.Fprintf(&sb, "\n<text x=\"%d\" y=\"50\" font-size=\"8\" text-anchor=\"middle\">%s</text>", wkX+ci*colW+colW/2, c)
		fmt.Fprintf(&sb, "\n<text x=\"%d\" y=\"50\" font-size=\"8\" text-anchor=\"middle\">%s</text>", dyX+ci*colW+colW/2, c)
	}

	// Collect column values for stats
	colVals := [6][]float64{} // wkCm, wkCp, wkCpm, dyCm, dyCp, dyCpm
	for _, e := range entries {
		vs := [6]float64{e.wkCm, e.wkCp, e.wkCpm, e.dyCm, e.dyCp, e.dyCpm}
		for ci, v := range vs {
			if !math.IsNaN(v) { colVals[ci] = append(colVals[ci], v) }
		}
	}

	for i, e := range entries {
		y := headerH + i*rowH; cy := y + rowH/2
		label := e.label; if len(label) > 38 { label = label[:38] }
		fmt.Fprintf(&sb, "\n<text x=\"3\" y=\"%d\" font-size=\"7\" dominant-baseline=\"middle\">%s</text>", cy, label)
		// Weekly block
		heatCell(&sb, wkX+0*colW, y, colW, rowH, e.wkCm)
		heatCell(&sb, wkX+1*colW, y, colW, rowH, e.wkCp)
		heatCell(&sb, wkX+2*colW, y, colW, rowH, e.wkCpm)
		// Daily block
		heatCell(&sb, dyX+0*colW, y, colW, rowH, e.dyCm)
		heatCell(&sb, dyX+1*colW, y, colW, rowH, e.dyCp)
		heatCell(&sb, dyX+2*colW, y, colW, rowH, e.dyCpm)
	}

	// Summary statistics rows
	statsY := headerH + len(entries)*rowH + statsGap
	// Separator line
	fmt.Fprintf(&sb, "\n<line x1=\"%d\" y1=\"%d\" x2=\"%d\" y2=\"%d\" stroke=\"#333\" stroke-width=\"1.5\"/>",
		labelW, statsY-2, labelW+blockW+gap+blockW, statsY-2)

	type statFn struct {
		label string
		fn    func([]float64) float64
	}
	statFns := []statFn{
		{"Average", mean},
		{"Median", median},
		{"Min", func(s []float64) float64 { if len(s)==0{return math.NaN()}; v:=s[0]; for _,x:=range s{if x<v{v=x}}; return v }},
		{"Max", func(s []float64) float64 { if len(s)==0{return math.NaN()}; v:=s[0]; for _,x:=range s{if x>v{v=x}}; return v }},
		{"Std Dev", stddev},
	}

	for si, sf := range statFns {
		y := statsY + si*rowH; cy := y + rowH/2
		fmt.Fprintf(&sb, "\n<text x=\"3\" y=\"%d\" font-size=\"7\" font-weight=\"bold\" dominant-baseline=\"middle\">%s</text>", cy, sf.label)
		xPositions := [6]int{
			wkX + 0*colW, wkX + 1*colW, wkX + 2*colW,
			dyX + 0*colW, dyX + 1*colW, dyX + 2*colW,
		}
		for ci := 0; ci < 6; ci++ {
			val := sf.fn(colVals[ci])
			statCell(&sb, xPositions[ci], y, colW, rowH, val)
		}
	}

	sb.WriteString("\n</svg>")
	return os.WriteFile(path, []byte(sb.String()), 0o644)
}

func heatCell(sb *strings.Builder, x, y, w, h int, val float64) {
	if math.IsNaN(val) {
		fmt.Fprintf(sb, "\n<rect x=\"%d\" y=\"%d\" width=\"%d\" height=\"%d\" fill=\"#f0f0f0\" stroke=\"#ddd\" stroke-width=\"0.5\"/>", x, y, w, h)
		fmt.Fprintf(sb, "<text x=\"%d\" y=\"%d\" font-size=\"9\" text-anchor=\"middle\" dominant-baseline=\"middle\">N/A</text>", x+w/2, y+h/2)
		return
	}
	t := math.Max(-1, math.Min(1, val))
	var r, g, b int
	if t >= 0 { r = 255; g = int(255*(1-t)); b = int(255*(1-t)) } else { r = int(255*(1+t)); g = int(255*(1+t)); b = 255 }
	tc := "#000"; if 0.299*float64(r)+0.587*float64(g)+0.114*float64(b) < 128 { tc = "#fff" }
	fmt.Fprintf(sb, "\n<rect x=\"%d\" y=\"%d\" width=\"%d\" height=\"%d\" fill=\"rgb(%d,%d,%d)\" stroke=\"#ddd\" stroke-width=\"0.5\"/>", x, y, w, h, r, g, b)
	fmt.Fprintf(sb, "<text x=\"%d\" y=\"%d\" font-size=\"9\" text-anchor=\"middle\" dominant-baseline=\"middle\" fill=\"%s\">%.2f</text>", x+w/2, y+h/2, tc, val)
}

func statCell(sb *strings.Builder, x, y, w, h int, val float64) {
	if math.IsNaN(val) {
		fmt.Fprintf(sb, "\n<rect x=\"%d\" y=\"%d\" width=\"%d\" height=\"%d\" fill=\"#e8e8e8\" stroke=\"#bbb\" stroke-width=\"0.5\"/>", x, y, w, h)
		return
	}
	fmt.Fprintf(sb, "\n<rect x=\"%d\" y=\"%d\" width=\"%d\" height=\"%d\" fill=\"#e8e8e8\" stroke=\"#bbb\" stroke-width=\"0.5\"/>", x, y, w, h)
	fmt.Fprintf(sb, "<text x=\"%d\" y=\"%d\" font-size=\"8\" font-weight=\"bold\" text-anchor=\"middle\" dominant-baseline=\"middle\">%.3f</text>", x+w/2, y+h/2, val)
}

// volCell renders a volatility cell with green intensity proportional to value.
// Designed for annualised vol in range [0, ~0.50]. Darker green = higher vol.
func volCell(sb *strings.Builder, x, y, w, h int, val float64) {
	if math.IsNaN(val) {
		fmt.Fprintf(sb, "\n<rect x=\"%d\" y=\"%d\" width=\"%d\" height=\"%d\" fill=\"#f0f0f0\" stroke=\"#ddd\" stroke-width=\"0.5\"/>", x, y, w, h)
		fmt.Fprintf(sb, "<text x=\"%d\" y=\"%d\" font-size=\"8\" text-anchor=\"middle\" dominant-baseline=\"middle\">N/A</text>", x+w/2, y+h/2)
		return
	}
	t := math.Max(0, math.Min(1, val/0.40)) // normalise: 0% → white, 40% → full color
	r := int(255 * (1 - 0.7*t))
	g := int(255 * (1 - 0.2*t))
	b := int(255 * (1 - 0.8*t))
	tc := "#000"
	if 0.299*float64(r)+0.587*float64(g)+0.114*float64(b) < 128 {
		tc = "#fff"
	}
	fmt.Fprintf(sb, "\n<rect x=\"%d\" y=\"%d\" width=\"%d\" height=\"%d\" fill=\"rgb(%d,%d,%d)\" stroke=\"#ddd\" stroke-width=\"0.5\"/>", x, y, w, h, r, g, b)
	fmt.Fprintf(sb, "<text x=\"%d\" y=\"%d\" font-size=\"8\" text-anchor=\"middle\" dominant-baseline=\"middle\" fill=\"%s\">%.1f%%</text>", x+w/2, y+h/2, tc, val*100)
}

// ─────────────────────────────────────────────────────────────────────────────
// VOLATILITY HEATMAP — all assets at last date, weekly + daily
// ─────────────────────────────────────────────────────────────────────────────

func WriteVolatilityHeatmapSVG(path string, rows []RollingStatsRow) error {
	var lastDate time.Time
	for _, r := range rows {
		if r.FlagWarmup == 0 && r.AsOfDate.After(lastDate) {
			lastDate = r.AsOfDate
		}
	}
	if lastDate.IsZero() {
		return nil
	}

	type entry struct {
		label, fundType                    string
		wkSSM, wkMkt, wkPrx               float64
		dySSM, dyMkt, dyPrx               float64
	}
	var entries []entry
	for _, r := range rows {
		if r.AsOfDate != lastDate || r.FlagWarmup == 1 {
			continue
		}
		entries = append(entries, entry{r.AssetID, r.FundType,
			r.AnnVol, r.MktAnnVol, r.PrxAnnVol,
			r.DailyAnnVol, r.DailyAnnVolMkt, r.DailyAnnVolPrx})
	}
	if len(entries) == 0 {
		return nil
	}
	sort.Slice(entries, func(i, j int) bool {
		if entries[i].fundType != entries[j].fundType {
			return entries[i].fundType < entries[j].fundType
		}
		return entries[i].label < entries[j].label
	})

	colW := 72
	labelW := 250
	gap := 20
	blockW := 3 * colW
	w := labelW + blockW + gap + blockW + 20
	rowH := 20
	headerH := 60
	statsRows := 5
	statsGap := 6
	h := headerH + len(entries)*rowH + statsGap + statsRows*rowH + 10

	var sb strings.Builder
	fmt.Fprintf(&sb, `<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" font-family="Arial,sans-serif">`, w, h)
	fmt.Fprintf(&sb, "\n<rect width=\"%d\" height=\"%d\" fill=\"white\"/>", w, h)
	fmt.Fprintf(&sb, "\n<text x=\"%d\" y=\"18\" font-size=\"12\" font-weight=\"bold\" text-anchor=\"middle\">Volatility Heatmap — as of %s</text>", w/2, lastDate.Format("2006-01-02"))

	wkX := labelW
	dyX := labelW + blockW + gap
	fmt.Fprintf(&sb, "\n<text x=\"%d\" y=\"32\" font-size=\"10\" font-weight=\"bold\" text-anchor=\"middle\">WEEKLY (√52)</text>", wkX+blockW/2)
	fmt.Fprintf(&sb, "\n<text x=\"%d\" y=\"32\" font-size=\"10\" font-weight=\"bold\" text-anchor=\"middle\">DAILY (√252)</text>", dyX+blockW/2)

	cols := []string{"r* SSM", "Market", "Proxy"}
	for ci, c := range cols {
		fmt.Fprintf(&sb, "\n<text x=\"%d\" y=\"50\" font-size=\"8\" text-anchor=\"middle\">%s</text>", wkX+ci*colW+colW/2, c)
		fmt.Fprintf(&sb, "\n<text x=\"%d\" y=\"50\" font-size=\"8\" text-anchor=\"middle\">%s</text>", dyX+ci*colW+colW/2, c)
	}

	// Collect column values for stats
	colVals := [6][]float64{}
	for _, e := range entries {
		vs := [6]float64{e.wkSSM, e.wkMkt, e.wkPrx, e.dySSM, e.dyMkt, e.dyPrx}
		for ci, v := range vs {
			if !math.IsNaN(v) {
				colVals[ci] = append(colVals[ci], v)
			}
		}
	}

	for i, e := range entries {
		y := headerH + i*rowH
		cy := y + rowH/2
		label := e.label
		if len(label) > 38 {
			label = label[:38]
		}
		fmt.Fprintf(&sb, "\n<text x=\"3\" y=\"%d\" font-size=\"7\" dominant-baseline=\"middle\">%s</text>", cy, label)
		volCell(&sb, wkX+0*colW, y, colW, rowH, e.wkSSM)
		volCell(&sb, wkX+1*colW, y, colW, rowH, e.wkMkt)
		volCell(&sb, wkX+2*colW, y, colW, rowH, e.wkPrx)
		volCell(&sb, dyX+0*colW, y, colW, rowH, e.dySSM)
		volCell(&sb, dyX+1*colW, y, colW, rowH, e.dyMkt)
		volCell(&sb, dyX+2*colW, y, colW, rowH, e.dyPrx)
	}

	// Summary statistics
	statsY := headerH + len(entries)*rowH + statsGap
	fmt.Fprintf(&sb, "\n<line x1=\"%d\" y1=\"%d\" x2=\"%d\" y2=\"%d\" stroke=\"#333\" stroke-width=\"1.5\"/>",
		labelW, statsY-2, labelW+blockW+gap+blockW, statsY-2)

	type statFn struct {
		label string
		fn    func([]float64) float64
	}
	statFns := []statFn{
		{"Average", mean},
		{"Median", median},
		{"Min", func(s []float64) float64 {
			if len(s) == 0 { return math.NaN() }
			v := s[0]; for _, x := range s { if x < v { v = x } }; return v
		}},
		{"Max", func(s []float64) float64 {
			if len(s) == 0 { return math.NaN() }
			v := s[0]; for _, x := range s { if x > v { v = x } }; return v
		}},
		{"Std Dev", stddev},
	}

	xPositions := [6]int{
		wkX + 0*colW, wkX + 1*colW, wkX + 2*colW,
		dyX + 0*colW, dyX + 1*colW, dyX + 2*colW,
	}
	for si, sf := range statFns {
		y := statsY + si*rowH
		cy := y + rowH/2
		fmt.Fprintf(&sb, "\n<text x=\"3\" y=\"%d\" font-size=\"7\" font-weight=\"bold\" dominant-baseline=\"middle\">%s</text>", cy, sf.label)
		for ci := 0; ci < 6; ci++ {
			val := sf.fn(colVals[ci])
			statCell(&sb, xPositions[ci], y, colW, rowH, val)
		}
	}

	sb.WriteString("\n</svg>")
	return os.WriteFile(path, []byte(sb.String()), 0o644)
}

// ─────────────────────────────────────────────────────────────────────────────
// SVG helpers
// ─────────────────────────────────────────────────────────────────────────────


func svgLineChart(path, title, yLabel, xLabel string, labels, colors []string, dates []time.Time, series [][]float64) error {
	if len(dates) == 0 { return nil }
	var allY []float64
	for _, s := range series { for _, v := range s { if !math.IsNaN(v) && !math.IsInf(v, 0) { allY = append(allY, v) } } }
	if len(allY) == 0 { return nil }
	lo, hi := rangeWithPad(allY, 0.08)

	const pX, pY, pW, pH = 80, 40, 840, 330
	const W, H = 1100, 420
	xMin := dates[0]; xMax := dates[len(dates)-1]
	xSpan := xMax.Sub(xMin).Seconds(); if xSpan <= 0 { return nil }
	toX := func(d time.Time) float64 { return float64(pX) + float64(pW)*d.Sub(xMin).Seconds()/xSpan }
	toY := func(v float64) float64   { return float64(pY+pH) - float64(pH)*(v-lo)/(hi-lo) }

	var sb strings.Builder
	fmt.Fprintf(&sb, `<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" font-family="Arial,sans-serif">`, W, H)
	fmt.Fprintf(&sb, "\n<rect width=\"%d\" height=\"%d\" fill=\"white\"/>", W, H)
	fmt.Fprintf(&sb, "\n<text x=\"%d\" y=\"20\" font-size=\"13\" font-weight=\"bold\" text-anchor=\"middle\">%s</text>", W/2, title)
	fmt.Fprintf(&sb, "\n<text x=\"15\" y=\"%d\" font-size=\"10\" text-anchor=\"middle\" transform=\"rotate(-90,15,%d)\">%s</text>", H/2, H/2, yLabel)
	fmt.Fprintf(&sb, "\n<rect x=\"%d\" y=\"%d\" width=\"%d\" height=\"%d\" fill=\"none\" stroke=\"#ccc\" stroke-width=\"1\"/>", pX, pY, pW, pH)
	fmt.Fprintf(&sb, "\n<defs><clipPath id=\"pa\"><rect x=\"%d\" y=\"%d\" width=\"%d\" height=\"%d\"/></clipPath></defs>", pX, pY, pW, pH)
	startYear := xMin.Year(); if xMin.Month() > 1 { startYear++ }
	for yr := startYear; yr <= xMax.Year(); yr++ {
		xt := toX(time.Date(yr, 1, 1, 0, 0, 0, 0, time.UTC))
		if xt < float64(pX) || xt > float64(pX+pW) { continue }
		fmt.Fprintf(&sb, "\n<line x1=\"%.1f\" y1=\"%d\" x2=\"%.1f\" y2=\"%d\" stroke=\"#eee\" stroke-width=\"1\"/>", xt, pY, xt, pY+pH)
		fmt.Fprintf(&sb, "\n<text x=\"%.1f\" y=\"%d\" font-size=\"9\" text-anchor=\"middle\">%d</text>", xt, pY+pH+13, yr)
	}
	for i := 0; i <= 5; i++ {
		v := lo + float64(i)*(hi-lo)/5; yt := toY(v)
		fmt.Fprintf(&sb, "\n<line x1=\"%d\" y1=\"%.1f\" x2=\"%d\" y2=\"%.1f\" stroke=\"#eee\" stroke-width=\"1\"/>", pX, yt, pX+pW, yt)
		fmt.Fprintf(&sb, "\n<text x=\"%d\" y=\"%.1f\" font-size=\"9\" text-anchor=\"end\" dominant-baseline=\"middle\">%.3f</text>", pX-3, yt, v)
	}
	for si, s := range series {
		if len(s) != len(dates) { continue }
		var pathSB strings.Builder; first := true
		for i, d := range dates {
			v := s[i]; if math.IsNaN(v) || math.IsInf(v, 0) { first = true; continue }
			x := toX(d); y := toY(v)
			if first { fmt.Fprintf(&pathSB, "M%.1f,%.1f", x, y); first = false } else { fmt.Fprintf(&pathSB, "L%.1f,%.1f", x, y) }
		}
		fmt.Fprintf(&sb, "\n<path d=\"%s\" fill=\"none\" stroke=\"%s\" stroke-width=\"1.8\" clip-path=\"url(#pa)\"/>", pathSB.String(), colors[si%len(colors)])
	}
	lx := pX + pW + 8
	for si, label := range labels {
		ly := pY + 14 + si*18
		fmt.Fprintf(&sb, "\n<line x1=\"%d\" y1=\"%d\" x2=\"%d\" y2=\"%d\" stroke=\"%s\" stroke-width=\"2\"/>", lx, ly, lx+14, ly, colors[si%len(colors)])
		fmt.Fprintf(&sb, "<text x=\"%d\" y=\"%d\" font-size=\"9\" dominant-baseline=\"middle\">%s</text>", lx+17, ly, label)
	}
	fmt.Fprintf(&sb, "\n<text x=\"%d\" y=\"%d\" font-size=\"10\" text-anchor=\"middle\">%s</text>", pX+pW/2, H-3, xLabel)
	sb.WriteString("\n</svg>")
	return os.WriteFile(path, []byte(sb.String()), 0o644)
}


func svgBandChart(path, title, yLabel, xLabel string, labels, colors []string,
	dates []time.Time,
	medians, means, q1s, q3s [][]float64) error {
	if len(dates) == 0 { return nil }
	var allY []float64
	for _, s := range medians { allY = append(allY, s...) }
	for _, s := range q3s     { allY = append(allY, s...) }
	for _, s := range q1s     { allY = append(allY, s...) }
	if len(allY) == 0 { return nil }
	lo, hi := rangeWithPad(allY, 0.08)

	const pX, pY, pW, pH = 80, 40, 840, 330
	const W, H = 1100, 420
	xMin := dates[0]; xMax := dates[len(dates)-1]
	xSpan := xMax.Sub(xMin).Seconds(); if xSpan <= 0 { return nil }
	toX := func(d time.Time) float64 { return float64(pX) + float64(pW)*d.Sub(xMin).Seconds()/xSpan }
	toY := func(v float64) float64   { return float64(pY+pH) - float64(pH)*(v-lo)/(hi-lo) }

	var sb strings.Builder
	fmt.Fprintf(&sb, `<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" font-family="Arial,sans-serif">`, W, H)
	fmt.Fprintf(&sb, "\n<rect width=\"%d\" height=\"%d\" fill=\"white\"/>", W, H)
	fmt.Fprintf(&sb, "\n<text x=\"%d\" y=\"20\" font-size=\"13\" font-weight=\"bold\" text-anchor=\"middle\">%s</text>", W/2, title)
	fmt.Fprintf(&sb, "\n<text x=\"15\" y=\"%d\" font-size=\"10\" text-anchor=\"middle\" transform=\"rotate(-90,15,%d)\">%s</text>", H/2, H/2, yLabel)
	fmt.Fprintf(&sb, "\n<rect x=\"%d\" y=\"%d\" width=\"%d\" height=\"%d\" fill=\"none\" stroke=\"#ccc\" stroke-width=\"1\"/>", pX, pY, pW, pH)
	fmt.Fprintf(&sb, "\n<defs><clipPath id=\"bc\"><rect x=\"%d\" y=\"%d\" width=\"%d\" height=\"%d\"/></clipPath></defs>", pX, pY, pW, pH)
	startYear := xMin.Year(); if xMin.Month() > 1 { startYear++ }
	for yr := startYear; yr <= xMax.Year(); yr++ {
		xt := toX(time.Date(yr, 1, 1, 0, 0, 0, 0, time.UTC))
		if xt < float64(pX) || xt > float64(pX+pW) { continue }
		fmt.Fprintf(&sb, "\n<line x1=\"%.1f\" y1=\"%d\" x2=\"%.1f\" y2=\"%d\" stroke=\"#eee\" stroke-width=\"1\"/>", xt, pY, xt, pY+pH)
		fmt.Fprintf(&sb, "\n<text x=\"%.1f\" y=\"%d\" font-size=\"9\" text-anchor=\"middle\">%d</text>", xt, pY+pH+13, yr)
	}
	for i := 0; i <= 5; i++ {
		v := lo + float64(i)*(hi-lo)/5; yt := toY(v)
		fmt.Fprintf(&sb, "\n<line x1=\"%d\" y1=\"%.1f\" x2=\"%d\" y2=\"%.1f\" stroke=\"#eee\" stroke-width=\"1\"/>", pX, yt, pX+pW, yt)
		fmt.Fprintf(&sb, "\n<text x=\"%d\" y=\"%.1f\" font-size=\"9\" text-anchor=\"end\" dominant-baseline=\"middle\">%.3f</text>", pX-3, yt, v)
	}

	for si := range medians {
		color := colors[si%len(colors)]
		r, g, b := hexToRGB(color)
		// Band
		var bandSB strings.Builder; first := true
		for i, d := range dates {
			if i >= len(q3s[si]) { break }
			v := q3s[si][i]; if math.IsNaN(v) { first = true; continue }
			if first { fmt.Fprintf(&bandSB, "M%.1f,%.1f", toX(d), toY(v)); first = false } else { fmt.Fprintf(&bandSB, "L%.1f,%.1f", toX(d), toY(v)) }
		}
		for i := len(dates) - 1; i >= 0; i-- {
			if i >= len(q1s[si]) { continue }
			v := q1s[si][i]; if math.IsNaN(v) { continue }
			fmt.Fprintf(&bandSB, "L%.1f,%.1f", toX(dates[i]), toY(v))
		}
		bandSB.WriteString("Z")
		fmt.Fprintf(&sb, "\n<path d=\"%s\" fill=\"rgba(%d,%d,%d,0.15)\" clip-path=\"url(#bc)\"/>", bandSB.String(), r, g, b)
		// Mean dashed
		var mnSB strings.Builder; mf := true
		for i, d := range dates {
			if i >= len(means[si]) { break }
			v := means[si][i]; if math.IsNaN(v) || math.IsInf(v, 0) { mf = true; continue }
			if mf { fmt.Fprintf(&mnSB, "M%.1f,%.1f", toX(d), toY(v)); mf = false } else { fmt.Fprintf(&mnSB, "L%.1f,%.1f", toX(d), toY(v)) }
		}
		fmt.Fprintf(&sb, "\n<path d=\"%s\" fill=\"none\" stroke=\"%s\" stroke-width=\"1\" stroke-dasharray=\"4,3\" clip-path=\"url(#bc)\"/>", mnSB.String(), color)
		// Median solid
		var medSB strings.Builder; mdf := true
		for i, d := range dates {
			if i >= len(medians[si]) { break }
			v := medians[si][i]; if math.IsNaN(v) || math.IsInf(v, 0) { mdf = true; continue }
			if mdf { fmt.Fprintf(&medSB, "M%.1f,%.1f", toX(d), toY(v)); mdf = false } else { fmt.Fprintf(&medSB, "L%.1f,%.1f", toX(d), toY(v)) }
		}
		fmt.Fprintf(&sb, "\n<path d=\"%s\" fill=\"none\" stroke=\"%s\" stroke-width=\"2\" clip-path=\"url(#bc)\"/>", medSB.String(), color)
	}
	lx := pX + pW + 8
	for si, label := range labels {
		color := colors[si%len(colors)]; r, g, b := hexToRGB(color)
		ly := pY + 14 + si*22
		fmt.Fprintf(&sb, "\n<rect x=\"%d\" y=\"%d\" width=\"14\" height=\"10\" fill=\"rgba(%d,%d,%d,0.2)\"/>", lx, ly-5, r, g, b)
		fmt.Fprintf(&sb, "\n<line x1=\"%d\" y1=\"%d\" x2=\"%d\" y2=\"%d\" stroke=\"%s\" stroke-width=\"2\"/>", lx, ly, lx+14, ly, color)
		fmt.Fprintf(&sb, "<text x=\"%d\" y=\"%d\" font-size=\"9\" dominant-baseline=\"middle\">%s (med/mean/IQR)</text>", lx+17, ly, label)
	}
	fmt.Fprintf(&sb, "\n<text x=\"%d\" y=\"%d\" font-size=\"10\" text-anchor=\"middle\">%s</text>", pX+pW/2, H-3, xLabel)
	sb.WriteString("\n</svg>")
	return os.WriteFile(path, []byte(sb.String()), 0o644)
}

// ─────────────────────────────────────────────────────────────────────────────
// Statistics helpers
// ─────────────────────────────────────────────────────────────────────────────

// ─────────────────────────────────────────────────────────────────────────────
// WEEKLY vs DAILY overlay charts
// ─────────────────────────────────────────────────────────────────────────────

func WriteRollingVolWeeklyDailySVG(path string, rows []RollingStatsRow) error {
	dates, wkMed, wkMn, wkQ1, wkQ3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.AnnVol })
	_, dMed, dMn, dQ1, dQ3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.DailyAnnVol })
	_, mMed, mMn, mQ1, mQ3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.MktAnnVol })
	_, pMed, pMn, pQ1, pQ3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.PrxAnnVol })
	_, dmMed, dmMn, dmQ1, dmQ3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.DailyAnnVolMkt })
	_, dpMed, dpMn, dpQ1, dpQ3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.DailyAnnVolPrx })
	if len(dates) == 0 { return nil }
	return svgBandChart(path,
		"Rolling annualized volatility — weekly (√52) vs daily (√252) — cross-asset median ± IQR",
		"Annualized vol", "AS-OF date",
		[]string{"Weekly r* (√52)", "Daily r* (√252)", "Weekly Mkt", "Daily Mkt", "Weekly Prx", "Daily Prx"},
		[]string{"#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#2ca02c", "#98df8a"},
		dates,
		[][]float64{wkMed, dMed, mMed, dmMed, pMed, dpMed},
		[][]float64{wkMn, dMn, mMn, dmMn, pMn, dpMn},
		[][]float64{wkQ1, dQ1, mQ1, dmQ1, pQ1, dpQ1},
		[][]float64{wkQ3, dQ3, mQ3, dmQ3, pQ3, dpQ3},
	)
}

func WriteRollingCorrWeeklyDailySVG(path string, rows []RollingStatsRow) error {
	dates, wkCmMed, wkCmMn, wkCmQ1, wkCmQ3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.CorrNavMkt })
	_, wkCpMed, wkCpMn, wkCpQ1, wkCpQ3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.CorrNavPrx })
	_, dCmMed, dCmMn, dCmQ1, dCmQ3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.DailyCorrMkt })
	_, dCpMed, dCpMn, dCpQ1, dCpQ3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.DailyCorrPrx })
	if len(dates) == 0 { return nil }
	return svgBandChart(path,
		"Rolling correlation — weekly vs daily — cross-asset median ± IQR",
		"Correlation", "AS-OF date",
		[]string{"Weekly corr(r*,Mkt)", "Daily corr(r*,Mkt)", "Weekly corr(r*,Prx)", "Daily corr(r*,Prx)"},
		[]string{"#1f77b4", "#aec7e8", "#2ca02c", "#98df8a"},
		dates,
		[][]float64{wkCmMed, dCmMed, wkCpMed, dCpMed},
		[][]float64{wkCmMn, dCmMn, wkCpMn, dCpMn},
		[][]float64{wkCmQ1, dCmQ1, wkCpQ1, dCpQ1},
		[][]float64{wkCmQ3, dCmQ3, wkCpQ3, dCpQ3},
	)
}

// ─────────────────────────────────────────────────────────────────────────────
// DAILY-ONLY aggregate charts
// ─────────────────────────────────────────────────────────────────────────────

func WriteRollingVolDailySVG(path string, rows []RollingStatsRow) error {
	dates, dMed, dMn, dQ1, dQ3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.DailyAnnVol })
	_, dmMed, dmMn, dmQ1, dmQ3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.DailyAnnVolMkt })
	_, dpMed, dpMn, dpQ1, dpQ3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.DailyAnnVolPrx })
	if len(dates) == 0 { return nil }
	return svgBandChart(path,
		"Rolling annualized volatility (daily, √252) — cross-asset median ± IQR",
		"Annualized vol", "AS-OF date",
		[]string{"Daily r*", "Daily Mkt", "Daily Prx"},
		[]string{"#1f77b4", "#ff7f0e", "#2ca02c"},
		dates,
		[][]float64{dMed, dmMed, dpMed},
		[][]float64{dMn, dmMn, dpMn},
		[][]float64{dQ1, dmQ1, dpQ1},
		[][]float64{dQ3, dmQ3, dpQ3},
	)
}

func WriteRollingCorrDailyDynamicsSVG(path string, rows []RollingStatsRow) error {
	dates, dCmMed, dCmMn, dCmQ1, dCmQ3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.DailyCorrMkt })
	_, dCpMed, dCpMn, dCpQ1, dCpQ3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.DailyCorrPrx })
	_, dCpmMed, dCpmMn, dCpmQ1, dCpmQ3 := aggregateByDate(rows, func(r RollingStatsRow) float64 { return r.DailyCorrPrxMkt })
	if len(dates) == 0 { return nil }
	return svgBandChart(path,
		"Rolling correlation (daily) — cross-asset median ± IQR",
		"Correlation", "AS-OF date",
		[]string{"corr(r*,Mkt)", "corr(r*,Prx)", "corr(Prx,Mkt)"},
		[]string{"#1f77b4", "#2ca02c", "#d62728"},
		dates,
		[][]float64{dCmMed, dCpMed, dCpmMed},
		[][]float64{dCmMn, dCpMn, dCpmMn},
		[][]float64{dCmQ1, dCpQ1, dCpmQ1},
		[][]float64{dCmQ3, dCpQ3, dCpmQ3},
	)
}

// ─────────────────────────────────────────────────────────────────────────────
// CUMULATIVE RETURN CHARTS — per asset and aggregate
// ─────────────────────────────────────────────────────────────────────────────

// cumSum computes cumulative sum, skipping NaN.
func cumSum(r []float64) []float64 {
	out := make([]float64, len(r))
	s := 0.0
	for i, v := range r {
		if !math.IsNaN(v) { s += v }
		out[i] = s
	}
	return out
}

// WritePerAssetReturnSVG writes a single asset's cumulative daily r* (last 500 days).
func WritePerAssetReturnSVG(path string, sum AssetSummary) error {
	if len(sum.Daily.Dates) == 0 || len(sum.Dates) < 2 {
		return nil
	}
	dates, rs, rm, rp := tailDaily(sum.Daily, DailyStatsWindowDays)
	if len(dates) < 10 { return nil }
	return svgLineChart(path,
		"Cumulative log-returns (last 500 days) — "+sum.Label,
		"Cumulative return", "",
		[]string{"Daily r*", "Market", "Proxy"},
		[]string{"#1f77b4", "#ff7f0e", "#2ca02c"},
		dates,
		[][]float64{cumSum(rs), cumSum(rm), cumSum(rp)},
	)
}

// WritePerAssetReturnWeeklySVG writes weekly-only cumulative return chart (last 104 weeks).
func WritePerAssetReturnWeeklySVG(path string, sum AssetSummary) error {
	if len(sum.Dates) < 2 { return nil }
	n := len(sum.Dates)
	s := 0; if n > BetaOLSWindowWeeks { s = n - BetaOLSWindowWeeks }
	return svgLineChart(path,
		"Cumulative log-returns (last 104 weeks) — "+sum.Label,
		"Cumulative return", "",
		[]string{"Weekly r*", "Market", "Proxy"},
		[]string{"#1f77b4", "#ff7f0e", "#2ca02c"},
		sum.Dates[s:],
		[][]float64{cumSum(sum.RStar[s:]), cumSum(sum.RMarket[s:]), cumSum(sum.RProxy[s:])},
	)
}

// WriteAllReturnSVGs writes per-asset return charts into subdirectories.
func WriteAllReturnSVGs(outDir string, summaries []AssetSummary) {
	wkDir := filepath.Join(outDir, "weekly")
	dyDir := filepath.Join(outDir, "daily")
	cbDir := filepath.Join(outDir, "combined")
	os.MkdirAll(wkDir, 0o755)
	os.MkdirAll(dyDir, 0o755)
	os.MkdirAll(cbDir, 0o755)

	for _, s := range summaries {
		name := sanitize(s.Label)
		WritePerAssetReturnWeeklySVG(filepath.Join(wkDir, name+"_returns.svg"), s)

		if len(s.Daily.Dates) > 0 {
			dates, rs, rm, rp := tailDaily(s.Daily, DailyStatsWindowDays)
			if len(dates) < 10 { continue }

			// Daily-only chart
			svgLineChart(filepath.Join(dyDir, name+"_returns.svg"),
				"Cumulative log-returns (daily, last 500 days) — "+s.Label,
				"Cumulative return", "",
				[]string{"Daily r*", "Market", "Proxy"},
				[]string{"#1f77b4", "#ff7f0e", "#2ca02c"},
				dates,
				[][]float64{cumSum(rs), cumSum(rm), cumSum(rp)},
			)

			// Combined: weekly r* (stepped) + daily r* on same grid
			_, wkRS, _, _ := tailDailyWithWeekly(s.Daily, DailyStatsWindowDays)
			wkCum := make([]float64, len(dates))
			acc := 0.0
			for i := range dates {
				if !math.IsNaN(wkRS[i]) { acc += wkRS[i] }
				wkCum[i] = acc
			}
			svgLineChart(filepath.Join(cbDir, name+"_returns.svg"),
				"Cumulative log-returns — weekly vs daily (last 500 days) — "+s.Label,
				"Cumulative return", "",
				[]string{"Weekly r*", "Daily r*", "Market", "Proxy"},
				[]string{"#d62728", "#1f77b4", "#ff7f0e", "#2ca02c"},
				dates,
				[][]float64{wkCum, cumSum(rs), cumSum(rm), cumSum(rp)},
			)
		}
	}
}

// tailDaily returns the last n days of daily data, filtering NaN.
func tailDaily(d DailyInterpResult, n int) ([]time.Time, []float64, []float64, []float64) {
	total := len(d.Dates)
	s := 0; if total > n { s = total - n }
	var dates []time.Time; var rs, rm, rp []float64
	for i := s; i < total; i++ {
		if !math.IsNaN(d.RStar[i]) {
			dates = append(dates, d.Dates[i])
			rs = append(rs, d.RStar[i])
			rm = append(rm, d.RMarket[i])
			rp = append(rp, d.RProxy[i])
		}
	}
	return dates, rs, rm, rp
}

// tailDailyWithWeekly returns last n days including the WeeklyRStar column.
func tailDailyWithWeekly(d DailyInterpResult, n int) ([]time.Time, []float64, []float64, []float64) {
	total := len(d.Dates)
	s := 0; if total > n { s = total - n }
	return d.Dates[s:], d.WeeklyRStar[s:], d.RMarket[s:], d.RProxy[s:]
}

// WriteAggregateReturnsSVG writes cross-asset median cumulative returns.
func WriteAggregateReturnsSVG(path string, summaries []AssetSummary, mode string) error {
	if len(summaries) == 0 { return nil }

	// Find common date range across all assets
	// Use the asset with the most daily dates as the reference grid
	var refDates []time.Time
	for _, s := range summaries {
		if mode == "weekly" {
			if len(s.Dates) > len(refDates) { refDates = s.Dates }
		} else {
			if len(s.Daily.Dates) > len(refDates) { refDates = s.Daily.Dates }
		}
	}
	if len(refDates) < 2 { return nil }

	nRef := len(refDates)
	// Collect cumulative returns per asset, aligned to refDates
	var allCumRS, allCumMkt, allCumPrx [][]float64

	for _, s := range summaries {
		var dates []time.Time
		var rStar, rMkt, rPrx []float64
		if mode == "weekly" {
			dates = s.Dates; rStar = s.RStar; rMkt = s.RMarket; rPrx = s.RProxy
		} else {
			dates = s.Daily.Dates; rStar = s.Daily.RStar; rMkt = s.Daily.RMarket; rPrx = s.Daily.RProxy
		}
		if len(dates) == 0 { continue }

		// Build date→cumulative lookup
		cumRS := cumSum(rStar)
		cumMkt := cumSum(rMkt)
		cumPrx := cumSum(rPrx)

		lookup := make(map[int64]int, len(dates))
		for i, d := range dates { lookup[d.Unix()] = i }

		crs := make([]float64, nRef)
		cmkt := make([]float64, nRef)
		cprx := make([]float64, nRef)
		for i, d := range refDates {
			if idx, ok := lookup[d.Unix()]; ok {
				crs[i] = cumRS[idx]; cmkt[i] = cumMkt[idx]; cprx[i] = cumPrx[idx]
			} else {
				crs[i] = math.NaN(); cmkt[i] = math.NaN(); cprx[i] = math.NaN()
			}
		}
		allCumRS = append(allCumRS, crs)
		allCumMkt = append(allCumMkt, cmkt)
		allCumPrx = append(allCumPrx, cprx)
	}

	if len(allCumRS) == 0 { return nil }

	// Compute cross-asset median at each date
	medRS := medianAcross(allCumRS, nRef)
	medMkt := medianAcross(allCumMkt, nRef)
	medPrx := medianAcross(allCumPrx, nRef)

	freq := "weekly"; scale := "√52"
	if mode == "daily" { freq = "daily"; scale = "√252" }

	return svgLineChart(path,
		fmt.Sprintf("Cross-asset median cumulative log-returns (%s, %s)", freq, scale),
		"Cumulative return", "",
		[]string{"r* (median)", "Market (median)", "Proxy (median)"},
		[]string{"#1f77b4", "#ff7f0e", "#2ca02c"},
		refDates,
		[][]float64{medRS, medMkt, medPrx},
	)
}

// medianAcross computes the median across multiple series at each time step.
func medianAcross(series [][]float64, n int) []float64 {
	out := make([]float64, n)
	for t := 0; t < n; t++ {
		var vals []float64
		for _, s := range series {
			if t < len(s) && !math.IsNaN(s[t]) {
				vals = append(vals, s[t])
			}
		}
		out[t] = median(vals)
	}
	return out
}
