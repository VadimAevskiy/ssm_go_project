package main

import (
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"
)

// ══════════════════════════════════════════════════════════════════════════════
// main.go — CLI entry point and pipeline orchestration
//
// Run modes:
//   prod    — Production: one as-of date → 104 r* returns per asset
//   asof    — Single as-of with full diagnostics
//   rolling — Monthly rolling window back-test
//   full    — Full-history single run
//   both    — full + rolling
//
// Output folder is auto-named from the configuration so each run is
// self-documenting:
//   outputs/{mode}_{regime}_{alpha}_{beta}_{kalman}[_{date}]/
//
// Subfolders within:
//   returns/          — per-asset weekly return CSVs
//   params/           — estimated parameter CSVs
//   stats/            — rolling statistics CSVs
//   charts/aggregate/ — cross-asset summary SVGs
//   charts/per_asset/ — individual asset SVGs
// ══════════════════════════════════════════════════════════════════════════════

func main() {
	modeFlag := flag.String("mode", "both", `Run mode:
  prod    = production: one as-of date → 104 r* per asset (minimal output)
  asof    = single as-of with full diagnostics
  rolling = monthly rolling window analysis
  full    = full-history single run
  both    = full + rolling`)
	asofFlag         := flag.String("asof", "", "As-of date YYYY-MM-DD (required for prod/asof)")
	rollingStartFlag := flag.String("rolling-start", "2006-01-01", "Earliest as-of date for rolling")
	workersFlag      := flag.Int("workers", 0, "Parallel workers (0 = auto: cores/3, min 2)")
	regimeFlag       := flag.Int("regime", 4, `Model regime:
  1 = GARCH + RTS
  2 = no-GARCH + RTS
  3 = GARCH + filter-only
  4 = no-GARCH + filter-only  (default)
  5 = run ALL four regimes`)
	fixAlphaFlag := flag.Bool("fix-alpha", false, "Fix alpha from OLS (default: free in MLE)")
	fixBetaFlag  := flag.Bool("fix-beta", false, "Fix beta from OLS (default: free in MLE)")
	kalmanFlag   := flag.String("kalman", "fast", "Kalman NLL: fast (unrolled) | core (reference)")
	interpFlag   := flag.String("interp", "proxy", "Daily interpolation: proxy (proxy-only) | model (market+proxy)")
	flag.Parse()

	FixAlphaOLS = *fixAlphaFlag
	FixBetaOLS  = *fixBetaFlag
	KalmanMode  = *kalmanFlag
	InterpMode  = *interpFlag

	// Auto-detect optimal worker count: cores/3, clamped to [2, 16]
	if *workersFlag <= 0 {
		w := runtime.NumCPU() / 3
		if w < 2 { w = 2 }
		if w > 16 { w = 16 }
		*workersFlag = w
	}

	// ── Banner ───────────────────────────────────────────────────────────
	fmt.Println("╔══════════════════════════════════════════════════════════╗")
	fmt.Println("║  BGG (2023) Private Equity NAV Nowcasting — SSM Engine  ║")
	fmt.Println("╚══════════════════════════════════════════════════════════╝")

	// ── Aggregate-only mode (no data loading needed) ──────────────────
	if *modeFlag == "aggregate" {
		AggregateCrossRunStats(nil)
		fmt.Println("\n✓ Aggregation complete.")
		return
	}

	// ── Parse dates ──────────────────────────────────────────────────────
	rollingStart, err := time.ParseInLocation("2006-01-02", *rollingStartFlag, time.UTC)
	if err != nil { log.Fatalf("Invalid rolling-start: %v", err) }
	var asofDate time.Time
	if *modeFlag == "asof" || *modeFlag == "prod" {
		if *asofFlag == "" { log.Fatalf("mode=%s requires --asof YYYY-MM-DD", *modeFlag) }
		asofDate, err = time.ParseInLocation("2006-01-02", *asofFlag, time.UTC)
		if err != nil { log.Fatalf("Invalid asof: %v", err) }
	}

	// ── Load inputs ──────────────────────────────────────────────────────
	fmt.Println("\nLoading inputs…")
	mapping, err := LoadMappingTable(filepath.Join(InputDir, "etp_and_index_mapping_table.csv"))
	if err != nil { log.Fatalf("mapping: %v", err) }
	etpDaily, err := LoadWideCSV(filepath.Join(InputDir, "etp_proxy_idio_daily.csv"))
	if err != nil { log.Fatalf("etp daily: %v", err) }
	idxDaily, err := LoadWideCSV(filepath.Join(InputDir, "index_prices_daily.csv"))
	if err != nil { log.Fatalf("index daily: %v", err) }
	navPrices, err := LoadWideCSV(filepath.Join(InputDir, "private_assets_prices_quarterly_wide.csv"))
	if err != nil { log.Fatalf("nav: %v", err) }
	fmt.Printf("  %d assets | %d ETP | %d index | %d NAV series\n",
		len(mapping), len(etpDaily), len(idxDaily), len(navPrices))

	rawAssets := loadAllAssets(mapping, etpDaily, idxDaily, navPrices)
	fmt.Printf("  %d assets loaded\n\n", len(rawAssets))

	// ── Build regime list ────────────────────────────────────────────────
	type regimeDef struct { id int; garch, rts bool; label, tag string }
	allRegimes := []regimeDef{
		{1, true,  true,  "GARCH + RTS",          "garch_rts"},
		{2, false, true,  "no-GARCH + RTS",        "std_rts"},
		{3, true,  false, "GARCH + filter-only",    "garch_filter"},
		{4, false, false, "no-GARCH + filter-only",  "std_filter"},
	}
	var regimesToRun []regimeDef
	switch *regimeFlag {
	case 1: regimesToRun = allRegimes[0:1]
	case 2: regimesToRun = allRegimes[1:2]
	case 3: regimesToRun = allRegimes[2:3]
	case 4: regimesToRun = allRegimes[3:4]
	case 5: regimesToRun = allRegimes
	default: log.Fatalf("Invalid --regime %d (must be 1–5)", *regimeFlag)
	}

	// ── Config labels for folder naming ──────────────────────────────────
	alphaSrc := "alphaMLE"; if FixAlphaOLS { alphaSrc = "alphaOLS" }
	betaSrc  := "betaMLE";  if FixBetaOLS  { betaSrc  = "betaOLS" }

	// ── Run each regime ──────────────────────────────────────────────────
	globalStart := time.Now()
	totalPhases := len(regimesToRun)
	if *modeFlag == "both" { totalPhases *= 2 } // full + rolling per regime
	phasesDone := 0

	printGlobal := func() {
		elapsed := time.Since(globalStart)
		if phasesDone > 0 && phasesDone < totalPhases {
			eta := time.Duration(float64(elapsed) * float64(totalPhases-phasesDone) / float64(phasesDone))
			fmt.Printf("\n  ⏱  GLOBAL: phase %d/%d done  |  elapsed %s  |  ETA %s\n",
				phasesDone, totalPhases, fmtDur(elapsed), fmtDur(eta))
		}
	}

	var allOutputDirs []string
	for ri, reg := range regimesToRun {
		if reg.garch { ResidVolMode = "garch" } else { ResidVolMode = "std" }
		UseRTSSmoother = reg.rts
		Engine = BuildEngine()

		// Build descriptive output folder name
		outDir := buildOutputDir(*modeFlag, reg.tag, alphaSrc, betaSrc, *kalmanFlag, asofDate)
		allOutputDirs = append(allOutputDirs, outDir)
		if len(regimesToRun) > 1 {
			fmt.Printf("\n════════════════════════════════════════════════════════\n")
			fmt.Printf("  REGIME %d/%d: %s\n", ri+1, len(regimesToRun), reg.label)
			fmt.Printf("════════════════════════════════════════════════════════\n")
		}
		nFree := 8 - btoi(FixAlphaOLS) - btoi(FixBetaOLS)
		fmt.Printf("  mode=%-8s regime=%d [%s]\n", *modeFlag, reg.id, reg.label)
		fmt.Printf("  alpha=%-4s  beta=%-4s  kalman=%-5s  interp=%-6s  free_params=%d  workers=%d\n",
			strings.TrimPrefix(alphaSrc, "alpha"), strings.TrimPrefix(betaSrc, "beta"),
			KalmanMode, InterpMode, nFree, *workersFlag)
		fmt.Printf("  output → %s/\n\n", outDir)

		phases := runPipeline(outDir, *modeFlag, asofDate, rollingStart, *workersFlag, rawAssets)
		phasesDone += phases
		printGlobal()
	}
	// Cross-run aggregation
	AggregateCrossRunStats(allOutputDirs)

	fmt.Printf("\n✓ All done in %s.\n", fmtDur(time.Since(globalStart)))
}

// buildOutputDir creates a self-documenting folder name from the run configuration.
// Example: outputs/rolling_std_filter_alphaMLE_betaOLS_fast/
// Example: outputs/prod_garch_rts_alphaOLS_betaOLS_fast_2025-11-30/
func buildOutputDir(mode, regimeTag, alphaSrc, betaSrc, kalman string, asof time.Time) string {
	parts := []string{mode, regimeTag, alphaSrc, betaSrc, kalman}
	if InterpMode != "proxy" {
		parts = append(parts, "interp_"+InterpMode)
	}
	if mode == "prod" || mode == "asof" {
		parts = append(parts, asof.Format("2006-01-02"))
	}
	dir := filepath.Join(OutputDir, strings.Join(parts, "_"))
	os.MkdirAll(dir, 0o755)
	return dir
}

// mkSub creates a subdirectory within outDir and returns its path.
func mkSub(outDir, sub string) string {
	p := filepath.Join(outDir, sub)
	os.MkdirAll(p, 0o755)
	return p
}

// ─────────────────────────────────────────────────────────────────────────────
// Pipeline dispatch
// ─────────────────────────────────────────────────────────────────────────────

func runPipeline(outDir, mode string, asofDate, rollingStart time.Time, workers int, rawAssets []RawAsset) int {
	runFull    := mode == "full"    || mode == "both"
	runRolling := mode == "rolling" || mode == "both"
	runAsof    := mode == "asof"
	runProd    := mode == "prod"
	phases := 0

	// ══════════════════════════════════════════════════════════════════════
	// PRODUCTION MODE: one date → returns/ only
	// ══════════════════════════════════════════════════════════════════════
	if runProd {
		retDir := mkSub(outDir, "returns/weekly")
		fmt.Printf("Production run: as-of %s\n", asofDate.Format("2006-01-02"))
		results := RunSSMAll(rawAssets, asofDate)
		for _, res := range results {
			WriteRStarCSV(filepath.Join(retDir, sanitize(res.AssetLabel)+"_rstar.csv"), res)
		}
		fmt.Printf("  → %d r* series → returns/\n\n", len(results))
		return 1
	}

	// ══════════════════════════════════════════════════════════════════════
	// FULL / AS-OF MODE → returns/ + params/ + stats/
	// ══════════════════════════════════════════════════════════════════════
	if runFull || runAsof {
		wkRetDir := mkSub(outDir, "returns/weekly")
		dyRetDir := mkSub(outDir, "returns/daily")
		cbRetDir := mkSub(outDir, "returns/combined")
		parDir := mkSub(outDir, "params")
		staDir := mkSub(outDir, "stats")

		cutoff := time.Date(9999, 1, 1, 0, 0, 0, 0, time.UTC)
		if runAsof { cutoff = asofDate }
		label := "Full-history SSM run"
		if runAsof { label = "As-of: " + asofDate.Format("2006-01-02") }
		fmt.Println(label + ":")
		fmt.Printf("  %-55s %7s %7s %8s %7s\n", "Asset", "T", "NAVobs", "logL", "λ")
		fmt.Println("  " + strings.Repeat("─", 88))

		var summaries []AssetSummary
		for ai, ra := range rawAssets {
			sum, err := fitAssetUpTo(ra, cutoff)
			if err != nil { fmt.Printf("  [ERR] %-50s %v\n", trunc(ra.asset.Label,50), err); continue }
			summaries = append(summaries, sum)
			fmt.Printf("  [%2d/%d] %-45s T=%-5d nav=%-4d logL=%8.1f λ=%.4f\n",
				ai+1, len(rawAssets), trunc(ra.asset.Label,45), sum.T, sum.NavObs, -sum.NegLogLik, sum.Params[2])
			suffix := ""; if runAsof { suffix = "_" + asofDate.Format("20060102") }
			WriteReturnsCSV(filepath.Join(wkRetDir, sanitize(ra.asset.Label)+suffix+"_desmoothed.csv"), sum)
			if len(sum.Daily.Dates) > 0 {
				WriteDailyReturnsCSV(filepath.Join(dyRetDir, sanitize(ra.asset.Label)+suffix+"_daily.csv"), sum.Label, sum.Daily)
				WriteCombinedReturnsCSV(filepath.Join(cbRetDir, sanitize(ra.asset.Label)+suffix+"_combined.csv"), sum, sum.Daily)
			}
		}
		WriteSummaryCSV(filepath.Join(staDir, "summary_all_assets.csv"), summaries)
		WriteParamsCSV(filepath.Join(parDir, "parameters_all_assets.csv"), summaries)

		// Flat-format wide CSVs: daily returns and NAV prices
		flatDir := mkSub(outDir, "returns/flat")
		WriteFlatDailyReturnsCSV(filepath.Join(flatDir, "daily_ssm_returns_500.csv"), summaries, DailyStatsWindowDays)
		WriteFlatDailyNAVCSV(filepath.Join(flatDir, "daily_ssm_nav_501.csv"), summaries, DailyStatsWindowDays)
		fmt.Println("  returns/flat/ (daily_ssm_returns_500.csv + daily_ssm_nav_501.csv)")

		// Return charts: per-asset (weekly/daily/combined) + aggregate
		retChartDir := mkSub(outDir, "charts/returns")
		WriteAllReturnSVGs(retChartDir, summaries)
		aggRetDir := mkSub(outDir, "charts/aggregate")
		WriteAggregateReturnsSVG(filepath.Join(aggRetDir, "returns_weekly.svg"), summaries, "weekly")
		WriteAggregateReturnsSVG(filepath.Join(aggRetDir, "returns_daily.svg"), summaries, "daily")
		fmt.Printf("  charts/returns/ (%d × 3 SVGs) + charts/aggregate/returns_{weekly,daily}.svg\n", len(summaries))

		fmt.Printf("\n  → %d assets: returns/weekly/ + returns/daily/ + returns/combined/ + params/ + stats/ + charts/\n\n", len(summaries))
		phases++
	}

	// ══════════════════════════════════════════════════════════════════════
	// ROLLING MODE → stats/ + params/ + charts/aggregate/ + charts/per_asset/
	// ══════════════════════════════════════════════════════════════════════
	if runRolling {
		staDir  := mkSub(outDir, "stats")
		parDir  := mkSub(outDir, "params")
		aggDir  := mkSub(outDir, "charts/aggregate")
		perDir  := mkSub(outDir, "charts/per_asset")

		fmt.Printf("Rolling (monthly from %s, %d workers):\n", rollingStart.Format("2006-01-02"), workers)
		type result struct { stats []RollingStatsRow; params []RollingParamsRow; label string; dur time.Duration }
		jobs := make(chan RawAsset, len(rawAssets))
		results := make(chan result, len(rawAssets))
		var wg sync.WaitGroup
		for w := 0; w < workers; w++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for ra := range jobs {
					t0 := time.Now()
					sr, pr := RunRollingForAsset(ra, rollingStart)
					results <- result{sr, pr, ra.asset.Label, time.Since(t0)}
				}
			}()
		}
		for _, ra := range rawAssets { jobs <- ra }
		close(jobs)
		go func() { wg.Wait(); close(results) }()

		var allStats []RollingStatsRow; var allParams []RollingParamsRow
		done, total := 0, len(rawAssets)
		tStart := time.Now()
		for res := range results {
			done++
			allStats = append(allStats, res.stats...)
			allParams = append(allParams, res.params...)
			elapsed := time.Since(tStart)
			eta := time.Duration(float64(elapsed) * float64(total-done) / float64(done))
			pct := float64(done) / float64(total)
			filled := int(pct * 30)
			bar := "[" + strings.Repeat("█", filled) + strings.Repeat("░", 30-filled) + "]"
			fmt.Printf("\r  %s %3.0f%% [%d/%d] %-35s  elapsed %s  ETA %s   ",
				bar, pct*100, done, total, trunc(res.label, 35), fmtDur(elapsed), fmtDur(eta))
		}
		fmt.Printf("\n  Done in %s\n\n", fmtDur(time.Since(tStart)))

		// stats/
		WriteRollingStatsCSV(filepath.Join(staDir, "rolling_stats_by_asset.csv"), allStats)
		fmt.Println("  stats/rolling_stats_by_asset.csv")

		// params/
		WriteRollingParamsCSV(filepath.Join(parDir, "rolling_params_by_asset.csv"), allParams)
		fmt.Println("  params/rolling_params_by_asset.csv")

		// charts/aggregate/
		WriteRollingVolSVG(filepath.Join(aggDir, "vol_compare.svg"), allStats)
		WriteRollingBetaLambdaSVG(filepath.Join(aggDir, "betas_lambda_alpha.svg"), allStats)
		WriteCorrelationHeatmapSVG(filepath.Join(aggDir, "corr_heatmap.svg"), allStats)
		WriteVolatilityHeatmapSVG(filepath.Join(aggDir, "vol_heatmap.svg"), allStats)
		WriteRollingCorrDynamicsSVG(filepath.Join(aggDir, "corr_dynamics.svg"), allStats)
		// Daily-only
		WriteRollingVolDailySVG(filepath.Join(aggDir, "vol_daily.svg"), allStats)
		WriteRollingCorrDailyDynamicsSVG(filepath.Join(aggDir, "corr_daily_dynamics.svg"), allStats)
		// Weekly vs daily overlay
		WriteRollingVolWeeklyDailySVG(filepath.Join(aggDir, "vol_weekly_vs_daily.svg"), allStats)
		WriteRollingCorrWeeklyDailySVG(filepath.Join(aggDir, "corr_weekly_vs_daily.svg"), allStats)
		fmt.Println("  charts/aggregate/ (9 SVGs)")

		// charts/per_asset/
		WritePerAssetCharts(perDir, allStats)
		fmt.Printf("  charts/per_asset/ (%d × 2 SVGs)\n", len(rawAssets))
		phases++
	}
	return phases
}

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

func sanitize(s string) string {
	rep := strings.NewReplacer("/","-","\\","-",":","-","*","-","?","-","\""," ","<","-",">"," ","|"," "," ","_")
	return rep.Replace(s)
}
func trunc(s string, n int) string { if len(s) <= n { return s }; return s[:n-1] + "…" }

func fmtDur(d time.Duration) string {
	d = d.Round(time.Second)
	m := int(d.Minutes()); s := int(d.Seconds()) % 60
	if m > 0 { return fmt.Sprintf("%dm%02ds", m, s) }
	return fmt.Sprintf("%ds", s)
}

func btoi(b bool) int { if b { return 1 }; return 0 }
