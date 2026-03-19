package main

import (
	"encoding/csv"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// ══════════════════════════════════════════════════════════════════════════════
// aggregate.go — Cross-run aggregation of statistics
//
// After all regime runs complete, this scans each output directory for
// summary and rolling CSV files, prepends a "config" column derived from
// the folder name, and writes combined files to outputs/aggregated/.
// ══════════════════════════════════════════════════════════════════════════════

// AggregateCrossRunStats reads stats CSVs from each outputDir and merges them.
// If outputDirs is nil, it scans outputs/*/ automatically.
func AggregateCrossRunStats(outputDirs []string) {
	if len(outputDirs) == 0 {
		// Auto-discover: scan outputs/*/
		matches, _ := filepath.Glob("outputs/*/stats")
		for _, m := range matches {
			outputDirs = append(outputDirs, filepath.Dir(m))
		}
	}
	if len(outputDirs) < 1 {
		return
	}

	aggDir := filepath.Join("outputs", "aggregated")
	os.MkdirAll(aggDir, 0o755)

	fmt.Println("\n── Cross-run aggregation ──────────────────────────────────")

	// Files to aggregate: source subpath → output name
	targets := []struct {
		subPath string
		outName string
	}{
		{"stats/summary_all_assets.csv", "all_runs_summary.csv"},
		{"stats/rolling_stats_by_asset.csv", "all_runs_rolling_stats.csv"},
		{"params/parameters_all_assets.csv", "all_runs_parameters.csv"},
		{"params/rolling_params_by_asset.csv", "all_runs_rolling_params.csv"},
	}

	for _, tgt := range targets {
		outPath := filepath.Join(aggDir, tgt.outName)
		outF, err := os.Create(outPath)
		if err != nil {
			fmt.Printf("  [ERR] cannot create %s: %v\n", outPath, err)
			continue
		}
		w := csv.NewWriter(outF)
		headerWritten := false
		totalRows := 0

		for _, dir := range outputDirs {
			srcPath := filepath.Join(dir, tgt.subPath)
			srcF, err := os.Open(srcPath)
			if err != nil {
				continue // file doesn't exist for this config (e.g. no rolling in "full" mode)
			}

			config := configFromDir(dir)
			r := csv.NewReader(srcF)
			records, err := r.ReadAll()
			srcF.Close()
			if err != nil || len(records) < 2 {
				continue
			}

			// Write header (once, with "config" prepended)
			if !headerWritten {
				header := append([]string{"config"}, records[0]...)
				w.Write(header)
				headerWritten = true
			}

			// Write data rows with config column
			for _, row := range records[1:] {
				w.Write(append([]string{config}, row...))
				totalRows++
			}
		}

		w.Flush()
		outF.Close()

		if totalRows > 0 {
			fmt.Printf("  %s ← %d rows\n", tgt.outName, totalRows)
		}
	}

	fmt.Printf("  → %s/\n", aggDir)
}

// configFromDir extracts a readable config label from the output folder name.
// e.g. "outputs/both_std_filter_alphaMLE_betaOLS_fast" → "std_filter_alphaMLE_betaOLS"
func configFromDir(dir string) string {
	base := filepath.Base(dir)
	// Strip the mode prefix (both_, rolling_, full_, etc.)
	parts := strings.SplitN(base, "_", 2)
	if len(parts) < 2 {
		return base
	}
	config := parts[1]
	// Strip the kalman suffix (_fast, _core)
	config = strings.TrimSuffix(config, "_fast")
	config = strings.TrimSuffix(config, "_core")
	return config
}
