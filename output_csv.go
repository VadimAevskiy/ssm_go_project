package main

import (
	"encoding/csv"
	"fmt"
	"math"
	"os"
	"sort"
	"strconv"
	"time"
)

// ══════════════════════════════════════════════════════════════════════════════
// output_csv.go — CSV output writers for full and rolling results
// ══════════════════════════════════════════════════════════════════════════════

func WriteReturnsCSV(path string, a AssetSummary) error {
	f, err := os.Create(path); if err != nil { return err }
	defer f.Close()
	w := csv.NewWriter(f); defer w.Flush()
	w.Write([]string{"date","r_star","s_t","m_t","r_proxy","r_market","log_nav"})
	for i, d := range a.Dates {
		lnStr := ""
		if i < len(a.LogNav) && !math.IsNaN(a.LogNav[i]) { lnStr = ff(a.LogNav[i]) }
		w.Write([]string{d.Format("2006-01-02"), ff(a.RStar[i]), ff(a.STrend[i]), ff(a.MSmooth[i]), ff(a.RProxy[i]), ff(a.RMarket[i]), lnStr})
	}
	return w.Error()
}

func WriteSummaryCSV(path string, summaries []AssetSummary) error {
	f, err := os.Create(path); if err != nil { return err }
	defer f.Close()
	w := csv.NewWriter(f); defer w.Flush()
	w.Write([]string{
		"asset_label","proxy_etp","market_index","T","nav_obs","beta_ols","log_likelihood",
		"wk_ann_vol","dy_ann_vol","wk_ann_vol_mkt","dy_ann_vol_mkt","wk_ann_vol_prx","dy_ann_vol_prx",
		"dy_corr_mkt","dy_corr_prx",
		"dy_vol_ratio_to_mkt","dy_vol_ratio_to_prx",
		"ann_ret_star","sharpe_star","daily_n_days",
		"date_start","date_end",
	})
	for _, a := range summaries {
		ds, de := "", ""
		if len(a.Dates) > 0 { ds = a.Dates[0].Format("2006-01-02"); de = a.Dates[len(a.Dates)-1].Format("2006-01-02") }
		d := a.DailyStats
		w.Write([]string{
			a.Label, a.ETPTicker, a.IndexTicker, strconv.Itoa(a.T), strconv.Itoa(a.NavObs),
			ff(a.BetaOLS), ff(-a.NegLogLik),
			ff(annVol(a.RStar)), ff(d.AnnVol),
			ff(annVol(a.RMarket)), ff(d.AnnVolMkt),
			ff(annVol(a.RProxy)), ff(d.AnnVolPrx),
			ff(d.CorrMkt), ff(d.CorrPrx),
			ff(d.VolRatioToMkt), ff(d.VolRatioToPrx),
			ff(annGeomRet(a.RStar)), ff(safeSharpe(annGeomRet(a.RStar), annVol(a.RStar))),
			itoa(d.NDays),
			ds, de,
		})
	}
	return w.Error()
}

// WriteDailyReturnsCSV writes interpolated daily r*.
func WriteDailyReturnsCSV(path string, label string, d DailyInterpResult) error {
	f, err := os.Create(path); if err != nil { return err }
	defer f.Close()
	w := csv.NewWriter(f); defer w.Flush()
	w.Write([]string{"date", "ssm_daily_return", "ssm_weekly_return", "r_proxy", "r_market"})
	for i, dt := range d.Dates {
		rs := ""; if !math.IsNaN(d.RStar[i]) { rs = ff(d.RStar[i]) }
		wr := ""; if i < len(d.WeeklyRStar) && !math.IsNaN(d.WeeklyRStar[i]) { wr = ff(d.WeeklyRStar[i]) }
		w.Write([]string{dt.Format("2006-01-02"), rs, wr, ff(d.RProxy[i]), ff(d.RMarket[i])})
	}
	return w.Error()
}

// WriteCombinedReturnsCSV writes weekly and daily on same grid with verification.
//
// sum_daily_in_week: sum of daily returns since previous anchor.
//   At each anchor row: sum_daily_in_week == ssm_weekly_return (exact).
// cum_daily / cum_weekly: running cumulative sums.
//   At each anchor row: cum_daily == cum_weekly (exact).
func WriteCombinedReturnsCSV(path string, wk AssetSummary, dy DailyInterpResult) error {
	f, err := os.Create(path); if err != nil { return err }
	defer f.Close()
	w := csv.NewWriter(f); defer w.Flush()
	w.Write([]string{"date", "ssm_weekly_return", "ssm_daily_return", "sum_daily_in_week", "cum_daily", "cum_weekly", "r_proxy", "r_market"})

	segAcc := 0.0
	cumD := 0.0
	cumW := 0.0
	for i, dt := range dy.Dates {
		isAnchor := i < len(dy.WeeklyRStar) && !math.IsNaN(dy.WeeklyRStar[i])

		if !math.IsNaN(dy.RStar[i]) {
			segAcc += dy.RStar[i]
			cumD += dy.RStar[i]
		}

		wr := ""; sumCol := ""; cwCol := ""
		if isAnchor {
			wr = ff(dy.WeeklyRStar[i])
			sumCol = ff(segAcc)
			cumW += dy.WeeklyRStar[i]
			cwCol = ff(cumW)
			segAcc = 0
		}

		rs := ""; if !math.IsNaN(dy.RStar[i]) { rs = ff(dy.RStar[i]) }
		w.Write([]string{dt.Format("2006-01-02"), wr, rs, sumCol, ff(cumD), cwCol, ff(dy.RProxy[i]), ff(dy.RMarket[i])})
	}
	return w.Error()
}

func WriteParamsCSV(path string, summaries []AssetSummary) error {
	f, err := os.Create(path); if err != nil { return err }
	defer f.Close()
	w := csv.NewWriter(f); defer w.Flush()
	w.Write([]string{"asset_label","alpha","beta_ols","lambda","F","sigma_nav","Fc","psi","beti"})
	for _, a := range summaries {
		w.Write([]string{a.Label, ff(a.Params[0]), ff(a.Params[1]), ff(a.Params[2]), ff(a.Params[3]), ff(a.Params[4]), ff(a.Params[5]), ff(a.Params[6]), ff(a.Params[7])})
	}
	return w.Error()
}

func WriteRollingStatsCSV(path string, rows []RollingStatsRow) error {
	f, err := os.Create(path); if err != nil { return err }
	defer f.Close(); w := csv.NewWriter(f); defer w.Flush()
	w.Write([]string{
		"as_of_date","window_start","asset_id","fund_type",
		"flag_warmup_period","calib_nav_count","n_weeks","n_nav_obs",
		// Weekly and daily vol side by side
		"wk_ann_vol","dy_ann_vol","wk_mkt_ann_vol","dy_mkt_ann_vol","wk_prx_ann_vol","dy_prx_ann_vol",
		"wk_vol_ratio_ssm_to_mkt","dy_vol_ratio_ssm_to_mkt","wk_vol_ratio_ssm_to_prx","dy_vol_ratio_ssm_to_prx",
		"vol_ratio_proxy_to_market",
		// Weekly and daily corr side by side
		"wk_corr_rstar_mkt","dy_corr_rstar_mkt","wk_corr_rstar_prx","dy_corr_rstar_prx",
		"wk_corr_prx_mkt","dy_corr_prx_mkt",
		"corr_gap",
		// Other weekly stats
		"acf1","VaR_95","ES_95","market_acf1","proxy_acf1",
		"flag_low_ssm_vol","flag_low_vol_ratio","flag_degenerate",
		// Parameters
		"alpha","beta_ols","beta_c","psi","lambda",
		"sigma_eta","sigma_nav","Fc","final_nll",
		// Diagnostics
		"corr_fitted_prx_vs_prx","rmse_fitted_prx",
		"std_innov_nav","std_innov_prx",
		"K_nav_median","K_prx_median",
		"share_market_in_r_star","share_idio_in_r_star",
		"daily_n_days",
	})
	for _, r := range rows {
		w.Write([]string{
			r.AsOfDate.Format("2006-01-02"), r.WindowStart.Format("2006-01-02"),
			r.AssetID, r.FundType,
			itoa(r.FlagWarmup), itoa(r.CalibNavCnt), itoa(r.NWeeks), itoa(r.NNavObs),
			// Weekly/daily vol
			ff(r.AnnVol), ff(r.DailyAnnVol), ff(r.MktAnnVol), ff(r.DailyAnnVolMkt),
			ff(r.PrxAnnVol), ff(r.DailyAnnVolPrx),
			ff(r.VolRatioSSMToMkt), ff(r.DailyVolRatioMkt),
			ff(r.VolRatioSSMToPrx), ff(r.DailyVolRatioPrx),
			ff(r.VolRatioPrxToMkt),
			// Weekly/daily corr
			ff(r.CorrNavMkt), ff(r.DailyCorrMkt), ff(r.CorrNavPrx), ff(r.DailyCorrPrx),
			ff(r.CorrPrxMkt), ff(r.DailyCorrPrxMkt),
			ff(r.CorrGap),
			// Other
			ff(r.ACF1), ff(r.VaR95), ff(r.ES95), ff(r.MktACF1), ff(r.PrxACF1),
			itoa(r.FlagLowSSMVol), itoa(r.FlagLowVolRatio), itoa(r.FlagDegenerate),
			// Params
			ff(r.Alpha), ff(r.BetaOLS), ff(r.BetaC), ff(r.Psi), ff(r.Lambda),
			ff(r.SigmaEta), ff(r.SigmaNav), ff(r.Fc), ff(r.FinalNLL),
			// Diag
			ff(r.CorrFittedPrx), ff(r.RMSEFittedPrx),
			ff(r.StdInnovNav), ff(r.StdInnovPrx),
			ff(r.KNavMedian), ff(r.KPrxMedian),
			ff(r.ShareMktRStar), ff(r.ShareIdioRStar),
			itoa(r.DailyNDays),
		})
	}
	return w.Error()
}

func WriteRollingParamsCSV(path string, rows []RollingParamsRow) error {
	f, err := os.Create(path); if err != nil { return err }
	defer f.Close(); w := csv.NewWriter(f); defer w.Flush()
	w.Write([]string{
		"as_of_date","window_start","asset_id","fund_type","flag_warmup_period","calib_nav_count",
		"alpha","beta_ols","beta_c","psi","lambda","sigma_eta","sigma_nav","Fc",
		"lambda_lo","lambda_hi","beta_c_lo","beta_c_hi",
		"flag_lambda_at_lo","flag_lambda_at_hi","flag_beta_c_at_lo","flag_beta_c_at_hi",
		"bound_hits_total","final_nll","calib_days","T0_est","T1_est",
	})
	for _, r := range rows {
		w.Write([]string{
			r.AsOfDate.Format("2006-01-02"), r.WindowStart.Format("2006-01-02"),
			r.AssetID, r.FundType, itoa(r.FlagWarmup), itoa(r.CalibNavCnt),
			ff(r.Alpha), ff(r.BetaOLS), ff(r.BetaC), ff(r.Psi), ff(r.Lambda),
			ff(r.SigmaEta), ff(r.SigmaNav), ff(r.Fc),
			ff(r.LambdaLo), ff(r.LambdaHi), ff(r.BetaCLo), ff(r.BetaCHi),
			itoa(r.FlagLambdaAtLo), itoa(r.FlagLambdaAtHi),
			itoa(r.FlagBetaCAtLo),  itoa(r.FlagBetaCAtHi),
			itoa(r.BoundHitsTotal), ff(r.FinalNLL), itoa(r.CalibDays),
			r.T0Est.Format("2006-01-02"), r.T1Est.Format("2006-01-02"),
		})
	}
	return w.Error()
}

// ─────────────────────────────────────────────────────────────────────────────
// Production output: minimal r* CSV
// ─────────────────────────────────────────────────────────────────────────────

// WriteRStarCSV writes the production output: just dates and r* values.
func WriteRStarCSV(path string, res SSMResult) error {
	f, err := os.Create(path); if err != nil { return err }
	defer f.Close()
	w := csv.NewWriter(f); defer w.Flush()
	w.Write([]string{"date", "r_star"})
	for i, d := range res.Dates {
		w.Write([]string{d.Format("2006-01-02"), ff(res.RStar[i])})
	}
	return w.Error()
}

// ─────────────────────────────────────────────────────────────────────────────
// Flat-format wide CSVs: date × assets (daily interpolated)
// ─────────────────────────────────────────────────────────────────────────────

// WriteFlatDailyReturnsCSV writes last nDays daily returns in wide format.
// Columns: date, asset1, asset2, ...
func WriteFlatDailyReturnsCSV(path string, summaries []AssetSummary, nDays int) error {
	if len(summaries) == 0 { return nil }

	// Build union date grid (last nDays), collect per-asset return maps
	dateSet := make(map[int64]time.Time)
	assetMaps := make([]map[int64]float64, len(summaries))
	for si, s := range summaries {
		am := make(map[int64]float64, len(s.Daily.Dates))
		for i, d := range s.Daily.Dates {
			if !math.IsNaN(s.Daily.RStar[i]) {
				am[d.Unix()] = s.Daily.RStar[i]
				dateSet[d.Unix()] = d
			}
		}
		assetMaps[si] = am
	}

	// Sort dates, take last nDays
	dates := make([]time.Time, 0, len(dateSet))
	for _, d := range dateSet { dates = append(dates, d) }
	sort.Slice(dates, func(i, j int) bool { return dates[i].Before(dates[j]) })
	if len(dates) > nDays {
		dates = dates[len(dates)-nDays:]
	}

	// Write
	f, err := os.Create(path); if err != nil { return err }
	defer f.Close()
	w := csv.NewWriter(f); defer w.Flush()

	header := []string{"date"}
	for _, s := range summaries { header = append(header, s.Label) }
	w.Write(header)

	for _, d := range dates {
		row := []string{d.Format("2006-01-02")}
		for si := range summaries {
			if v, ok := assetMaps[si][d.Unix()]; ok {
				row = append(row, ff(v))
			} else {
				row = append(row, "")
			}
		}
		w.Write(row)
	}
	return w.Error()
}

// WriteFlatDailyNAVCSV writes last (nDays+1) daily NAV prices in wide format.
// NAV is recovered from daily returns: P[0]=100, P[t]=P[t-1]*exp(r[t]).
// The extra row (501st) is the base price needed to compute the first return.
func WriteFlatDailyNAVCSV(path string, summaries []AssetSummary, nDays int) error {
	if len(summaries) == 0 { return nil }

	// Build union date grid, collect per-asset return maps
	dateSet := make(map[int64]time.Time)
	assetMaps := make([]map[int64]float64, len(summaries))
	for si, s := range summaries {
		am := make(map[int64]float64, len(s.Daily.Dates))
		for i, d := range s.Daily.Dates {
			if !math.IsNaN(s.Daily.RStar[i]) {
				am[d.Unix()] = s.Daily.RStar[i]
				dateSet[d.Unix()] = d
			}
		}
		assetMaps[si] = am
	}

	// Sort dates, take last nDays+1 (one extra for base)
	dates := make([]time.Time, 0, len(dateSet))
	for _, d := range dateSet { dates = append(dates, d) }
	sort.Slice(dates, func(i, j int) bool { return dates[i].Before(dates[j]) })
	if len(dates) > nDays+1 {
		dates = dates[len(dates)-nDays-1:]
	}

	// Compute cumulative NAV: base=100 at first date, P[t]=P[t-1]*exp(r[t])
	navs := make([][]float64, len(summaries))
	for si := range summaries {
		nav := make([]float64, len(dates))
		nav[0] = 100.0
		for i := 1; i < len(dates); i++ {
			r := 0.0
			if v, ok := assetMaps[si][dates[i].Unix()]; ok {
				r = v
			}
			nav[i] = nav[i-1] * math.Exp(r)
		}
		navs[si] = nav
	}

	// Write
	f, err := os.Create(path); if err != nil { return err }
	defer f.Close()
	w := csv.NewWriter(f); defer w.Flush()

	header := []string{"date"}
	for _, s := range summaries { header = append(header, s.Label) }
	w.Write(header)

	for i, d := range dates {
		row := []string{d.Format("2006-01-02")}
		for si := range summaries {
			row = append(row, fmt.Sprintf("%.6f", navs[si][i]))
		}
		w.Write(row)
	}
	return w.Error()
}
