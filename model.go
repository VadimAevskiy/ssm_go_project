package main

import (
	"fmt"
	"math"
	"time"
)

// ══════════════════════════════════════════════════════════════════════════════
// model.go — Model orchestration and single as-of fitting
//
// RunModel:    dispatches to KF or RTS, with optional GARCH pre-step.
// RunModelNLL: negative log-likelihood wrapper for GARCH path.
// fitAssetUpTo: single as-of date fitting (OLS + MLE + state extraction).
// innovStds / kalmanGainMedians: post-fit diagnostic helpers.
// ══════════════════════════════════════════════════════════════════════════════

// ─────────────────────────────────────────────────────────────────────────────

func RunModel(params [8]float64, yy [][2]float64, rmt, rct []float64) [3][]float64 {
	sigmaT := Engine.Vol.Fit(rct, rmt, params[1])

	if Engine.Smoother != nil {
		return Engine.Smoother.Smooth(params, yy, rmt, sigmaT)
	}
	return Engine.Filter.Filter(params, yy, rmt, sigmaT)
}

// RunModelNLL: negative log-likelihood via the active NLL evaluator.
func RunModelNLL(params [8]float64, yy [][2]float64, rmt, rct []float64) float64 {
	sigmaT := Engine.Vol.Fit(rct, rmt, params[1])
	return Engine.NLL.NLL(params, yy, rmt, sigmaT)
}

// ─────────────────────────────────────────────────────────────────────────────
// Post-fit diagnostics
// ─────────────────────────────────────────────────────────────────────────────

func innovStds(params [8]float64, yy [][2]float64, rmt []float64, sigmaT []float64) (float64, float64) {
	a:=params[0];b:=params[1];lm:=params[2];F:=params[3];sN:=params[4];Fc:=params[5];ps:=params[6];bt:=params[7]
	T:=len(yy);A:=[3][3]float64{{0,0,0},{1,1,0},{0,1-lm,lm}}
	f0:=F;fc0:=Fc;if len(sigmaT)>0{f0=F*sigmaT[0];fc0=Fc*sigmaT[0]}
	SS:=[3][3]float64{};SS[0][0]=f0*f0
	c1:=[3]float64{bt,0,0};C:=[2][3]float64{{0,0,1},{bt,0,0}}
	var Xt [3]float64;sig:=SS;var nI,pI []float64;_=fc0
	for t:=0;t<T;t++{
		Ft:=F;Fct:=Fc;if t<len(sigmaT){Ft=F*sigmaT[t];Fct=Fc*sigmaT[t]}
		SSt:=[3][3]float64{};SSt[0][0]=Ft*Ft
		var xl [3]float64;for i:=0;i<3;i++{for j:=0;j<3;j++{xl[i]+=A[i][j]*Xt[j]}};xl[0]+=a+b*rmt[t]
		var AP [3][3]float64;for i:=0;i<3;i++{for j:=0;j<3;j++{for k:=0;k<3;k++{AP[i][j]+=A[i][k]*sig[k][j]}}}
		var sl [3][3]float64;for i:=0;i<3;i++{for j:=0;j<3;j++{for k:=0;k<3;k++{sl[i][j]+=AP[i][k]*A[j][k]};sl[i][j]+=SSt[i][j]}}
		if math.IsNaN(yy[t][0]){
			var ft float64;for j:=0;j<3;j++{var s float64;for k:=0;k<3;k++{s+=c1[k]*sl[k][j]};ft+=s*c1[j]};ft+=Fct*Fct
			if ft<InnovVarFloor{ft=InnovVarFloor}
			var c1X float64;for j:=0;j<3;j++{c1X+=c1[j]*xl[j]};inn:=yy[t][1]-c1X-ps
			if t>0&&ft>0{pI=append(pI,inn/math.Sqrt(ft))}
			var K [3]float64;for i:=0;i<3;i++{for j:=0;j<3;j++{K[i]+=sl[i][j]*c1[j]};K[i]/=ft}
			for i:=0;i<3;i++{Xt[i]=xl[i]+K[i]*inn}
			var Kc [3][3]float64;for i:=0;i<3;i++{for j:=0;j<3;j++{for k:=0;k<3;k++{Kc[i][j]+=K[i]*c1[k]*sl[k][j]}}}
			for i:=0;i<3;i++{for j:=0;j<3;j++{sig[i][j]=sl[i][j]-Kc[i][j]}}
		}else{
			var CP [2][3]float64;for i:=0;i<2;i++{for j:=0;j<3;j++{for k:=0;k<3;k++{CP[i][j]+=C[i][k]*sl[k][j]}}}
			var Fm [2][2]float64;for i:=0;i<2;i++{for j:=0;j<2;j++{for k:=0;k<3;k++{Fm[i][j]+=CP[i][k]*C[j][k]}}};Fm[0][0]+=sN*sN;Fm[1][1]+=Fct*Fct
			if Fm[0][0]<InnovVarFloor{Fm[0][0]=InnovVarFloor};if Fm[1][1]<InnovVarFloor{Fm[1][1]=InnovVarFloor}
			var CX [2]float64;for i:=0;i<2;i++{for j:=0;j<3;j++{CX[i]+=C[i][j]*xl[j]}}
			it:=[2]float64{yy[t][0]-CX[0],yy[t][1]-CX[1]-ps}
			det:=Fm[0][0]*Fm[1][1]-Fm[0][1]*Fm[1][0]
			if det>0&&t>0{nI=append(nI,it[0]/math.Sqrt(Fm[0][0]));pI=append(pI,it[1]/math.Sqrt(Fm[1][1]))}
			iF:=[2][2]float64{{Fm[1][1]/det,-Fm[0][1]/det},{-Fm[1][0]/det,Fm[0][0]/det}}
			var SC [3][2]float64;for i:=0;i<3;i++{for j:=0;j<2;j++{for k:=0;k<3;k++{SC[i][j]+=sl[i][k]*C[j][k]}}}
			var K [3][2]float64;for i:=0;i<3;i++{for j:=0;j<2;j++{for k:=0;k<2;k++{K[i][j]+=SC[i][k]*iF[k][j]}}}
			for i:=0;i<3;i++{Xt[i]=xl[i];for j:=0;j<2;j++{Xt[i]+=K[i][j]*it[j]}}
			var KC [3][3]float64;for i:=0;i<3;i++{for j:=0;j<3;j++{for k:=0;k<2;k++{KC[i][j]+=K[i][k]*C[k][j]}}}
			var KS [3][3]float64;for i:=0;i<3;i++{for j:=0;j<3;j++{for k:=0;k<3;k++{KS[i][j]+=KC[i][k]*sl[k][j]}}}
			for i:=0;i<3;i++{for j:=0;j<3;j++{sig[i][j]=sl[i][j]-KS[i][j]}}
		}
	}
	return stddev(nI),stddev(pI)
}

func kalmanGainMedians(params [8]float64, yy [][2]float64, rmt []float64, sigmaT []float64) (float64, float64) {
	a:=params[0];b:=params[1];lm:=params[2];F:=params[3];sN:=params[4];Fc:=params[5];ps:=params[6];bt:=params[7]
	T:=len(yy);A:=[3][3]float64{{0,0,0},{1,1,0},{0,1-lm,lm}}
	f0:=F;if len(sigmaT)>0{f0=F*sigmaT[0]}
	SS:=[3][3]float64{};SS[0][0]=f0*f0
	c1:=[3]float64{bt,0,0};C:=[2][3]float64{{0,0,1},{bt,0,0}}
	var Xt [3]float64;sig:=SS;var kN,kP []float64
	for t:=0;t<T;t++{
		Ft:=F;Fct:=Fc;if t<len(sigmaT){Ft=F*sigmaT[t];Fct=Fc*sigmaT[t]}
		SSt:=[3][3]float64{};SSt[0][0]=Ft*Ft
		var xl [3]float64;for i:=0;i<3;i++{for j:=0;j<3;j++{xl[i]+=A[i][j]*Xt[j]}};xl[0]+=a+b*rmt[t]
		var AP [3][3]float64;for i:=0;i<3;i++{for j:=0;j<3;j++{for k:=0;k<3;k++{AP[i][j]+=A[i][k]*sig[k][j]}}}
		var sl [3][3]float64;for i:=0;i<3;i++{for j:=0;j<3;j++{for k:=0;k<3;k++{sl[i][j]+=AP[i][k]*A[j][k]};sl[i][j]+=SSt[i][j]}}
		if math.IsNaN(yy[t][0]){
			var ft float64;for j:=0;j<3;j++{var s float64;for k:=0;k<3;k++{s+=c1[k]*sl[k][j]};ft+=s*c1[j]};ft+=Fct*Fct
			if ft<InnovVarFloor{ft=InnovVarFloor}
			var K [3]float64;for i:=0;i<3;i++{for j:=0;j<3;j++{K[i]+=sl[i][j]*c1[j]};K[i]/=ft}
			kP=append(kP,K[0])
			var c1X float64;for j:=0;j<3;j++{c1X+=c1[j]*xl[j]};inn:=yy[t][1]-c1X-ps
			for i:=0;i<3;i++{Xt[i]=xl[i]+K[i]*inn}
			var Kc [3][3]float64;for i:=0;i<3;i++{for j:=0;j<3;j++{for k:=0;k<3;k++{Kc[i][j]+=K[i]*c1[k]*sl[k][j]}}}
			for i:=0;i<3;i++{for j:=0;j<3;j++{sig[i][j]=sl[i][j]-Kc[i][j]}}
		}else{
			var CP [2][3]float64;for i:=0;i<2;i++{for j:=0;j<3;j++{for k:=0;k<3;k++{CP[i][j]+=C[i][k]*sl[k][j]}}}
			var Fm [2][2]float64;for i:=0;i<2;i++{for j:=0;j<2;j++{for k:=0;k<3;k++{Fm[i][j]+=CP[i][k]*C[j][k]}}};Fm[0][0]+=sN*sN;Fm[1][1]+=Fct*Fct
			if Fm[0][0]<InnovVarFloor{Fm[0][0]=InnovVarFloor};if Fm[1][1]<InnovVarFloor{Fm[1][1]=InnovVarFloor}
			det:=Fm[0][0]*Fm[1][1]-Fm[0][1]*Fm[1][0];if det<=0{continue}
			iF:=[2][2]float64{{Fm[1][1]/det,-Fm[0][1]/det},{-Fm[1][0]/det,Fm[0][0]/det}}
			var SC [3][2]float64;for i:=0;i<3;i++{for j:=0;j<2;j++{for k:=0;k<3;k++{SC[i][j]+=sl[i][k]*C[j][k]}}}
			var K [3][2]float64;for i:=0;i<3;i++{for j:=0;j<2;j++{for k:=0;k<2;k++{K[i][j]+=SC[i][k]*iF[k][j]}}}
			kN=append(kN,K[0][0]);kP=append(kP,K[0][1])
			var CX [2]float64;for i:=0;i<2;i++{for j:=0;j<3;j++{CX[i]+=C[i][j]*xl[j]}}
			it:=[2]float64{yy[t][0]-CX[0],yy[t][1]-CX[1]-ps}
			for i:=0;i<3;i++{Xt[i]=xl[i];for j:=0;j<2;j++{Xt[i]+=K[i][j]*it[j]}}
			var KC [3][3]float64;for i:=0;i<3;i++{for j:=0;j<3;j++{for k:=0;k<2;k++{KC[i][j]+=K[i][k]*C[k][j]}}}
			var KS [3][3]float64;for i:=0;i<3;i++{for j:=0;j<3;j++{for k:=0;k<3;k++{KS[i][j]+=KC[i][k]*sl[k][j]}}}
			for i:=0;i<3;i++{for j:=0;j<3;j++{sig[i][j]=sl[i][j]-KS[i][j]}}
		}
	}
	return median(kN),median(kP)
}


// ─────────────────────────────────────────────────────────────────────────────
// Single as-of fitting
// ─────────────────────────────────────────────────────────────────────────────

func fitAssetUpTo(ra RawAsset, cutoff time.Time) (AssetSummary, error) {
	cutIdx := len(ra.allDates)
	for i, d := range ra.allDates { if d.After(cutoff) { cutIdx = i; break } }
	if cutIdx < 52 { return AssetSummary{}, fmt.Errorf("only %d obs before cutoff", cutIdx) }

	dates := ra.allDates[:cutIdx]; rct := ra.allRct[:cutIdx]
	rmt   := ra.allRmt[:cutIdx];   logNav := ra.allLogNav[:cutIdx]
	T := cutIdx
	navCnt := 0; for _, v := range logNav { if !math.IsNaN(v) { navCnt++ } }
	if navCnt < 8 { return AssetSummary{}, fmt.Errorf("only %d NAV obs", navCnt) }

	yy := make([][2]float64, T)
	for t := 0; t < T; t++ { yy[t] = [2]float64{logNav[t], rct[t]} }
	olsStart := T - OLSBetaWindowWeeks
	if olsStart < 0 { olsStart = 0 }
	alphaOLS, betaOLS := Engine.Coeff.Estimate(rct[olsStart:], rmt[olsStart:])
	if ra.asset.BetaBounds[0] > 0 { betaOLS = math.Max(ra.asset.BetaBounds[0], betaOLS) }
	if ra.asset.BetaBounds[1] < 100 { betaOLS = math.Min(ra.asset.BetaBounds[1], betaOLS) }
	params, negLL := FitSSM(ra.asset, yy, rmt, rct, alphaOLS, betaOLS)
	if negLL >= 1e9 {
		return AssetSummary{}, fmt.Errorf("MLE failed (negLL=%.0f)", negLL)
	}
	states := RunModel(params, yy, rmt, rct)
	if len(states[0]) == 0 {
		return AssetSummary{}, fmt.Errorf("filter returned empty states")
	}
	// Daily interpolation (full history, stats from trailing DailyStatsWindowDays)
	daily := InterpolateDailyReturns(dates, states[0], params, ra.daily)
	dStats := ComputeDailyStats(daily, DailyStatsWindowDays)

	return AssetSummary{
		Label: ra.asset.Label, Dates: dates,
		RStar: states[0], STrend: states[1], MSmooth: states[2],
		RProxy: rct, RMarket: rmt, LogNav: logNav,
		Params: params, BetaOLS: betaOLS, NegLogLik: negLL, T: T, NavObs: navCnt,
		Daily: daily, DailyStats: dStats,
	}, nil
}

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
