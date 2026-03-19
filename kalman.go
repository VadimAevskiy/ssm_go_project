package main

import "math"

// ══════════════════════════════════════════════════════════════════════════════
// kalman.go — Reference Kalman filter implementation
//
// BGG (2022) 3-state SSM:  x = [r*, s, m]
//   State:       x_t = A · x_{t-1} + [alpha + beta*rm_t, 0, 0] + B · eta_t
//   Observation: y_t = C · x_t + [0, psi] + D · eps_t
//
// A = [[0,0,0],[1,1,0],[0,1-λ,λ]]   C = [[0,0,1],[βc,0,0]]
// B = diag(F,0,0)                     D = diag(σ_nav, Fc)
//
// Used for state extraction (storeStates=true) and as GARCH fallback.
// For MLE optimisation hot path, use nllFast in kalman_fast.go.
// ══════════════════════════════════════════════════════════════════════════════

func RunKalman(params [8]float64, yy [][2]float64, rmt []float64, storeStates bool) KalmanResult {
	return runKalmanCore(params, yy, rmt, nil, storeStates)
}

// RunKalmanGARCH is like RunKalman but with a GARCH-scaled noise vector.
func RunKalmanGARCH(params [8]float64, yy [][2]float64, rmt []float64, sigmaT []float64, storeStates bool) KalmanResult {
	return runKalmanCore(params, yy, rmt, sigmaT, storeStates)
}

func runKalmanCore(params [8]float64, yy [][2]float64, rmt []float64, sigmaT []float64, storeStates bool) KalmanResult {
	alpha := params[0]; beta := params[1]; lambd := params[2]
	F     := params[3]; signN := params[4]; Fc    := params[5]
	psi   := params[6]; beti  := params[7]

	T  := len(yy)
	A  := [3][3]float64{{0, 0, 0}, {1, 1, 0}, {0, 1 - lambd, lambd}}
	c1 := [3]float64{beti, 0, 0}
	C  := [2][3]float64{{0, 0, 1}, {beti, 0, 0}}

	llfn := -0.5 * 2.0 * float64(T-1) * math.Log(2*math.Pi)

	// Initial process noise (constant unless GARCH)
	SS := [3][3]float64{}
	f0 := F; if len(sigmaT) > 0 { f0 = F * sigmaT[0] }
	SS[0][0] = f0 * f0

	var Xt [3]float64
	sigmat := SS

	var states [3][]float64
	if storeStates {
		states[0] = make([]float64, T)
		states[1] = make([]float64, T)
		states[2] = make([]float64, T)
	}

	for t := 0; t < T; t++ {
		// Time-varying noise scales (MATLAB: B{t}=[F*vol(t)...], D{t}=diag([..,Fc*vol(t)]))
		Ft := F; Fct := Fc
		if len(sigmaT) > t { Ft = F * sigmaT[t]; Fct = Fc * sigmaT[t] }
		SS_t := [3][3]float64{}
		SS_t[0][0] = Ft * Ft

		// Predict
		var Xt_lag [3]float64
		for i := 0; i < 3; i++ {
			for j := 0; j < 3; j++ { Xt_lag[i] += A[i][j] * Xt[j] }
		}
		Xt_lag[0] += alpha + beta*rmt[t]

		var AP [3][3]float64
		for i := 0; i < 3; i++ {
			for j := 0; j < 3; j++ {
				for k := 0; k < 3; k++ { AP[i][j] += A[i][k] * sigmat[k][j] }
			}
		}
		var sigmat_lag [3][3]float64
		for i := 0; i < 3; i++ {
			for j := 0; j < 3; j++ {
				for k := 0; k < 3; k++ { sigmat_lag[i][j] += AP[i][k] * A[j][k] }
				sigmat_lag[i][j] += SS_t[i][j]
			}
		}

		// Update
		navPresent := !math.IsNaN(yy[t][0])
		if !navPresent {
			var c1P [3]float64
			for j := 0; j < 3; j++ {
				for k := 0; k < 3; k++ { c1P[j] += c1[k] * sigmat_lag[k][j] }
			}
			var ft float64
			for j := 0; j < 3; j++ { ft += c1P[j] * c1[j] }
			ft += Fct * Fct
			if ft < InnovVarFloor { ft = InnovVarFloor }
			var c1X float64
			for j := 0; j < 3; j++ { c1X += c1[j] * Xt_lag[j] }
			innov := yy[t][1] - c1X - psi
			if t > 0 { llfn -= 0.5*math.Log(ft) + 0.5*(innov*innov)/ft }
			var K [3]float64
			for i := 0; i < 3; i++ {
				for j := 0; j < 3; j++ { K[i] += sigmat_lag[i][j] * c1[j] }
				K[i] /= ft
			}
			for i := 0; i < 3; i++ { Xt[i] = Xt_lag[i] + K[i]*innov }
			var Kc1P [3][3]float64
			for i := 0; i < 3; i++ {
				for j := 0; j < 3; j++ {
					for k := 0; k < 3; k++ { Kc1P[i][j] += K[i] * c1[k] * sigmat_lag[k][j] }
				}
			}
			for i := 0; i < 3; i++ {
				for j := 0; j < 3; j++ { sigmat[i][j] = sigmat_lag[i][j] - Kc1P[i][j] }
			}
		} else {
			var CP [2][3]float64
			for i := 0; i < 2; i++ {
				for j := 0; j < 3; j++ {
					for k := 0; k < 3; k++ { CP[i][j] += C[i][k] * sigmat_lag[k][j] }
				}
			}
			var Fmat [2][2]float64
			for i := 0; i < 2; i++ {
				for j := 0; j < 2; j++ {
					for k := 0; k < 3; k++ { Fmat[i][j] += CP[i][k] * C[j][k] }
				}
			}
			Fmat[0][0] += signN * signN; Fmat[1][1] += Fct * Fct
			if Fmat[0][0] < InnovVarFloor { Fmat[0][0] = InnovVarFloor }
			if Fmat[1][1] < InnovVarFloor { Fmat[1][1] = InnovVarFloor }
			var CX [2]float64
			for i := 0; i < 2; i++ {
				for j := 0; j < 3; j++ { CX[i] += C[i][j] * Xt_lag[j] }
			}
			itat := [2]float64{yy[t][0] - CX[0], yy[t][1] - CX[1] - psi}
			det  := Fmat[0][0]*Fmat[1][1] - Fmat[0][1]*Fmat[1][0]
			if det < 1e-30 { det = 1e-30 }
			invF := [2][2]float64{
				{Fmat[1][1] / det, -Fmat[0][1] / det},
				{-Fmat[1][0] / det, Fmat[0][0] / det},
			}
			if t > 0 {
				var Finv_itat [2]float64
				for i := 0; i < 2; i++ {
					for j := 0; j < 2; j++ { Finv_itat[i] += invF[i][j] * itat[j] }
				}
				var quad float64
				for i := 0; i < 2; i++ { quad += itat[i] * Finv_itat[i] }
				llfn -= 0.5*math.Log(det) + 0.5*quad
			}
			var SigCT [3][2]float64
			for i := 0; i < 3; i++ {
				for j := 0; j < 2; j++ {
					for k := 0; k < 3; k++ { SigCT[i][j] += sigmat_lag[i][k] * C[j][k] }
				}
			}
			var K [3][2]float64
			for i := 0; i < 3; i++ {
				for j := 0; j < 2; j++ {
					for k := 0; k < 2; k++ { K[i][j] += SigCT[i][k] * invF[k][j] }
				}
			}
			for i := 0; i < 3; i++ {
				Xt[i] = Xt_lag[i]
				for j := 0; j < 2; j++ { Xt[i] += K[i][j] * itat[j] }
			}
			var KC [3][3]float64
			for i := 0; i < 3; i++ {
				for j := 0; j < 3; j++ {
					for k := 0; k < 2; k++ { KC[i][j] += K[i][k] * C[k][j] }
				}
			}
			var KCSig [3][3]float64
			for i := 0; i < 3; i++ {
				for j := 0; j < 3; j++ {
					for k := 0; k < 3; k++ { KCSig[i][j] += KC[i][k] * sigmat_lag[k][j] }
				}
			}
			for i := 0; i < 3; i++ {
				for j := 0; j < 3; j++ { sigmat[i][j] = sigmat_lag[i][j] - KCSig[i][j] }
			}
		}
		if storeStates {
			states[0][t] = Xt[0]; states[1][t] = Xt[1]; states[2][t] = Xt[2]
		}
	}

	negLL := -llfn
	if math.IsNaN(negLL) || math.IsInf(negLL, 0) { negLL = 1e10 }
	return KalmanResult{NegLogLik: negLL, States: states}
}

// ─────────────────────────────────────────────────────────────────────────────
// RunModel: respects config flags (GARCH + RTS)
// Call this everywhere instead of RunKalman directly for state extraction.
