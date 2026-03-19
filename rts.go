package main

import "math"

// ══════════════════════════════════════════════════════════════════════════════
// rts.go — Rauch-Tung-Striebel backward smoother
//
// Runs a forward Kalman pass, then a backward pass that uses future data to
// refine each state estimate.  Produces smoother r* series (better in-sample)
// but is NOT causal — enabled only when UseRTSSmoother = true.
// ══════════════════════════════════════════════════════════════════════════════

func RunRTS(params [8]float64, yy [][2]float64, rmt []float64, sigmaT []float64) RTSResult {
	alpha := params[0]; beta := params[1]; lambd := params[2]
	F     := params[3]; signN := params[4]; Fc    := params[5]
	psi   := params[6]; beti  := params[7]

	T := len(yy)
	A := [3][3]float64{{0, 0, 0}, {1, 1, 0}, {0, 1 - lambd, lambd}}
	c1 := [3]float64{beti, 0, 0}
	C  := [2][3]float64{{0, 0, 1}, {beti, 0, 0}}

	// Storage for forward pass
	Xt_t   := make([][3]float64, T) // filtered means
	Pt_t   := make([][3][3]float64, T) // filtered covariances
	Xt_lag := make([][3]float64, T) // predicted means
	Pt_lag := make([][3][3]float64, T) // predicted covariances

	var Xt [3]float64
	SS := [3][3]float64{}
	// Use first sigmaT value for initial covariance
	f0 := F; if len(sigmaT) > 0 { f0 = F * sigmaT[0] }
	SS[0][0] = f0 * f0
	sigmat := SS

	// ── Forward pass ─────────────────────────────────────────────────────────
	for t := 0; t < T; t++ {
		// Time-varying noise scales (MATLAB: B{t}=[F*vol(t)...], D{t}=diag([..,Fc*vol(t)]))
		Ft := F; Fct := Fc
		if len(sigmaT) > t { Ft = F * sigmaT[t]; Fct = Fc * sigmaT[t] }
		SS_t := [3][3]float64{}
		SS_t[0][0] = Ft * Ft

		// Predict
		var xl [3]float64
		for i := 0; i < 3; i++ {
			for j := 0; j < 3; j++ { xl[i] += A[i][j] * Xt[j] }
		}
		xl[0] += alpha + beta*rmt[t]

		var AP [3][3]float64
		for i := 0; i < 3; i++ {
			for j := 0; j < 3; j++ {
				for k := 0; k < 3; k++ { AP[i][j] += A[i][k] * sigmat[k][j] }
			}
		}
		var sl [3][3]float64
		for i := 0; i < 3; i++ {
			for j := 0; j < 3; j++ {
				for k := 0; k < 3; k++ { sl[i][j] += AP[i][k] * A[j][k] }
				sl[i][j] += SS_t[i][j]
			}
		}

		Xt_lag[t] = xl
		Pt_lag[t] = sl

		// Update (same as RunKalman)
		navPresent := !math.IsNaN(yy[t][0])
		if !navPresent {
			var ft float64
			for j := 0; j < 3; j++ {
				var s float64
				for k := 0; k < 3; k++ { s += c1[k] * sl[k][j] }
				ft += s * c1[j]
			}
			ft += Fct * Fct
			if ft < InnovVarFloor { ft = InnovVarFloor }
			var c1X float64
			for j := 0; j < 3; j++ { c1X += c1[j] * xl[j] }
			innov := yy[t][1] - c1X - psi
			var K [3]float64
			for i := 0; i < 3; i++ {
				for j := 0; j < 3; j++ { K[i] += sl[i][j] * c1[j] }
				K[i] /= ft
			}
			for i := 0; i < 3; i++ { Xt[i] = xl[i] + K[i]*innov }
			var Kc [3][3]float64
			for i := 0; i < 3; i++ {
				for j := 0; j < 3; j++ {
					for k := 0; k < 3; k++ { Kc[i][j] += K[i] * c1[k] * sl[k][j] }
				}
			}
			for i := 0; i < 3; i++ {
				for j := 0; j < 3; j++ { sigmat[i][j] = sl[i][j] - Kc[i][j] }
			}
		} else {
			var CP [2][3]float64
			for i := 0; i < 2; i++ {
				for j := 0; j < 3; j++ {
					for k := 0; k < 3; k++ { CP[i][j] += C[i][k] * sl[k][j] }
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
			det := Fmat[0][0]*Fmat[1][1] - Fmat[0][1]*Fmat[1][0]
			if det <= 0 { Xt_t[t] = Xt; Pt_t[t] = sigmat; continue }
			invF := [2][2]float64{
				{Fmat[1][1] / det, -Fmat[0][1] / det},
				{-Fmat[1][0] / det, Fmat[0][0] / det},
			}
			var CX [2]float64
			for i := 0; i < 2; i++ {
				for j := 0; j < 3; j++ { CX[i] += C[i][j] * xl[j] }
			}
			itat := [2]float64{yy[t][0] - CX[0], yy[t][1] - CX[1] - psi}
			var SC [3][2]float64
			for i := 0; i < 3; i++ {
				for j := 0; j < 2; j++ {
					for k := 0; k < 3; k++ { SC[i][j] += sl[i][k] * C[j][k] }
				}
			}
			var K [3][2]float64
			for i := 0; i < 3; i++ {
				for j := 0; j < 2; j++ {
					for k := 0; k < 2; k++ { K[i][j] += SC[i][k] * invF[k][j] }
				}
			}
			for i := 0; i < 3; i++ {
				Xt[i] = xl[i]
				for j := 0; j < 2; j++ { Xt[i] += K[i][j] * itat[j] }
			}
			var KC [3][3]float64
			for i := 0; i < 3; i++ {
				for j := 0; j < 3; j++ {
					for k := 0; k < 2; k++ { KC[i][j] += K[i][k] * C[k][j] }
				}
			}
			var KS [3][3]float64
			for i := 0; i < 3; i++ {
				for j := 0; j < 3; j++ {
					for k := 0; k < 3; k++ { KS[i][j] += KC[i][k] * sl[k][j] }
				}
			}
			for i := 0; i < 3; i++ {
				for j := 0; j < 3; j++ { sigmat[i][j] = sl[i][j] - KS[i][j] }
			}
		}
		Xt_t[t] = Xt
		Pt_t[t] = sigmat
	}

	// ── RTS backward pass ─────────────────────────────────────────────────────
	// Initialise smoother at last filtered state
	xs := make([][3]float64, T)
	Ps := make([][3][3]float64, T)
	xs[T-1] = Xt_t[T-1]
	Ps[T-1] = Pt_t[T-1]

	for t := T - 2; t >= 0; t-- {
		// Smoother gain: G_t = P_{t|t} * A^T * P_{t+1|t}^{-1}
		// We need inverse of Pt_lag[t+1] (3x3)
		pLagInv, ok := inv3x3(Pt_lag[t+1])
		if !ok {
			// Fallback: copy filtered
			xs[t] = Xt_t[t]; Ps[t] = Pt_t[t]; continue
		}

		// G = P_{t|t} * A^T * pLagInv
		var PAT [3][3]float64
		for i := 0; i < 3; i++ {
			for j := 0; j < 3; j++ {
				for k := 0; k < 3; k++ { PAT[i][j] += Pt_t[t][i][k] * A[j][k] } // A^T
			}
		}
		var G [3][3]float64
		for i := 0; i < 3; i++ {
			for j := 0; j < 3; j++ {
				for k := 0; k < 3; k++ { G[i][j] += PAT[i][k] * pLagInv[k][j] }
			}
		}

		// xs_t = x_{t|t} + G * (xs_{t+1} - x_{t+1|t})
		var diff [3]float64
		for i := 0; i < 3; i++ { diff[i] = xs[t+1][i] - Xt_lag[t+1][i] }
		for i := 0; i < 3; i++ {
			xs[t][i] = Xt_t[t][i]
			for j := 0; j < 3; j++ { xs[t][i] += G[i][j] * diff[j] }
		}

		// Ps_t = P_{t|t} + G * (Ps_{t+1} - P_{t+1|t}) * G^T
		var diffP [3][3]float64
		for i := 0; i < 3; i++ {
			for j := 0; j < 3; j++ { diffP[i][j] = Ps[t+1][i][j] - Pt_lag[t+1][i][j] }
		}
		var GdP [3][3]float64
		for i := 0; i < 3; i++ {
			for j := 0; j < 3; j++ {
				for k := 0; k < 3; k++ { GdP[i][j] += G[i][k] * diffP[k][j] }
			}
		}
		for i := 0; i < 3; i++ {
			for j := 0; j < 3; j++ {
				Ps[t][i][j] = Pt_t[t][i][j]
				for k := 0; k < 3; k++ { Ps[t][i][j] += GdP[i][k] * G[j][k] } // G^T
			}
		}
	}

	var states [3][]float64
	states[0] = make([]float64, T)
	states[1] = make([]float64, T)
	states[2] = make([]float64, T)
	for t := 0; t < T; t++ {
		states[0][t] = xs[t][0]
		states[1][t] = xs[t][1]
		states[2][t] = xs[t][2]
	}
	return RTSResult{States: states}
}

// inv3x3 inverts a 3×3 matrix. Returns (inverse, true) or (zero, false) if singular.
func inv3x3(m [3][3]float64) ([3][3]float64, bool) {
	det := m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1]) -
		m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0]) +
		m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0])
	if math.Abs(det) < 1e-20 {
		return [3][3]float64{}, false
	}
	inv := [3][3]float64{}
	inv[0][0] = (m[1][1]*m[2][2] - m[1][2]*m[2][1]) / det
	inv[0][1] = (m[0][2]*m[2][1] - m[0][1]*m[2][2]) / det
	inv[0][2] = (m[0][1]*m[1][2] - m[0][2]*m[1][1]) / det
	inv[1][0] = (m[1][2]*m[2][0] - m[1][0]*m[2][2]) / det
	inv[1][1] = (m[0][0]*m[2][2] - m[0][2]*m[2][0]) / det
	inv[1][2] = (m[0][2]*m[1][0] - m[0][0]*m[1][2]) / det
	inv[2][0] = (m[1][0]*m[2][1] - m[1][1]*m[2][0]) / det
	inv[2][1] = (m[0][1]*m[2][0] - m[0][0]*m[2][1]) / det
	inv[2][2] = (m[0][0]*m[1][1] - m[0][1]*m[1][0]) / det
	return inv, true
}


// ══════════════════════════════════════════════════════════════════════════════
// optimizer.go
// ══════════════════════════════════════════════════════════════════════════════

// ─────────────────────────────────────────────────────────────────────────────
// Nelder-Mead simplex minimiser
// ─────────────────────────────────────────────────────────────────────────────
