package main

// ══════════════════════════════════════════════════════════════════════════════
// config.go — Global configuration constants and runtime switches
//
// Edit these values to change model behaviour without touching any logic.
// ══════════════════════════════════════════════════════════════════════════════

const (
	// ── Window lengths ────────────────────────────────────────────────────

	// BetaOLSWindowWeeks — trailing window for computing output vol and
	// correlations from filtered r*.  104 weeks ≈ 2 years.
	BetaOLSWindowWeeks = 104

	// CalibWindowDays — maximum lookback for MLE-Kalman calibration.
	// 10 000 calendar days ≈ 1 428 weeks ≈ 27 years.  For assets with
	// shorter history the window is capped at available data.
	CalibWindowDays  = 10000
	CalibWindowWeeks = CalibWindowDays / 7

	// OLSBetaWindowWeeks — trailing window for the OLS regression that
	// produces the fixed alpha and beta fed into the state equation.
	// Set equal to CalibWindowWeeks so OLS and MLE see the same data.
	OLSBetaWindowWeeks = CalibWindowWeeks

	// ── Minimum data requirements ────────────────────────────────────────

	minNavObsForFit = 16  // skip windows with fewer quarterly NAV obs
	minWeeksForFit  = 156 // skip windows shorter than ~3 years
)

// ── IO paths ─────────────────────────────────────────────────────────────────
const (
	InputDir  = "inputs"
	OutputDir = "outputs"
)

// ── Runtime model switches (set by --regime flag in main.go) ─────────────────
var (
	// UseRTSSmoother: false = forward Kalman filter only (causal);
	//                 true  = RTS backward smoother (retrospective).
	UseRTSSmoother = false

	// ResidVolMode: "std"   = constant F (homoskedastic);
	//              "garch" = GARCH(1,1) time-varying σ_t.
	ResidVolMode = "std"

	// KalmanMode: "fast" = unrolled zero-alloc NLL (3-5× faster, default);
	//             "core" = reference 3×3 matrix implementation.
	// Both produce identical NLL values. "fast" is used for MLE hot path;
	// state extraction always uses "core" (needs stored states).
	KalmanMode = "fast"

	// InnovVarFloor: minimum innovation variance in the Kalman filter.
	// Prevents the filter from becoming overconfident when GARCH sigma
	// is low, which causes innov²/ft to explode for moderate innovations.
	// MATLAB equivalent: 'tol' parameter in ssm.estimate().
	// Set to 0 to disable (pure constant-F mode is unaffected).
	InnovVarFloor = 1e-6

	// DailyStatsWindowDays: trailing window for daily vol/corr statistics.
	// 500 business days ≈ 2 years, comparable to BetaOLSWindowWeeks = 104.
	DailyStatsWindowDays = 500

	// InterpMode: daily interpolation method.
	//   "proxy" — proxy-only texture (default)
	//   "model" — state equation (α + β×r_market) + proxy residual texture
	InterpMode = "proxy"

	// ── State-equation coefficient source ────────────────────────────────
	// r*_t = alpha + beta · rmt + F · eta_t
	//
	// FixAlphaOLS = true  → alpha fixed from OLS intercept (not in MLE)
	//            = false → alpha is a free MLE parameter (Python notebook default)
	// FixBetaOLS  = true  → beta fixed from OLS slope (Python notebook default)
	//            = false → beta is a free MLE parameter
	//
	// Combinations:
	//   both true  → 6 free MLE params (tightest, most stable)
	//   alpha free → 7 free MLE params (matches Python notebook exactly)
	//   beta free  → 7 free MLE params
	//   both free  → 8 free MLE params (most flexible, slowest)
	FixAlphaOLS = false // default: alpha free in MLE
	FixBetaOLS  = false // default: beta free in MLE
)
