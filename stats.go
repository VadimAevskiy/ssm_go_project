package main

import (
	"strings"
	"fmt"
	"math"
	"sort"
	"strconv"
)

// ══════════════════════════════════════════════════════════════════════════════
// stats.go — Statistical utility functions
// ══════════════════════════════════════════════════════════════════════════════

func annVol(r []float64) float64 {
	if len(r) < 2 { return math.NaN() }
	var sum, sum2 float64; n := float64(len(r))
	for _, v := range r { sum += v; sum2 += v * v }
	mean := sum / n
	vari := (sum2/n - mean*mean) * n / (n - 1)
	if vari < 0 { vari = 0 }
	return math.Sqrt(vari) * math.Sqrt(52)
}

func annGeomRet(r []float64) float64 {
	if len(r) == 0 { return math.NaN() }
	prod := 1.0
	for _, v := range r { prod *= math.Exp(v) }
	return math.Pow(prod, 52.0/float64(len(r))) - 1
}

func safeSharpe(ret, vol float64) float64 {
	if vol <= 0 || math.IsNaN(vol) || math.IsNaN(ret) { return math.NaN() }
	return ret / vol
}

func ff(v float64) string {
	if math.IsNaN(v) || math.IsInf(v, 0) { return "" }
	return fmt.Sprintf("%.10f", v)
}


// ══════════════════════════════════════════════════════════════════════════════
// rolling.go
// ══════════════════════════════════════════════════════════════════════════════

func acf1(r []float64) float64 {
	if len(r) < 3 { return math.NaN() }
	var sum float64; for _, v := range r { sum += v }
	mean := sum / float64(len(r))
	var c0, c1 float64
	for _, v := range r { c0 += (v-mean)*(v-mean) }
	for i := 1; i < len(r); i++ { c1 += (r[i]-mean)*(r[i-1]-mean) }
	if c0 == 0 { return math.NaN() }
	return c1/c0
}
func varES(r []float64, alpha float64) (float64, float64) {
	if len(r) == 0 { return math.NaN(), math.NaN() }
	s := make([]float64, len(r)); copy(s, r); sort.Float64s(s)
	idx := int(math.Floor(alpha*float64(len(s)))); if idx >= len(s) { idx = len(s)-1 }
	v95 := s[idx]; var es float64; cnt := 0
	for _, v := range s { if v <= v95 { es += v; cnt++ } }
	if cnt == 0 { return v95, v95 }
	return v95, es/float64(cnt)
}
func correlation(x, y []float64) float64 {
	n := len(x); if n != len(y) || n < 3 { return math.NaN() }
	var sx, sy, sxx, syy, sxy float64; fn := float64(n)
	for i := range x { sx += x[i]; sy += y[i]; sxx += x[i]*x[i]; syy += y[i]*y[i]; sxy += x[i]*y[i] }
	num := sxy - sx*sy/fn; den := math.Sqrt((sxx-sx*sx/fn)*(syy-sy*sy/fn))
	if den == 0 { return math.NaN() }; return num/den
}
func variance(r []float64) float64 {
	if len(r) < 2 { return math.NaN() }
	var sum, sum2 float64; n := float64(len(r))
	for _, v := range r { sum += v; sum2 += v*v }
	mean := sum/n; return sum2/n - mean*mean
}
func rmse(pred, actual []float64) float64 {
	if len(pred) != len(actual) || len(pred) == 0 { return math.NaN() }
	var s float64; for i := range pred { d := pred[i]-actual[i]; s += d*d }
	return math.Sqrt(s/float64(len(pred)))
}
func median(s []float64) float64 {
	if len(s) == 0 { return math.NaN() }
	c := make([]float64, len(s)); copy(c, s); sort.Float64s(c); n := len(c)
	if n%2 == 1 { return c[n/2] }; return (c[n/2-1]+c[n/2])/2
}
func mean(s []float64) float64 {
	if len(s) == 0 { return math.NaN() }
	var sum float64; for _, v := range s { sum += v }; return sum/float64(len(s))
}
func stddev(s []float64) float64 {
	if len(s) < 2 { return math.NaN() }
	m := mean(s); var v float64
	for _, x := range s { v += (x-m)*(x-m) }
	return math.Sqrt(v/float64(len(s)))
}
func quantile(s []float64, q float64) float64 {
	if len(s) == 0 { return math.NaN() }
	c := make([]float64, len(s)); copy(c, s); sort.Float64s(c)
	idx := q * float64(len(c)-1)
	lo := int(math.Floor(idx)); hi := int(math.Ceil(idx))
	if lo == hi { return c[lo] }
	return c[lo]*(float64(hi)-idx) + c[hi]*(idx-float64(lo))
}
func rangeWithPad(vals []float64, pad float64) (float64, float64) {
	lo, hi := math.Inf(1), math.Inf(-1)
	for _, v := range vals { if !math.IsNaN(v) && !math.IsInf(v,0) { if v<lo{lo=v}; if v>hi{hi=v} } }
	if math.IsInf(lo,1) { return 0, 1 }
	p := (hi-lo)*pad; if p==0{p=0.05}
	return lo-p, hi+p
}
func hexToRGB(hex string) (int, int, int) {
	hex = strings.TrimPrefix(hex, "#")
	if len(hex) != 6 { return 100, 100, 200 }
	r, _ := strconv.ParseInt(hex[0:2], 16, 32)
	g, _ := strconv.ParseInt(hex[2:4], 16, 32)
	b, _ := strconv.ParseInt(hex[4:6], 16, 32)
	return int(r), int(g), int(b)
}
func itoa(i int) string { return strconv.Itoa(i) }
