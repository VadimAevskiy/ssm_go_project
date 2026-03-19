#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# Comprehensive run: all main config combinations
#   Vol+Smoother: std_filter (4) / garch_filter (3) / std_rts (2) / garch_rts (1)
#   Alpha:       MLE (default) / OLS (--fix-alpha)
#   Beta:        MLE (default) / OLS (--fix-beta)
#   Mode:        both (full + rolling)
#
# Total: 4 regimes × 2 alpha × 2 beta = 16 configurations
# Cross-run aggregation runs automatically after each ./ssm invocation.
# ══════════════════════════════════════════════════════════════════════════════

set -e
START=$(date +%s)

run=0
total=16

for vol in "4:std_filter" "3:garch_filter" "2:std_rts" "1:garch_rts"; do
    regime="${vol%%:*}"
    vlabel="${vol##*:}"
    for alpha_flag in "" "--fix-alpha"; do
        for beta_flag in "" "--fix-beta"; do
            run=$((run + 1))
            alabel="alphaMLE"; if [ -n "$alpha_flag" ]; then alabel="alphaOLS"; fi
            blabel="betaMLE";  if [ -n "$beta_flag" ];  then blabel="betaOLS";  fi
            echo ""
            echo "═══════════════════════════════════════════════════════════"
            echo "  RUN $run/$total: $vlabel / $alabel / $blabel"
            echo "═══════════════════════════════════════════════════════════"
            ./ssm --mode both --regime "$regime" $alpha_flag $beta_flag || echo "  ⚠ Run $run failed"
        done
    done
done

END=$(date +%s)
ELAPSED=$((END - START))
MINS=$((ELAPSED / 60))
SECS=$((ELAPSED % 60))

echo ""
echo "═══════════════════════════════════════════════════════════"
echo "  ALL $total RUNS COMPLETE in ${MINS}m${SECS}s"
echo "═══════════════════════════════════════════════════════════"
echo ""

# Final cross-run aggregation (picks up all outputs/*/)
echo "Running cross-run aggregation..."
./ssm --mode aggregate

echo ""
echo "Output directories:"
ls -d outputs/*/
echo ""
echo "Aggregated files:"
ls -la outputs/aggregated/ 2>/dev/null || echo "  (none)"
