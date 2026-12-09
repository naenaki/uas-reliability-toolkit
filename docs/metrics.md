# Metric Definitions

| Metric | Formula | What it tells you |
|---|---|---|
| **Unit flight hours** | fleet flight hours × quantity per aircraft | Exposure. Six motors per aircraft means each flight hour is six motor-hours. |
| **MTBUR** (mean time between unscheduled removals) | unit hours ÷ all removals | What maintenance and spares planning experience. |
| **MTBF** (mean time between failures) | unit hours ÷ confirmed failures | The part's true reliability. Used by engineering. |
| **NFF rate** | NFF findings ÷ closed returns | Share of removed parts that weren't broken. High = troubleshooting gap. |
| **Failure rate** | confirmed failures ÷ unit hours × 1,000 | Failures per 1,000 unit hours; comparable across parts. |
| **Removal rate (trend)** | removals in month ÷ fleet hours in month × 1,000 | Normalizes for fleet growth: more flying means more removals, and that alone isn't a reliability problem. |
| **Turnaround** | disposition date − received date | Analysis speed. |
| **Days open** | as-of date − removal date | Backlog age, measured against the SLA. |

## Why MTBUR and MTBF differ
Every NFF removal lowers MTBUR but not MTBF. A large gap between them means parts
are being pulled that work. Each one costs a part swap, shipping, bench time and
aircraft downtime, with no reliability gain.

## Watch-list logic
For each part, compare the removal rate in the last 3 months with the rate in all
earlier months (the baseline). Flag it when all three hold:

1. **Ratio ≥ 1.5×.** The rise is big enough to matter.
2. **≥ 3 removals in the window.** Going from 0 to 1 isn't a trend.
3. **Statistically significant.** If the baseline rate were still true, the number of
   removals is Poisson-distributed with mean = baseline rate × recent hours. The
   p-value is the chance of seeing at least this many anyway. The threshold is
   0.05 ÷ number of parts (Bonferroni correction), because checking many parts at
   once makes a chance spike somewhere likely.

**Why removals and not confirmed failures?** A removal is known the day it happens.
The confirmed finding can sit in analysis for weeks, so using removals gives earlier
warning. The confirmed failure mode is then used to explain the spike.

**Validation:** across 15 randomly generated datasets with a planted ESC spike, the
watch list caught the spike in 14 and raised 1 false alarm across 105 checks of
unchanged parts.

## Known limitations
- Open returns have no finding yet, so MTBF is slightly optimistic until they close.
- Fleet-level hours are used for every installed position. Per-serial time tracking
  would allow Weibull analysis (infant mortality vs. wear-out). That's on the roadmap.
- Months with very few fleet hours give unstable rates and are omitted from trend charts.
