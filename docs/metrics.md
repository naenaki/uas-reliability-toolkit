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

## Weibull life analysis
The Weibull distribution describes how long parts last. Its **shape β** tells you
what kind of failure you're dealing with, and that decides the fix:

| β | Pattern | What it means | What to do |
|---|---|---|---|
| < 1 | Early-life (infant mortality) | Weak units fail fast; survivors are fine | Screen or burn-in, quarantine the lot, supplier corrective action |
| ≈ 1 | Random | Age doesn't matter (impact, handling, environment) | Remove the cause; scheduled replacement won't help |
| > 1 | Wear-out | Older parts fail more | Scheduled inspection or replacement interval |

- **Suspensions count.** Units still flying, and units removed for other reasons, have
  survived that long without failing from this mode. The fit uses maximum likelihood
  with right censoring. A unit test shows that dropping suspensions makes a part look
  much worse than it is.
- **A pattern is only assigned when the whole 95% confidence interval for β agrees**
  (e.g. the interval is entirely above 1). Otherwise it's "Random / not yet clear".
- **B10 life** = hours by which 10% of units fail from that mode. It's a common
  starting point for setting an inspection interval.
- **Mixed populations.** When one bad lot is mixed with good lots, a single fit for
  the whole part gives a strange shape. The lot screen separates them first.
- **Validation:** fitting data drawn from known Weibull distributions (β = 0.6, 1.0,
  3.0, with heavy censoring) recovers β within 10%. On the demo data, propeller erosion
  (true β = 3.0) fits β = 2.65, and the bad lot comes out early-life in 10 of 10 random
  datasets.

## Supplier lot screen
Each lot's confirmed failures per unit hour (total hours flown by that lot's units)
is compared with all other lots of the same part. A lot is flagged at ≥ 2× with 3+
failures and significance after Bonferroni correction across every lot tested.
Then a Weibull fit for the flagged lot shows *how* it fails.

## Site comparison
For each failure mode with 3+ confirmed failures, each site's rate per 1,000 FH is
compared with the rest of the fleet (Poisson test, Bonferroni-corrected across all
site × mode comparisons). With small counts, big ratios happen by chance often; the
significance test is what separates a real environmental effect from noise.

## Real-flight health screening
Computed from real PX4 ULog files (public uploads to PX4 Flight Review):

| Indicator | Source | Points to |
|---|---|---|
| Vibration p95 | `vehicle_imu_status.accel_vibration_metric`, worst IMU, armed | Props, motor mounts, IMU isolation |
| Lowest cell voltage | pack voltage 1st percentile ÷ cell count | Battery |
| Cell imbalance | `battery_status.max_cell_voltage_delta` (smart batteries only) | Battery |
| Internal resistance | −slope of voltage vs. current over short windows, with a time term to remove the discharge trend | Battery aging |
| GPS | min satellites used, p95 horizontal error (3D fix, armed) | GNSS receiver/antenna |
| Motor imbalance | (max − min mean motor command) ÷ mean | Motor, ESC, prop, CG |

PX4's documentation gives few hard limits, so each flight is benchmarked against the
other flights using the **modified z-score**, 0.6745 × (x − median) / MAD, and
flagged at |z| > 3.5 in the "bad" direction (Iglewicz & Hoaglin). Median and MAD
aren't dragged by the outliers they're trying to find, which a mean and standard
deviation would be.

The sample mixes many operators and setups, so it isn't one fleet. On a real fleet
the same method would benchmark each aircraft against identical aircraft, which is
far more sensitive.

## Known limitations
- Open returns have no finding yet, so MTBF is slightly optimistic until they close.
- Months with very few fleet hours give unstable rates and are omitted from trend charts.
