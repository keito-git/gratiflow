# A2 — Sensitivity of the fading controller to its own parameters

Reviewer 1, comments #3 (parameter justification) and #4 (sensitivity depth).

Ground-truth proxy SRR throughout; no LLM judgment, no API call.


## S1. Four multiplier regimes at a matched sample size (20 paired-RNG seeds)

The submitted Table 4 reported the baseline over 20 seeds and the other three regimes over a single seed (10 personas), so its `Seeds` column mixed two units and the rows were not comparable. All four regimes are re-run here over the same 20 seeds.

### S1a. Paired RNG (identical draw stream for both conditions)

| Regime | mult (H/M/L) | Seeds | Mean A-B | SD | 95% CI | d_z | Wilcoxon p | Seeds A>B |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.5/1.2/1.8 | 20 | +0.0993 | 0.0617 | [+0.0704, +0.1282] | 1.61 | 1.335e-05 | 18/20 |
| compressed | 0.8/1.0/1.2 | 20 | +0.0430 | 0.0460 | [+0.0214, +0.0645] | 0.93 | 0.0002098 | 17/20 |
| flat | 1.0/1.0/1.0 | 20 | +0.0000 | 0.0000 | [+0.0000, +0.0000] | n/a | n/a | 0/20 |
| reversed | 1.8/1.2/0.5 | 20 | -0.1397 | 0.0724 | [-0.1736, -0.1058] | -1.93 | 9.537e-06 | 2/20 |

### S1b. Unpaired RNG — reproduction of the analysis actually run for the submission

`run_multiseed_analysis()` offsets the RNG seed by a per-condition hash, so the two conditions consume different random streams. The submitted manuscript reported the resulting +0.081 as a *paired* result; it is not. Both variants are given so the correction is auditable.

| Regime | mult (H/M/L) | Seeds | Mean A-B | SD | 95% CI | Seeds A>B |
|---|---|---|---|---|---|---|
| baseline | 0.5/1.2/1.8 | 20 | +0.0807 | 0.1042 | [+0.0319, +0.1294] | 16/20 |
| compressed | 0.8/1.0/1.2 | 20 | +0.0141 | 0.1281 | [-0.0459, +0.0740] | 11/20 |
| flat | 1.0/1.0/1.0 | 20 | -0.0095 | 0.1220 | [-0.0666, +0.0476] | 10/20 |
| reversed | 1.8/1.2/0.5 | 20 | -0.1579 | 0.1348 | [-0.2209, -0.0948] | 2/20 |

## S2. Scaffolding threshold grid (published observed-skill proxy, 20 seeds/cell)


**baseline regime** — 48 threshold pairs; mean A-B ranges [+0.0624, +0.1421]; 48/48 cells positive.

| theta_low \ theta_high | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 | 0.75 | 0.80 |
|---|---|---|---|---|---|---|---|
| **0.20** | +0.138 | +0.122 | +0.115 | +0.105 | +0.101 | +0.097 | +0.091 |
| **0.25** | +0.136 | +0.120 | +0.118 | +0.109 | +0.104 | +0.100 | +0.094 |
| **0.30** | +0.142 | +0.121 | +0.126 | +0.114 | +0.109 | +0.105 | +0.100 |
| **0.35** | +0.128 | +0.104 | +0.111 | +0.099 | +0.098 | +0.094 | +0.088 |
| **0.40** | +0.127 | +0.110 | +0.108 | +0.102 | +0.102 | +0.099 | +0.092 |
| **0.45** | +0.111 | +0.101 | +0.095 | +0.087 | +0.087 | +0.083 | +0.078 |
| **0.50** | — | +0.079 | +0.075 | +0.071 | +0.069 | +0.067 | +0.062 |

**flat regime** — 48 threshold pairs; mean A-B ranges [+0.0000, +0.0000]; 0/48 cells positive.

| theta_low \ theta_high | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 | 0.75 | 0.80 |
|---|---|---|---|---|---|---|---|
| **0.20** | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| **0.25** | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| **0.30** | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| **0.35** | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| **0.40** | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| **0.45** | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| **0.50** | — | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |

## S3. Threshold x window grid (controller-faithful, Eq. 3, 20 seeds/cell)

Under the published proxy the window width W is inert because observed skill is set equal to latent skill. S3 restores the deployed controller (moving average of session SRR over the most recent W attempted sessions), so S3 has its own baseline cell and is not numerically comparable with S1/S2.


**baseline regime** — 125 cells; mean A-B in [+0.0633, +0.0900]; 125/125 cells positive. Default cell (0.35 / 0.65, W = 5): +0.0740 (SD 0.0718, 18/20 seeds A>B).


**flat regime** — 125 cells; mean A-B in [+0.0000, +0.0000]; 0/125 cells positive. Default cell (0.35 / 0.65, W = 5): +0.0000 (SD 0.0000, 0/20 seeds A>B).


### S3b. Marginal effect of the window width at the default thresholds

| W | baseline mean A-B | SD | seeds A>B | flat mean A-B |
|---|---|---|---|---|
| 2 | +0.0730 | 0.0721 | 17/20 | +0.0000 |
| 3 | +0.0680 | 0.0745 | 17/20 | +0.0000 |
| 4 | +0.0711 | 0.0722 | 17/20 | +0.0000 |
| 5 | +0.0740 | 0.0718 | 18/20 | +0.0000 |
| 6 | +0.0740 | 0.0718 | 18/20 | +0.0000 |
| 7 | +0.0735 | 0.0723 | 17/20 | +0.0000 |
| 8 | +0.0735 | 0.0723 | 17/20 | +0.0000 |
| 10 | +0.0735 | 0.0723 | 17/20 | +0.0000 |
| 12 | +0.0735 | 0.0723 | 17/20 | +0.0000 |
| 14 | +0.0735 | 0.0723 | 17/20 | +0.0000 |
