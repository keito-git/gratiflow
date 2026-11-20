# A1 — Statistical re-analysis with uncertainty measures

Reviewer 1, comments #6 (kappa interpretation) and #8 (statistical reporting).

All numbers are re-derived from the frozen data already deposited in `data/processed/`; no simulation and no LLM call was re-executed.


## 1. Primary outcome — seed-level A-B (20 paired RNG seeds, baseline regime)

- Mean A-B = **+0.0807** (sample SD 0.1042; population SD 0.1015)
- 95% CI (bootstrap, 20,000 resamples): **[+0.0354, +0.1245]**
- 95% CI (Student t, df = 19): [+0.0319, +0.1294]
- Effect size d_z = 0.774, 95% CI [+0.321, +1.574]
- Wilcoxon signed-rank (exact): p = 0.004221; one-sample t: t(19) = 3.463, p = 0.002604
- Sign test: 16/20 seeds positive, p = 0.01182
- Coefficient of variation = 1.29

## 2. LLM-judged outcome — per-persona A-B (single seed 42, N = 10 personas)

- Mean A-B = **+0.2210** (SD 0.3132, median +0.2656)
- 95% CI (bootstrap): **[+0.0456, +0.4124]**; 95% CI (t): [-0.0030, +0.4451]
- Effect size d_z = 0.706, 95% CI [+0.219, +1.514]
- Wilcoxon signed-rank (exact): p = 0.08398
- Sign test: 6/10 personas positive, p = 0.7539

| PID | Label | Delta-SRR (A) | Delta-SRR (B) | A-B |
|---|---|---|---|---|
| P1 | Novice, steady growth | +0.306 | +0.383 | -0.078 |
| P2 | Novice, stagnant | +0.024 | +0.060 | -0.036 |
| P3 | Intermediate, stable growth | +0.600 | -0.283 | +0.883 |
| P4 | Novice, high-responsive | +0.298 | -0.150 | +0.448 |
| P5 | Intermediate, cautious | +0.161 | -0.156 | +0.317 |
| P6 | Advanced, high-autonomous | +0.317 | -0.025 | +0.342 |
| P7 | Novice, high-negativity | +0.000 | +0.042 | -0.042 |
| P8 | Intermediate, fluctuating | +0.012 | +0.167 | -0.155 |
| P9 | Novice, passive-observer | +0.200 | -0.067 | +0.267 |
| P10 | Intermediate, rapid-growth | +0.344 | +0.080 | +0.264 |

## 3. SRR instrument validation (N = 70)

- Cohen's kappa = **0.430**
  - 95% CI (bootstrap): **[+0.185, +0.648]**
  - 95% CI (asymptotic, Fleiss et al. 1969): [+0.201, +0.658] (SE = 0.116)
- Observed agreement p_o = 0.757; chance agreement p_e = 0.574
- PABAK = 0.514; prevalence index = 0.386; bias index = 0.014
- Accuracy 0.757 [+0.645, +0.842]
- Precision 0.619 [+0.409, +0.792]
- Recall 0.591 [+0.387, +0.767]
- F1 0.605 [+0.410, +0.760]
- McNemar exact test of marginal homogeneity: p = 1 (FP = 8, FN = 9)

## 4. Multiplier regimes (paired RNG, single seed, 10 personas)

| Regime | mult (H/M/L) | n | Mean A-B | 95% CI (bootstrap) | d_z | Wilcoxon p |
|---|---|---|---|---|---|---|
| baseline | 0.5/1.2/1.8 | 10 | +0.1217 | [-0.0667, +0.3650] | 0.32 | 0.5 |
| compressed | 0.8/1.0/1.2 | 10 | +0.1100 | [+0.0000, +0.3100] | 0.35 | 0.5 |
| flat | 1.0/1.0/1.0 | 10 | +0.0000 | [+0.0000, +0.0000] | n/a | n/a |
| reversed | 1.8/1.2/0.5 | 10 | -0.0917 | [-0.3250, +0.0750] | -0.26 | 0.75 |
