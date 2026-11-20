# A3 — Cross-model (independent judge family) validation

Reviewer 1, comments #5 (multiple raters) and #7 (LLM evaluation bias).

Only the JUDGE varies. All text being judged was generated earlier by gpt-5.4-mini and is unchanged, so any attenuation under an independent judge family is attributable to judge self-consistency.


## B1. Instrument validation, N = 70 (English; Ziems et al. 2022)

### Agreement with the human expert

| Judge | Family | kappa | 95% CI | Accuracy | Precision | Recall | F1 | Positive rate |
|---|---|---|---|---|---|---|---|---|
| gpt-5.4-mini | OpenAI | 0.430 | [0.197, 0.646] | 0.757 | 0.619 | 0.591 | 0.605 | 0.300 |
| claude-sonnet-4-5 | Anthropic | 0.470 | [0.237, 0.681] | 0.771 | 0.636 | 0.636 | 0.636 | 0.314 |
| gemini-2.5-flash | Google | 0.321 | [0.093, 0.537] | 0.686 | 0.500 | 0.636 | 0.560 | 0.400 |
| qwen3-235b-a22b | Alibaba (open weights) | 0.443 | [0.208, 0.658] | 0.757 | 0.609 | 0.636 | 0.622 | 0.329 |
| **majority of 4** | — | **0.497** | [0.263, 0.706] | 0.786 | — | — | — | 0.300 |

### Agreement between judges

| Pair | kappa | 95% CI | Raw agreement |
|---|---|---|---|
| gpt-5.4-mini vs qwen3-235b-a22b | 0.801 | [0.632, 0.935] | 0.914 |
| claude-sonnet-4-5 vs gpt-5.4-mini | 0.832 | [0.676, 0.964] | 0.929 |
| claude-sonnet-4-5 vs gemini-2.5-flash | 0.753 | [0.581, 0.902] | 0.886 |
| claude-sonnet-4-5 vs qwen3-235b-a22b | 0.902 | [0.776, 1.000] | 0.957 |
| gemini-2.5-flash vs gpt-5.4-mini | 0.596 | [0.392, 0.776] | 0.814 |
| gemini-2.5-flash vs qwen3-235b-a22b | 0.785 | [0.621, 0.914] | 0.900 |

- Fleiss' kappa across the 4 LLM judges: **0.776**
- Krippendorff's alpha (nominal): 0.777
- Judges unanimous on 57/70 items (81.4%); human agrees with the unanimous verdict on 77.2% of those, versus 84.6% of the split items.

## B2. Re-judgment of the 280 stored simulation sessions (Japanese)

Sessions with a stored reframe attempt: 228.

### Headline contrast recomputed under each judge

| Judge | Family | mean Delta-SRR (A) | mean Delta-SRR (B) | mean A-B | SD | personas A>B | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| gpt-5.4-mini | OpenAI | +0.2261 | +0.0051 | **+0.2210** | 0.3132 | 6/10 | 0.08398 |
| claude-sonnet-4-5 | Anthropic | +0.0909 | -0.0100 | **+0.1009** | 0.1942 | 4/10 | 0.125 |
| gemini-2.5-flash | Google | +0.2102 | -0.0033 | **+0.2135** | 0.3060 | 5/10 | 0.0625 |
| qwen3-235b-a22b | Alibaba (open weights) | +0.1889 | +0.0472 | **+0.1417** | 0.3032 | 6/10 | 0.1934 |

### Session-level agreement on the spontaneity decision

| Pair | n | kappa | 95% CI | Raw agreement | Positive rates |
|---|---|---|---|---|---|
| gpt-5.4-mini vs claude-sonnet-4-5 | 228 | 0.300 | [0.066, 0.522] | 0.917 | 0.061 / 0.066 |
| gpt-5.4-mini vs gemini-2.5-flash | 228 | 0.144 | [-0.052, 0.350] | 0.895 | 0.061 / 0.070 |
| gpt-5.4-mini vs qwen3-235b-a22b | 228 | 0.302 | [0.157, 0.445] | 0.820 | 0.061 / 0.224 |
| claude-sonnet-4-5 vs gemini-2.5-flash | 228 | 0.481 | [0.222, 0.689] | 0.934 | 0.066 / 0.070 |
| claude-sonnet-4-5 vs qwen3-235b-a22b | 228 | 0.359 | [0.209, 0.500] | 0.833 | 0.066 / 0.224 |
| gemini-2.5-flash vs qwen3-235b-a22b | 228 | 0.415 | [0.264, 0.556] | 0.846 | 0.070 / 0.224 |

- Fleiss' kappa across judges at session level: **0.333**
- Krippendorff's alpha: 0.333
