# A4 — Second instrument validation against an independent gold standard (N = 300)

Reviewer 1, comments #5 (larger validation set) and #9 (external validity).

Gold labels come from the reframing-strategy annotations distributed with Ziems et al. (2022), not from the author. They are therefore independent of both the SRR rubric and the expert annotator used for the N = 70 study.

**These two validations answer different questions.** The N = 70 study asks whether an LLM applying the SRR rubric agrees with a human applying the same rubric. The N = 300 study asks whether SRR fires on every text the source dataset calls a positive reframe. SRR is by construction narrower than the dataset's notion of a reframe — it requires reappraisal of the SAME negative event and excludes separate-event positivity (X2) and pure future planning (X1) — so a low sensitivity against this gold is an expected consequence of the operational definition, and the number is reported here for exactly that reason.


## Paired (context-aware) evaluation

- N = 300; gold positive rate 0.500; SRR positive rate 0.077
- Accuracy 0.550 [0.493, 0.605]
- **Specificity 0.973** [0.933, 0.990]
- **Sensitivity 0.127** [0.083, 0.189]
- Precision 0.826 [0.629, 0.930]
- Balanced accuracy 0.550; Youden's J 0.100 [0.042, 0.161]
- Cohen's kappa 0.100 [0.042, 0.163]
- Confusion: TP 19, FP 4, FN 131, TN 146

## Solo evaluation (reframed text only)

- N = 300; gold positive rate 0.500; SRR positive rate 0.047
- Accuracy 0.520 [0.464, 0.576]
- **Specificity 0.973** [0.933, 0.990]
- **Sensitivity 0.067** [0.037, 0.118]
- Precision 0.714 [0.454, 0.883]
- Balanced accuracy 0.520; Youden's J 0.040 [-0.006, 0.089]
- Cohen's kappa 0.040 [-0.006, 0.089]
- Confusion: TP 10, FP 4, FN 140, TN 146

## Firing rate by sample type (paired evaluation)

| Sample type | n | SRR fires | Rate | 95% CI |
|---|---|---|---|---|
| easy_negative | 75 | 1 | 0.013 | [0.002, 0.072] |
| hard_negative | 75 | 3 | 0.040 | [0.014, 0.111] |
| positive | 150 | 19 | 0.127 | [0.083, 0.189] |

## Firing rate by annotated reframing strategy (paired evaluation)

| Strategy | n | Gold positive | SRR fires | Rate | 95% CI |
|---|---|---|---|---|---|
| growth | 76 | 57 | 8 | 0.105 | [0.054, 0.194] |
| impermanence | 26 | 0 | 2 | 0.077 | [0.021, 0.241] |
| neutralizing | 63 | 0 | 1 | 0.016 | [0.003, 0.085] |
| optimism | 103 | 71 | 5 | 0.049 | [0.021, 0.109] |
| self_affirmation | 17 | 12 | 3 | 0.176 | [0.062, 0.410] |
| thankfulness | 15 | 10 | 4 | 0.267 | [0.109, 0.520] |

## Reading of the two validations together

- Against the dataset gold, SRR is a **high-specificity, low-sensitivity** instrument: specificity 0.973, sensitivity 0.127. It almost never labels an unreframed or out-of-scope text as spontaneous reframing, but it declines a large share of texts the dataset counts as reframes.
- The error is therefore directional. In deployment SRR **under-counts** autonomous production; it does not inflate it. A fading controller driven by SRR consequently fades support later than a perfectly sensitive instrument would, which is the conservative direction for a well-being application.
- The direction of the bias also matters for the between-condition contrast: an instrument that under-counts positives in both arms cannot manufacture an A > B difference, though it does attenuate whatever difference exists.
- Sensitivity is strategy-dependent. Comparing the per-strategy firing rates above shows where the SRR definition and the dataset's definition part company, and this is the concrete evidence base for the rubric refinements discussed in the revised Section 7.
