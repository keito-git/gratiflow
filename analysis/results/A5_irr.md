# A5 — Human-human inter-rater reliability for the SRR rubric

Reviewer 1, comment #5.

N = 70 items, two independent expert annotators applying the same clarified rubric; the second annotator was blind to the first annotator's labels, to the LLM labels, and to the original item order.


| Pair | n | kappa | 95% CI | % agreement | Gwet's AC1 | PABAK |
|---|---|---|---|---|---|---|
| annotator 1 vs annotator 2 | 70 | 0.422 | [0.215, 0.619] | 0.714 | 0.451 | 0.429 |
| annotator 1 vs LLM | 70 | 0.430 | [0.190, 0.643] | 0.757 | 0.577 | 0.514 |
| annotator 2 vs LLM | 70 | 0.335 | [0.125, 0.538] | 0.671 | 0.372 | 0.343 |

## Is the disagreement a threshold shift or noise?

| Pair | positive rates | 0 to 1 | 1 to 0 | bias index | McNemar exact p |
|---|---|---|---|---|---|
| annotator 1 vs annotator 2 | 0.314 vs 0.486 | 16 | 4 | 0.171 | 0.01182 |
| annotator 1 vs LLM | 0.314 vs 0.300 | 8 | 9 | 0.014 | 1 |
| annotator 2 vs LLM | 0.486 vs 0.300 | 5 | 18 | 0.186 | 0.01062 |

## Where the 20 disagreements sit in the rubric

| Code | items |
|---|---|
| X1 | 8 |
| X4 | 7 |
| F2 | 6 |
| F1 | 2 |
| X2 | 2 |
| X3 | 1 |

- Where the humans agree, the LLM matches them on 80.0% of items.
- Where they disagree, the LLM sides with annotator 1 on 65.0% and with annotator 2 on 35.0%.

- The two annotators agree on 50/70 items (71.4%).
- On those consensus items the LLM judge is correct 80.0% of the time.
- On the items where the humans themselves disagree, the LLM assigns SRR = 1 at a rate of 0.250.

## Reliance on the Japanese reference translation

- Annotator 2 flagged 0/70 items (0.0%) as judged with help from the translation.
- Excluding flagged items, human-human kappa is 0.422 [0.215, 0.619] over n = 70.

## Items requiring adjudication (20)

| id | annotator 1 | annotator 2 | LLM | used translation |
|---|---|---|---|---|
| H01 | 0 | 1 | 0 | no |
| H02 | 1 | 0 | 0 | no |
| H09 | 1 | 0 | 0 | no |
| H18 | 0 | 1 | 1 | no |
| H19 | 0 | 1 | 0 | no |
| H29 | 0 | 1 | 0 | no |
| H31 | 0 | 1 | 0 | no |
| H34 | 0 | 1 | 1 | no |
| H35 | 0 | 1 | 1 | no |
| H36 | 1 | 0 | 1 | no |
| H38 | 0 | 1 | 0 | no |
| H41 | 0 | 1 | 1 | no |
| H49 | 0 | 1 | 0 | no |
| H55 | 0 | 1 | 0 | no |
| H59 | 0 | 1 | 0 | no |
| H61 | 0 | 1 | 0 | no |
| H66 | 0 | 1 | 0 | no |
| H67 | 1 | 0 | 0 | no |
| H68 | 0 | 1 | 0 | no |
| H70 | 0 | 1 | 0 | no |
