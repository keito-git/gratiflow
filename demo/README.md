# GratiFlow demos

Two small programs that let you see the system work without reading the whole codebase.
Start with the first one: it needs nothing but Python.

## 1. `replay_controller.py` — no key, no cost

Replays the sessions released with the paper through the same fading controller the
simulation used, and prints what the controller saw and what it decided.

```bash
python demo/replay_controller.py --persona P3
```

```
P3  |  condition: adaptive-fading
  thresholds: High below 0.35, Mid below 0.65, Low at or above it; window W = 5
  session  attempt  reframes   neg  session rate   s-hat  scaffold
  --------------------------------------------------------------------------
        1    False         0     2            --   0.000  High (modeling)
      ...
       10    False         0     4            --   0.000  High (modeling)
       11     True         2     2         1.000   1.000  Low (independent)  <- level changed
```

That jump is worth looking at. P3 attempts nothing for ten sessions, then succeeds twice in
one session, and the moving average has only that session to average, so the estimate goes
straight from 0.0 to 1.0 and the scaffold drops two levels at once. Section 6.1 of the paper
discusses this failure mode; here you can watch it happen.

Try `--persona P7` for the opposite case, a user who never attempts and never moves, and
`--condition fixed-high` for the control condition.

## 2. `run_one_session.py` — calls a model, costs about US$0.01

Runs one session end to end and prints every turn: the journal entry, the Savoring Agent,
the user's savoring reply, the Reframing-Coach Agent at the chosen level, the user's own
reframe attempt, the SRR judgment under the rubric, the feedback the user is shown, and the
curriculum summary.

```bash
export OPENAI_API_KEY=sk-...
python demo/run_one_session.py --persona P5
python demo/run_one_session.py --persona P5 --scaffold low   # compare the coach's reply
```

Running the same persona at `--scaffold high` and `--scaffold low` shows the difference the
fading controller is actually making: a worked example against a single question.

The user turns come from a synthetic persona. No human took part in this study, and the
paper reports a design and a simulation, not an intervention trial.

## What the demos do not show

Neither demo evaluates whether fading helps a person. The paper is explicit that it does not
test that, and that the between-condition difference in the full pipeline cannot be
separated from run-to-run variation. See Sections 6.4 and 7.
