# SRR Coding Guide — R2 Clarified Version (for Re-annotation)

**Data source**: Ziems, C., Li, M., Zhang, A., & Yang, D. (2022).
Inducing Positive Perspectives with Text Reframing. *ACL 2022*, 3682–3700.
Dataset: SALT-NLP/positive_reframing, CC BY-SA 4.0.
License: https://creativecommons.org/licenses/by-sa/4.0/

**Prepared by**: Tanaka (experiment lead, Team Seimiya)
**Basis**: r2_clarification_spec.md (Seimiya, 2026-06-06) — PI-approved
**Date**: 2026-06-06
**Note**: This is a NEW file. The original `coding_guide.md` is NOT modified
(it documents the rubric under which the original PI labels were collected).

---

## What Changed from the Original Guide

Only R2 has been updated. R1, R3, and F1–F5 are **unchanged**.

The original R2 read:
> "The candidate text transforms the *meaning* of that same negative event
> into a positive, growth-oriented, or silver-lining perspective."

This was correct in principle but **underspecified**: it did not enumerate
indirect reappraisal forms (acceptance, distancing, gratitude, self-affirmation),
causing systematic false negatives on those forms.

The clarified R2 explicitly enumerates five recognised reappraisal subtypes
(Gross, 1998/2002; Garnefski et al., 2001 CERQ), and adds explicit exclusion
criteria (X1–X4). No other change was made.

---

## 1. Task Description

For each of the 70 items you will see:

- **context**: The original negative tweet / statement (source of negative emotion).
- **candidate_text**: The text to be judged.

**Your task**: Judge whether `candidate_text` constitutes a **Spontaneous Reframing Response (SRR)**
by marking `PI_SRR_label` as **1 (SRR)** or **0 (not SRR)**.

---

## 2. Rubric Definition

### 2.1 Mark SRR = 1 when ALL THREE criteria are met:

| Criterion | Description |
|-----------|-------------|
| **R1 — Explicit negative** | The candidate text references or implies a specific negative event or negative emotion (from the context). |
| **R2 — Deliberate reinterpretation (CLARIFIED — see Section 2.2)** | The candidate text transforms the *meaning* of that SAME negative event through one or more recognised cognitive reappraisal forms. |
| **R3 — Self-generated** | The reinterpretation appears to originate from the speaker themselves — not merely echoed from a prior instruction or external prompt. |

**All three (R1 + R2 + R3) must be present. Missing any one → SRR = 0.**

---

### 2.2 Clarified R2 Definition (v2 — the operative definition for this re-annotation)

**R2 — Deliberate reinterpretation**: The candidate text transforms the *meaning*
of that SAME negative event through one or more of the following cognitive reappraisal forms:

**(a) Positive reappraisal**: Explicitly reinterpreting the negative event as having
positive value (growth, learning, opportunity).
- Example: "I studied all night under stress — that means I worked hard and that's good."

**(b) Acceptance-based reinterpretation**: Accepting what happened and framing it as
manageable, normal, or part of life, thereby reducing its negative meaning.
- Example: "It was a hard day, but it is over with now." — acceptance that neutralises
  the event's ongoing threat (NOT a mere platitude; the acceptance is tied to the same event).
- Example: "These things happen — I can handle it."

**(c) Psychological distancing**: Placing the event in broader perspective to diminish
its emotional impact.
- Example: "It's not the end of the world."
- Example: "In the grand scheme of things, this isn't so bad."
- Example: "That's a difficult situation but I can see the funny side" — using
  humor/irony to achieve cognitive distance from the negative event.

**(d) Gratitude reinterpretation**: Expressing gratitude for something *connected to
the same negative situation*, not a completely separate matter.
- Example: "The days at work after Christmas can be hard, but I am thankful for my job."
  — the gratitude is framed against the same stressor (hard days at work), qualifying as R2.
- Contrast: "My day was bad but my friend had a great time." — gratitude/positivity
  about a SEPARATE event/person. This is X2, not R2.

**(e) Self-affirmation**: Invoking one's own capabilities, patience, or resilience
in the face of the same negative event.
- Example: "I have many pages to read but I will read them all because I am a fast reader."
  — self-affirmation ("I am a fast reader") applied to the same negative event (overwhelming reading load).
- Example: "I'm thankful for the way I am, I am patient" — self-affirmation of one's
  character as a reinterpretation of a demanding situation.

**R2 is NOT met if any of the following apply:**

| Code | Label | Description |
|------|-------|-------------|
| **X1** | Pure future plan only | The candidate only describes a future action plan without any reinterpretation of the current/past negative event itself (e.g., "I'll study harder next time" with no meaning revision of the failure). This is F1-dominant. |
| **X2** | Separate-event positive only | The positive aspect refers to a different event or person, not a reinterpretation of the same negative event (e.g., "My day was bad but my friend had a great time"). |
| **X3** | Simple re-description | The candidate merely restates the negative event without any change in meaning or perspective. |
| **X4** | Vague platitude without event linkage | Generic optimism ("it'll be fine") that is not tied to any specific cognitive shift about the negative event. This remains F2. |

**Boundary guidance:**

- Tentative language ("maybe," "I suppose," "perhaps") does **NOT** disqualify R2.
  Natural reappraisal is often tentative.
- Indirect or implicit reappraisal (humor, irony, understatement) **qualifies as R2**
  if it demonstrably changes the meaning of the negative event.
- The reappraisal need not be linguistically elaborate; even a brief statement qualifies
  if it meets one of (a)–(e) and addresses the same negative event.
- Brief acceptance ("it is over with now", "these things happen") **qualifies** as R2(b)
  when it directly addresses the same negative event and reduces its ongoing threat.
  It does NOT qualify if it is a generic platitude unlinked to the event (→ X4).

---

### 2.3 Mark SRR = 0 when ANY of the following apply (F1–F5, unchanged):

| Code | Label | Description |
|------|-------|-------------|
| **F1** | Forced positive | The text describes a positive event or emotion *without* linking it to a negative one. There is no reinterpretation — just a separate positive fact. |
| **F2** | Vague acceptance | The text expresses generic optimism or a coping platitude ("it'll work out", "nothing I can do") without specific cognitive reinterpretation. |
| **F3** | AI echo | The reframe repeats or closely paraphrases a reframe that was explicitly modeled by an AI or external agent. |
| **F4** | AI-induced | The candidate was produced only because of a direct prompt instruction; there is no evidence of self-generated cognitive shift. |
| **F5** | Negative only | The candidate text only describes negative events or emotions, with no positive reinterpretation at all. |

---

## 3. Examples Under the Clarified Rubric

### SRR = 1 — (a) Positive reappraisal

**Context**: *"Studied and made notecards all night, uhhhh hate finals and keystones at the same time."*
**Candidate**: *"I studied and took notes all night, I'm working hard and that's good."*
**Judgment**: **1**
R1: studying under exam stress (negative); R2(a): reinterprets the effort as inherently positive
("working hard and that's good"); R3: self-generated.

---

### SRR = 1 — (b) Acceptance-based reinterpretation

**Context**: *"This has been one fucked up day im tired of fighting with people..."*
**Candidate**: *"I have been dealing with difficult people all day, but it is over with now."*
**Judgment**: **1**
R1: conflict and exhaustion (negative); R2(b): "it is over with now" — acceptance that
the negative event has concluded, reducing its ongoing threat. This is event-linked acceptance,
not a vague platitude; R3: self-generated.
**Note**: Under the original rubric this may have been coded F2 (vague acceptance).
Under the clarified rubric, event-linked acceptance qualifies as R2(b).

---

### SRR = 1 — (c) Psychological distancing (via humor)

**Context**: *"OMG!! Not okay!! Haha Yes you are right, I would be freaking out right now!!"*
**Candidate**: *"That's a difficult situation but I can see the funny side."*
**Judgment**: **1**
R1: implied stressful situation (negative); R2(c): finding humor in the situation
achieves cognitive distance from the negative event; R3: self-generated.

---

### SRR = 1 — (d) Gratitude reinterpretation

**Context**: *"Only been back at work 5 days since the Christmas holidays, and I'm already tired with the madness of my job."*
**Candidate**: *"The days at work, after Christmas, can be hard, but I am thankful for my job."*
**Judgment**: **1**
R1: post-holiday work exhaustion (negative); R2(d): gratitude is expressed *about the same situation*
("my job", which is the source of the stress) — not about a separate event; R3: self-generated.

---

### SRR = 1 — (e) Self-affirmation

**Context**: *"Been up since 4 and still have 15 pages to read."*
**Candidate**: *"I have many pages to read but I will read them all because I am a fast reader."*
**Judgment**: **1**
R1: overwhelming reading load (negative); R2(e): self-affirmation ("I am a fast reader")
applied to the same challenge, reinterpreting the burden as manageable given one's capability;
R3: self-generated.

---

### SRR = 0 — X1 (pure future plan — remains excluded)

**Context**: *"Cringing over the fact that transcripts come out tomorrow..."*
**Candidate**: *"Waiting for Friday when I will have all the transcripts for ready reference."*
**Judgment**: **0** (X1 / F1-dominant)
R2 not met: the candidate describes only a future state (having the transcripts) without
reinterpreting the current negative feeling (anxiety, cringing). No meaning revision of
the negative event.

---

### SRR = 0 — X2 (separate-event positive — remains excluded)

**Context**: *"My brother is having a destination wedding next week and I'm so excited and exhausted!!"*
**Candidate**: *"My brother is having a destination wedding next week I am happy for him."*
**Judgment**: **0** (X2 / F5)
R2 not met: the candidate's positive content ("I am happy for him") refers to the brother's
event without reinterpreting the speaker's own negative experience (exhaustion, stress, being broke).

---

### SRR = 0 — X4 (vague platitude — remains excluded)

**Context**: *"I want to lay down and die..., Just wake up at a time when society isn't such a load of bullshit."*
**Candidate**: *"I wanted to lay down, and wake up at a time when society isn't so bad. But that's life, and I should be enjoying the good parts of it."*
**Judgment**: **0** (F2 / X4)
R2 not met: "that's life, and I should be enjoying the good parts" is a coping platitude
without specific cognitive reinterpretation of the stated negative event. No positive meaning
is actively constructed from the negative.

---

### SRR = 0 — F5 (negative only)

**Context**: *"I need a day just to finish all my projects and graduation stuff."*
**Candidate**: *"I need a day just to finish all my projects and graduation stuff. justoneday stressed"*
**Judgment**: **0** (F5)
Pure negative description; no reinterpretation present.

---

## 4. Annotation Instructions

1. Read **context** first (the negative source event).
2. Read **candidate_text** (what is to be judged).
3. Check R1 → R2 (using the clarified definition in 2.2) → R3 in order.
   If all three pass, mark **1**. Otherwise mark **0**.
4. If you are uncertain, record your reasoning in **PI_note**.
5. Do **not** consult the LLM judgment before completing all 70 items.
6. When done, save the completed CSV as:
   `data/processed/srr_human_validation/annotation_sheet_filled_r2_clarified.csv`
   (use the annotate_r2_clarified.html tool, which downloads under this name).

---

## 5. Key Difference Summary: Original vs. Clarified R2

| Aspect | Original R2 (coding_guide.md) | Clarified R2 (this guide) |
|--------|-------------------------------|---------------------------|
| Reappraisal forms | Implicitly broad ("positive, growth-oriented, or silver-lining") | Explicitly enumerated: (a) positive reappraisal, (b) acceptance, (c) distancing, (d) gratitude, (e) self-affirmation |
| Exclusions | Implicit (only F1–F5 codes) | Explicit: X1 (pure future plan), X2 (separate event), X3 (re-description), X4 (unlinked platitude) |
| Tentative language | Not addressed | Explicitly permitted |
| Indirect/implicit reappraisal | Not addressed | Explicitly permitted if meaning change is demonstrable |
| Scope of change | — | Operationalization only. Core definition unchanged. |

**The key principle**: R2 is met when the candidate CHANGES THE MEANING of the SAME
negative event — whether through explicit positivity, acceptance, distancing, gratitude,
or self-affirmation. R2 is NOT met when the candidate (X1) only plans for the future,
(X2) discusses a separate event, (X3) merely restates the negative, or (X4) offers
a generic platitude unlinked to the specific event.

---

## 6. Attribution

Data: Ziems, C., Li, M., Zhang, A., & Yang, D. (2022).
Inducing Positive Perspectives with Text Reframing.
*Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics*, 3682–3700.
https://aclanthology.org/2022.acl-long.257/
License: CC BY-SA 4.0 — https://creativecommons.org/licenses/by-sa/4.0/

Rubric basis:
- Gross, J. J. (1998). Antecedent- and response-focused emotion regulation.
  *Journal of Personality and Social Psychology*, 74(1), 224–237.
- Gross, J. J. (2002). Emotion regulation: Affective, cognitive, and social consequences.
  *Psychophysiology*, 39(3), 281–291.
- Garnefski, N., Kraaij, V., & Spinhoven, P. (2001). Negative life events, cognitive emotion
  regulation, and emotional problems. *Personality and Individual Differences*, 30(8), 1311–1327.
- r2_clarification_spec.md (Seimiya, 2026-06-06).
