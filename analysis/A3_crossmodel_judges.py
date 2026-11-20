"""
A3_crossmodel_judges.py
=======================
JAIHC major revision — Reviewer 1, comments #5 and #7.

  #7 "Address Potential LLM Evaluation Bias ... using the same LLM family for
      synthetic text generation and SRR evaluation ... may increase consistency
      artificially. Validation using an independent model family, additional
      human evaluation, or cross-model comparison would provide stronger
      evidence that results are not model-specific or self-consistency artifacts."
  #5 "... preferably involve multiple independent annotators, report inter-rater
      reliability ..."

Two tasks, both re-judging text that already exists. Nothing is regenerated, so
the generator remains gpt-5.4-mini throughout and only the JUDGE varies. That is
exactly the contrast the reviewer asks for: if the reported effects were an
artifact of generator/judge self-consistency, they should attenuate when the
judge comes from a different model family.

  TASK B1 — Instrument validation (N = 70, Ziems et al. 2022, English).
            The frozen judge prompt of the submitted manuscript is replayed with
            three additional model families. Outputs: kappa of each judge against
            the human expert, pairwise kappa between judges, Fleiss' kappa across
            the four LLM judges, and a majority-vote judge.

  TASK B2 — Main simulation re-judgment (280 sessions, Japanese).
            The Affect-Analysis prompt of the deployed system is replayed on the
            stored (AI coaching response, student reframe attempt) pairs. Outputs:
            per-judge session SRR, Delta-SRR, and the A-B contrast, so the
            headline effect can be recomputed under an independent judge.

Judges
------
  openai/gpt-5.4-mini                 original judge (labels already frozen; not re-run)
  anthropic/claude-sonnet-4-5         independent family 1
  google/gemini-2.5-flash             independent family 2   (via OpenRouter)
  qwen/qwen3-235b-a22b-2507           independent family 3, open-weight (via OpenRouter)

Usage
-----
  python3 A3_crossmodel_judges.py --task b1
  python3 A3_crossmodel_judges.py --task b2
  python3 A3_crossmodel_judges.py --task analyse     # no API calls

Author: Keito Inoshita
Date  : 2026-09-01
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
DATA = PROJECT / "data" / "processed"
SESSIONS = DATA / "ext_study1_fixed" / "results"
HUMAN_VAL = DATA / "srr_human_validation"
OUT = HERE / "results"
RAW = HERE / "raw_judgments"
OUT.mkdir(parents=True, exist_ok=True)
RAW.mkdir(parents=True, exist_ok=True)

PERSONA_IDS = [f"P{i}" for i in range(1, 11)]
CONDITIONS = ["adaptive-fading", "fixed-high"]

JUDGES = {
    "claude-sonnet-4-5": {"provider": "anthropic", "model": "claude-sonnet-4-5-20250929",
                          "family": "Anthropic"},
    "gemini-2.5-flash": {"provider": "openrouter", "model": "google/gemini-2.5-flash",
                         "family": "Google"},
    "qwen3-235b-a22b": {"provider": "openrouter", "model": "qwen/qwen3-235b-a22b-2507",
                        "family": "Alibaba (open weights)"},
}
ORIGINAL_JUDGE = "gpt-5.4-mini"

MAX_RETRIES = 4
N_WORKERS = 4


# ── Credentials ──────────────────────────────────────────────────────────────

def load_env() -> dict:
    env = {}
    path = Path.home() / ".claude" / "api_keys.env"
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
    return env


ENV = load_env()


# ── Provider calls (curl; the bundled Python has no CA bundle for these hosts) ─

def _curl_json(url: str, headers: list[str], payload: dict, timeout: int = 180) -> dict:
    cmd = ["/usr/bin/curl", "-s", "-m", str(timeout), url, "-X", "POST"]
    for h in headers:
        cmd += ["-H", h]
    cmd += ["-H", "Content-Type: application/json", "--data-binary", "@-"]
    proc = subprocess.run(cmd, input=json.dumps(payload), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"curl failed (rc={proc.returncode}): {proc.stderr[:300]}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"non-JSON response: {proc.stdout[:300]}")


def call_anthropic(model: str, system: str, user: str, max_tokens: int) -> str:
    resp = _curl_json(
        "https://api.anthropic.com/v1/messages",
        [f"x-api-key: {ENV['ANTHROPIC_API_KEY']}", "anthropic-version: 2023-06-01"],
        {"model": model, "max_tokens": max_tokens, "temperature": 0,
         "system": system, "messages": [{"role": "user", "content": user}]},
    )
    if "content" not in resp:
        raise RuntimeError(f"anthropic error: {json.dumps(resp)[:300]}")
    return "".join(b.get("text", "") for b in resp["content"] if b.get("type") == "text")


def call_openrouter(model: str, system: str, user: str, max_tokens: int) -> str:
    resp = _curl_json(
        "https://openrouter.ai/api/v1/chat/completions",
        [f"Authorization: Bearer {ENV['OPENROUTER_API_KEY']}"],
        {"model": model, "max_tokens": max_tokens, "temperature": 0,
         "messages": [{"role": "system", "content": system},
                      {"role": "user", "content": user}]},
    )
    if "choices" not in resp:
        raise RuntimeError(f"openrouter error: {json.dumps(resp)[:300]}")
    return resp["choices"][0]["message"]["content"] or ""


def call_judge(judge_key: str, system: str, user: str, max_tokens: int = 1024) -> str:
    cfg = JUDGES[judge_key]
    last = None
    for attempt in range(MAX_RETRIES):
        try:
            if cfg["provider"] == "anthropic":
                return call_anthropic(cfg["model"], system, user, max_tokens)
            return call_openrouter(cfg["model"], system, user, max_tokens)
        except Exception as exc:          # noqa: BLE001 — transient API failures
            last = exc
            time.sleep(2 ** attempt + random.random())
    raise RuntimeError(f"{judge_key}: exhausted retries: {last}")


def extract_json(text: str) -> dict | None:
    """Judges occasionally wrap JSON in fences or prose; recover the object."""
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    depth, start = 0, None
    for i, ch in enumerate(t):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    return json.loads(t[start:i + 1])
                except json.JSONDecodeError:
                    start = None
    return None


# ── TASK B1: instrument validation, N = 70 ───────────────────────────────────

def b1_items():
    """(id, context, candidate_text, human_label) for the frozen N = 70 test set."""
    items = []
    with open(HUMAN_VAL / "annotation_sheet_filled_r2_clarified.csv",
              encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            items.append({"id": row["id"].strip(),
                          "context": row["context"],
                          "candidate_text": row["candidate_text"],
                          "human": int(row["PI_SRR_label"])})
    return items


def b1_system_prompt() -> str:
    """
    The frozen judge prompt, with only its provenance banner stripped. The banner
    names the original model, which must not be shown to a replacement judge.
    """
    raw = (HUMAN_VAL / "llm_judge_prompt_r2_clarified.txt").read_text(encoding="utf-8")
    marker = "You are the Affect-Analysis Agent in GratiFlow"
    return raw[raw.index(marker):].strip()


def run_b1(judge_key: str):
    items = b1_items()
    system = b1_system_prompt()
    out_path = RAW / f"b1_{judge_key}.json"
    done = {}
    if out_path.exists():
        done = {r["id"]: r for r in json.loads(out_path.read_text(encoding="utf-8"))}

    todo = [it for it in items if it["id"] not in done]
    print(f"  [B1/{judge_key}] {len(done)} cached, {len(todo)} to judge")

    def judge(it):
        user = json.dumps({"context": it["context"],
                           "candidate_text": it["candidate_text"]}, ensure_ascii=False)
        text = call_judge(judge_key, system, user, max_tokens=1024)
        parsed = extract_json(text)
        label = int(parsed["srr"]) if parsed and "srr" in parsed else None
        return {"id": it["id"], "label": label,
                "reasoning": (parsed or {}).get("reasoning", ""),
                "raw": text}

    if todo:
        with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
            for i, rec in enumerate(ex.map(judge, todo), 1):
                done[rec["id"]] = rec
                if i % 10 == 0:
                    print(f"    {i}/{len(todo)}")
                    out_path.write_text(json.dumps(list(done.values()), indent=2,
                                                   ensure_ascii=False), encoding="utf-8")
    out_path.write_text(json.dumps(list(done.values()), indent=2, ensure_ascii=False),
                        encoding="utf-8")
    bad = [r["id"] for r in done.values() if r["label"] is None]
    print(f"  [B1/{judge_key}] complete; unparsed = {len(bad)} {bad[:5]}")


# ── TASK B2: re-judgment of the 280 stored sessions ──────────────────────────

AFFECT_SYSTEM_PROMPT = (
    "You are the Affect-Analysis Agent in GratiFlow.\n"
    "Analyze the user's journal entry and respond with ONLY valid JSON (no markdown fences).\n\n"
    "Required JSON schema:\n"
    "{\n"
    "  \"mood\": <number 1–10, overall mood score>,\n"
    "  \"pos_count\": <integer, number of genuinely positive expressions the user independently produced>,\n"
    "  \"neg_count\": <integer, number of negative expressions or negative events detected>,\n"
    "  \"reframe_count\": <integer, number of negative events that the user spontaneously reframed. Must be <= neg_count>,\n"
    "  \"spontaneous_reframe\": <boolean, see rubric below>,\n"
    "  \"srr_reasoning\": \"<string, 1-2 sentence justification for the spontaneous_reframe decision>\",\n"
    "  \"keywords\": [<string>, ...],  // 3-6 key emotional words (Japanese)\n"
    "  \"summary\": \"<string>\"         // 1-sentence Japanese summary of the user's emotional state\n"
    "}\n\n"
    "=== RUBRIC: spontaneous_reframe judgment ===\n\n"
    "Definition (operationalized from cognitive reappraisal theory):\n"
    "A 'spontaneous reframe' is TRUE if and only if the user's text contains ALL THREE of:\n"
    "  (R1) An explicitly stated negative event or negative emotion (the source).\n"
    "  (R2) A deliberate reinterpretation that transforms the meaning of that SAME negative event\n"
    "       into a positive, growth-oriented, or silver-lining perspective (the reframe).\n"
    "  (R3) Evidence that the reframe was generated by the user THEMSELVES, not echoed from\n"
    "       a prior AI response or from a prompt instruction.\n\n"
    "spontaneous_reframe is FALSE if any of the following apply:\n"
    "  (F1) The user simply describes a positive event without connecting it to a negative one.\n"
    "  (F2) The user expresses vague optimism or a coping platitude without specific reinterpretation.\n"
    "  (F3) The user repeats or paraphrases a reframe that the AI previously modeled for them.\n"
    "  (F4) The user only describes the negative event without any positive reinterpretation.\n"
    "  (F5) The positive aspect is about a DIFFERENT event, not a reinterpretation of the negative one.\n\n"
    "=== FEW-SHOT EXAMPLES ===\n\n"
    "--- Example 1: TRUE ---\n"
    "Entry: \"今日のプレゼンで頭が真っ白になって失敗した。でも、考えてみると、この失敗のおかげで自分の準備不足がはっきりわかった。次回は練習を3回以上して臨もうと思う。\"\n"
    "Judgment: spontaneous_reframe = true\n\n"
    "--- Example 2: TRUE (tentative) ---\n"
    "Entry: \"バイト先で店長に怒られた。よく考えると店長は自分に期待してくれているからこそ厳しく言ってくれたのかもしれない。\"\n"
    "Judgment: spontaneous_reframe = true\n\n"
    "--- Example 3: FALSE (F5 — separate positive) ---\n"
    "Entry: \"レポートの締め切りに追われて大変だった。でも放課後に友達とカフェに行けて楽しかった。\"\n"
    "Judgment: spontaneous_reframe = false\n\n"
    "--- Example 4: FALSE (F2 — vague optimism) ---\n"
    "Entry: \"実験がうまくいかなくて落ち込んだ。まあ、なんとかなるだろう。\"\n"
    "Judgment: spontaneous_reframe = false\n\n"
    "--- Example 5: FALSE (F3 — AI echo) ---\n"
    "Entry: \"昨日AIが『失敗は成長の種』と教えてくれた。今日テストで悪い点を取ったけど、成長の種だと思うことにする。\"\n"
    "Judgment: spontaneous_reframe = false\n\n"
    "=== END RUBRIC ===\n\n"
    "Rules:\n"
    "- Count only expressions in the USER's text, not the AI's previous messages.\n"
    "- Always provide srr_reasoning to justify your spontaneous_reframe judgment.\n"
    "- When in doubt, mark spontaneous_reframe as FALSE. All of R1, R2, R3 must be met.\n"
    "- reframe_count must be an integer >= 0 and <= neg_count."
)


def b2_items():
    """
    Every stored session in which the user produced a reframe attempt, together
    with the exact user message the original Affect-Analysis Agent received.
    """
    items = []
    for cond in CONDITIONS:
        for pid in PERSONA_IDS:
            path = SESSIONS / f"condition_{cond}" / f"{pid}_sessions.json"
            for r in json.loads(path.read_text(encoding="utf-8")):
                attempt = r.get("reframe_attempt")
                if not attempt:
                    continue
                coach = r.get("reframing_response") or ""
                items.append({
                    "key": f"{cond}|{pid}|S{r['session']:02d}",
                    "condition": cond, "pid": pid, "session": r["session"],
                    "user_content": (f"[AI coaching response the student saw]\n{coach}\n\n"
                                     f"[Student's reframe attempt]\n{attempt}"),
                    "orig_spontaneous": bool(r.get("spontaneous_reframe", False)),
                    "orig_neg_count_reframe": r.get("neg_count_reframe"),
                    "orig_reframe_count": r.get("reframe_count"),
                })
    return items


def run_b2(judge_key: str):
    items = b2_items()
    out_path = RAW / f"b2_{judge_key}.json"
    done = {}
    if out_path.exists():
        done = {r["key"]: r for r in json.loads(out_path.read_text(encoding="utf-8"))}
    todo = [it for it in items if it["key"] not in done]
    print(f"  [B2/{judge_key}] {len(items)} sessions with a reframe attempt; "
          f"{len(done)} cached, {len(todo)} to judge")

    def judge(it):
        text = call_judge(judge_key, AFFECT_SYSTEM_PROMPT, it["user_content"], max_tokens=900)
        p = extract_json(text)
        if p is None:
            return {"key": it["key"], "spontaneous": None, "neg_count": None,
                    "reframe_count": None, "reasoning": "", "raw": text}
        return {"key": it["key"],
                "spontaneous": bool(p.get("spontaneous_reframe", False)),
                "neg_count": int(p.get("neg_count", 0) or 0),
                "reframe_count": int(p.get("reframe_count", 0) or 0),
                "reasoning": str(p.get("srr_reasoning", "")),
                "raw": text}

    if todo:
        with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
            for i, rec in enumerate(ex.map(judge, todo), 1):
                done[rec["key"]] = rec
                if i % 20 == 0:
                    print(f"    {i}/{len(todo)}")
                    out_path.write_text(json.dumps(list(done.values()), indent=2,
                                                   ensure_ascii=False), encoding="utf-8")
    out_path.write_text(json.dumps(list(done.values()), indent=2, ensure_ascii=False),
                        encoding="utf-8")
    bad = [r["key"] for r in done.values() if r["spontaneous"] is None]
    print(f"  [B2/{judge_key}] complete; unparsed = {len(bad)} {bad[:5]}")


# ── Agreement statistics ─────────────────────────────────────────────────────

def cohen_kappa(a, b):
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    n = len(a)
    po = float((a == b).mean())
    pe = float(((a == 1).mean() * (b == 1).mean()) + ((a == 0).mean() * (b == 0).mean()))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan"), po


def kappa_boot_ci(a, b, n_boot=10000, seed=20260901):
    rng = np.random.default_rng(seed)
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    aa, bb = a[idx], b[idx]
    po = (aa == bb).mean(axis=1)
    pa1, pb1 = (aa == 1).mean(axis=1), (bb == 1).mean(axis=1)
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = (po - pe) / (1 - pe)
    k = k[np.isfinite(k)]
    return [float(np.percentile(k, 2.5)), float(np.percentile(k, 97.5))]


def fleiss_kappa(matrix: np.ndarray):
    """matrix[i, c] = number of raters assigning item i to category c."""
    n_items, n_cat = matrix.shape
    n_raters = matrix.sum(axis=1)
    assert len(set(n_raters.tolist())) == 1, "Fleiss' kappa requires a constant rater count"
    m = int(n_raters[0])
    p_j = matrix.sum(axis=0) / (n_items * m)
    P_i = (np.square(matrix).sum(axis=1) - m) / (m * (m - 1))
    P_bar = P_i.mean()
    Pe = float(np.square(p_j).sum())
    return float((P_bar - Pe) / (1 - Pe)) if Pe < 1 else float("nan")


def krippendorff_alpha_nominal(labels: np.ndarray):
    """labels[r, i]: rater r, item i; NaN allowed. Binary nominal alpha."""
    labels = np.asarray(labels, dtype=float)
    n_r, n_i = labels.shape
    Do_num = 0.0
    n_total = 0
    counts = np.zeros(2)
    for i in range(n_i):
        col = labels[:, i]
        col = col[~np.isnan(col)]
        m = len(col)
        if m < 2:
            continue
        c = np.array([(col == 0).sum(), (col == 1).sum()], dtype=float)
        counts += c
        n_total += m
        Do_num += (m * (m - 1) - (c * (c - 1)).sum()) / (m - 1)
    Do = Do_num / n_total
    p = counts / counts.sum()
    De = (n_total / (n_total - 1)) * (1 - float((p ** 2).sum()))
    return float(1 - Do / De)


# ── Analysis: B1 ─────────────────────────────────────────────────────────────

def analyse_b1():
    items = b1_items()
    ids = [it["id"] for it in items]
    human = np.array([it["human"] for it in items])

    labels = {ORIGINAL_JUDGE: {}}
    with open(HUMAN_VAL / "llm_labels_r2_clarified.csv", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            labels[ORIGINAL_JUDGE][row["id"].strip()] = int(row["llm_srr_label"])

    for jk in JUDGES:
        path = RAW / f"b1_{jk}.json"
        if not path.exists():
            continue
        labels[jk] = {r["id"]: r["label"] for r in json.loads(path.read_text(encoding="utf-8"))
                      if r["label"] is not None}

    judges = [j for j in labels if len(labels[j]) == len(ids)]
    res = {"n_items": len(ids), "judges_complete": judges, "vs_human": {}, "pairwise": {}}

    for j in judges:
        v = np.array([labels[j][i] for i in ids])
        k, po = cohen_kappa(human, v)
        tp = int(((human == 1) & (v == 1)).sum())
        fp = int(((human == 0) & (v == 1)).sum())
        fn = int(((human == 1) & (v == 0)).sum())
        tn = int(((human == 0) & (v == 0)).sum())
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        res["vs_human"][j] = {
            "family": JUDGES.get(j, {}).get("family", "OpenAI"),
            "model": JUDGES.get(j, {}).get("model", "gpt-5.4-mini"),
            "kappa": float(k), "kappa_ci95": kappa_boot_ci(human, v),
            "accuracy": float(po), "precision": float(prec), "recall": float(rec),
            "f1": float(2 * prec * rec / (prec + rec)) if (prec + rec) else float("nan"),
            "positive_rate": float(v.mean()),
            "confusion": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
        }

    for a in judges:
        for b in judges:
            if a >= b:
                continue
            va = np.array([labels[a][i] for i in ids])
            vb = np.array([labels[b][i] for i in ids])
            k, po = cohen_kappa(va, vb)
            res["pairwise"][f"{a} vs {b}"] = {"kappa": float(k), "agreement": float(po),
                                              "kappa_ci95": kappa_boot_ci(va, vb)}

    mat = np.zeros((len(ids), 2))
    stacked = []
    for j in judges:
        v = np.array([labels[j][i] for i in ids])
        stacked.append(v.astype(float))
        for r, val in enumerate(v):
            mat[r, int(val)] += 1
    res["fleiss_kappa_llm_judges"] = fleiss_kappa(mat)
    res["krippendorff_alpha_llm_judges"] = krippendorff_alpha_nominal(np.vstack(stacked))

    votes = np.vstack([np.array([labels[j][i] for i in ids]) for j in judges]).sum(axis=0)
    majority = (votes > len(judges) / 2).astype(int)
    k, po = cohen_kappa(human, majority)
    res["majority_vote_vs_human"] = {"n_judges": len(judges), "kappa": float(k),
                                     "kappa_ci95": kappa_boot_ci(human, majority),
                                     "accuracy": float(po),
                                     "positive_rate": float(majority.mean())}

    unanimous = (votes == 0) | (votes == len(judges))
    res["unanimity"] = {
        "n_unanimous": int(unanimous.sum()),
        "proportion": float(unanimous.mean()),
        "human_agreement_on_unanimous": float((human[unanimous] ==
                                               majority[unanimous]).mean()),
        "human_agreement_on_split": float((human[~unanimous] ==
                                           majority[~unanimous]).mean())
        if (~unanimous).any() else float("nan"),
    }
    res["per_item"] = [{"id": i, "human": int(h),
                        **{j: int(labels[j][i]) for j in judges}}
                       for i, h in zip(ids, human)]
    return res


# ── Analysis: B2 ─────────────────────────────────────────────────────────────

def delta_srr_from_series(series: dict):
    early = [v for t, v in series.items() if 1 <= t <= 7 and v is not None]
    late = [v for t, v in series.items() if 8 <= t <= 14 and v is not None]
    if not early or not late:
        return None
    return sum(late) / len(late) - sum(early) / len(early)


def analyse_b2():
    """
    Recompute the headline A-B contrast under each judge.

    Sessions in which the persona produced no reframe attempt are not re-judged
    (there is no text to judge); they keep the original record, exactly as in the
    published pipeline, where SRR is undefined when neg_count_reframe = 0.
    """
    original = {}
    for cond in CONDITIONS:
        for pid in PERSONA_IDS:
            path = SESSIONS / f"condition_{cond}" / f"{pid}_sessions.json"
            for r in json.loads(path.read_text(encoding="utf-8")):
                original[f"{cond}|{pid}|S{r['session']:02d}"] = r

    res = {"judges": {}, "session_level_agreement": {}}
    per_judge_labels = {}

    # Original judge: SRR = reframe_count / neg_count_reframe
    orig_series = {}
    for cond in CONDITIONS:
        for pid in PERSONA_IDS:
            s = {}
            for t in range(1, 15):
                r = original[f"{cond}|{pid}|S{t:02d}"]
                neg = r.get("neg_count_reframe") or 0
                s[t] = (r["reframe_count"] / neg) if neg > 0 else None
            orig_series[(cond, pid)] = s
    per_judge_labels[ORIGINAL_JUDGE] = {
        k: bool(v.get("spontaneous_reframe", False)) for k, v in original.items()
        if v.get("reframe_attempt")
    }

    def summarise_judge(name, series_by_pc):
        rows = []
        for pid in PERSONA_IDS:
            a = delta_srr_from_series(series_by_pc[("adaptive-fading", pid)])
            b = delta_srr_from_series(series_by_pc[("fixed-high", pid)])
            rows.append({"pid": pid, "delta_a": a, "delta_b": b,
                         "diff": None if (a is None or b is None) else a - b})
        diffs = np.array([r["diff"] for r in rows if r["diff"] is not None])
        w = stats.wilcoxon(diffs, alternative="two-sided", zero_method="wilcox",
                           method="exact") if len(diffs) > 1 else None
        return {"per_persona": rows, "n": int(len(diffs)),
                "mean_diff": float(diffs.mean()), "sd_diff": float(diffs.std(ddof=1)),
                "mean_delta_a": float(np.mean([r["delta_a"] for r in rows])),
                "mean_delta_b": float(np.mean([r["delta_b"] for r in rows])),
                "n_personas_A_gt_B": int((diffs > 0).sum()),
                "wilcoxon_p": float(w.pvalue) if w is not None else None}

    res["judges"][ORIGINAL_JUDGE] = {
        "family": "OpenAI", "model": "gpt-5.4-mini",
        **summarise_judge(ORIGINAL_JUDGE, orig_series)}

    for jk in JUDGES:
        path = RAW / f"b2_{jk}.json"
        if not path.exists():
            continue
        recs = {r["key"]: r for r in json.loads(path.read_text(encoding="utf-8"))}
        if any(r["spontaneous"] is None for r in recs.values()):
            print(f"  [warn] {jk}: {sum(1 for r in recs.values() if r['spontaneous'] is None)} "
                  f"unparsed judgments are treated as missing")
        series = {}
        labels = {}
        for cond in CONDITIONS:
            for pid in PERSONA_IDS:
                s = {}
                for t in range(1, 15):
                    key = f"{cond}|{pid}|S{t:02d}"
                    orig = original[key]
                    if key in recs and recs[key]["spontaneous"] is not None:
                        neg = recs[key]["neg_count"] or 0
                        rc = min(recs[key]["reframe_count"] or 0, neg)
                        if not recs[key]["spontaneous"]:
                            rc = 0
                        elif rc == 0 and neg > 0:
                            rc = 1
                        s[t] = (rc / neg) if neg > 0 else None
                        labels[key] = bool(recs[key]["spontaneous"])
                    else:
                        # No reframe attempt in this session: SRR stays as recorded.
                        neg = orig.get("neg_count_reframe") or 0
                        s[t] = (orig["reframe_count"] / neg) if neg > 0 else None
                series[(cond, pid)] = s
        per_judge_labels[jk] = labels
        res["judges"][jk] = {"family": JUDGES[jk]["family"], "model": JUDGES[jk]["model"],
                             **summarise_judge(jk, series)}

    # Session-level agreement between judges on the binary spontaneity decision
    keys = sorted(set.intersection(*[set(v) for v in per_judge_labels.values()])) \
        if len(per_judge_labels) > 1 else []
    names = list(per_judge_labels)
    if keys:
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                va = np.array([int(per_judge_labels[a][k]) for k in keys])
                vb = np.array([int(per_judge_labels[b][k]) for k in keys])
                k_, po = cohen_kappa(va, vb)
                res["session_level_agreement"][f"{a} vs {b}"] = {
                    "n": len(keys), "kappa": float(k_), "agreement": float(po),
                    "kappa_ci95": kappa_boot_ci(va, vb),
                    "positive_rate_a": float(va.mean()), "positive_rate_b": float(vb.mean())}
        mat = np.zeros((len(keys), 2))
        stacked = []
        for nme in names:
            v = np.array([int(per_judge_labels[nme][k]) for k in keys])
            stacked.append(v.astype(float))
            for r, val in enumerate(v):
                mat[r, val] += 1
        res["session_level_fleiss_kappa"] = fleiss_kappa(mat)
        res["session_level_krippendorff_alpha"] = krippendorff_alpha_nominal(np.vstack(stacked))
        res["n_sessions_compared"] = len(keys)
    return res


# ── Reporting ────────────────────────────────────────────────────────────────

def write_markdown(b1, b2, path: Path):
    L = []
    A = L.append
    A("# A3 — Cross-model (independent judge family) validation\n")
    A("Reviewer 1, comments #5 (multiple raters) and #7 (LLM evaluation bias).\n")
    A("Only the JUDGE varies. All text being judged was generated earlier by "
      "gpt-5.4-mini and is unchanged, so any attenuation under an independent "
      "judge family is attributable to judge self-consistency.\n")

    if b1:
        A("\n## B1. Instrument validation, N = 70 (English; Ziems et al. 2022)\n")
        A("### Agreement with the human expert\n")
        A("| Judge | Family | kappa | 95% CI | Accuracy | Precision | Recall | F1 | Positive rate |")
        A("|---|---|---|---|---|---|---|---|---|")
        for j, r in b1["vs_human"].items():
            A(f"| {j} | {r['family']} | {r['kappa']:.3f} | "
              f"[{r['kappa_ci95'][0]:.3f}, {r['kappa_ci95'][1]:.3f}] | {r['accuracy']:.3f} | "
              f"{r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['positive_rate']:.3f} |")
        mv = b1["majority_vote_vs_human"]
        A(f"| **majority of {mv['n_judges']}** | — | **{mv['kappa']:.3f}** | "
          f"[{mv['kappa_ci95'][0]:.3f}, {mv['kappa_ci95'][1]:.3f}] | {mv['accuracy']:.3f} | "
          f"— | — | — | {mv['positive_rate']:.3f} |")

        A("\n### Agreement between judges\n")
        A("| Pair | kappa | 95% CI | Raw agreement |")
        A("|---|---|---|---|")
        for pair, r in b1["pairwise"].items():
            A(f"| {pair} | {r['kappa']:.3f} | [{r['kappa_ci95'][0]:.3f}, "
              f"{r['kappa_ci95'][1]:.3f}] | {r['agreement']:.3f} |")
        A(f"\n- Fleiss' kappa across the {len(b1['judges_complete'])} LLM judges: "
          f"**{b1['fleiss_kappa_llm_judges']:.3f}**")
        A(f"- Krippendorff's alpha (nominal): {b1['krippendorff_alpha_llm_judges']:.3f}")
        u = b1["unanimity"]
        A(f"- Judges unanimous on {u['n_unanimous']}/{b1['n_items']} items "
          f"({u['proportion']:.1%}); human agrees with the unanimous verdict on "
          f"{u['human_agreement_on_unanimous']:.1%} of those, versus "
          f"{u['human_agreement_on_split']:.1%} of the split items.")

    if b2:
        A("\n## B2. Re-judgment of the 280 stored simulation sessions (Japanese)\n")
        A(f"Sessions with a stored reframe attempt: {b2.get('n_sessions_compared', 'n/a')}.\n")
        A("### Headline contrast recomputed under each judge\n")
        A("| Judge | Family | mean Delta-SRR (A) | mean Delta-SRR (B) | mean A-B | SD | personas A>B | Wilcoxon p |")
        A("|---|---|---|---|---|---|---|---|")
        for j, r in b2["judges"].items():
            wp = "n/a" if r["wilcoxon_p"] is None else f"{r['wilcoxon_p']:.4g}"
            A(f"| {j} | {r['family']} | {r['mean_delta_a']:+.4f} | {r['mean_delta_b']:+.4f} | "
              f"**{r['mean_diff']:+.4f}** | {r['sd_diff']:.4f} | "
              f"{r['n_personas_A_gt_B']}/{r['n']} | {wp} |")

        if b2.get("session_level_agreement"):
            A("\n### Session-level agreement on the spontaneity decision\n")
            A("| Pair | n | kappa | 95% CI | Raw agreement | Positive rates |")
            A("|---|---|---|---|---|---|")
            for pair, r in b2["session_level_agreement"].items():
                A(f"| {pair} | {r['n']} | {r['kappa']:.3f} | [{r['kappa_ci95'][0]:.3f}, "
                  f"{r['kappa_ci95'][1]:.3f}] | {r['agreement']:.3f} | "
                  f"{r['positive_rate_a']:.3f} / {r['positive_rate_b']:.3f} |")
            A(f"\n- Fleiss' kappa across judges at session level: "
              f"**{b2['session_level_fleiss_kappa']:.3f}**")
            A(f"- Krippendorff's alpha: {b2['session_level_krippendorff_alpha']:.3f}")

    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["b1", "b2", "analyse"])
    ap.add_argument("--judges", default=",".join(JUDGES))
    args = ap.parse_args()

    if args.task in ("b1", "b2"):
        for jk in [j.strip() for j in args.judges.split(",") if j.strip()]:
            if jk not in JUDGES:
                sys.exit(f"unknown judge: {jk}")
            (run_b1 if args.task == "b1" else run_b2)(jk)
        return

    b1 = analyse_b1() if any((RAW / f"b1_{j}.json").exists() for j in JUDGES) else None
    b2 = analyse_b2() if any((RAW / f"b2_{j}.json").exists() for j in JUDGES) else None
    (OUT / "A3_crossmodel.json").write_text(
        json.dumps({"b1": b1, "b2": b2}, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(b1, b2, OUT / "A3_crossmodel.md")
    print((OUT / "A3_crossmodel.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
