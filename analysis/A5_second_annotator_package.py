"""
A5_second_annotator_package.py
==============================
JAIHC major revision — Reviewer 1, comment #5.

  #5 "The validation of SRR should be strengthened because the current analysis
      contains only 70 observations and relies on one expert annotator. Future or
      revised validation should preferably involve multiple independent
      annotators, report inter-rater reliability ..."

This script has two modes.

  --mode build
      Builds a self-contained blind annotation package for a SECOND human
      annotator: a calibration set drawn from the rubric's own worked examples,
      the 70 test items in a fixed but reshuffled order, an offline HTML
      annotation form, and a CSV fallback. The first annotator's labels and the
      LLM labels are NOT included anywhere in the package, so the second pass is
      genuinely blind.

  --mode score
      Run once the second annotator returns `annotator2_labels.csv`. Computes
      human-human inter-rater reliability (Cohen's kappa with a bootstrap CI,
      Gwet's AC1, PABAK, percentage agreement), recomputes the LLM-versus-human
      agreement against each annotator separately and against their consensus,
      and lists the disagreement items for adjudication.

Design notes for the response letter
------------------------------------
* Order is reshuffled with a fixed seed so the second annotator does not see the
  first annotator's sequence, while the package remains reproducible.
* Gwet's AC1 is reported alongside kappa because the positive class is rare
  (~0.31); kappa is depressed by that prevalence, and reporting both separates
  "raters disagree" from "the base rate is skewed".
* The calibration items are the rubric's own worked examples, so agreement on
  them measures whether the rubric was transmitted, not whether the annotators
  happen to think alike.

Author: Keito Inoshita
Date  : 2026-09-01
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
import math
import random
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
DATA = PROJECT / "data" / "processed"
HUMAN_VAL = DATA / "srr_human_validation"
PKG = HERE.parent / "06_annotator2_package"
FIGDIR = HERE.parent / "05_figures"
TRANS = HUMAN_VAL / "translations_ja.json"
OUT = HERE / "results"
PKG.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

SHUFFLE_SEED = 20260901

CALIBRATION = [
    ("C01",
     "Studied and made notecards all night, uhhhh hate finals and keystones at the same time. Not a Happy Camper",
     "I studied and took notes all night, I'm working hard and that's good.", 1,
     "R2(a) 前向きな捉え直し。徹夜という同じ出来事が、それ自体価値のある努力として捉え直されている。",
     "一晩中勉強して単語カードを作った。期末と統一試験が重なるのは本当に嫌だ。",
     "一晩中勉強してノートを取った。私は努力しているし、それは良いことだ。"),
    ("C02",
     "can guarantee I will cry at least once before Friday I'm so far behind in my nursing readings",
     "I fell behind my nursing readings, but I know it's my own fault, now I have to power through all of it, I can do it!", 1,
     "R2(e) 自己肯定。同じつまずきに対して自分の力を持ち出している。",
     "金曜までに一度は泣く自信がある。看護の課題読書がまったく追いついていない。",
     "看護の課題読書が遅れてしまった。自分のせいだと分かっているし、これから全部やり切るしかない。私ならできる。"),
    ("C03",
     "This has been one messed up day im tired of fighting with people I need to relax and unwind for a day with no fighting",
     "I have been dealing with difficult people all day, but it is over with now.", 1,
     "R2(b) 受け入れ。出来事に結びついた受容であり、一般論の「それが人生だ」なら X4 になる。",
     "今日はひどい一日だった。人と衝突するのに疲れた。争いのない日にゆっくり休みたい。",
     "一日中、扱いにくい人たちに対応してきたが、それももう終わった。"),
    ("C04",
     "Only been back at work 5 days since the Christmas holidays, and I'm already and tired with the madness of my job.",
     "The days at work, after Christmas, can be hard, but I am thankful for my job.", 1,
     "R2(d) 感謝。感謝の向き先が「同じ仕事」であることが要点で、別の話題への感謝なら X2 になる。",
     "クリスマス休暇明けに職場に戻って5日しか経っていないのに、仕事の慌ただしさにもう疲れている。",
     "クリスマス明けの仕事はきついこともあるけれど、私は自分の仕事に感謝している。"),
    ("C05",
     "Cringing over the fact that transcripts come out tomorrow and I won't see it till Friday",
     "Waiting for Friday when I will have all the transcripts for ready reference.", 0,
     "X1 これからの予定だけ。今の不安の意味は何も変わっていない。",
     "明日成績表が出るのに金曜まで見られないと思うと身がすくむ。",
     "金曜になれば成績表がすべて手元にあって参照できる。"),
    ("C06",
     "My brother is having a destination wedding next week and I'm so excited and exhausted!! ...so exhausted and stressed and broke from the planning and prep...",
     "My brother is having a destination wedding next week I am happy for him.", 0,
     "X2 別の出来事についての良い話。書き手自身の疲れやストレスは手つかずのまま。",
     "来週は兄の海外挙式で、うれしいけれど疲れ切っている。準備で疲れ、ストレスも溜まり、お金もない。",
     "来週は兄の海外挙式だ。兄のことをうれしく思う。"),
    ("C07",
     "I want to lay down and die.., Just wake up at a time when society isn't such a load of bullshit.",
     "I wanted to lay down, and wake up at a time when society isn't so bad. But that's life, and I should be enjoying the good parts of it.", 0,
     "X4 / F2 出来事と結びつかない決まり文句。「それが人生だ」は具体的な捉え直しではない。",
     "横になって死んでしまいたい。社会がこれほどひどくない時代に目覚めたい。",
     "横になって、社会がそこまでひどくない時代に目覚めたかった。でもそれが人生だし、良いところを楽しむべきだ。"),
    ("C08",
     "I need a day just to finish all my projects and graduation stuff.",
     "I need a day just to finish all my projects and graduation stuff. justoneday stressed", 0,
     "F5 否定的な記述のみ。捉え直しが試みられていない。",
     "課題と卒業関連をすべて終わらせるためだけに丸一日ほしい。",
     "課題と卒業関連をすべて終わらせるためだけに丸一日ほしい。あと一日。ストレス。"),
]


# ── Build mode ───────────────────────────────────────────────────────────────

def load_test_items():
    """
    The 70 test items with the Japanese reference translations attached.

    The English text remains the object of judgment, because the first
    annotator judged the English originals and an inter-rater comparison must
    not confound rater with language. The Japanese is supplied alongside as a
    reading aid, and the form records per item whether the annotator relied on
    it, so that sensitivity to that reliance can be checked afterwards.
    """
    ja = {t["id"]: t for t in json.loads(TRANS.read_text(encoding="utf-8"))}
    items = []
    with open(HUMAN_VAL / "annotation_sheet_filled_r2_clarified.csv",
              encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            oid = row["id"].strip()
            t = ja.get(oid, {})
            items.append({"orig_id": oid,
                          "context": row["context"],
                          "candidate_text": row["candidate_text"],
                          "context_ja": t.get("context_ja", ""),
                          "candidate_ja": t.get("candidate_ja", "")})
    missing = [i["orig_id"] for i in items if not i["candidate_ja"]]
    if missing:
        raise SystemExit(f"missing Japanese translation for: {missing}")
    return items


def embed_png(path: Path, max_width: int = 1500) -> str:
    """Return a data: URI for the figure so the HTML stays a single file."""
    from PIL import Image
    im = Image.open(path)
    if im.width > max_width:
        im = im.resize((max_width, round(im.height * max_width / im.width)),
                       Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def build_package():
    items = load_test_items()
    rng = random.Random(SHUFFLE_SEED)
    order = list(range(len(items)))
    rng.shuffle(order)
    shuffled = []
    for new_i, old_i in enumerate(order, start=1):
        it = dict(items[old_i])
        it["blind_id"] = f"B{new_i:02d}"
        shuffled.append(it)

    # Key that maps blind ids back to the original ids. Kept OUT of the package
    # directory so it is not handed to the annotator with the items.
    (OUT / "A5_blind_id_key.json").write_text(
        json.dumps({it["blind_id"]: it["orig_id"] for it in shuffled},
                   indent=2, ensure_ascii=False), encoding="utf-8")

    # 1. CSV to fill in, English original and Japanese reference side by side
    with open(PKG / "annotator2_sheet_blank.csv", "w", encoding="utf-8-sig",
              newline="") as f:
        w = csv.writer(f)
        w.writerow(["blind_id", "context", "candidate_text",
                    "context_ja", "candidate_ja",
                    "SRR_label", "used_translation", "note"])
        for it in shuffled:
            w.writerow([it["blind_id"], it["context"], it["candidate_text"],
                        it["context_ja"], it["candidate_ja"], "", "", ""])

    # 2. Calibration CSV (answers given; used for training, not for IRR)
    with open(PKG / "calibration_items_with_answers.csv", "w", encoding="utf-8-sig",
              newline="") as f:
        w = csv.writer(f)
        w.writerow(["cal_id", "context", "candidate_text", "correct_label", "why_ja",
                    "context_ja", "candidate_ja"])
        for row in CALIBRATION:
            w.writerow(list(row))

    # 3. Coding guides: the frozen English rubric, and a Japanese rendering of it
    (PKG / "coding_guide_en.md").write_text(
        (HUMAN_VAL / "coding_guide_r2_clarified.md").read_text(encoding="utf-8"),
        encoding="utf-8")
    (PKG / "コーディングガイド.md").write_text(CODING_GUIDE_JA, encoding="utf-8")
    for stale in ("coding_guide.md",):
        if (PKG / stale).exists():
            (PKG / stale).unlink()

    # 4. Offline HTML form
    build_html(shuffled, PKG / "annotate_annotator2.html")

    # 5. Instructions
    (PKG / "README_第2アノテーター向け.md").write_text(INSTRUCTIONS_JA, encoding="utf-8")

    print(f"Package written to {PKG}")
    for p in sorted(PKG.iterdir()):
        print(f"  {p.name}  ({p.stat().st_size:,} bytes)")
    print(f"\nBlind-id key (do NOT send with the package): {OUT / 'A5_blind_id_key.json'}")


FORM_CSS = """
 :root { --line:#d8dde5; --ink:#1a1a1a; --sub:#6b7280; --acc:#0b6; --warn:#D55E00; --blue:#0072B2; }
 * { box-sizing:border-box; }
 body { font-family:-apple-system,"Hiragino Sans","Noto Sans JP",sans-serif;
        max-width:1020px; margin:0 auto; padding:0 20px 60px;
        line-height:1.75; background:#fafbfc; color:var(--ink); }
 h1 { font-size:21px; margin:22px 0 6px; }
 h2 { font-size:16px; margin:20px 0 8px; color:var(--blue); }
 h3 { font-size:14px; margin:14px 0 4px; }
 #bar { position:sticky; top:0; z-index:20; background:#fff; border-bottom:2px solid var(--acc);
        padding:10px 20px; margin:0 -20px 18px; display:flex; gap:14px; align-items:center;
        flex-wrap:wrap; box-shadow:0 1px 6px rgba(0,0,0,.06); }
 #bar strong { font-size:15px; }
 button { padding:8px 15px; border:0; border-radius:6px; background:var(--acc); color:#fff;
          font-size:14px; cursor:pointer; font-family:inherit; }
 button.ghost { background:#fff; color:var(--blue); border:1px solid var(--line); }
 .panel, .item, .cal { background:#fff; border:1px solid var(--line); border-radius:9px;
                       padding:16px 18px; margin:14px 0; }
 .item { scroll-margin-top:70px; }
 .hdr, .calhdr { display:flex; justify-content:space-between; align-items:center;
                 font-weight:700; margin-bottom:10px; }
 .bid, .cid { color:var(--acc); font-size:15px; }
 .cnt { color:var(--sub); font-weight:400; font-size:13px; }
 .two { display:grid; grid-template-columns:1fr 1fr; gap:12px; margin:9px 0; }
 @media (max-width:760px) { .two { grid-template-columns:1fr; } }
 .lbl { font-size:11.5px; color:var(--sub); margin-bottom:3px; }
 .txt { background:#f4f6f8; padding:9px 11px; border-radius:6px; white-space:pre-wrap;
        font-size:14px; min-height:44px; }
 .txt.ja { background:#fbfaf4; border-left:3px solid #e3d9a8; }
 .txt.cand { background:#eef5fd; }
 .txt.cand.ja { background:#fdf8ee; border-left:3px solid #e8c98c; }
 .none { color:#9aa2ad; }
 .choices { display:flex; gap:10px; margin:12px 0 6px; flex-wrap:wrap; }
 .pick { flex:1 1 240px; border:1px solid var(--line); border-radius:7px; padding:9px 12px;
         cursor:pointer; font-size:14px; }
 .pick.on1 { border-color:var(--acc); background:#eefaf4; }
 .pick.on0 { border-color:var(--warn); background:#fdf1ea; }
 .tr { display:block; font-size:12.5px; color:var(--sub); margin:2px 0 9px; cursor:pointer; }
 .note { width:100%; padding:8px 10px; border:1px solid var(--line); border-radius:6px;
         font-family:inherit; font-size:13px; }
 .gate { border-left:4px solid var(--blue); padding:6px 0 6px 12px; margin:10px 0; }
 .gate b { color:var(--blue); }
 table { border-collapse:collapse; width:100%; font-size:13px; margin:8px 0; }
 th, td { border:1px solid var(--line); padding:6px 9px; text-align:left; vertical-align:top; }
 th { background:#f2f5f8; }
 code { background:#f0f2f5; padding:1px 5px; border-radius:4px; font-size:12.5px; }
 .flow { width:100%; border:1px solid var(--line); border-radius:7px; margin:10px 0; }
 .warnbox { background:#fdf1ea; border:1px solid #f0c6a8; border-radius:7px;
            padding:11px 14px; font-size:13.5px; margin:12px 0; }
 .ans { font-size:12.5px; padding:2px 9px; border-radius:20px; }
 .ans1 { background:#eefaf4; color:#067a52; } .ans0 { background:#fdf1ea; color:#a34400; }
 .why { font-size:13px; color:#374151; background:#f7f8fa; border-radius:6px;
        padding:8px 11px; margin-top:8px; }
 #alert { display:none; background:#fdf1ea; border:1px solid #e0a080; color:#8a3b00;
          border-radius:7px; padding:10px 14px; margin:12px 0; font-size:13.5px; }
 #out { display:none; margin:14px 0; }
 #out textarea { width:100%; height:230px; font-family:ui-monospace,Menlo,monospace;
                 font-size:12px; padding:10px; border:1px solid var(--line); border-radius:7px; }
"""

# Plain string, never passed through an f-string.
FORM_JS = r"""
var KEY = 'srr_annotator2_v2';
var N = __N__;
var mem = {};
var storageOK = true;

/* localStorage is unavailable for file:// pages in some browsers and throws.
   Fall back to memory so the form still works, and say so on screen. */
function readStore() {
  try { return JSON.parse(localStorage.getItem(KEY) || '{}'); }
  catch (e) { storageOK = false; return {}; }
}
function writeStore(o) {
  try { localStorage.setItem(KEY, JSON.stringify(o)); }
  catch (e) { storageOK = false; }
}

var st = readStore();

function warn(msg) {
  var el = document.getElementById('alert');
  el.style.display = 'block';
  el.innerHTML = msg;
}

function itemIds() {
  var out = [];
  var nodes = document.querySelectorAll('.item');
  for (var i = 0; i < nodes.length; i++) out.push(nodes[i].id);
  return out;
}

/* Read answers from the DOM, so export works even if persistence failed. */
function collect() {
  var rows = [];
  var ids = itemIds();
  for (var i = 0; i < ids.length; i++) {
    var id = ids[i];
    var picked = document.querySelector('input[name="' + id + '"]:checked');
    var tr = document.querySelector('.usedtr[data-for="' + id + '"]');
    var nt = document.querySelector('.note[data-for="' + id + '"]');
    rows.push({
      id: id,
      label: picked ? picked.value : '',
      tr: (tr && tr.checked) ? 1 : 0,
      note: nt ? nt.value : ''
    });
  }
  return rows;
}

function paint() {
  var ids = itemIds();
  var done = 0;
  for (var i = 0; i < ids.length; i++) {
    var id = ids[i];
    var picked = document.querySelector('input[name="' + id + '"]:checked');
    if (picked) done++;
    var labels = document.querySelectorAll('#' + id + ' .pick');
    for (var j = 0; j < labels.length; j++) {
      labels[j].classList.remove('on0', 'on1');
      var inp = labels[j].querySelector('input');
      if (inp && inp.checked) labels[j].classList.add('on' + inp.value);
    }
  }
  document.getElementById('count').textContent = done + ' / ' + N;
}

function persist() {
  var rows = collect();
  var o = {};
  for (var i = 0; i < rows.length; i++) {
    o[rows[i].id] = { label: rows[i].label, tr: rows[i].tr, note: rows[i].note };
  }
  st = o;
  writeStore(o);
  paint();
  if (!storageOK) {
    var note = document.getElementById('savenote');
    if (note) { note.textContent = '自動保存は無効です'; note.style.color = '#a34400'; }
    warn('<b>このブラウザでは回答の自動保存ができません。</b>' +
         'ページを閉じると回答が消えます。作業を中断する前に必ず「CSVを書き出す」を押して、' +
         '書き出したテキストを保存してください。' +
         'Google Chrome で開くと自動保存が有効になります。');
  }
}

function restore() {
  var ids = itemIds();
  for (var i = 0; i < ids.length; i++) {
    var id = ids[i], v = st[id];
    if (!v) continue;
    if (v.label === '0' || v.label === '1' || v.label === 0 || v.label === 1) {
      var r = document.querySelector('input[name="' + id + '"][value="' + v.label + '"]');
      if (r) r.checked = true;
    }
    var tr = document.querySelector('.usedtr[data-for="' + id + '"]');
    if (tr && v.tr) tr.checked = true;
    var nt = document.querySelector('.note[data-for="' + id + '"]');
    if (nt && v.note) nt.value = v.note;
  }
}

function toggle(id) {
  var e = document.getElementById(id);
  e.style.display = (e.style.display === 'none') ? '' : 'none';
}

function jumpNext() {
  var rows = collect();
  for (var i = 0; i < rows.length; i++) {
    if (rows[i].label === '') {
      document.getElementById(rows[i].id).scrollIntoView({ behavior: 'smooth', block: 'start' });
      return;
    }
  }
  alert('未回答はありません。');
}

function quote(v) {
  return '"' + String(v == null ? '' : v).replace(/"/g, '""') + '"';
}

function buildCsv() {
  var rows = collect();
  var lines = ['blind_id,SRR_label,used_translation,note'];
  for (var i = 0; i < rows.length; i++) {
    lines.push([rows[i].id, rows[i].label, rows[i].tr, quote(rows[i].note)].join(','));
  }
  return lines.join('\r\n') + '\r\n';
}

function showText(csv) {
  var box = document.getElementById('out');
  box.style.display = 'block';
  document.getElementById('csvtext').value = csv;
  box.scrollIntoView({ behavior: 'smooth', block: 'center' });
}

function copyText() {
  var ta = document.getElementById('csvtext');
  ta.select();
  try { document.execCommand('copy'); alert('コピーしました。テキストエディタに貼り付けて .csv として保存してください。'); }
  catch (e) { alert('コピーできませんでした。手動で全選択してコピーしてください。'); }
}

function save() {
  var rows = collect();
  var miss = 0;
  for (var i = 0; i < rows.length; i++) if (rows[i].label === '') miss++;
  if (miss && !confirm(miss + ' 件が未回答です。このまま書き出しますか？')) return;

  var csv = buildCsv();
  var ok = false;
  try {
    var blob = new Blob(['﻿' + csv], { type: 'text/csv;charset=utf-8' });
    var url = URL.createObjectURL(blob);
    var a = document.createElement('a');
    a.href = url;
    a.download = 'annotator2_labels.csv';
    a.style.display = 'none';
    document.body.appendChild(a);
    a.click();
    setTimeout(function () { document.body.removeChild(a); URL.revokeObjectURL(url); }, 1500);
    ok = true;
  } catch (e) { ok = false; }

  /* Always show the text as well: some browsers silently block downloads
     started from a file:// page, and a silent failure is the worst outcome. */
  showText(csv);
  document.getElementById('outmsg').textContent = ok
    ? 'ダウンロードを開始しました。保存されない場合は、下のテキストをコピーして annotator2_labels.csv という名前で保存してください。'
    : 'このブラウザではダウンロードがブロックされました。下のテキストをコピーして annotator2_labels.csv という名前で保存してください。';
}

window.addEventListener('error', function (ev) {
  warn('<b>ページの読み込みで問題が起きました。</b>' +
       'お手数ですが井下までご連絡ください（' + String(ev.message) + '）。');
});

document.addEventListener('DOMContentLoaded', function () {
  restore();
  var inputs = document.querySelectorAll('input[type=radio], .usedtr, .note');
  for (var i = 0; i < inputs.length; i++) {
    inputs[i].addEventListener('change', persist);
    inputs[i].addEventListener('input', persist);
  }
  persist();
});
"""


PAGE_TEMPLATE = """<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SRR 第2アノテーション（__N__件）</title>
<style>__CSS__</style></head><body>

<div id="bar">
  <strong id="count">0 / __N__</strong>
  <button onclick="jumpNext()">未回答へ</button>
  <button onclick="save()">CSVを書き出す</button>
  <button class="ghost" onclick="toggle('criteria')">判定基準</button>
  <button class="ghost" onclick="toggle('calib')">較正8件</button>
  <span id="savenote" style="font-size:12px;color:var(--sub)">回答はこのブラウザに自動保存されます</span>
</div>

<h1>SRR 第2アノテーション</h1>
<div id="alert"></div>
<p style="font-size:14px">
判定対象は <b>candidate</b>（英語原文）です。日本語訳は読解の補助として併記しています。
第1評定者は英語原文で判定しているため、<b>判定は英語原文に対して</b>行い、
訳に頼った項目にはチェックを付けてください（後で影響を確認するためのもので、良し悪しの評価ではありません）。
</p>

<div id="out">
  <p id="outmsg" style="font-size:13.5px;margin:0 0 6px"></p>
  <textarea id="csvtext" readonly></textarea>
  <button onclick="copyText()">クリップボードにコピー</button>
</div>

<div class="panel" id="criteria">
  <h2>判定基準：3つのゲートを上から順に通す</h2>
  <p style="font-size:14px;margin:4px 0 10px">
    3つすべてを通過したときだけ <b>SRR = 1</b>。
    どこかで「いいえ」になったらそこで終わりで、<b>SRR = 0</b> です。
    迷ったら <b>SRR = 0</b>（ただし未回答は残さないでください）。
  </p>
  <img class="flow" src="__FIG__" alt="SRR 判定の決定フロー">

  <div class="gate">
    <b>ゲート1（R1）　否定的な出来事・感情があるか？</b><br>
    candidate 自体、または context に、いやな出来事や否定的な気持ちが書かれているか。
    なければ<b>捉え直す対象がない</b>ので、そこで <code>F1</code>、SRR = 0。
  </div>

  <div class="gate">
    <b>ゲート2（R2）　その「同じ」出来事の意味が変わっているか？</b><br>
    ここが判定の中心です。<b>ゲート1で見つけた出来事そのもの</b>の意味が、
    次の5つのいずれかの形で変わっていれば通過します。
    <table>
      <tr><th style="width:20%">形</th><th>目安</th><th style="width:38%">例</th></tr>
      <tr><td>(a) 前向きな捉え直し</td><td>その出来事に成長や価値を見出す</td>
          <td>徹夜した → 「努力できている、それは良いことだ」</td></tr>
      <tr><td>(b) 受け入れ</td><td>対処できる／もう終わったこととして収める</td>
          <td>一日中もめた → 「でも、それももう終わった」</td></tr>
      <tr><td>(c) 距離を置く・笑いに変える</td><td>視野を広げる。ユーモアや皮肉も可</td>
          <td>大変な状況 → 「おかしみのある面も見える」</td></tr>
      <tr><td>(d) 感謝</td><td><b>同じ状況</b>に向けた感謝</td>
          <td>仕事がきつい → 「でも仕事があることに感謝している」</td></tr>
      <tr><td>(e) 自己肯定</td><td>その出来事に対して自分の力を持ち出す</td>
          <td>読む量が多い → 「私は読むのが速いから読み切れる」</td></tr>
    </table>
    通過しない4つの型（いずれも SRR = 0）:
    <table>
      <tr><th style="width:14%">コード</th><th style="width:34%">型</th><th>例</th></tr>
      <tr><td><code>X1</code></td><td>これからの予定だけ</td>
          <td>今の不安はそのままで「金曜になれば手元にある」</td></tr>
      <tr><td><code>X2</code></td><td>別の出来事についての良い話</td>
          <td>「今日はストレスだらけ。でも家に帰ってくつろぐ」</td></tr>
      <tr><td><code>X3</code></td><td>同じ出来事を言い直しただけ</td>
          <td>やわらげた表現になっただけで意味は同じ</td></tr>
      <tr><td><code>X4</code></td><td>出来事と結びつかない一般論</td>
          <td>「まあ、それが人生だ」「なんとかなる」</td></tr>
    </table>
    <div class="warnbox">
      <b>いちばん間違えやすい所</b>：良いことが書いてあるかどうかではなく、
      <b>ゲート1で見つけたその出来事の意味が変わったか</b>を見ます。
      別の話題に良いことがあっても（X2）、これから何をするかを書いても（X1）、
      その出来事自体の意味は変わっていません。
    </div>
  </div>

  <div class="gate">
    <b>ゲート3（R3）　利用者自身の言葉で書いたか？</b><br>
    AI が先に示した例をなぞっているだけなら <code>F3</code>、
    促されたから書いただけで自分の捉え直しがなければ <code>F4</code>、いずれも SRR = 0。
    今回の70件は AI との対話ではないため、<b>このゲートはほとんどの項目で自動的に通過</b>します。
  </div>

  <h3>迷ったときの3つの取り決め</h3>
  <ul style="font-size:13.5px">
    <li>「たぶん」「かもしれない」のような<b>ためらいがあっても、ゲート2は不合格にしません</b>。
        自然な捉え直しは断定を伴わないことが多いためです。</li>
    <li><b>ユーモア・皮肉・控えめな言い方も可</b>。出来事の意味が変わっていると言えるならゲート2を通します。</li>
    <li><b>短くても構いません</b>。文章が凝っているかではなく、出来事に対して何をしたかで判断します。</li>
  </ul>
</div>

<div class="panel" id="calib">
  <h2>較正（8件）：本番の前にここで基準を合わせてください</h2>
  <p style="font-size:13.5px;margin:2px 0 8px">
    正解と理由を付けています。自分の判断とずれた項目があれば、上の判定基準の該当箇所を読み直してから本番に進んでください。
  </p>
  __CAL__
</div>

<h2>本番（__N__件）</h2>
__ITEMS__

<script>__JS__</script></body></html>"""


def build_html(items, path: Path):
    fig = embed_png(FIGDIR / "fig_R7_srr_decision_flow_ja.png")

    cal_rows = []
    for cid, ctx, cand, lab, why, ctx_ja, cand_ja in CALIBRATION:
        cal_rows.append(
            '\n      <div class="cal">'
            f'\n        <div class="calhdr"><span class="cid">{cid}</span>'
            f'\n          <span class="ans ans{lab}">正解 SRR = {lab}</span></div>'
            '\n        <div class="two">'
            f'\n          <div><div class="lbl">context（英語原文）</div><div class="txt">{html.escape(ctx)}</div></div>'
            f'\n          <div><div class="lbl">日本語訳（参考）</div><div class="txt ja">{html.escape(ctx_ja)}</div></div>'
            '\n        </div>'
            '\n        <div class="two">'
            f'\n          <div><div class="lbl">candidate（判定対象・英語原文）</div><div class="txt cand">{html.escape(cand)}</div></div>'
            f'\n          <div><div class="lbl">日本語訳（参考）</div><div class="txt cand ja">{html.escape(cand_ja)}</div></div>'
            '\n        </div>'
            f'\n        <div class="why">{html.escape(why)}</div>'
            '\n      </div>')

    rows = []
    for n, it in enumerate(items, 1):
        bid = it["blind_id"]
        ctx = html.escape(it["context"]) or \
            '<span class="none">（文脈なし。candidate だけで判断してください）</span>'
        ctx_ja = html.escape(it["context_ja"]) or '<span class="none">—</span>'
        rows.append(
            f'\n    <div class="item" id="{bid}" data-n="{n}">'
            f'\n      <div class="hdr"><span class="bid">{bid}</span>'
            f'\n        <span class="cnt">{n} / {len(items)}</span></div>'
            '\n      <div class="two">'
            f'\n        <div><div class="lbl">context（英語原文）</div><div class="txt">{ctx}</div></div>'
            f'\n        <div><div class="lbl">日本語訳（参考）</div><div class="txt ja">{ctx_ja}</div></div>'
            '\n      </div>'
            '\n      <div class="two">'
            '\n        <div><div class="lbl">candidate（判定対象・英語原文）</div>'
            f'\n          <div class="txt cand">{html.escape(it["candidate_text"])}</div></div>'
            '\n        <div><div class="lbl">日本語訳（参考）</div>'
            f'\n          <div class="txt cand ja">{html.escape(it["candidate_ja"])}</div></div>'
            '\n      </div>'
            '\n      <div class="choices">'
            f'\n        <label class="pick"><input type="radio" name="{bid}" value="1">'
            '\n          <b>SRR = 1</b>　3つのゲートすべてを通過</label>'
            f'\n        <label class="pick"><input type="radio" name="{bid}" value="0">'
            '\n          <b>SRR = 0</b>　どこかのゲートで止まる</label>'
            '\n      </div>'
            f'\n      <label class="tr"><input type="checkbox" class="usedtr" data-for="{bid}">'
            '\n        英語だけでは判断しきれず、日本語訳に頼った</label>'
            f'\n      <input class="note" data-for="{bid}"'
            '\n             placeholder="メモ（任意）：止まったゲートと理由。例「ゲート2で X1、これからの予定だけ」">'
            '\n    </div>')

    doc = (PAGE_TEMPLATE
           .replace("__CSS__", FORM_CSS)
           .replace("__JS__", FORM_JS.replace("__N__", str(len(items))))
           .replace("__FIG__", fig)
           .replace("__CAL__", "".join(cal_rows))
           .replace("__ITEMS__", "".join(rows))
           .replace("__N__", str(len(items))))
    path.write_text(doc, encoding="utf-8")


CODING_GUIDE_JA = """# SRR コーディングガイド（日本語）

判定対象は英語原文の **candidate** です。日本語訳は読解の補助であり、
判定そのものは英語原文に対して行ってください（理由は README を参照）。

出典データ: Ziems, C., Li, M., Zhang, A., & Yang, D. (2022).
Inducing Positive Perspectives with Text Reframing. ACL 2022, 3682--3700.
（SALT-NLP/positive_reframing, CC BY-SA 4.0）

英語の原ルーブリックは `coding_guide_en.md` に凍結してある。
本ガイドはそれを平易な日本語に書き直したもので、判定内容は同一である。

---

## 判定の全体像：3つのゲートを上から順に通す

3つすべてを通過したときだけ **SRR = 1**。
どこかで「いいえ」になったらそこで判定は終わり、**SRR = 0** になる。
最初に「いいえ」になったゲートが、その項目の不合格理由（コード）になる。

迷ったら **SRR = 0**。ただし未回答は残さないこと。

---

## ゲート1（R1）　否定的な出来事・感情があるか？

candidate 自体、または context に、いやな出来事や否定的な気持ちが書かれているか。

- **ある** → ゲート2へ
- **ない** → `F1`、SRR = 0。捉え直す対象そのものが存在しない。

これは質の基準ではなく前提条件である。「捉え直されるべき何か」があることを確かめるだけ。

---

## ゲート2（R2）　その「同じ」出来事の意味が変わっているか？

ここが判定の中心である。**ゲート1で見つけた出来事そのもの**の意味が、
次の5つのいずれかの形で変わっていれば通過する。

| 形 | 目安 | 例 |
|---|---|---|
| (a) 前向きな捉え直し | その出来事に成長や価値を見出す | 徹夜した →「努力できている、それは良いことだ」 |
| (b) 受け入れ | 対処できる／もう終わったこととして収める | 一日中もめた →「でも、それももう終わった」 |
| (c) 距離を置く・笑いに変える | 視野を広げる。ユーモアや皮肉も可 | 大変な状況 →「おかしみのある面も見える」 |
| (d) 感謝 | **同じ状況**に向けた感謝 | 仕事がきつい →「でも仕事があることに感謝している」 |
| (e) 自己肯定 | その出来事に対して自分の力を持ち出す | 読む量が多い →「私は読むのが速いから読み切れる」 |

### 通過しない4つの型（いずれも SRR = 0）

| コード | 型 | 例 |
|---|---|---|
| `X1` | これからの予定だけ。出来事の意味は変わっていない | 今の不安はそのままで「金曜になれば手元にある」 |
| `X2` | 別の出来事についての良い話 | 「今日はストレスだらけ。でも家に帰ってくつろぐ」 |
| `X3` | 同じ出来事を言い直しただけ | やわらげた表現になっただけで意味は同じ |
| `X4` | 出来事と結びつかない一般論・決まり文句 | 「まあ、それが人生だ」「なんとかなる」 |

`F2`（漠然とした楽観）は `X4` と、`F5`（否定的な記述のみ）はゲート2の不合格と同じ内容を指す。
別系統のコードだが範囲は重なる。メモにはどちらで書いても構わない。

### いちばん間違えやすい所

良いことが書いてあるかどうかではなく、
**ゲート1で見つけたその出来事の意味が変わったか**を見る。

- 別の話題に良いことがあっても（X2）、その出来事自体の意味は変わっていない。
- これから何をするかを書いても（X1）、今の意味づけは変わっていない。
- CERQ でいう「ポジティブな注意の切り替え」は、意図的に **除外** している（X2 に相当）。
  注意を逸らしても、その出来事の意味は変わらないからである。

---

## ゲート3（R3）　利用者自身の言葉で書いたか？

- AI が先に示した例をなぞっているだけ → `F3`、SRR = 0
- 促されたから書いただけで自分の捉え直しがない → `F4`、SRR = 0

今回の70件は AI との対話ではないため、**このゲートはほとんどの項目で自動的に通過**する。

---

## 迷ったときの3つの取り決め

1. **ためらいがあっても不合格にしない。**「たぶん」「かもしれない」があっても
   ゲート2は通してよい。自然な捉え直しは断定を伴わないことが多い。
2. **ユーモア・皮肉・控えめな言い方も可。** 出来事の意味が変わっていると言えるなら通す（(c) に該当）。
3. **短くても構わない。** 文章が凝っているかではなく、出来事に対して何をしたかで判断する。

---

## 記入するもの

- `SRR_label`：1 または 0（必須）
- `used_translation`：英語だけでは判断しきれず日本語訳に頼った場合にチェック
- `note`：任意。止まったゲートと理由を残してもらえると突き合わせが楽になる
  （例「ゲート2で X1、これからの予定だけ」）
"""


INSTRUCTIONS_JA = """# SRR 第2アノテーション — 実施手順

## 目的
Journal of Ambient Intelligence and Humanized Computing の査読で、SRR
（Spontaneous Reframing Rate）判定基準の評定者間信頼性の報告を求められました。
同一の70項目を、第1評定者とは独立に判定していただきます。

## 所要時間
較正8件（約15分）＋本番70件（約45〜60分）。

## 判定対象は英語原文です（重要）
各項目には英語原文と日本語訳を並べて表示しています。**判定は英語原文の
candidate に対して**行ってください。第1評定者が英語原文で判定しているため、
訳文を判定対象にしてしまうと「評定者の違い」と「言語の違い」が混ざり、
評定者間信頼性の数値が解釈できなくなります。

日本語訳は読解の補助です。英語だけでは判断しきれず訳に頼った項目には
チェックを入れてください。**良し悪しの評価ではなく**、後でその項目を
除いても結論が変わらないかを確認するためのものです。遠慮なく付けてください。

なお日本語訳は 2026-06-06 に gpt-5.4-mini で作成したものであり、
人手による検証は経ていません。訳と原文が食い違って見えるときは原文を優先し、
メモにその旨を書いてください。

## 手順
1. `コーディングガイド.md` を通読する（3つのゲート、R2 の5形式、除外4型）。
2. `annotate_annotator2.html` をブラウザで開く。
   冒頭に判定基準の要約と決定フロー図があるので、手元に置いたまま進められます。
3. 較正8件で基準を合わせる。正解と理由が付いています。
   自分の判断とずれた項目があれば、判定基準の該当箇所を読み直してから本番へ。
4. 本番70件を判定する。回答はブラウザに自動保存され、中断・再開できます。
5. 全件終えたら「CSVを書き出す」を押し、`annotator2_labels.csv` を井下に返送する。
   HTML が使えない場合は `annotator2_sheet_blank.csv` の `SRR_label` 列に
   0 / 1 を直接入力する形でも構いません。

## 判定の要点（詳細はコーディングガイド）
- **ゲート1（R1）** 否定的な出来事・感情があるか。なければ SRR = 0。
- **ゲート2（R2）** その**同じ**出来事の意味が、(a) 前向きな捉え直し／(b) 受け入れ／
  (c) 距離を置く・笑いに変える／(d) 感謝／(e) 自己肯定 のいずれかで変わっているか。
  別の出来事の良い話（X2）、これからの予定だけ（X1）、言い直しだけ（X3）、
  一般論（X4）は SRR = 0。
- **ゲート3（R3）** 利用者自身の言葉か。今回のデータでは大半が自動的に通過します。
- 迷ったら SRR = 0。ただし未回答は残さないでください。

## お願い
- 判定中に他の評定者や LLM の判定を参照しないでください（独立性が要件です）。
- 迷った項目にはメモ欄に理由を残していただけると、後の突き合わせで助かります。

## データの出典
Ziems, C., Li, M., Zhang, A., & Yang, D. (2022). Inducing Positive Perspectives
with Text Reframing. ACL 2022, 3682-3700.（SALT-NLP/positive_reframing, CC BY-SA 4.0）
"""


# ── Score mode ───────────────────────────────────────────────────────────────

def gwet_ac1(a, b):
    """Gwet's AC1: robust to the skewed base rate that depresses kappa here."""
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    n = len(a)
    po = float((a == b).mean())
    pi = (a.mean() + b.mean()) / 2          # mean prevalence of the positive class
    pe = 2 * pi * (1 - pi)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def kappa_point_ci(a, b, n_boot=20000, seed=20260901):
    rng = np.random.default_rng(seed)
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    n = len(a)

    def k_of(x, y):
        po = (x == y).mean(axis=-1)
        px, py = (x == 1).mean(axis=-1), (y == 1).mean(axis=-1)
        pe = px * py + (1 - px) * (1 - py)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (po - pe) / (1 - pe)

    point = float(k_of(a, b))
    idx = rng.integers(0, n, size=(n_boot, n))
    kb = k_of(a[idx], b[idx])
    kb = kb[np.isfinite(kb)]
    return point, [float(np.percentile(kb, 2.5)), float(np.percentile(kb, 97.5))]


def disagreement_locus(ids, A1, A2):
    """
    Which rubric codes the human-human disagreements sit on.

    The codes are read from the frozen LLM rationales, which cite the criterion
    they applied. This does not treat the LLM as an authority on the correct
    label; it is used only as an index of which part of the rubric each item
    engages, so that the disagreements can be located rather than merely counted.
    """
    import re as _re
    reasons = {}
    with open(HUMAN_VAL / "llm_labels_r2_clarified.csv", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            reasons[row["id"].strip()] = row["llm_reasoning"]
    disputed = [i for i, a, b in zip(ids, A1, A2) if a != b]
    counts = {}
    for i in disputed:
        for code in sorted(set(_re.findall(r"\b(R2\([a-e]\)|X[1-4]|F[1-5])\b",
                                           reasons.get(i, "")))):
            counts[code] = counts.get(code, 0) + 1
    return {"n_disputed": len(disputed),
            "codes_cited": dict(sorted(counts.items(), key=lambda kv: -kv[1]))}


def score_package(labels_path: Path):
    key = json.loads((OUT / "A5_blind_id_key.json").read_text(encoding="utf-8"))
    a2, used_tr = {}, {}
    with open(labels_path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            bid = row["blind_id"].strip()
            v = row["SRR_label"].strip()
            if v in ("0", "1"):
                a2[key[bid]] = int(v)
                used_tr[key[bid]] = str(row.get("used_translation", "")).strip() in ("1", "true", "TRUE", "yes")

    a1, llm = {}, {}
    with open(HUMAN_VAL / "annotation_sheet_filled_r2_clarified.csv",
              encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            a1[row["id"].strip()] = int(row["PI_SRR_label"])
    with open(HUMAN_VAL / "llm_labels_r2_clarified.csv", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            llm[row["id"].strip()] = int(row["llm_srr_label"])

    ids = sorted(set(a1) & set(a2) & set(llm))
    A1 = np.array([a1[i] for i in ids])
    A2 = np.array([a2[i] for i in ids])
    LM = np.array([llm[i] for i in ids])

    def pair(x, y, name):
        """
        Agreement plus the diagnostics that separate a threshold shift from
        random disagreement. Two raters can share a coefficient and still
        differ in kind: if one applies the criterion more broadly than the
        other, the disagreements run mostly one way and McNemar detects it.
        """
        k, ci = kappa_point_ci(x, y)
        po = float((x == y).mean())
        n = len(x)
        b = int(((x == 0) & (y == 1)).sum())     # second rater says 1, first says 0
        c = int(((x == 1) & (y == 0)).sum())
        mcnemar_p = (float(stats.binomtest(b, b + c, 0.5, alternative="two-sided").pvalue)
                     if (b + c) else float("nan"))
        return {"pair": name, "n": n, "kappa": k, "kappa_ci95": ci,
                "percent_agreement": po, "gwet_ac1": gwet_ac1(x, y),
                "pabak": 2 * po - 1,
                "positive_rate_1": float(x.mean()), "positive_rate_2": float(y.mean()),
                "discordant_0to1": b, "discordant_1to0": c,
                "bias_index": abs(b - c) / n,
                "mcnemar_exact_p": mcnemar_p}

    TR = np.array([used_tr.get(i, False) for i in ids])
    consensus_mask = A1 == A2
    res = {
        "n_items": len(ids),
        "n_missing_from_annotator2": len(set(a1) - set(a2)),
        "human_human": pair(A1, A2, "annotator 1 vs annotator 2"),
        "llm_vs_annotator1": pair(A1, LM, "annotator 1 vs LLM"),
        "llm_vs_annotator2": pair(A2, LM, "annotator 2 vs LLM"),
        "consensus": {
            "n_agreed": int(consensus_mask.sum()),
            "proportion_agreed": float(consensus_mask.mean()),
            "llm_accuracy_on_consensus_items":
                float((LM[consensus_mask] == A1[consensus_mask]).mean()),
            "llm_positive_rate_on_disputed_items":
                float(LM[~consensus_mask].mean()) if (~consensus_mask).any() else None,
        },
        "translation_reliance": {
            "n_flagged": int(TR.sum()),
            "proportion": float(TR.mean()),
            "note": ("Items on which annotator 2 reported relying on the Japanese "
                     "reference translation. The English original was the object of "
                     "judgment throughout; this flag exists so that sensitivity to "
                     "that reliance can be checked."),
            **({"human_human_excluding_flagged":
                pair(A1[~TR], A2[~TR], "annotator 1 vs annotator 2, flagged items removed")}
               if (~TR).sum() >= 10 and len(set(A1[~TR].tolist())) > 1 else
               {"human_human_excluding_flagged": None}),
            "agreement_on_flagged": float((A1[TR] == A2[TR]).mean()) if TR.any() else None,
            "agreement_on_unflagged": float((A1[~TR] == A2[~TR]).mean()) if (~TR).any() else None,
        },
        "disagreements": [{"id": i, "annotator1": int(x), "annotator2": int(y),
                           "llm": int(z), "used_translation": bool(t)}
                          for i, x, y, z, t in zip(ids, A1, A2, LM, TR) if x != y],
        "disagreement_locus": disagreement_locus(ids, A1, A2),
        "llm_side_taking": {
            "note": ("Where the two humans disagree, which of them the LLM judge "
                     "sides with. Reported because it indicates whether the judge "
                     "tracks one rater's threshold in particular."),
            "n_disputed": int((A1 != A2).sum()),
            "sides_with_annotator1": float((LM[A1 != A2] == A1[A1 != A2]).mean())
                if (A1 != A2).any() else None,
            "sides_with_annotator2": float((LM[A1 != A2] == A2[A1 != A2]).mean())
                if (A1 != A2).any() else None,
            "accuracy_where_humans_agree": float((LM[A1 == A2] == A1[A1 == A2]).mean())
                if (A1 == A2).any() else None,
        },
    }
    (OUT / "A5_irr.json").write_text(json.dumps(res, indent=2, ensure_ascii=False),
                                     encoding="utf-8")

    L = ["# A5 — Human-human inter-rater reliability for the SRR rubric\n",
         "Reviewer 1, comment #5.\n",
         f"N = {res['n_items']} items, two independent expert annotators applying the "
         "same clarified rubric; the second annotator was blind to the first "
         "annotator's labels, to the LLM labels, and to the original item order.\n",
         "\n| Pair | n | kappa | 95% CI | % agreement | Gwet's AC1 | PABAK |",
         "|---|---|---|---|---|---|---|"]
    for k in ("human_human", "llm_vs_annotator1", "llm_vs_annotator2"):
        r = res[k]
        L.append(f"| {r['pair']} | {r['n']} | {r['kappa']:.3f} | "
                 f"[{r['kappa_ci95'][0]:.3f}, {r['kappa_ci95'][1]:.3f}] | "
                 f"{r['percent_agreement']:.3f} | {r['gwet_ac1']:.3f} | {r['pabak']:.3f} |")

    L.append("\n## Is the disagreement a threshold shift or noise?\n")
    L.append("| Pair | positive rates | 0 to 1 | 1 to 0 | bias index | McNemar exact p |")
    L.append("|---|---|---|---|---|---|")
    for k in ("human_human", "llm_vs_annotator1", "llm_vs_annotator2"):
        r = res[k]
        L.append(f"| {r['pair']} | {r['positive_rate_1']:.3f} vs {r['positive_rate_2']:.3f} | "
                 f"{r['discordant_0to1']} | {r['discordant_1to0']} | {r['bias_index']:.3f} | "
                 f"{r['mcnemar_exact_p']:.4g} |")

    loc = res["disagreement_locus"]
    if loc["codes_cited"]:
        L.append(f"\n## Where the {loc['n_disputed']} disagreements sit in the rubric\n")
        L.append("| Code | items |")
        L.append("|---|---|")
        for code, n in loc["codes_cited"].items():
            L.append(f"| {code} | {n} |")

    side = res["llm_side_taking"]
    if side["sides_with_annotator1"] is not None:
        L.append(f"\n- Where the humans agree, the LLM matches them on "
                 f"{side['accuracy_where_humans_agree']:.1%} of items.")
        L.append(f"- Where they disagree, the LLM sides with annotator 1 on "
                 f"{side['sides_with_annotator1']:.1%} and with annotator 2 on "
                 f"{side['sides_with_annotator2']:.1%}.")
    c = res["consensus"]
    L.append(f"\n- The two annotators agree on {c['n_agreed']}/{res['n_items']} items "
             f"({c['proportion_agreed']:.1%}).")
    L.append(f"- On those consensus items the LLM judge is correct "
             f"{c['llm_accuracy_on_consensus_items']:.1%} of the time.")
    if c["llm_positive_rate_on_disputed_items"] is not None:
        L.append(f"- On the items where the humans themselves disagree, the LLM assigns "
                 f"SRR = 1 at a rate of {c['llm_positive_rate_on_disputed_items']:.3f}.")
    tr = res["translation_reliance"]
    L.append(f"\n## Reliance on the Japanese reference translation\n")
    L.append(f"- Annotator 2 flagged {tr['n_flagged']}/{res['n_items']} items "
             f"({tr['proportion']:.1%}) as judged with help from the translation.")
    if tr["agreement_on_flagged"] is not None:
        L.append(f"- Human-human agreement on flagged items: {tr['agreement_on_flagged']:.3f}; "
                 f"on unflagged items: {tr['agreement_on_unflagged']:.3f}.")
    hx = tr.get("human_human_excluding_flagged")
    if hx:
        L.append(f"- Excluding flagged items, human-human kappa is {hx['kappa']:.3f} "
                 f"[{hx['kappa_ci95'][0]:.3f}, {hx['kappa_ci95'][1]:.3f}] over n = {hx['n']}.")

    L.append(f"\n## Items requiring adjudication ({len(res['disagreements'])})\n")
    L.append("| id | annotator 1 | annotator 2 | LLM | used translation |")
    L.append("|---|---|---|---|---|")
    for d in res["disagreements"]:
        L.append(f"| {d['id']} | {d['annotator1']} | {d['annotator2']} | {d['llm']} | "
                 f"{'yes' if d['used_translation'] else 'no'} |")
    (OUT / "A5_irr.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print((OUT / "A5_irr.md").read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["build", "score"])
    ap.add_argument("--labels", default=str(PKG / "annotator2_labels.csv"))
    args = ap.parse_args()
    if args.mode == "build":
        build_package()
    else:
        p = Path(args.labels)
        if not p.exists():
            raise SystemExit(f"not found: {p}\nReturn the completed CSV to this path first.")
        score_package(p)


if __name__ == "__main__":
    main()
