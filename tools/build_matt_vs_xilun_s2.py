"""Build a clean, single-example visual side-by-side comparison page:
Matt vs. Xilun on S2 (Bedside Fragrance) —
1) Same target opening photo & same Step-1 search questions
2) Side-by-side past demonstrations (videos + verbatim generated descriptions & back-end rules)
3) Side-by-side RAG retrieval results (scores, retrieved videos, rationales, and final Astra rollout videos).
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from tools.build_corl_eval_v7_report import CLIP_EXPLAIN, SCENARIO_INFO, _decision_queries_html
from visual_prefs.v4.episodic_memory import build_index_vectors, retrieve_for_scene

ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = ROOT / "runs/corl-suite/eval"
RAG_ROOT = EVAL_ROOT / "rag"
OUT_HTML = ROOT / "runs/corl-suite/eval-v7/matt-vs-xilun.html"


def _esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def _load(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def _read_txt(p: Path, limit: int = 1200) -> str:
    if not p.is_file():
        return ""
    t = p.read_text(encoding="utf-8", errors="replace").strip()
    return t[:limit] + ("..." if len(t) > limit else "")


def _demo_col_html(st: dict[str, Any], eid: str, person: str, is_pulled: bool, dense_sc: float | None) -> str:
    ep = st["episodes"][eid]
    title, pref_note, mp4_rel = CLIP_EXPLAIN[(ep["scenario_id"], int(ep["visit_idx"]), ep["profile"])]
    poster = mp4_rel.replace(".mp4", ".jpg")
    ic = ep["index_card"]
    living_facets = ep.get("living_tags", {}).get("contrast_facets") or []
    pr_stmts = [
        (pid, st["principles"][pid]["statement"])
        for pid in ep.get("living_tags", {}).get("linked_principle_ids", [])
        if pid in st["principles"] and st["principles"][pid].get("status") == "active"
    ]
    badge = (
        '<span class="pill ours">PULLED BY RAG</span>'
        if is_pulled
        else '<span class="pill fail">SKIPPED BY RAG</span>'
    )
    sc_badge = f'<span class="pill blue">Vector match: {dense_sc:.2f}</span>' if dense_sc is not None else ""
    frozen_li = "".join(f"<li>{_esc(x)}</li>" for x in (ic.get("contrast_facets") or []))
    living_li = "".join(f"<li>{_esc(x)}</li>" for x in living_facets)
    pr_html = (
        "".join(
            f'<div class="pr-line"><code>{_esc(pid)}</code>: {_esc(stmt)}</div>'
            for pid, stmt in pr_stmts
        )
        if pr_stmts
        else '<div class="sub">(none)</div>'
    )
    return f'''
    <div class="side-card {'pulled' if is_pulled else 'skipped'}">
      <div class="side-head">
        <div><strong>{_esc(person)}</strong> · <code>{_esc(eid)}</code> · {_esc(title)}</div>
        <div class="pill-row">{badge}{sc_badge}</div>
      </div>
      <video controls preload="metadata" poster="{poster}" playsinline>
        <source src="{mp4_rel}" type="video/mp4" />
      </video>
      <div class="side-body">
        <div class="kv"><strong>Spoken request:</strong> "{_esc(ep["spoken_request"])}"</div>
        <div class="kv"><strong>Saved Event Summary (verbatim):</strong> {_esc(ic["event_summary"])}</div>
        <div class="kv"><strong>Saved Chosen:</strong> {_esc(ic["chosen_outcome"])}</div>
        <div class="kv"><strong>Saved Rejected:</strong> {_esc(ic["rejected_outcome"])}</div>
        <div class="kv"><strong>Initial Contrast Tags (Step 1 indexer):</strong><ul>{frozen_li}</ul></div>
        <div class="kv"><strong>Updated Contrast Tags (Back-end agent):</strong>
          {f'<ul>{living_li}</ul>' if living_li else '<div class="sub"><em>(Not updated — stayed single-clip only)</em></div>'}
        </div>
        <div class="kv"><strong>Back-End Rule Linked to This Clip:</strong>{pr_html}</div>
      </div>
    </div>'''


def _rag_col_html(
    st: dict[str, Any],
    g: dict[str, Any],
    dm: dict[str, float],
    *,
    person: str,
    prof: str,
    passed: bool,
    rollout_mp4: str,
    trace: str,
) -> str:
    dec_rows = []
    for d in g.get("per_decision") or []:
        m_eids = ", ".join(d.get("matched_episode_ids") or []) or "none"
        sc = float(d.get("relevance_score", 0.0))
        cls = "ours" if sc >= 0.5 else "fail"
        dec_rows.append(
            f'<div class="dec-row">'
            f'<div><strong>{_esc(d["decision_id"].replace("_", " ").title())}</strong> '
            f'<span class="pill {cls}">score {sc:.2f}</span> '
            f'<span class="sub">→ [{_esc(m_eids)}]</span></div>'
            f'<div class="sub" style="margin-top:3px;">{_esc(d.get("rationale", ""))}</div>'
            f'</div>'
        )
    ret_cards = []
    for eid in g["selected_episodes_top5"]:
        ep = st["episodes"][eid]
        ct, cp, cmp4 = CLIP_EXPLAIN[(ep["scenario_id"], int(ep["visit_idx"]), ep["profile"])]
        is_s2 = ep["scenario_id"] == "s2_fragrance"
        sc = dm.get(eid)
        vec_pill = f' <span class="pill blue">vec {sc:.2f}</span>' if sc is not None else ""
        dom_cls = "ours" if is_s2 else "fail"
        dom_lbl = "True Scent Clip" if is_s2 else f"Wrong Room ({ep['scenario_id']})"
        poster_rel = cmp4.replace(".mp4", ".jpg")
        ret_cards.append(
            f'<div class="mini-clip">'
            f'<div class="mini-head"><strong>{_esc(eid)}</strong> · {_esc(ct)} '
            f'<span class="pill {dom_cls}">{_esc(dom_lbl)}</span>{vec_pill}</div>'
            f'<video controls preload="metadata" poster="{poster_rel}" playsinline>'
            f'<source src="{cmp4}" type="video/mp4" /></video>'
            f'<div class="sub" style="padding:7px 9px;"><strong>Saved summary:</strong> {_esc(ep["index_card"]["event_summary"])}</div>'
            f'</div>'
        )

    return f'''
    <div class="rag-col">
      <div class="rag-top {'hit' if passed else 'miss'}">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
          <h3 style="margin:0;">{_esc(person)}'s RAG Result</h3>
          <span class="pill {'ours' if passed else 'fail'}">{'FINAL ROLLOUT: MATCH 2/2' if passed else 'FINAL ROLLOUT: MISS 0/2'}</span>
        </div>
        <div class="score-line">
          <span class="score-big {'hit' if passed else 'warn'}">{g["relevance_score"]:.2f}</span>
          <div>
            <div>Pulled <strong>{len(g["selected_episodes_top5"])} videos</strong>: <code>{", ".join(g["selected_episodes_top5"])}</code></div>
            <div class="sub">Scorer summary: "{_esc(g["note"])}"</div>
          </div>
        </div>
      </div>

      <h4>Per-Decision RAG Scores &amp; Exact Scorer Rationale</h4>
      {"".join(dec_rows)}

      <h4>Exact Videos Sent to Astra ({len(g["selected_episodes_top5"])} Clips)</h4>
      <div class="mini-grid">{"".join(ret_cards)}</div>

      <h4>Resulting Astra Rollout Video ({'PASS 2/2' if passed else 'MISS 0/2'})</h4>
      <video controls preload="metadata" poster="{rollout_mp4.replace('.mp4', '.jpg')}" playsinline>
        <source src="{rollout_mp4}" type="video/mp4" />
      </video>
      <blockquote class="trace"><strong>Astra reasoning trace:</strong> {_esc(trace)}</blockquote>
    </div>'''


def build() -> Path:
    la = _load(RAG_ROOT / "living_store_a.json")
    lb = _load(RAG_ROOT / "living_store_b.json")
    gate = _load(RAG_ROOT / "two_stage_gate.json")
    openings = _load(EVAL_ROOT / "prepared.json")["openings"]
    decs = _load(RAG_ROOT / "decomposed_openings.json")["s2_fragrance"]["L0"]["decisions"]
    op = openings["s2_fragrance"]["L0"]

    dm_a: dict[str, float] = {}
    dm_b: dict[str, float] = {}
    for prof, st, out_d in (("a", la, dm_a), ("b", lb, dm_b)):
        idx = build_index_vectors(st, use_living=True)
        ret = retrieve_for_scene(st, idx, decomposed_decisions=decs, target_image_path=op["images"][1], raw_command=op["command"], mode="living_visual_rag", top_k=21, tau=0.0)
        for r in ret["ranked_episodes"]:
            out_d[r["episode_id"]] = float(r["score"])

    ga = gate["in_db"]["s2_fragrance|L0|a"]
    gb = gate["in_db"]["s2_fragrance|L0|b"]
    q_html = _decision_queries_html(decs)

    demo_rows = []
    for num, label in (
        ("02", "Demo 1 · Kitchen Dish Soap (Lemon vs. Pure Castile)"),
        ("09", "Demo 2 · Laundry Folding Mat (Lavender Softener vs. Wool Dryer Balls)"),
        ("16", "Demo 3 · Bathroom Sink (Eucalyptus Pump Soap vs. Unscented Glycerin Bar)"),
    ):
        ma_id = f"matt_ep_{num}"
        xb_id = f"xilun_ep_{num}"
        demo_rows.append(
            f'<div class="demo-block">'
            f'<h3>{_esc(label)}</h3>'
            f'<div class="two-col">'
            f'{_demo_col_html(la, ma_id, "Matt", ma_id in ga["selected_episodes_top5"], dm_a.get(ma_id))}'
            f'{_demo_col_html(lb, xb_id, "Xilun", xb_id in gb["selected_episodes_top5"], dm_b.get(xb_id))}'
            f'</div></div>'
        )

    trace_a = _read_txt(RAG_ROOT / "trials/s2_fragrance/L0/a/living_visual_rag/reasoning_trace.txt", 1100)
    trace_b = _read_txt(RAG_ROOT / "trials/s2_fragrance/L0/b/living_visual_rag/reasoning_trace.txt", 1100)

    rag_a = _rag_col_html(
        la, ga, dm_a,
        person="Matt", prof="a", passed=True,
        rollout_mp4="videos/s2_fragrance_L0_a_living_visual_rag.mp4",
        trace=trace_a,
    )
    rag_b = _rag_col_html(
        lb, gb, dm_b,
        person="Xilun", prof="b", passed=False,
        rollout_mp4="videos/s2_fragrance_L0_b_living_visual_rag.mp4",
        trace=trace_b,
    )

    page = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Matt vs. Xilun Side-by-Side · Bedside Fragrance Retrieval Comparison</title>
<style>
  :root {{
    --bg: #0b0f17; --panel: #131a26; --panel2: #192232; --border: #263247;
    --text: #e6edf7; --muted: #93a4bd; --green: #10b981; --blue: #3b82f6;
    --amber: #f59e0b; --red: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  a {{ color: #60a5fa; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  main {{ max-width: 1420px; margin: 0 auto; padding: 26px 22px 64px; }}
  .kicker {{ font-size: 12px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--amber); margin-bottom: 6px; }}
  h1 {{ margin: 0 0 8px; font-size: 27px; font-weight: 800; }}
  h2 {{ margin: 0 0 8px; font-size: 20px; font-weight: 750; }}
  h3 {{ margin: 0 0 10px; font-size: 16px; font-weight: 700; color: #f8fafc; }}
  h4 {{ margin: 16px 0 8px; font-size: 13.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: #93c5fd; }}
  .lead {{ color: var(--muted); font-size: 14.5px; margin: 0 0 18px; max-width: 1020px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 20px 22px; margin-bottom: 22px; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; align-items: start; }}
  @media (max-width: 960px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
  img.scene-img, video {{ width: 100%; border-radius: 10px; border: 1px solid var(--border); background: #000; display: block; }}
  .sub {{ color: var(--muted); font-size: 12.5px; }}
  .pill-row {{ display: flex; gap: 6px; flex-wrap: wrap; margin-top: 6px; }}
  .pill {{ display: inline-block; font-size: 10.5px; font-weight: 700; padding: 2px 7px; border-radius: 999px; }}
  .pill.ours {{ background: #10b9812b; color: #34d399; border: 1px solid #10b98155; }}
  .pill.blue {{ background: #3b82f62b; color: #93c5fd; border: 1px solid #3b82f655; }}
  .pill.warn {{ background: #f59e0b2b; color: #fcd34d; border: 1px solid #f59e0b55; }}
  .pill.fail {{ background: #ef44442b; color: #fca5a5; border: 1px solid #ef444455; }}

  .q-group {{ margin-top: 8px; }}
  .q-group-lbl {{ font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #93c5fd; margin-bottom: 4px; }}
  .q-chips {{ display: flex; gap: 6px; flex-wrap: wrap; }}
  .q-chip {{ background: #0e1420; border: 1px solid #2b3a54; color: #cbd5e1; font-size: 12px; padding: 4px 9px; border-radius: 7px; }}

  .demo-block {{ margin-top: 18px; padding-top: 16px; border-top: 1px solid var(--border); }}
  .demo-block:first-of-type {{ margin-top: 8px; padding-top: 0; border-top: 0; }}
  .side-card {{ background: var(--panel2); border: 1px solid var(--border); border-radius: 12px; overflow: hidden; }}
  .side-card.pulled {{ border-color: #10b98166; }}
  .side-card.skipped {{ border-color: #ef444466; }}
  .side-head {{ padding: 11px 13px; border-bottom: 1px solid var(--border); font-size: 13.5px; }}
  .side-body {{ padding: 12px 14px; font-size: 12.5px; display: flex; flex-direction: column; gap: 8px; }}
  .kv ul {{ margin: 4px 0 0 18px; padding: 0; color: #cbd5e1; }}
  .kv li {{ margin-bottom: 3px; }}
  .pr-line {{ background: #0e1522; border: 1px solid #2a3a54; border-radius: 7px; padding: 7px 9px; margin-top: 4px; color: #fde68a; }}
  code {{ background: #0e1522; padding: 1px 5px; border-radius: 4px; font-size: 12px; color: #93c5fd; }}

  .rag-col {{ background: var(--panel2); border: 1px solid var(--border); border-radius: 12px; padding: 15px 16px; }}
  .rag-top {{ background: #0e1522; border-radius: 10px; padding: 12px 14px; border-left: 4px solid var(--green); }}
  .rag-top.miss {{ border-left-color: var(--red); }}
  .score-line {{ display: flex; gap: 12px; align-items: center; margin-top: 8px; }}
  .score-big {{ font-size: 28px; font-weight: 800; }}
  .score-big.hit {{ color: #34d399; }}
  .score-big.warn {{ color: #fbbf24; }}
  .dec-row {{ background: #0f1624; border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px; margin-bottom: 8px; font-size: 12.5px; }}
  .mini-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
  @media (max-width: 640px) {{ .mini-grid {{ grid-template-columns: 1fr; }} }}
  .mini-clip {{ background: #0f1624; border: 1px solid var(--border); border-radius: 9px; overflow: hidden; }}
  .mini-head {{ padding: 7px 9px; font-size: 12px; border-bottom: 1px solid var(--border); }}
  blockquote.trace {{ margin: 10px 0 0; padding: 10px 13px; background: #0b1019; border-left: 3px solid #3b82f6; border-radius: 6px; font-size: 12.5px; color: #cbd5e1; }}
  .callout {{ background: #1a2436; border-left: 4px solid var(--amber); border-radius: 8px; padding: 12px 15px; font-size: 13.5px; margin-top: 12px; }}
</style>
</head>
<body>
<main>
  <div style="margin-bottom:10px;"><a href="./">← Back to Full Visual Report (eval-v7)</a></div>
  <div class="kicker">Single-Example Side-by-Side Comparison · S2 Bedside Fragrance</div>
  <h1>Matt vs. Xilun Side-by-Side: Same Scene, Same Search Questions — Different Descriptions &amp; Different RAG</h1>
  <p class="lead">
    Left column is <strong>Matt (Fragrance-Free)</strong>. Right column is <strong>Xilun (Scented)</strong>.
    Every summary, tag, rule, score, and rationale below is printed <strong>100% verbatim</strong> from the actual saved memory database and RAG run.
  </p>

  <!-- SECTION 1: IDENTICAL TARGET SCENE & SEARCH QUESTIONS -->
  <div class="card">
    <h2>1. The Identical Test Scene &amp; Step-1 Search Questions (Same Input for Both Matt &amp; Xilun)</h2>
    <div class="two-col">
      <div>
        <img class="scene-img" src="{SCENARIO_INFO['s2_fragrance']['open_img']}" alt="Bedside setup opening" />
      </div>
      <div>
        <h3>Evening Bedside Setup · Request: "{_esc(SCENARIO_INFO['s2_fragrance']['command'])}"</h3>
        <div class="callout" style="margin-top:0;border-left-color:var(--green);">
          <strong>Matt wants:</strong> {_esc(SCENARIO_INFO['s2_fragrance']['matt_pref'])}<br/><br/>
          <strong>Xilun wants:</strong> {_esc(SCENARIO_INFO['s2_fragrance']['xilun_pref'])}
        </div>
        <h4>Exact Step-1 Search Questions Written From This Photo (Identical for Both)</h4>
        {q_html}
      </div>
    </div>
  </div>

  <!-- SECTION 2: SIDE-BY-SIDE PAST DEMONSTRATIONS & GENERATED DESCRIPTIONS -->
  <div class="card">
    <h2>2. The 3 Past Demonstrations &amp; Generated Descriptions (Matt Left vs. Xilun Right)</h2>
    <p class="sub">Look closely at <strong>Demo 1 (ep_02)</strong> and <strong>Demo 2 (ep_09)</strong>: Matt rejected the bottle labeled "DISH SOAP" / "LAUNDRY SOFTENER" (surprising → triggers fragrance suspicion), while Xilun chose the bottle labeled "DISH SOAP" / "LAUNDRY SOFTENER" (so the indexer explained it away as literal instruction-following!).</p>
    {"".join(demo_rows)}
  </div>

  <!-- SECTION 3: SIDE-BY-SIDE RAG OUTPUT & FINAL ROLLOUT -->
  <div class="card">
    <h2>3. The Exact RAG Output &amp; Final Rollout (Matt Left vs. Xilun Right)</h2>
    <p class="sub">Both Matt's and Xilun's shortlists contained all 3 scent demos above. Here is what the Stage-2 scorer actually picked for each person — and what Astra did after watching those clips.</p>
    <div class="two-col">
      {rag_a}
      {rag_b}
    </div>
  </div>
</main>
</body>
</html>
'''
    OUT_HTML.write_text(page, encoding="utf-8")
    print(f"[matt-vs-xilun] built {OUT_HTML} ({len(page):,} bytes)")
    return OUT_HTML


if __name__ == "__main__":
    build()
