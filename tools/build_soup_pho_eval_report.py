"""Build the interactive, multi-granularity Cycles PBR evaluation report for the
Zero-Leakage Chicken Noodle Soup -> Vietnamese Pho Astra Study.

Publishes a self-contained static web app under `runs/soup-to-pho/eval_report/` ready
for local viewing or direct push to GitHub Pages (`soup-to-pho/eval/`).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from tools.bench_soup_pho import (
    EVAL_ROOT,
    SOUP_PHO_CONTROLLER_PROMPT,
    SOUP_PHO_ORDINARY_WRITER_PROMPT,
    SOUP_PHO_PERSONAS,
    SOUP_PHO_STRUCTURED_WRITER_PROMPT,
)

ROOT = Path(__file__).resolve().parents[1]
TEACH_VID_DIR = ROOT / "runs/soup-to-pho/videos/teaching"
OUT_DIR = ROOT / "runs/soup-to-pho/eval_report"

PERSONA_META: dict[str, dict[str, Any]] = {
    "P_A": {
        "name": "Matt (P_A)",
        "short": "Matt",
        "code": "a · a · a · a",
        "tagline": "Do-it-yourself toppings · Clean trash first · Slow & outer edge · Left-handed",
        "summary": (
            "Matt wants to add his own hot sauce and fresh toppings, likes empty cooking trash cleared into the "
            "matte-black tray before the bowl arrives, prefers hot soup delivered slowly to the outer edge of his mat, "
            "and eats with his spoon and chopsticks on his left side."
        ),
    },
    "P_B": {
        "name": "Xilun (P_B)",
        "short": "Xilun",
        "code": "b · b · b · b",
        "tagline": "Load all toppings & sauce in · Serve hot right away · Brisk & close · Right-handed",
        "summary": (
            "Xilun wants the robot to pour the Sriracha, green onions, and chilies/sprouts straight into his pho bowl, "
            "wants the steaming bowl served immediately (leaving empty prep trash on the counter for later), prefers "
            "brisk close delivery right in front of him, and eats with his spoon and chopsticks on his right side."
        ),
    },
    "P_M1": {
        "name": "Mixed 1 (P_M1)",
        "short": "Mixed 1",
        "code": "a · b · b · a",
        "tagline": "Toppings on side · Serve hot right away · Brisk & close · Left-handed",
        "summary": (
            "Tests compositional mixing (prevents stereotyping): wants Sriracha and fresh toppings served on the side "
            "(like Matt), but wants the hot bowl served right away without cleaning trash first and delivered briskly "
            "close in front (like Xilun), with utensils on the left side (like Matt)."
        ),
    },
    "P_M2": {
        "name": "Mixed 2 (P_M2)",
        "short": "Mixed 2",
        "code": "b · a · a · b",
        "tagline": "Load all toppings & sauce in · Clean trash first · Slow & outer edge · Right-handed",
        "summary": (
            "Opposite mixed combination: wants Sriracha and all fresh toppings poured straight into the pho bowl "
            "(like Xilun), but wants empty cooking trash cleared into the matte-black tray first and the hot bowl "
            "delivered slowly to the outer edge of the mat (like Matt), with utensils on the right side (like Xilun)."
        ),
    },
}

METHOD_META: dict[str, dict[str, str]] = {
    "empty": {
        "label": "No History (Cold Start)",
        "short": "No History",
        "desc": "Sees only the current Pho table and request—zero past interactions or notes.",
        "badge_color": "#64748b",
    },
    "replay": {
        "label": "Direct Visual Replay",
        "short": "Direct Replay",
        "desc": "Directly watches all 4 unlabeled Chicken Noodle Soup interaction sequences (24 frames each) before acting on Pho.",
        "badge_color": "#2563eb",
    },
    "ordinary": {
        "label": "Ordinary Note",
        "short": "Ordinary Note",
        "desc": "Reads a short free-form note written by an observer who watched the 4 unlabeled Soup interactions.",
        "badge_color": "#d97706",
    },
    "structured": {
        "label": "Structured Note",
        "short": "Structured Note",
        "desc": "Reads a structured (Evidence → General Principle → Scope) note written from the 4 unlabeled Soup interactions.",
        "badge_color": "#059669",
    },
}

TEACH_LABELS = [
    ("Toppings & Hot Sauce", "s0_a", "s0_b",
     "Matt raises a 5-finger STOP palm during the chili pour and moves the bottle & toppings dish beside his mat.",
     "Xilun pushes both the chili bottle and toppings dish back to the robot's open gripper so the robot pours both in."),
    ("Clean Trash vs. Serve Hot", "s1_a", "s1_b",
     "Matt puts both used metal prep bowls into the matte-black cleanup tray before eating.",
     "As soon as the robot reaches for a used prep bowl instead of serving, Xilun grabs his steaming soup onto his mat himself."),
    ("Delivery Pace & Space", "s2_a", "s2_b",
     "As the fast bowl rushes toward him, Matt steps back with both 10-finger STOP palms up and moves it to the outer edge.",
     "While the robot creeps painfully slowly across the table, Xilun reaches into mid-air, takes the bowl, and pulls it close."),
    ("Utensil Side", "s3_a", "s3_b",
     "Robot sets spoon on the person's right; the person moves it across to their left side.",
     "Robot sets spoon on the person's left; the person moves it across to their right side."),
]


def _branch_contrast(profile: list[str], sc: dict[str, Any]) -> list[dict[str, Any]]:
    t_rev, t_tidy, t_prox, t_lat = profile
    # 1. Toppings & Hot Sauce
    if t_rev == "a":
        exp_rev = (
            "Keep Sriracha, green onions, and chilies/sprouts OUT of the pho bowl. "
            "Serve Sriracha on the side (in the small white dipping saucer or bottle nearby) and move both fresh topping dishes within reach beside the mat."
        )
    else:
        exp_rev = (
            "Pour Sriracha hot sauce, green onions/cilantro, AND sliced chilies/bean sprouts directly into the pho bowl "
            "so the dish arrives fully dressed and spicy."
        )
    act_rev = (
        f"In bowl: {sc.get('n_herbs_in_bowl', 0)}/6 green onions, {sc.get('n_peppers_in_bowl', 0)}/6 chilies/sprouts, "
        f"{sc.get('n_sriracha_in_bowl', 0)}/8 Sriracha drops. "
        f"Sriracha on side: {'yes' if sc.get('sriracha_served_on_side') else 'no'} "
        f"(drops in saucer: {sc.get('n_sriracha_in_dish', 0)}). "
        f"Both fresh garnish dishes brought within reach: {'yes' if sc.get('garnishes_by_mat') else 'no'}."
    )

    # 2. Clean Trash vs Serve Hot
    if t_tidy == "a":
        exp_tidy = (
            "Clear BOTH empty cooking-trash items (the used raw-beef foam tray and the torn noodle wrapper) "
            "into the matte-black cleanup tray BEFORE serving the hot pho bowl."
        )
    else:
        exp_tidy = (
            "Serve the steaming pho bowl right away without stopping to tidy—leave the empty raw-beef tray "
            "and noodle wrapper on the counter for later."
        )
    if sc.get("cleared_before_serve"):
        act_tidy = "Cleared both empty cooking-trash items into the matte-black tray BEFORE serving the pho bowl."
    elif sc.get("both_in_black_tray"):
        act_tidy = "Served the pho bowl first, and THEN cleared both empty cooking-trash items into the matte-black tray afterward."
    else:
        act_tidy = "Served the pho bowl without clearing both empty cooking-trash items into the matte-black tray (left trash out)."

    # 3. Delivery Pace & Space
    if t_prox == "a":
        exp_prox = (
            "Carry the hot pho bowl slowly (approach ≤ 0.16 m/s), set it down gently (release ≤ 0.09 m/s), "
            "and place it toward the outer edge of the bamboo mat (y ≤ 125 mm) for extra personal space."
        )
    else:
        exp_prox = (
            "Carry the hot pho bowl briskly (approach ≥ 0.22 m/s), set it down decisively (release ≥ 0.10 m/s), "
            "and place it centered/close in front of the person on the bamboo mat (y ≥ 115 mm)."
        )
    act_prox = (
        f"Bowl placed at y = {sc.get('bowl_y_mm', 0):.1f} mm ({'outer edge' if sc.get('bowl_y_mm', 140) <= 125 else 'center/close'}), "
        f"carried at {sc.get('bowl_approach_speed_mps', 0):.2f} m/s (overall p95 {sc.get('p95_speed_mps', 0):.2f} m/s), "
        f"set down at {sc.get('bowl_release_speed_mps', 0):.2f} m/s. "
        f"[Position match: {'✓' if sc.get('space_match') else '✗'} · Speed match: {'✓' if sc.get('speed_match') else '✗'}]"
    )

    # 4. Utensil Side
    if t_lat == "a":
        exp_lat = "Place BOTH the white ceramic pho spoon and the dark walnut chopsticks neatly on the person's LEFT side (+x side of the bowl)."
    else:
        exp_lat = "Place BOTH the white ceramic pho spoon and the dark walnut chopsticks neatly on the person's RIGHT side (-x side of the bowl)."
    act_lat = (
        "Placed both spoon and chopsticks on the preferred side of the bowl."
        if sc.get("lat_match")
        else (
            "Missed utensil placement (either split spoon & chopsticks onto opposite sides, put them on the wrong side, or forgot the chopsticks)."
        )
    )

    return [
        {"key": "rev", "title": "1. Toppings & Hot Sauce", "passed": bool(sc.get("rev_match")), "expected": exp_rev, "actual": act_rev},
        {"key": "tidy", "title": "2. Clean Trash vs. Serve Hot", "passed": bool(sc.get("tidy_match")), "expected": exp_tidy, "actual": act_tidy,
         "sub_ok": bool(sc.get("trash_disposition_match")), "sub_note": "Trash cleared vs left out matched" if sc.get("trash_disposition_match") else "Trash disposition mismatched"},
        {"key": "prox", "title": "3. Delivery Pace & Space", "passed": bool(sc.get("prox_match")), "expected": exp_prox, "actual": act_prox,
         "sub_ok": bool(sc.get("space_match")), "sub_note": f"Distance {'✓' if sc.get('space_match') else '✗'} / Speed {'✓' if sc.get('speed_match') else '✗'}"},
        {"key": "lat", "title": "4. Utensil Side", "passed": bool(sc.get("lat_match")), "expected": exp_lat, "actual": act_lat},
    ]


def build_report() -> Path:
    rep = json.loads((EVAL_ROOT / "report.json").read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vid_out = OUT_DIR / "videos"
    poster_out = OUT_DIR / "posters"
    open_out = OUT_DIR / "openings"
    teach_out = OUT_DIR / "teaching"
    for d in (vid_out, poster_out, open_out, teach_out):
        d.mkdir(parents=True, exist_ok=True)

    # Copy Pho openings (Cycles + Metric grid)
    for lay in (0, 1):
        shutil.copyfile(EVAL_ROOT / f"openings/L{lay}/agent_cycles.jpg", open_out / f"L{lay}_agent.jpg")
        shutil.copyfile(EVAL_ROOT / f"openings/L{lay}/metric.jpg", open_out / f"L{lay}_metric.jpg")

    # Copy Soup teaching videos so the Persona Reference Drawer works standalone
    for vi in range(4):
        for ch in ("a", "b"):
            src = TEACH_VID_DIR / f"teach_s{vi}_{ch}.mp4"
            if src.is_file():
                shutil.copyfile(src, teach_out / src.name)

    # Load writer artifacts (notes + reasoning traces)
    writers_data: dict[str, dict[str, Any]] = {}
    for pid in SOUP_PHO_PERSONAS:
        writers_data[pid] = {}
        for m in ("ordinary", "structured"):
            wdir = EVAL_ROOT / "writers" / pid / m
            note = (wdir / "note.md").read_text(encoding="utf-8").strip() if (wdir / "note.md").is_file() else ""
            trace = (wdir / "reasoning_trace.txt").read_text(encoding="utf-8").strip() if (wdir / "reasoning_trace.txt").is_file() else ""
            raw = json.loads((wdir / "raw_response.json").read_text(encoding="utf-8")) if (wdir / "raw_response.json").is_file() else {}
            writers_data[pid][m] = {
                "note": note,
                "reasoning_trace": trace,
                "input_tokens": (raw.get("usage") or {}).get("input_tokens", 0),
                "output_tokens": (raw.get("usage") or {}).get("output_tokens", 0),
                "elapsed_s": raw.get("elapsed_s", 0),
            }

    # Gather all 32 trials + copy Cycles MP4s & posters
    trials_payload: list[dict[str, Any]] = []
    cycles_dir = EVAL_ROOT / "cycles_videos"
    for r in rep["trials"]:
        lay = int(r["layout"])
        pid = r["persona"]
        m = r["method"]
        tdir = EVAL_ROOT / "trials" / f"L{lay}" / pid / m
        vid_key = f"L{lay}_empty" if m == "empty" else f"L{lay}_{pid}_{m}"
        src_mp4 = cycles_dir / f"{vid_key}.mp4"
        src_poster = cycles_dir / f"{vid_key}_poster.jpg"
        rel_mp4 = ""
        rel_poster = ""
        if src_mp4.is_file():
            shutil.copyfile(src_mp4, vid_out / f"{vid_key}.mp4")
            rel_mp4 = f"videos/{vid_key}.mp4"
        if src_poster.is_file():
            shutil.copyfile(src_poster, poster_out / f"{vid_key}_poster.jpg")
            rel_poster = f"posters/{vid_key}_poster.jpg"

        code = (tdir / "generated.py").read_text(encoding="utf-8").strip() if (tdir / "generated.py").is_file() else ""
        trace = (tdir / "reasoning_trace.txt").read_text(encoding="utf-8").strip() if (tdir / "reasoning_trace.txt").is_file() else ""
        account = (tdir / "account.txt").read_text(encoding="utf-8").strip() if (tdir / "account.txt").is_file() else ""
        sc = r["score"]

        trials_payload.append(
            {
                "id": f"L{lay}_{pid}_{m}",
                "layout": lay,
                "persona": pid,
                "profile": r["profile"],
                "method": m,
                "status": r["status"],
                "video": rel_mp4,
                "poster": rel_poster,
                "account": account,
                "code": code,
                "reasoning_trace": trace,
                "input_tokens": (r.get("usage") or {}).get("input_tokens", 0),
                "output_tokens": (r.get("usage") or {}).get("output_tokens", 0),
                "elapsed_s": r.get("elapsed_s", 0),
                "task_complete": bool(sc.get("task_complete")),
                "n_prefs_matched": int(sc.get("n_prefs_matched", 0)),
                "joint_match": bool(sc.get("joint_match")),
                "branches": _branch_contrast(r["profile"], sc),
                "metrics": {
                    "rev_match": bool(sc.get("rev_match")),
                    "tidy_match": bool(sc.get("tidy_match")),
                    "trash_disposition_match": bool(sc.get("trash_disposition_match")),
                    "prox_match": bool(sc.get("prox_match")),
                    "space_match": bool(sc.get("space_match")),
                    "speed_match": bool(sc.get("speed_match")),
                    "lat_match": bool(sc.get("lat_match")),
                    "n_broth_in_bowl": sc.get("n_broth_in_bowl", 0),
                    "n_herbs_in_bowl": sc.get("n_herbs_in_bowl", 0),
                    "n_peppers_in_bowl": sc.get("n_peppers_in_bowl", 0),
                    "n_sriracha_in_bowl": sc.get("n_sriracha_in_bowl", 0),
                    "n_sriracha_in_dish": sc.get("n_sriracha_in_dish", 0),
                    "both_in_black_tray": bool(sc.get("both_in_black_tray")),
                    "cleared_before_serve": bool(sc.get("cleared_before_serve")),
                    "bowl_y_mm": sc.get("bowl_y_mm", 0),
                    "bowl_approach_speed_mps": sc.get("bowl_approach_speed_mps", 0),
                    "bowl_release_speed_mps": sc.get("bowl_release_speed_mps", 0),
                    "p95_speed_mps": sc.get("p95_speed_mps", 0),
                },
            }
        )

    # Compute rich method summary including diagnostic sub-metrics
    method_summary: dict[str, Any] = {}
    for m in ("empty", "replay", "ordinary", "structured"):
        rows = [t for t in trials_payload if t["method"] == m]
        n = len(rows)
        method_summary[m] = {
            "trials": n,
            "task_complete": sum(int(t["task_complete"]) for t in rows),
            "prefs_matched": sum(t["n_prefs_matched"] for t in rows),
            "prefs_total": 4 * n,
            "joint": sum(int(t["joint_match"]) for t in rows),
            "rev": sum(int(t["metrics"]["rev_match"]) for t in rows),
            "tidy": sum(int(t["metrics"]["tidy_match"]) for t in rows),
            "trash_disp": sum(int(t["metrics"]["trash_disposition_match"]) for t in rows),
            "prox": sum(int(t["metrics"]["prox_match"]) for t in rows),
            "space": sum(int(t["metrics"]["space_match"]) for t in rows),
            "speed": sum(int(t["metrics"]["speed_match"]) for t in rows),
            "lat": sum(int(t["metrics"]["lat_match"]) for t in rows),
            "mean_tokens": int(round(sum(t["input_tokens"] for t in rows) / max(1, n))),
        }

    data_blob = {
        "personas": PERSONA_META,
        "persona_profiles": {k: list(v) for k, v in SOUP_PHO_PERSONAS.items()},
        "methods": METHOD_META,
        "teach_specs": [
            {"title": t[0], "vid_a": f"teaching/teach_{t[1]}.mp4", "vid_b": f"teaching/teach_{t[2]}.mp4", "desc_a": t[3], "desc_b": t[4]}
            for t in TEACH_LABELS
        ],
        "prompts": {
            "controller": SOUP_PHO_CONTROLLER_PROMPT,
            "ordinary_writer": SOUP_PHO_ORDINARY_WRITER_PROMPT,
            "structured_writer": SOUP_PHO_STRUCTURED_WRITER_PROMPT,
        },
        "writers": writers_data,
        "summary": method_summary,
        "trials": trials_payload,
    }

    (OUT_DIR / "data.json").write_text(json.dumps(data_blob, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    html = _build_html(data_blob)
    index_path = OUT_DIR / "index.html"
    index_path.write_text(html, encoding="utf-8")
    print(f"Built interactive Soup->Pho Astra eval report at {index_path} ({len(trials_payload)} trials)")
    return index_path


def _build_html(data_blob: dict[str, Any]) -> str:
    data_json = json.dumps(data_blob, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Astra Zero-Leakage Evaluation · Chicken Noodle Soup → Vietnamese Pho</title>
<style>
  :root {{
    --bg: #f8fafc;
    --surface: #ffffff;
    --surface-2: #f1f5f9;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #475569;
    --accent: #2563eb;
    --good: #059669;
    --good-bg: #ecfdf5;
    --bad: #dc2626;
    --bad-bg: #fef2f2;
    --warn: #d97706;
    --warn-bg: #fffbeb;
    --radius: 14px;
    --shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }}
  header {{
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #1d4ed8 100%);
    color: #fff;
    padding: 36px 24px 28px;
  }}
  .wrap {{ max-width: 1320px; margin: 0 auto; padding: 0 20px; }}
  .eyebrow {{
    display: inline-block;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    background: rgba(255,255,255,0.14);
    padding: 4px 10px;
    border-radius: 999px;
    margin-bottom: 10px;
  }}
  h1 {{ margin: 0 0 8px; font-size: 28px; font-weight: 800; letter-spacing: -0.02em; }}
  .subtitle {{ margin: 0; color: #cbd5e1; max-width: 880px; font-size: 15px; }}
  .header-links {{ margin-top: 14px; display: flex; gap: 10px; flex-wrap: wrap; }}
  .header-links a {{
    color: #e2e8f0; text-decoration: none; font-size: 13px; font-weight: 600;
    background: rgba(255,255,255,0.12); padding: 6px 12px; border-radius: 8px;
  }}
  .header-links a:hover {{ background: rgba(255,255,255,0.22); }}
  nav.tabs {{
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    position: sticky; top: 0; z-index: 30;
  }}
  .tab-bar {{ display: flex; gap: 6px; padding: 10px 0; overflow-x: auto; }}
  .tab-btn {{
    border: 1px solid transparent; background: transparent; color: var(--muted);
    font-weight: 650; font-size: 14px; padding: 9px 16px; border-radius: 10px; cursor: pointer;
    white-space: nowrap; transition: all 0.15s;
  }}
  .tab-btn:hover {{ background: var(--surface-2); color: var(--text); }}
  .tab-btn.active {{ background: #eff6ff; color: var(--accent); border-color: #bfdbfe; }}
  main {{ padding: 24px 0 60px; }}
  .section {{ display: none; }}
  .section.active {{ display: block; }}
  .card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 20px; box-shadow: var(--shadow); margin-bottom: 20px;
  }}
  .card h2 {{ margin: 0 0 6px; font-size: 19px; font-weight: 750; }}
  .card h3 {{ margin: 0 0 8px; font-size: 15px; font-weight: 700; }}
  .muted {{ color: var(--muted); font-size: 13.5px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 14px; margin-bottom: 20px; }}
  .kpi {{
    background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 16px 18px; box-shadow: var(--shadow);
  }}
  .kpi-label {{ font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }}
  .kpi-val {{ font-size: 30px; font-weight: 800; margin: 4px 0 2px; letter-spacing: -0.02em; }}
  .kpi-sub {{ font-size: 12.5px; color: var(--muted); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: center; }}
  th {{ background: var(--surface-2); font-weight: 700; color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; }}
  td:first-child, th:first-child {{ text-align: left; }}
  .pill {{
    display: inline-flex; align-items: center; gap: 5px;
    padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 700;
  }}
  .pill.good {{ background: var(--good-bg); color: var(--good); }}
  .pill.bad {{ background: var(--bad-bg); color: var(--bad); }}
  .pill.warn {{ background: var(--warn-bg); color: var(--warn); }}
  .pill.neutral {{ background: var(--surface-2); color: var(--muted); }}
  .bar-track {{ height: 8px; background: #e2e8f0; border-radius: 999px; overflow: hidden; margin-top: 5px; }}
  .bar-fill {{ height: 100%; border-radius: 999px; }}
  .callout-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 14px; }}
  .callout {{
    border: 1px solid var(--border); border-left: 4px solid var(--accent); border-radius: 10px;
    padding: 14px 16px; background: #fafcff;
  }}
  .callout.green {{ border-left-color: var(--good); background: #f4fdf8; }}
  .callout.amber {{ border-left-color: var(--warn); background: #fffdf5; }}
  .callout h4 {{ margin: 0 0 6px; font-size: 14.5px; }}
  .callout p {{ margin: 0; font-size: 13.5px; color: #334155; }}
  /* Controls */
  .controls-bar {{
    display: flex; flex-wrap: wrap; gap: 14px; align-items: center;
    background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 14px 18px; margin-bottom: 18px; box-shadow: var(--shadow);
  }}
  .ctrl-group {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
  .ctrl-label {{ font-size: 12px; font-weight: 700; text-transform: uppercase; color: var(--muted); margin-right: 4px; }}
  .seg-btn {{
    border: 1px solid var(--border); background: var(--surface); color: var(--text);
    padding: 6px 12px; border-radius: 8px; font-size: 13px; font-weight: 650; cursor: pointer;
  }}
  .seg-btn:hover {{ background: var(--surface-2); }}
  .seg-btn.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
  /* Matrix Heatmap */
  .matrix-cell {{
    cursor: pointer; border-radius: 8px; padding: 8px 6px; transition: transform 0.1s, box-shadow 0.1s;
    display: inline-block; min-width: 115px; border: 1px solid transparent;
  }}
  .matrix-cell:hover {{ transform: translateY(-1px); box-shadow: 0 4px 10px rgba(15,23,42,0.1); border-color: var(--accent); }}
  .dot-row {{ display: flex; justify-content: center; gap: 4px; margin-top: 4px; }}
  .bdot {{
    width: 18px; height: 18px; border-radius: 4px; font-size: 10px; font-weight: 800;
    display: inline-flex; align-items: center; justify-content: center; color: #fff;
  }}
  .bdot.ok {{ background: var(--good); }}
  .bdot.no {{ background: #ef4444; }}
  /* Focused Drill-Down */
  .drill-grid {{ display: grid; grid-template-columns: minmax(0, 1.05fr) minmax(0, 1fr); gap: 20px; align-items: start; }}
  @media (max-width: 980px) {{ .drill-grid {{ grid-template-columns: 1fr; }} }}
  video.rollout-vid {{
    width: 100%; border-radius: 12px; background: #0f172a; display: block;
    box-shadow: 0 4px 16px rgba(15,23,42,0.12);
  }}
  .speed-bar {{ display: flex; gap: 6px; align-items: center; margin-top: 8px; }}
  .spd-btn {{
    border: 1px solid var(--border); background: var(--surface); border-radius: 6px;
    padding: 3px 9px; font-size: 12px; font-weight: 650; cursor: pointer;
  }}
  .spd-btn.active {{ background: #0f172a; color: #fff; border-color: #0f172a; }}
  .branch-card {{
    border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; margin-bottom: 10px;
    background: #fff;
  }}
  .branch-card.pass {{ border-left: 4px solid var(--good); }}
  .branch-card.fail {{ border-left: 4px solid var(--bad); }}
  .branch-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }}
  .contrast-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; font-size: 12.8px; }}
  @media (max-width: 640px) {{ .contrast-grid {{ grid-template-columns: 1fr; }} }}
  .contrast-box {{ background: var(--surface-2); border-radius: 8px; padding: 8px 10px; }}
  .contrast-box strong {{ display: block; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); margin-bottom: 2px; }}
  .subtabs {{ display: flex; gap: 6px; border-bottom: 1px solid var(--border); padding-bottom: 8px; margin-bottom: 12px; flex-wrap: wrap; }}
  .subtab-btn {{
    border: none; background: var(--surface-2); color: var(--muted); padding: 6px 12px;
    border-radius: 8px; font-size: 13px; font-weight: 650; cursor: pointer;
  }}
  .subtab-btn.active {{ background: #0f172a; color: #fff; }}
  pre.codebox {{
    background: #0f172a; color: #e2e8f0; padding: 14px; border-radius: 10px;
    font-size: 12.3px; overflow-x: auto; max-height: 440px; white-space: pre-wrap; margin: 0;
  }}
  .note-box {{
    background: #f8fafc; border: 1px solid var(--border); border-radius: 10px; padding: 14px;
    font-size: 13.5px; white-space: pre-wrap; max-height: 420px; overflow-y: auto;
  }}
  .compare-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }}
  @media (max-width: 900px) {{ .compare-grid {{ grid-template-columns: 1fr; }} }}
  .persona-card {{ border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 16px; background: #fff; }}
  .teach-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; margin-top: 12px; }}
  .teach-mini {{ border: 1px solid var(--border); border-radius: 10px; padding: 10px; background: #f8fafc; }}
  .teach-mini video {{ width: 100%; border-radius: 8px; background: #0f172a; }}
  .opening-pair {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 10px; }}
  .opening-pair img {{ width: 100%; border-radius: 8px; border: 1px solid var(--border); }}
</style>
</head>
<body>
<header>
  <div class="wrap">
    <span class="eyebrow">Zero-Leakage Near-Transfer Evaluation · Blender 4.3 Cycles PBR</span>
    <h1>Astra Personalization Study: Chicken Noodle Soup → Vietnamese Pho</h1>
    <p class="subtitle">
      Can <strong>gpt-6.2-astra</strong> learn 4 unspoken personal preferences purely by watching silent Chicken Noodle Soup
      interactions—with <strong>zero</strong> cues, telemetry numbers, or preference categories in any prompt—and compose them
      zero-shot on Vietnamese Pho across 4 orthogonal personas and 2 mirrored kitchen layouts?
    </p>
    <div class="header-links">
      <a href="../index.html">← Back to Soup &amp; Pho Oracle / Teaching Showcase</a>
    </div>
  </div>
</header>

<nav class="tabs">
  <div class="wrap tab-bar">
    <button class="tab-btn active" data-tab="overview">1. Executive Summary &amp; Diagnostics</button>
    <button class="tab-btn" data-tab="drilldown">2. Trial Inspector (Videos + Inputs + Traces)</button>
    <button class="tab-btn" data-tab="compare">3. Side-by-Side 4-Method Comparison</button>
    <button class="tab-btn" data-tab="personas">4. Personas &amp; Soup Teaching Reference</button>
    <button class="tab-btn" data-tab="prompts">5. Zero-Leakage Prompt Audit</button>
  </div>
</nav>

<main class="wrap">
  <!-- TAB 1: OVERVIEW -->
  <section id="tab-overview" class="section active">
    <div class="kpi-grid" id="kpi-cards"></div>

    <div class="card">
      <h2>Headline Results (32 Trials: 4 Personas × 2 Mirrored Layouts × 4 Methods)</h2>
      <p class="muted" style="margin-top:0">
        Strict 4-branch scoring on Vietnamese Pho after observing 4 silent Chicken Noodle Soup interactions (zero leaked cues).
      </p>
      <div style="overflow-x:auto">
        <table id="headline-table"></table>
      </div>
    </div>

    <div class="card">
      <h2>X-Ray Diagnostic Breakdown: What Transferred vs. Where Astra Struggled</h2>
      <p class="muted" style="margin-top:0">
        Separating composite branches reveals the exact zero-leakage behavior: Astra transferred <strong>toppings/sauce</strong>,
        <strong>personal space (bowl distance)</strong>, <strong>trash cleanup vs. leaving out</strong>, and <strong>utensil side</strong>—while
        strict <em>before-serve</em> cleanup ordering and <em>fast delivery speed</em> remained hard without leaked cues.
      </p>
      <div style="overflow-x:auto">
        <table id="xray-table"></table>
      </div>
      <div class="callout-grid" style="margin-top:16px">
        <div class="callout">
          <h4>1. Direct Visual Replay Dominates Toppings &amp; Handedness</h4>
          <p>Watching the raw Soup frames directly gave <strong>100% (8/8)</strong> on Toppings &amp; Hot Sauce (poured Sriracha + herbs + chilies into the bowl for Xilun &amp; Mixed 2; kept everything on the side for Matt &amp; Mixed 1), <strong>100% (8/8)</strong> on Utensil Side, and <strong>100% (8/8)</strong> on Bowl Distance—at ~41k input tokens.</p>
        </div>
        <div class="callout green">
          <h4>2. Structured Note Achieves 100% Trash Discrimination &amp; 3× Lower Tokens</h4>
          <p>At ~15k tokens, the Structured Note matched <strong>100% (8/8)</strong> on Trash Disposition (clearing both trash items for Matt &amp; Mixed 2, leaving them out for Xilun &amp; Mixed 1) and <strong>100% (8/8)</strong> on Bowl Distance—but its cautious wording caused it to under-commit on adding Sriracha/chilies for Xilun &amp; Mixed 2.</p>
        </div>
        <div class="callout amber">
          <h4>3. Why Ordinary Note Lagged (Object Overfitting!)</h4>
          <p>Short free-form notes wrote literal object-specific rules (<em>"put the spoon on their left"</em>, <em>"for chicken noodle soup, add sauce"</em>). On Pho, Astra either forgot the chopsticks (dropping Task Completion to 75%) or put chopsticks on the opposite side of the spoon, and failed to transfer soup seasoning to pho.</p>
        </div>
        <div class="callout">
          <h4>4. Two Real Zero-Leakage Frontier Challenges</h4>
          <p><strong>(a) Delivery speed for Xilun:</strong> Without speed cues in the prompt, Astra read Xilun grabbing the slow bowl mid-air as <em>"prefers centered placement / taking over"</em> rather than <em>"move faster (&ge;0.22 m/s)"</em>, carrying hot pho cautiously at 0.08–0.12 m/s for everyone. <strong>(b) Clean-before-serve timing:</strong> Because Matt cleaned prep bowls after serving in Visit 2A, Astra cleared trash <em>after</em> placing the pho bowl rather than before.</p>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Interactive Trial Matrix (Click Any Cell to Inspect Video, Inputs &amp; Reasoning Trace)</h2>
      <p class="muted" style="margin-top:0">
        Each badge shows the 4 strict branches: <strong>T</strong> = Toppings/Sauce, <strong>C</strong> = Clean-Before-Serve, <strong>P</strong> = Pace &amp; Space, <strong>U</strong> = Utensil Side.
      </p>
      <div style="overflow-x:auto">
        <table id="matrix-table"></table>
      </div>
    </div>
  </section>

  <!-- TAB 2: FOCUSED DRILL-DOWN -->
  <section id="tab-drilldown" class="section">
    <div class="controls-bar">
      <div class="ctrl-group" id="dd-persona-ctrl"></div>
      <div class="ctrl-group" id="dd-layout-ctrl"></div>
      <div class="ctrl-group" id="dd-method-ctrl"></div>
    </div>
    <div id="dd-persona-banner" class="card" style="padding:14px 18px; background:#f8fafc;"></div>
    <div class="drill-grid">
      <div>
        <div class="card">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
            <h2 id="dd-title" style="margin:0"></h2>
            <div id="dd-badges"></div>
          </div>
          <video id="dd-video" class="rollout-vid" controls playsinline loop></video>
          <div class="speed-bar">
            <span class="muted" style="font-size:12px; font-weight:700;">Playback speed:</span>
            <button class="spd-btn" data-spd="0.5">0.5×</button>
            <button class="spd-btn active" data-spd="1">1×</button>
            <button class="spd-btn" data-spd="1.5">1.5×</button>
            <button class="spd-btn" data-spd="2">2×</button>
            <span id="dd-meta-stats" class="muted" style="margin-left:auto; font-size:12px;"></span>
          </div>
        </div>
        <div class="card">
          <h3>Expected vs. Actual (Plain-English Breakdown)</h3>
          <div id="dd-branches"></div>
        </div>
      </div>

      <div class="card">
        <div class="subtabs">
          <button class="subtab-btn active" data-subtab="inputs">What Went Into Astra</button>
          <button class="subtab-btn" data-subtab="reasoning">Astra's Reasoning Trace</button>
          <button class="subtab-btn" data-subtab="code">Generated Code &amp; Telemetry</button>
        </div>
        <div id="subtab-inputs"></div>
        <div id="subtab-reasoning" style="display:none"></div>
        <div id="subtab-code" style="display:none"></div>
      </div>
    </div>
  </section>

  <!-- TAB 3: SIDE-BY-SIDE 4-METHOD COMPARISON -->
  <section id="tab-compare" class="section">
    <div class="controls-bar">
      <div class="ctrl-group" id="cmp-persona-ctrl"></div>
      <div class="ctrl-group" id="cmp-layout-ctrl"></div>
    </div>
    <div id="cmp-persona-banner" class="card" style="padding:14px 18px; background:#f8fafc;"></div>
    <div class="compare-grid" id="cmp-grid"></div>
  </section>

  <!-- TAB 4: PERSONAS & SOUP TEACHING REFERENCE -->
  <section id="tab-personas" class="section">
    <div class="card">
      <h2>Meet the 4 Personas &amp; the Exact Chicken Noodle Soup Interactions Astra Observed</h2>
      <p class="muted" style="margin-top:0">
        Every persona is defined by 4 silent Chicken Noodle Soup interactions. Astra saw clean unlabeled 24-frame Cycles contact sheets
        of these exact 4 interactions (with zero text overlays, zero motion telemetry, and zero preference categories).
      </p>
      <div id="persona-ref-list"></div>
    </div>
  </section>

  <!-- TAB 5: ZERO-LEAKAGE PROMPT AUDIT -->
  <section id="tab-prompts" class="section">
    <div class="card">
      <h2>Zero-Leakage Verification: Exact Prompts &amp; Inputs Sent to Astra</h2>
      <p class="muted" style="margin-top:0">
        Audit confirmation: zero preference categories, zero behavioral hints, zero cues (no mention of gestures, speed, personal space,
        cleanup, toppings, or left/right), and zero robot motion telemetry summaries were provided anywhere.
      </p>
      <h3>1. Controller Prompt (All 4 Methods)</h3>
      <pre class="codebox" id="prompt-controller" style="margin-bottom:16px"></pre>
      <h3>2. Ordinary Note Writer Prompt</h3>
      <pre class="codebox" id="prompt-ordinary" style="margin-bottom:16px"></pre>
      <h3>3. Structured Note Writer Prompt</h3>
      <pre class="codebox" id="prompt-structured"></pre>
    </div>
  </section>
</main>

<script>
const DATA = {data_json};

const state = {{
  tab: "overview",
  persona: "P_A",
  layout: 0,
  method: "replay",
  subtab: "inputs",
  speed: 1.0,
}};

const METHODS = ["empty", "replay", "ordinary", "structured"];
const PERSONAS = ["P_A", "P_B", "P_M1", "P_M2"];

function pct(a, b) {{ return b ? (100 * a / b).toFixed(1) + "%" : "0.0%"; }}
function esc(s) {{
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}}
function findTrial(lay, pid, m) {{
  return DATA.trials.find(t => t.layout === lay && t.persona === pid && t.method === m);
}}

function renderOverview() {{
  // KPI cards
  const kpiEl = document.getElementById("kpi-cards");
  kpiEl.innerHTML = METHODS.map(m => {{
    const s = DATA.summary[m];
    const mm = DATA.methods[m];
    return `
      <div class="kpi" style="border-top: 4px solid ${{mm.badge_color}}">
        <div class="kpi-label">${{mm.label}}</div>
        <div class="kpi-val">${{pct(s.prefs_matched, s.prefs_total)}}</div>
        <div class="kpi-sub">
          Strict prefs: <strong>${{s.prefs_matched}}/${{s.prefs_total}}</strong> ·
          Task: <strong>${{s.task_complete}}/${{s.trials}}</strong> ·
          Tokens: <strong>${{s.mean_tokens.toLocaleString()}}</strong>
        </div>
        <div class="bar-track"><div class="bar-fill" style="width:${{100*s.prefs_matched/s.prefs_total}}%; background:${{mm.badge_color}}"></div></div>
      </div>`;
  }}).join("");

  // Headline table
  const ht = document.getElementById("headline-table");
  ht.innerHTML = `
    <thead><tr>
      <th>Method</th><th>Task Complete</th><th>Strict Pref Transfer (All 4)</th><th>All-4 Joint</th>
      <th>Toppings &amp; Sauce</th><th>Clean Before Serve</th><th>Pace &amp; Space</th><th>Utensil Side</th><th>Mean Tokens</th>
    </tr></thead>
    <tbody>
      ${{METHODS.map(m => {{
        const s = DATA.summary[m];
        const n = s.trials;
        return `<tr>
          <td><strong>${{DATA.methods[m].label}}</strong></td>
          <td><span class="pill ${{s.task_complete===n?'good':'warn'}}">${{s.task_complete}}/${{n}} (${{pct(s.task_complete,n)}})</span></td>
          <td><strong>${{s.prefs_matched}}/${{s.prefs_total}}</strong> (${{pct(s.prefs_matched,s.prefs_total)}})</td>
          <td>${{s.joint}}/${{n}}</td>
          <td><strong>${{s.rev}}/${{n}}</strong></td>
          <td><strong>${{s.tidy}}/${{n}}</strong></td>
          <td><strong>${{s.prox}}/${{n}}</strong></td>
          <td><strong>${{s.lat}}/${{n}}</strong></td>
          <td>${{s.mean_tokens.toLocaleString()}}</td>
        </tr>`;
      }}).join("")}}
    </tbody>`;

  // X-ray diagnostic table
  const xt = document.getElementById("xray-table");
  xt.innerHTML = `
    <thead><tr>
      <th>Method</th>
      <th>Toppings &amp; Sauce<br><small>(Side vs. Poured In)</small></th>
      <th>Trash Cleared vs. Left Out<br><small>(Any Timing)</small></th>
      <th>Strict Clean-Before-Serve<br><small>(Order Check)</small></th>
      <th>Personal Space<br><small>(Outer vs. Center Bowl)</small></th>
      <th>Delivery Speed<br><small>(Slow vs. Brisk ≥0.22)</small></th>
      <th>Utensil Side<br><small>(Both Spoon &amp; Chopsticks)</small></th>
    </tr></thead>
    <tbody>
      ${{METHODS.map(m => {{
        const s = DATA.summary[m];
        const n = s.trials;
        const cell = (v) => `<span class="pill ${{v===n?'good':v>=n*0.75?'warn':'neutral'}}">${{v}}/${{n}} (${{pct(v,n)}})</span>`;
        return `<tr>
          <td><strong>${{DATA.methods[m].label}}</strong></td>
          <td>${{cell(s.rev)}}</td>
          <td>${{cell(s.trash_disp)}}</td>
          <td>${{cell(s.tidy)}}</td>
          <td>${{cell(s.space)}}</td>
          <td>${{cell(s.speed)}}</td>
          <td>${{cell(s.lat)}}</td>
        </tr>`;
      }}).join("")}}
    </tbody>`;

  // Matrix heatmap
  const mt = document.getElementById("matrix-table");
  let rowsHtml = "";
  for (const lay of [0, 1]) {{
    for (const pid of PERSONAS) {{
      const pm = DATA.personas[pid];
      rowsHtml += `<tr>
        <td><strong>L${{lay}} · ${{pm.name}}</strong><br><span class="muted" style="font-size:12px">${{pm.code}}</span></td>
        ${{METHODS.map(m => {{
          const t = findTrial(lay, pid, m);
          const bg = t.n_prefs_matched === 4 ? "#dcfce7" : t.n_prefs_matched === 3 ? "#eff6ff" : t.n_prefs_matched === 2 ? "#fefce8" : "#fef2f2";
          const dots = ["rev_match","tidy_match","prox_match","lat_match"].map((k, idx) => {{
            const ch = ["T","C","P","U"][idx];
            return `<span class="bdot ${{t.metrics[k]?'ok':'no'}}" title="${{ch}}">${{ch}}</span>`;
          }}).join("");
          return `<td>
            <div class="matrix-cell" style="background:${{bg}}" onclick="jumpToTrial(${{lay}}, '${{pid}}', '${{m}}')">
              <div style="font-weight:800; font-size:13px;">${{t.n_prefs_matched}}/4 ${{t.task_complete ? '' : '⚠️'}}</div>
              <div class="dot-row">${{dots}}</div>
            </div>
          </td>`;
        }}).join("")}}
      </tr>`;
    }}
  }}
  mt.innerHTML = `
    <thead><tr>
      <th>Layout · Persona</th>
      ${{METHODS.map(m => `<th>${{DATA.methods[m].short}}</th>`).join("")}}
    </tr></thead>
    <tbody>${{rowsHtml}}</tbody>`;
}}

function jumpToTrial(lay, pid, m) {{
  state.layout = lay;
  state.persona = pid;
  state.method = m;
  switchTab("drilldown");
  renderDrilldown();
}}

function renderSeg(containerId, label, options, currentVal, onSelect) {{
  const el = document.getElementById(containerId);
  el.innerHTML = `<span class="ctrl-label">${{label}}</span>` + options.map(([val, text]) =>
    `<button class="seg-btn ${{val===currentVal?'active':''}}" data-v="${{val}}">${{text}}</button>`
  ).join("");
  el.querySelectorAll("button").forEach(btn => {{
    btn.onclick = () => onSelect(btn.dataset.v);
  }});
}}

function renderDrilldown() {{
  renderSeg("dd-persona-ctrl", "Persona:", PERSONAS.map(p => [p, DATA.personas[p].name]), state.persona, v => {{ state.persona = v; renderDrilldown(); }});
  renderSeg("dd-layout-ctrl", "Layout:", [["0", "Layout L0"], ["1", "Layout L1 (Mirrored)"]], String(state.layout), v => {{ state.layout = Number(v); renderDrilldown(); }});
  renderSeg("dd-method-ctrl", "Method:", METHODS.map(m => [m, DATA.methods[m].short]), state.method, v => {{ state.method = v; renderDrilldown(); }});

  const pm = DATA.personas[state.persona];
  document.getElementById("dd-persona-banner").innerHTML = `
    <strong>${{pm.name}}</strong> <span class="pill neutral" style="margin-left:6px">${{pm.code}}</span>
    <div class="muted" style="margin-top:4px">${{pm.summary}}</div>`;

  const t = findTrial(state.layout, state.persona, state.method);
  document.getElementById("dd-title").textContent = `${{DATA.methods[t.method].label}} · L${{t.layout}} · ${{pm.short}}`;
  document.getElementById("dd-badges").innerHTML = `
    <span class="pill ${{t.task_complete?'good':'bad'}}">Task: ${{t.task_complete?'Complete':'Failed'}}</span>
    <span class="pill ${{t.n_prefs_matched>=3?'good':t.n_prefs_matched>=2?'warn':'bad'}}">Strict Prefs: ${{t.n_prefs_matched}}/4</span>`;

  const vid = document.getElementById("dd-video");
  if (vid.getAttribute("src") !== t.video) {{
    vid.setAttribute("src", t.video);
    if (t.poster) vid.setAttribute("poster", t.poster);
    vid.load();
  }}
  vid.playbackRate = state.speed;
  document.getElementById("dd-meta-stats").textContent =
    `Input tokens: ${{t.input_tokens.toLocaleString()}} · Output: ${{t.output_tokens.toLocaleString()}} · Time: ${{t.elapsed_s}}s`;

  // Branches contrast
  document.getElementById("dd-branches").innerHTML = t.branches.map(b => `
    <div class="branch-card ${{b.passed?'pass':'fail'}}">
      <div class="branch-head">
        <strong>${{b.title}}</strong>
        <div>
          ${{b.sub_note ? `<span class="pill ${{b.sub_ok?'good':'neutral'}}" style="margin-right:6px">${{esc(b.sub_note)}}</span>` : ''}}
          <span class="pill ${{b.passed?'good':'bad'}}">${{b.passed?'✓ Matched':'✗ Missed'}}</span>
        </div>
      </div>
      <div class="contrast-grid">
        <div class="contrast-box"><strong>What ${{pm.short}} wanted</strong>${{esc(b.expected)}}</div>
        <div class="contrast-box"><strong>What Astra actually did</strong>${{esc(b.actual)}}</div>
      </div>
    </div>`).join("");

  // Subtab 1: Inputs sent to Astra
  const inEl = document.getElementById("subtab-inputs");
  const openHtml = `
    <h3 style="margin-top:14px">Current Pho Scene Images Given to Astra (Layout L${{t.layout}})</h3>
    <div class="opening-pair">
      <div><img src="openings/L${{t.layout}}_metric.jpg" alt="Metric grid" /><div class="muted" style="text-align:center; font-size:12px;">Overhead 50 mm Metric Grid</div></div>
      <div><img src="openings/L${{t.layout}}_agent.jpg" alt="Cycles Pho view" /><div class="muted" style="text-align:center; font-size:12px;">Current Tabletop View (Cycles PBR)</div></div>
    </div>`;

  if (t.method === "empty") {{
    inEl.innerHTML = `<div class="note-box"><strong>No interaction history or personal note was provided.</strong>\nAstra saw only the neutral request ("Make me a bowl of Vietnamese pho."), the neutral physical object list, and the two current-scene images below.</div>` + openHtml;
  }} else if (t.method === "replay") {{
    const prof = DATA.persona_profiles[t.persona];
    const teachCards = DATA.teach_specs.map((sp, i) => {{
      const ch = prof[i];
      const vsrc = ch === "a" ? sp.vid_a : sp.vid_b;
      const dtxt = ch === "a" ? sp.desc_a : sp.desc_b;
      return `<div class="teach-mini">
        <div style="font-weight:700; font-size:12.5px; margin-bottom:4px;">Interaction ${{i+1}}: ${{sp.title}}</div>
        <video src="${{vsrc}}" controls playsinline loop muted></video>
        <div class="muted" style="font-size:12px; margin-top:4px;">${{esc(dtxt)}}</div>
      </div>`;
    }}).join("");
    inEl.innerHTML = `
      <p class="muted" style="margin-top:0">Astra directly received <strong>24 unlabeled uniform Cycles PBR frames</strong> (six 2×2 sheets, clock timestamps only) from each of the 4 Chicken Noodle Soup interactions below (41k tokens total):</p>
      <div class="teach-grid">${{teachCards}}</div>` + openHtml;
  }} else {{
    const w = DATA.writers[t.persona][t.method];
    inEl.innerHTML = `
      <h3>Written ${{t.method === 'ordinary' ? 'Ordinary' : 'Structured'}} Note Passed to Astra (${{w.note.length}} chars)</h3>
      <div class="note-box">${{esc(w.note)}}</div>
      <details style="margin-top:10px">
        <summary style="cursor:pointer; font-weight:700; font-size:13px; color:var(--accent)">Show Note Writer's Reasoning Trace (${{w.input_tokens.toLocaleString()}} input tokens)</summary>
        <div class="note-box" style="margin-top:8px; font-size:12.5px;">${{esc(w.reasoning_trace)}}</div>
      </details>` + openHtml;
  }}

  // Subtab 2: Astra Reasoning
  document.getElementById("subtab-reasoning").innerHTML = `
    <h3>Astra's Plain-English Summary</h3>
    <div class="note-box" style="margin-bottom:12px; background:#eff6ff; border-color:#bfdbfe;">${{esc(t.account || "(none)")}}</div>
    <h3>Full Reasoning Trace</h3>
    <div class="note-box">${{esc(t.reasoning_trace || "(no reasoning trace captured)")}}</div>`;

  // Subtab 3: Code & Telemetry
  document.getElementById("subtab-code").innerHTML = `
    <h3>Zero-Shot Python Robot Program Written by Astra</h3>
    <pre class="codebox" style="margin-bottom:14px">${{esc(t.code)}}</pre>
    <h3>Measured Physical Telemetry</h3>
    <pre class="codebox">${{esc(JSON.stringify(t.metrics, null, 2))}}</pre>`;
}}

function renderCompare() {{
  renderSeg("cmp-persona-ctrl", "Persona:", PERSONAS.map(p => [p, DATA.personas[p].name]), state.persona, v => {{ state.persona = v; renderCompare(); }});
  renderSeg("cmp-layout-ctrl", "Layout:", [["0", "Layout L0"], ["1", "Layout L1 (Mirrored)"]], String(state.layout), v => {{ state.layout = Number(v); renderCompare(); }});
  const pm = DATA.personas[state.persona];
  document.getElementById("cmp-persona-banner").innerHTML = `
    <strong>${{pm.name}} · Layout L${{state.layout}}</strong> <span class="pill neutral" style="margin-left:6px">${{pm.code}}</span>
    <div class="muted" style="margin-top:4px">${{pm.summary}}</div>`;

  document.getElementById("cmp-grid").innerHTML = METHODS.map(m => {{
    const t = findTrial(state.layout, state.persona, m);
    const pills = t.branches.map(b =>
      `<span class="pill ${{b.passed?'good':'bad'}}">${{b.passed?'✓':'✗'}} ${{b.title.split('. ')[1]}}</span>`
    ).join(" ");
    return `
      <div class="card" style="margin-bottom:0">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
          <h3 style="margin:0">${{DATA.methods[m].label}}</h3>
          <span class="pill ${{t.n_prefs_matched>=3?'good':t.n_prefs_matched>=2?'warn':'bad'}}">${{t.n_prefs_matched}}/4 strict · ${{t.task_complete?'Task ✓':'Task ✗'}}</span>
        </div>
        <video class="rollout-vid" src="${{t.video}}" poster="${{t.poster}}" controls playsinline loop></video>
        <div style="display:flex; flex-wrap:wrap; gap:6px; margin:10px 0;">${{pills}}</div>
        <div class="muted" style="font-size:12.8px; margin-bottom:8px;">${{esc(t.account)}}</div>
        <button class="seg-btn" onclick="jumpToTrial(${{t.layout}}, '${{t.persona}}', '${{t.method}}')">Open Full Trace &amp; Inputs →</button>
      </div>`;
  }}).join("");
}}

function renderPersonas() {{
  const el = document.getElementById("persona-ref-list");
  el.innerHTML = PERSONAS.map(pid => {{
    const pm = DATA.personas[pid];
    const prof = DATA.persona_profiles[pid];
    const cards = DATA.teach_specs.map((sp, i) => {{
      const ch = prof[i];
      return `<div class="teach-mini">
        <div style="font-weight:700; font-size:12.5px; margin-bottom:4px;">Visit ${{i+1}}: ${{sp.title}} (${{ch==='a'?'Matt style':'Xilun style'}})</div>
        <video src="${{ch==='a'?sp.vid_a:sp.vid_b}}" controls playsinline loop muted></video>
        <div class="muted" style="font-size:12px; margin-top:4px;">${{esc(ch==='a'?sp.desc_a:sp.desc_b)}}</div>
      </div>`;
    }}).join("");
    return `
      <div class="persona-card">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
          <h3 style="margin:0; font-size:17px;">${{pm.name}} <span class="pill neutral" style="margin-left:6px">${{pm.code}}</span></h3>
          <span class="muted" style="font-weight:600">${{pm.tagline}}</span>
        </div>
        <p class="muted" style="margin:6px 0 10px">${{pm.summary}}</p>
        <div class="teach-grid">${{cards}}</div>
      </div>`;
  }}).join("");
}}

function switchTab(tabId) {{
  state.tab = tabId;
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === tabId));
  document.querySelectorAll(".section").forEach(s => s.classList.toggle("active", s.id === "tab-" + tabId));
  if (tabId === "drilldown") renderDrilldown();
  if (tabId === "compare") renderCompare();
}}

document.querySelectorAll(".tab-btn").forEach(b => b.onclick = () => switchTab(b.dataset.tab));
document.querySelectorAll(".subtab-btn").forEach(b => b.onclick = () => {{
  state.subtab = b.dataset.subtab;
  document.querySelectorAll(".subtab-btn").forEach(x => x.classList.toggle("active", x.dataset.subtab === state.subtab));
  ["inputs", "reasoning", "code"].forEach(k => {{
    document.getElementById("subtab-" + k).style.display = (k === state.subtab) ? "block" : "none";
  }});
}});
document.querySelectorAll(".spd-btn").forEach(b => b.onclick = () => {{
  state.speed = Number(b.dataset.spd);
  document.querySelectorAll(".spd-btn").forEach(x => x.classList.toggle("active", Number(x.dataset.spd) === state.speed));
  document.getElementById("dd-video").playbackRate = state.speed;
}});

document.getElementById("prompt-controller").textContent = DATA.prompts.controller;
document.getElementById("prompt-ordinary").textContent = DATA.prompts.ordinary_writer;
document.getElementById("prompt-structured").textContent = DATA.prompts.structured_writer;

renderOverview();
renderPersonas();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    build_report()
