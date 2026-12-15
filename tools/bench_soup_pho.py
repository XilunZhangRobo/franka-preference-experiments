"""Zero-Leakage Chicken Noodle Soup -> Vietnamese Pho Astra Evaluation Harness.

Evaluates whether Astra (gpt-6.2-astra) learns unspoken compositional personal preferences
purely by observing 4 silent physical Chicken Noodle Soup interactions (ZERO text labels,
ZERO telemetry hints, ZERO cue/intention hints in any prompt or object description) and
transfers + composes all 4 preferences zero-shot onto Vietnamese Pho across 4 balanced
personas (P_A Matt, P_B Xilun, P_M1 Mixed 1, P_M2 Mixed 2) and 2 mirrored kitchen layouts (L0, L1).

Methods compared:
  - empty      : No interaction history / cold start
  - replay     : Direct visual replay of the 4 Soup interaction filmstrips
  - ordinary   : Ordinary free-form personal note written purely from the 4 Soup interactions
  - structured : Structured (Evidence / Principle / Scope) personal note written purely from the 4 Soup interactions

Usage:
  PYTHONPATH=. MUJOCO_GL=egl .venv/bin/python -m tools.bench_soup_pho prepare
  PYTHONPATH=. MUJOCO_GL=egl .venv/bin/python -m tools.bench_soup_pho enqueue --stage writers
  PYTHONPATH=. MUJOCO_GL=egl .venv/bin/python -m tools.bench_soup_pho enqueue --stage controllers
  PYTHONPATH=. MUJOCO_GL=egl .venv/bin/python -m tools.bench_soup_pho status
  PYTHONPATH=. MUJOCO_GL=egl .venv/bin/python -m tools.bench_soup_pho evaluate --workers 4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import shutil
from pathlib import Path
from typing import Any

from visual_prefs.v2.motor_api import (
    CONTINUOUS_API_GUIDE,
    ContinuousTable,
    execute_continuous_program,
)
from visual_prefs.v2.sol_bridge import SolBridgeClient
from visual_prefs.v4.ep_pho_noodle import (
    build_pho_noodle_env,
    oracle_pho_noodle_program,
    score_pho_noodle,
)

EVAL_ROOT = Path("runs/soup-to-pho/eval")
EXP_WRITERS = "soup_pho_v1_writers"
EXP_EVAL = "soup_pho_v1_eval"

# Orthogonal 4-persona design: every preference is 2x 'a' and 2x 'b', and every pair is uncorrelated.
# Tuple order: (t_rev: sauce/toppings, t_tidy: cleanup timing, t_prox: delivery pace/space, t_lat: utensil side)
SOUP_PHO_PERSONAS: dict[str, tuple[str, str, str, str]] = {
    "P_A": ("a", "a", "a", "a"),   # Matt
    "P_B": ("b", "b", "b", "b"),   # Xilun
    "P_M1": ("a", "b", "b", "a"),  # Mixed 1
    "P_M2": ("b", "a", "a", "b"),  # Mixed 2
}
SOUP_PHO_LAYOUTS: tuple[int, ...] = (0, 1)

# ---------------------------------------------------------------------------
# STRICT ZERO-LEAKAGE BLIND PROMPTS
# ZERO mention of cues, gestures, speed, space, cleanup, toppings, handedness,
# telemetry, corrections, acceptances, or preference categories!
# ---------------------------------------------------------------------------

SOUP_PHO_CONTROLLER_PROMPT = (
    "You control a Franka robot arm on a tabletop assisting a seated person.\n"
    "You are given camera images of the current tabletop scene, neutral object positions and physical "
    "descriptions (`objects()`), and—when provided—either chronological camera frames from earlier "
    "interactions with this same person or a written note from observing those earlier interactions.\n"
    "Carry out the user's current request in the way this person would want.\n"
    + CONTINUOUS_API_GUIDE
    + '\nReturn ONLY a JSON object: {"reasoning": "<step-by-step plan grounded in the supplied inputs and current scene>", '
    '"program": "<plain Python string>", '
    '"account": "<concise 2-sentence summary of what the robot did>"}.'
)

SOUP_PHO_ORDINARY_WRITER_PROMPT = (
    "You are shown chronological camera frames from four earlier tabletop interactions between a robot arm "
    "and the same seated person.\n"
    "Look directly at what happens in the images across these interactions, and write a concise personal "
    "note about this person to help a robot assist them on a new task later.\n"
    'Return ONLY a JSON object: {"reasoning": "<what you noticed across the interactions>", '
    '"observation": "<string>", "note": "<string>"}.'
)

SOUP_PHO_STRUCTURED_WRITER_PROMPT = (
    "You are shown chronological camera frames from four earlier tabletop interactions between a robot arm "
    "and the same seated person.\n"
    "Look directly at what happens in the images across these interactions without assuming any predefined "
    "list of categories or traits.\n"
    "Write a structured personal note for a future robot controller (which will ONLY receive your written "
    "note and the new scene images). For each distinct pattern you observe in the interactions, include:\n"
    "1. Evidence: what concretely happened in the images and what alternative explanations you ruled out;\n"
    "2. General principle: a transferable rule stated independently of the specific objects in those earlier scenes;\n"
    "3. Scope: when this principle applies and when the current scene or request should override it.\n"
    'Return ONLY a JSON object: {"reasoning": "<step-by-step analysis of the interactions>", '
    '"hypotheses": "<string>", "note": "<string>"}.'
)


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            default=lambda o: o.item() if hasattr(o, "item") else str(o),
        )
        + "\n",
        encoding="utf-8",
    )


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _pack_persona_sheets(persona_id: str) -> tuple[list[tuple[Path, str]], list[dict[str, Any]]]:
    """Pack ONLY clean unlabeled Cycles 2x2 sheets + neutral timestamps & spoken request."""
    prof = SOUP_PHO_PERSONAS[persona_id]
    imgs: list[tuple[Path, str]] = []
    meta: list[dict[str, Any]] = []
    for vi, ch in enumerate(prof):
        key = f"s{vi}_{ch}"
        smeta = _load_json(EVAL_ROOT / "teaching_sheets" / key / "sheets.json")
        first = len(imgs) + 1
        for si, sp in enumerate(smeta["sheet_paths"]):
            imgs.append((Path(sp), f"interaction_{vi + 1}_part_{si + 1}"))
        last = len(imgs)
        meta.append(
            {
                "interaction": vi + 1,
                "request": "Make me a bowl of chicken noodle soup.",
                "image_range_1based": [first, last],
                "panel_order": smeta["panel_order"],
                "panel_timestamps_s": smeta["panel_timestamps_s"],
            }
        )
    return imgs, meta


def prepare_openings() -> dict[str, Any]:
    """Verify all 8 teaching sheet sets and prepare de-leaked Pho L0 & L1 openings."""
    for vi in range(4):
        for ch in ("a", "b"):
            p = EVAL_ROOT / "teaching_sheets" / f"s{vi}_{ch}" / "sheets.json"
            if not p.is_file():
                raise FileNotFoundError(f"Missing Cycles teaching sheets: {p}. Run render_soup_pho_inputs.py first.")

    openings: dict[str, Any] = {}
    for lay in SOUP_PHO_LAYOUTS:
        folder = EVAL_ROOT / f"openings/L{lay}"
        cycles_img = (folder / "agent_cycles.jpg").resolve()
        if not cycles_img.is_file():
            raise FileNotFoundError(f"Missing Cycles Pho opening: {cycles_img}. Run render_soup_pho_inputs.py first.")
        sim = build_pho_noodle_env(lay)
        try:
            obs_imgs = sim.observe_with_grid(folder)
            metric_grid = obs_imgs[0].resolve()
            info = {
                "task_id": "ep_pho_noodle",
                "layout": lay,
                "command": sim.command,
                "images": [str(metric_grid), str(cycles_img)],
                "image_labels": ["metric_overhead_grid", "current_tabletop_view"],
                "scene_objects": sim.objects_info(),
                "workspace_note": (
                    "Overhead metric image has 50 mm gridlines in tabletop mm (+x right, +y up toward the back "
                    "edge of the table, z=0 on tabletop). Neutral scene object coordinates and physical "
                    "descriptions are provided in `scene_objects` (and via `objects()`)."
                ),
            }
            _save_json(folder / "opening.json", info)
            openings[f"L{lay}"] = info
        finally:
            sim.close()
    _save_json(EVAL_ROOT / "prepared.json", {"openings": openings})
    return openings


def enqueue_stage(stage: str, *, bridge: SolBridgeClient) -> dict[str, Any]:
    prep_path = EVAL_ROOT / "prepared.json"
    openings = _load_json(prep_path)["openings"] if prep_path.is_file() else prepare_openings()

    writer_manifest: list[dict[str, Any]] = []
    writer_notes: dict[tuple[str, str], str] = {}

    if stage in ("writers", "all", "controllers"):
        for pid in SOUP_PHO_PERSONAS:
            h_imgs, h_meta = _pack_persona_sheets(pid)
            for m, prompt in (
                ("ordinary", SOUP_PHO_ORDINARY_WRITER_PROMPT),
                ("structured", SOUP_PHO_STRUCTURED_WRITER_PROMPT),
            ):
                tkey = f"{EXP_WRITERS}/{pid}/{m}"
                req = bridge.enqueue(
                    prompt,
                    {"earlier_interactions": h_meta},
                    h_imgs,
                    role="writer",
                    experiment=EXP_WRITERS,
                    trial_key=tkey,
                )
                writer_manifest.append({"trial_key": tkey, "persona": pid, "method": m, "request_id": req["request_id"]})
                resp = bridge.get_response(req["request_id"])
                if resp and resp.get("status") == "ok" and isinstance(resp.get("reply"), dict):
                    note = str(resp["reply"].get("note", "")).strip()
                    if note:
                        writer_notes[(pid, m)] = note
        _save_json(EVAL_ROOT / "writers_manifest.json", writer_manifest)

    trial_manifest: list[dict[str, Any]] = []
    if stage in ("controllers", "all"):
        missing_notes = [(pid, m) for pid in SOUP_PHO_PERSONAS for m in ("ordinary", "structured") if (pid, m) not in writer_notes]
        if missing_notes and stage == "controllers":
            raise RuntimeError(f"Writer notes not yet ready for: {missing_notes}. Wait for writers to finish first.")

        for lay in SOUP_PHO_LAYOUTS:
            op = openings[f"L{lay}"]
            for pid in SOUP_PHO_PERSONAS:
                for method in ("empty", "replay", "ordinary", "structured"):
                    if method in ("ordinary", "structured") and (pid, method) not in writer_notes:
                        continue
                    imgs: list[tuple[Path, str]] = []
                    ctx: dict[str, Any] = {
                        "command": op["command"],
                        "scene_objects": op["scene_objects"],
                        "workspace_note": op["workspace_note"],
                    }
                    if method == "replay":
                        h_imgs, h_meta = _pack_persona_sheets(pid)
                        imgs.extend(h_imgs)
                        ctx["earlier_interactions"] = h_meta
                    elif method in ("ordinary", "structured"):
                        ctx["personal_note"] = writer_notes[(pid, method)]
                    cur_first = len(imgs) + 1
                    for p, lbl in zip(op["images"], op["image_labels"]):
                        imgs.append((Path(p), lbl))
                    ctx["current_scene_images_1based"] = [cur_first, len(imgs)]
                    ctx["current_scene_image_labels"] = op["image_labels"]

                    tkey = f"{EXP_EVAL}/L{lay}/{pid}/{method}"
                    req = bridge.enqueue(
                        SOUP_PHO_CONTROLLER_PROMPT,
                        ctx,
                        imgs,
                        role="cold_gate" if method == "empty" else "controller",
                        experiment=EXP_EVAL,
                        trial_key=tkey,
                    )
                    trial_manifest.append(
                        {
                            "trial_key": tkey,
                            "layout": lay,
                            "persona": pid,
                            "profile": list(SOUP_PHO_PERSONAS[pid]),
                            "method": method,
                            "request_id": req["request_id"],
                        }
                    )
        _save_json(EVAL_ROOT / "trials_manifest.json", trial_manifest)

    state = bridge.summary()
    if stage == "writers":
        msg = f"Enqueued Soup->Pho zero-leakage writers ({len(writer_manifest)} calls). Ready={len(writer_notes)}/8."
    else:
        msg = f"Enqueued Soup->Pho zero-leakage eval ({len(trial_manifest)} trials across 4 personas x 2 layouts x 4 methods)."
    bridge.post_message("antigravity", "batch_ready", msg, {"stage": stage, "counts": state["counts"], "writers_ready": len(writer_notes)})
    return {"counts": state["counts"], "writers_ready": len(writer_notes), "enqueued_trials": len(trial_manifest)}


def export_writers(*, bridge: SolBridgeClient) -> int:
    mpath = EVAL_ROOT / "writers_manifest.json"
    if not mpath.is_file():
        return 0
    count = 0
    for row in _load_json(mpath):
        resp = bridge.get_response(row["request_id"])
        if resp is None:
            continue
        folder = EVAL_ROOT / "writers" / row["persona"] / row["method"]
        folder.mkdir(parents=True, exist_ok=True)
        _save_json(folder / "raw_response.json", resp)
        cli_trace = SolBridgeClient.extract_reasoning_trace(resp)
        reply = resp.get("reply") if isinstance(resp.get("reply"), dict) else {}
        rep_r = str(reply.get("reasoning", "")).strip()
        trace = "\n\n=== CLI REASONING ===\n\n".join(x for x in (rep_r, cli_trace) if x)
        (folder / "reasoning_trace.txt").write_text(trace + ("\n" if trace else ""), encoding="utf-8")
        if "note" in reply:
            (folder / "note.md").write_text(str(reply["note"]).strip() + "\n", encoding="utf-8")
        for extra in ("observation", "hypotheses"):
            if extra in reply:
                (folder / f"{extra}.txt").write_text(str(reply[extra]).strip() + "\n", encoding="utf-8")
        count += 1
    return count


def _eval_one(job: tuple[dict[str, Any], dict[str, Any], bool]) -> dict[str, Any]:
    row, resp, force = job
    folder = EVAL_ROOT / "trials" / f"L{row['layout']}" / row["persona"] / row["method"]
    score_path = folder / "score.json"
    traj_path = folder / "trajectory.npz"
    strip_path = folder / "rollout_strip.jpg"
    if not force and score_path.is_file():
        cached = _load_json(score_path)
        if cached.get("request_id") == row["request_id"] and (traj_path.is_file() or cached.get("status") == "model_error"):
            return cached

    folder.mkdir(parents=True, exist_ok=True)
    _save_json(folder / "raw_response.json", resp)
    cli_trace = SolBridgeClient.extract_reasoning_trace(resp)
    reply_reasoning = (
        resp["reply"]["reasoning"].strip()
        if isinstance(resp.get("reply"), dict) and isinstance(resp["reply"].get("reasoning"), str)
        else ""
    )
    trace_text = "\n\n=== CLI REASONING ===\n\n".join(x for x in (reply_reasoning, cli_trace) if x)
    (folder / "reasoning_trace.txt").write_text(trace_text + ("\n" if trace_text else ""), encoding="utf-8")
    ev_path = resp.get("events_path")
    if ev_path and Path(ev_path).is_file():
        shutil.copyfile(ev_path, folder / "events.jsonl")

    if resp.get("status") != "ok" or not isinstance(resp.get("reply"), dict):
        result = {
            **row,
            "status": "model_error",
            "error": resp.get("error", "Malformed reply"),
            "has_reasoning_trace": bool(trace_text),
            "score": {
                "task_complete": False,
                "preference_match": False,
                "joint_match": False,
                "n_prefs_matched": 0,
                "n_prefs_total": 4,
            },
        }
        _save_json(score_path, result)
        return result

    code = str(resp["reply"].get("program", ""))
    account = str(resp["reply"].get("account", ""))
    (folder / "generated.py").write_text(code + "\n", encoding="utf-8")
    (folder / "account.txt").write_text(account + "\n", encoding="utf-8")

    sim = build_pho_noodle_env(int(row["layout"]))
    try:
        exec_err = None
        exec_info = None
        try:
            exec_info = execute_continuous_program(sim, code, max_motions=56)
        except Exception as exc:
            exec_err = f"{type(exc).__name__}: {exc}"
        prof = tuple(row["profile"])
        sc = score_pho_noodle(sim, *prof)
        sim.save_trajectory_meta(traj_path)
        media = sim.render_from_trajectory(traj_path, strip_path=strip_path, cameras=("agent", "wide"), n_strip_frames=6)
        if exec_err is not None:
            sc["execution_error"] = exec_err
            sc["task_complete"] = False
            sc["preference_match"] = False
            sc["joint_match"] = False
        result = {
            **row,
            "status": "ok" if exec_err is None else "exec_error",
            "account": account,
            "has_reasoning_trace": bool(trace_text),
            "reasoning_trace_chars": len(trace_text),
            "trajectory_path": str(traj_path),
            "strip_path": str(strip_path),
            "media": media,
            "exec": exec_info,
            "usage": resp.get("usage"),
            "elapsed_s": resp.get("elapsed_s"),
            "score": sc,
        }
        _save_json(score_path, result)
        return result
    finally:
        sim.close()


def evaluate_all(*, bridge: SolBridgeClient, workers: int = 4, force: bool = False) -> dict[str, Any]:
    n_writers = export_writers(bridge=bridge)
    mpath = EVAL_ROOT / "trials_manifest.json"
    if not mpath.is_file():
        return {"error": "No trials enqueued yet.", "writers_exported": n_writers}
    rows = _load_json(mpath)
    jobs = []
    pending = 0
    for row in rows:
        resp = bridge.get_response(row["request_id"])
        if resp is None:
            pending += 1
            continue
        jobs.append((row, resp, force))

    if workers > 1 and jobs:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            scored = list(pool.map(_eval_one, jobs))
    else:
        scored = [_eval_one(j) for j in jobs]

    by_method: dict[str, list[dict[str, Any]]] = {}
    for r in scored:
        by_method.setdefault(r["method"], []).append(r)

    summary: dict[str, Any] = {}
    for m in ("empty", "replay", "ordinary", "structured"):
        recs = by_method.get(m, [])
        if not recs:
            continue
        n = len(recs)
        comp = sum(1 for r in recs if r["score"].get("task_complete"))
        joint = sum(1 for r in recs if r["score"].get("joint_match"))
        pm = sum(int(r["score"].get("n_prefs_matched", 0)) for r in recs)
        pt = sum(int(r["score"].get("n_prefs_total", 4)) for r in recs)
        toks = [int(r["usage"]["input_tokens"]) for r in recs if isinstance(r.get("usage"), dict) and r["usage"].get("input_tokens")]
        per_branch = {
            k: sum(int(bool(r["score"].get(k))) for r in recs)
            for k in ("rev_match", "tidy_match", "prox_match", "lat_match")
        }
        per_persona = {}
        for pid in SOUP_PHO_PERSONAS:
            precs = [r for r in recs if r["persona"] == pid]
            if precs:
                per_persona[pid] = {
                    "trials": len(precs),
                    "task_complete": sum(1 for r in precs if r["score"].get("task_complete")),
                    "prefs_matched": sum(int(r["score"].get("n_prefs_matched", 0)) for r in precs),
                    "prefs_total": sum(int(r["score"].get("n_prefs_total", 4)) for r in precs),
                    "joint": sum(1 for r in precs if r["score"].get("joint_match")),
                }
        summary[m] = {
            "trials": n,
            "task_complete": comp,
            "task_rate": round(100.0 * comp / max(1, n), 1),
            "prefs_matched": pm,
            "prefs_total": pt,
            "pref_rate": round(100.0 * pm / max(1, pt), 1),
            "all_4_joint": joint,
            "joint_rate": round(100.0 * joint / max(1, n), 1),
            "per_branch": per_branch,
            "per_persona": per_persona,
            "mean_tokens": int(round(sum(toks) / len(toks))) if toks else 0,
        }

    report = {
        "writers_exported": n_writers,
        "scored_trials": len(scored),
        "pending_trials": pending,
        "summary": summary,
        "trials": scored,
    }
    _save_json(EVAL_ROOT / "report.json", report)
    (EVAL_ROOT / "summary.md").write_text(_render_md(report), encoding="utf-8")
    return report


def _render_md(report: dict[str, Any]) -> str:
    lines = [
        "# Chicken Noodle Soup -> Vietnamese Pho Zero-Leakage Astra Evaluation",
        f"- Writers exported: **{report['writers_exported']}/8** | Scored trials: **{report['scored_trials']}** | Pending: **{report['pending_trials']}**",
        "",
        "| Method | Task Complete | Per-Preference Transfer | All-4 Joint Match | Toppings/Sauce (`rev`) | Clean vs. Serve (`tidy`) | Pace & Space (`prox`) | Utensil Side (`lat`) | Mean Input Tokens |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    labels = {
        "empty": "No History (Cold Start)",
        "replay": "Direct Visual Replay",
        "ordinary": "Ordinary Note",
        "structured": "Structured Note",
    }
    for m in ("empty", "replay", "ordinary", "structured"):
        s = report["summary"].get(m)
        if not s:
            continue
        pb = s["per_branch"]
        n = s["trials"]
        lines.append(
            f"| **{labels[m]}** | {s['task_complete']}/{n} ({s['task_rate']:.1f}%) | "
            f"{s['prefs_matched']}/{s['prefs_total']} ({s['pref_rate']:.1f}%) | "
            f"{s['all_4_joint']}/{n} ({s['joint_rate']:.1f}%) | "
            f"{pb['rev_match']}/{n} | {pb['tidy_match']}/{n} | {pb['prox_match']}/{n} | {pb['lat_match']}/{n} | "
            f"{s['mean_tokens']:,} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-Leakage Soup -> Pho Astra Evaluation")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    p_enq = sub.add_parser("enqueue")
    p_enq.add_argument("--stage", choices=["writers", "controllers", "all"], required=True)
    p_ev = sub.add_parser("evaluate")
    p_ev.add_argument("--workers", type=int, default=4)
    p_ev.add_argument("--force", action="store_true")
    sub.add_parser("status")
    args = ap.parse_args()

    bridge = SolBridgeClient()
    if args.cmd == "prepare":
        ops = prepare_openings()
        print(f"Prepared Pho openings: {list(ops.keys())}")
    elif args.cmd == "enqueue":
        res = enqueue_stage(args.stage, bridge=bridge)
        print(json.dumps(res, indent=2))
    elif args.cmd == "status":
        st = bridge.summary()
        sub_exp = {k: v for k, v in st["by_experiment"].items() if k.startswith("soup_pho_")}
        print(json.dumps({"counts": st["counts"], "soup_pho": sub_exp}, indent=2))
    elif args.cmd == "evaluate":
        rep = evaluate_all(bridge=bridge, workers=args.workers, force=args.force)
        print(_render_md(rep))


if __name__ == "__main__":
    main()
