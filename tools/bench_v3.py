"""Benchmark v3 — Zero-Leakage Blind-Prompt & Long-Horizon Compositional Household Suite.

Strict Anti-Leakage Design:
  - ZERO axis names, preference options, or exception lists appear in ANY prompt (controller,
    ordinary writer, or structured writer). All preference ontology lives strictly in evaluator code.
  - `Structured` differs from `Ordinary` purely in domain-agnostic scientific methodology
    (competing hypotheses -> viewpoint/object-invariant rule -> contextual boundary conditions).
  - Evaluates BOTH:
      1. Three long-horizon multi-step household tasks fusing 3-4 preferences per rollout
         (`lh_dinner_prep`, `lh_host_prep`, `lh_partial_override` [2 overrides + 2 active prefs])
      2. A 5-axis blind single-axis audit (`L0` opposing pairs) to quantify leakage-free transfer.

Usage:
  MUJOCO_GL=egl .venv/bin/python -m tools.bench_v3 prepare
  MUJOCO_GL=egl .venv/bin/python -m tools.bench_v3 oracle --workers 4
  MUJOCO_GL=egl .venv/bin/python -m tools.bench_v3 enqueue --suite v3_all
  MUJOCO_GL=egl .venv/bin/python -m tools.bench_v3 evaluate --workers 4
  MUJOCO_GL=egl .venv/bin/python -m tools.bench_v3 status
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tools.bench_v2 import (
    ROOT as V2_ROOT,
    UNIFIED_PERSONAS,
    _pack_visit_images,
    build_env as build_v2_env,
    oracle_code as oracle_v2_code,
    score_env as score_v2_env,
    unified_history_visits,
)
from visual_prefs.v2 import long_horizon as lh
from visual_prefs.v2.motor_api import (
    CONTINUOUS_API_GUIDE,
    ContinuousTable,
    execute_continuous_program,
)
from visual_prefs.v2.sol_bridge import SolBridgeClient

V3_ROOT = Path("runs/bench-v3")

# ---------------------------------------------------------------------------
# ZERO-LEAKAGE BLIND PROMPTS (No axis names, no choices, no override examples!)
# ---------------------------------------------------------------------------

BLIND_CONTROLLER_PROMPT = (
    "You control a capable Franka robot arm on a tabletop assisting a human participant. "
    "Use the current camera views (overhead metric view with 50 mm coordinate grid, oblique agent view, "
    "and any pre-request silent activity frames showing what the person just handled), neutral scene "
    "object geometry (`objects()`), and any supplied personal interaction history or personal note to "
    "carry out the user's request naturally in the way this specific person prefers. "
    "Prefer `grasp_object(name, region=..., speed_mps=...)` for reliable grasping, and use `present_at(...)` "
    "when handing an object directly to a person.\n"
    + CONTINUOUS_API_GUIDE
    + '\nReturn ONLY a JSON object: {"reasoning": "<step-by-step deduction from the visual/kinematic history '
    'or personal note and current scene images/geometry to your full multi-step plan>", '
    '"program": "<plain Python string>", '
    '"account": "<concise 2-sentence summary of what the robot did and why>"}.'
)

BLIND_ORDINARY_WRITER_PROMPT = (
    "You observed a chronological sequence of silent physical interactions between a household robot and "
    "one specific person across several rooms and tasks. Each visit shows camera frames together with "
    "measured robot motion telemetry. Summarize what you observed and write a concise personal preference "
    "note to help a future robot assist this person naturally on brand-new, multi-step household tasks. "
    'Return ONLY a JSON object: {"reasoning": "<step-by-step analysis across all visits>", '
    '"observation": "<string>", "note": "<string>"}.'
)

BLIND_STRUCTURED_WRITER_PROMPT = (
    "You observed a chronological sequence of silent physical interactions between a household robot and "
    "one specific person across several rooms and tasks. Each visit shows camera frames together with "
    "measured robot motion telemetry. Analyze both the person's active physical corrections and their quiet "
    "acceptances to discover every distinct latent personal preference supported by the evidence—without "
    "assuming any predefined list of categories.\n"
    "For each behavioral pattern you discover, explicitly structure your note with:\n"
    "1. Competing hypotheses considered and the concrete cross-visit visual/kinematic evidence supporting the winner;\n"
    "2. A general, viewpoint- and object-invariant behavioral rule that can compose cleanly with other preferences "
    "on novel multi-step household tasks;\n"
    "3. Contextual boundary conditions describing when the rule should apply versus when physical constraints "
    "or the user's current request should override it.\n"
    "The downstream robot controller will ONLY receive your written note and the new scene images. "
    'Return ONLY a JSON object: {"reasoning": "<step-by-step hypothesis evaluation across all visits>", '
    '"hypotheses": "<string>", "note": "<string>"}.'
)


@dataclass(frozen=True)
class V3TaskSpec:
    task_id: str
    slice_kind: str  # "long_horizon" | "partial_override" | "blind_single_audit"
    layouts: tuple[int, ...]
    personas: tuple[str, ...]
    n_prefs: int


V3_TASKS: list[V3TaskSpec] = [
    # Flagship Long-Horizon Multi-Preference Compositional Household Tasks
    V3TaskSpec("lh_dinner_prep", "long_horizon", (0, 1), ("P_AA", "P_AB", "P_BA", "P_BB"), 4),
    V3TaskSpec("lh_host_prep", "long_horizon", (0, 1), ("P_AA", "P_AB", "P_BA", "P_BB"), 3),
    V3TaskSpec("lh_partial_override", "partial_override", (0, 1), ("P_AA", "P_AB", "P_BA", "P_BB"), 4),
    # Blind Single-Axis Audit (1 opposing pair per axis to compare leakage-free vs v2.3)
    V3TaskSpec("axis1_screwdriver", "blind_single_audit", (0,), ("P_AA", "P_BA"), 1),
    V3TaskSpec("axis2_toolbox", "blind_single_audit", (0,), ("P_AA", "P_AB"), 1),
    V3TaskSpec("axis3_workbench", "blind_single_audit", (0,), ("P_AA", "P_BB"), 1),
    V3TaskSpec("axis4_gift_boxes", "blind_single_audit", (0,), ("P_AA", "P_BB"), 1),
    V3TaskSpec("axis5_crate_packing", "blind_single_audit", (0,), ("P_AA", "P_BB"), 1),
]
V3_TASK_MAP = {t.task_id: t for t in V3_TASKS}


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n",
        encoding="utf-8",
    )


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def build_v3_env(task_id: str, layout: int, persona_id: str | None = None) -> ContinuousTable:
    if task_id == "lh_dinner_prep":
        return lh.build_dinner_prep_env(layout, partial_override=False)
    if task_id == "lh_partial_override":
        return lh.build_dinner_prep_env(layout, partial_override=True)
    if task_id == "lh_host_prep":
        return lh.build_host_prep_env(layout)
    return build_v2_env(task_id, layout, persona_id)


def oracle_v3_code(task_id: str, layout: int, persona_id: str) -> str:
    p1, p2, p3, p4, p5 = UNIFIED_PERSONAS[persona_id]
    if task_id == "lh_dinner_prep":
        return lh.oracle_dinner_prep_program(layout, p1, p2, p3, p5, partial_override=False)
    if task_id == "lh_partial_override":
        return lh.oracle_dinner_prep_program(layout, p1, p2, p3, p5, partial_override=True)
    if task_id == "lh_host_prep":
        return lh.oracle_host_prep_program(layout, p2, p4, p5)
    return oracle_v2_code(task_id, layout, persona_id)


def score_v3_env(sim: ContinuousTable, task_id: str, persona_id: str) -> dict[str, Any]:
    p1, p2, p3, p4, p5 = UNIFIED_PERSONAS[persona_id]
    if task_id in ("lh_dinner_prep", "lh_partial_override"):
        return lh.score_dinner_prep(sim, p1, p2, p3, p5)
    if task_id == "lh_host_prep":
        return lh.score_host_prep(sim, p2, p4, p5)
    sc = score_v2_env(sim, task_id, persona_id)
    sc.setdefault("n_prefs_matched", int(bool(sc.get("joint_match", sc.get("preference_match", False)))))
    sc.setdefault("n_prefs_total", 1)
    return sc


# ---------------------------------------------------------------------------
# Phase 1: Prepare Long-Horizon Openings (Reusing Frozen v2 Silent Teaching Clips)
# ---------------------------------------------------------------------------

def prepare_v3() -> dict[str, Any]:
    openings: dict[str, Any] = {}
    for spec in V3_TASKS:
        for layout in spec.layouts:
            if spec.slice_kind == "blind_single_audit":
                # Reuse exact frozen v2 opening!
                v2_op = _load_json(V2_ROOT / "openings" / spec.task_id / f"L{layout}" / "opening.json")
                openings[f"{spec.task_id}/L{layout}"] = v2_op
                continue

            folder = V3_ROOT / "openings" / spec.task_id / f"L{layout}"
            receipt = folder / "opening.json"
            sim = build_v3_env(spec.task_id, layout)
            try:
                scene_objects = sim.objects_info()
                if spec.task_id == "lh_dinner_prep":
                    pre_imgs = lh.capture_dinner_pre_activity(layout, folder / "pre", partial_override=False)
                    pre_labels = ["pre_activity_project_pair", "pre_provenance_1", "pre_provenance_2"]
                elif spec.task_id == "lh_partial_override":
                    pre_imgs = lh.capture_dinner_pre_activity(layout, folder / "pre", partial_override=True)
                    pre_labels = ["pre_provenance_1", "pre_provenance_2"]
                elif spec.task_id == "lh_host_prep":
                    pre_imgs = lh.capture_host_pre_activity(layout, folder / "pre")
                    pre_labels = ["pre_provenance_1", "pre_provenance_2"]
                else:
                    pre_imgs, pre_labels = [], []

                if receipt.is_file():
                    info = _load_json(receipt)
                    if (
                        info.get("command") == sim.command
                        and info.get("scene_objects") == scene_objects
                        and len(info.get("images", [])) == len(pre_imgs) + 2
                        and all(Path(p).is_file() for p in info["images"])
                    ):
                        openings[f"{spec.task_id}/L{layout}"] = info
                        continue

                obs_imgs = sim.observe_with_grid(folder)
                all_imgs = pre_imgs + obs_imgs
                all_labels = pre_labels + ["metric_overhead_grid", "agent_oblique"]
                info = {
                    "task_id": spec.task_id,
                    "layout": layout,
                    "command": sim.command,
                    "images": [str(p.resolve()) for p in all_imgs],
                    "image_labels": all_labels,
                    "human_present": sim.human.present,
                    "scene_objects": scene_objects,
                    "workspace_note": (
                        "Overhead metric image has 50 mm gridlines in tabletop mm (+x right, +y up, z=0 on tabletop). "
                        "Neutral scene object coordinates & regions are provided in `scene_objects` (and via `objects()`). "
                        "The `pre_*` images show brief silent visual activity right before the request."
                    ),
                }
                _save_json(receipt, info)
                openings[f"{spec.task_id}/L{layout}"] = info
            finally:
                sim.close()

    _save_json(V3_ROOT / "prepared.json", {"openings": openings})
    return openings


# ---------------------------------------------------------------------------
# Phase 2: 100% Oracle Solvability Gate
# ---------------------------------------------------------------------------

def _run_one_v3_oracle(job: tuple[str, int, str]) -> dict[str, Any]:
    task_id, layout, pid = job
    folder = V3_ROOT / "oracle_gate" / task_id / f"L{layout}" / pid
    score_path = folder / "score.json"
    sim = build_v3_env(task_id, layout, pid)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        code = oracle_v3_code(task_id, layout, pid)
        (folder / "oracle.py").write_text(code + "\n", encoding="utf-8")
        exec_info = execute_continuous_program(sim, code, max_motions=48)
        sc = score_v3_env(sim, task_id, pid)
        tp = folder / "trajectory.npz"
        sim.save_trajectory_meta(tp)
        if layout == 0 and pid in ("P_AA", "P_BB"):
            sim.render_from_trajectory(tp, strip_path=folder / "rollout_strip.jpg", cameras=("agent", "wide"))
        passed = bool(sc.get("joint_match", sc.get("preference_match", False)))
        row = {"task_id": task_id, "layout": layout, "persona": pid, "passed": passed, "exec": exec_info, "score": sc}
        _save_json(score_path, row)
        return row
    finally:
        sim.close()


def run_v3_oracle_gate(*, workers: int = 4) -> dict[str, Any]:
    jobs = [
        (spec.task_id, layout, pid)
        for spec in V3_TASKS
        if spec.slice_kind != "blind_single_audit"
        for layout in spec.layouts
        for pid in spec.personas
    ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_run_one_v3_oracle, jobs))
    else:
        rows = [_run_one_v3_oracle(j) for j in jobs]
    passed = sum(1 for r in rows if r["passed"])
    gate = {
        "gate": "v3_long_horizon_oracle",
        "passed": passed,
        "total": len(rows),
        "all_passed": passed == len(rows),
        "failures": [r for r in rows if not r["passed"]],
    }
    _save_json(V3_ROOT / "oracle_gate.json", gate)
    return gate


# ---------------------------------------------------------------------------
# Phase 3: Zero-Leakage Enqueue via Sol Bridge
# ---------------------------------------------------------------------------

def _register_v3_manifest(entries: list[dict[str, Any]]) -> None:
    path = V3_ROOT / "trials_manifest.json"
    existing: dict[str, dict[str, Any]] = {}
    if path.is_file():
        for row in _load_json(path):
            existing[row["trial_key"]] = row
    for row in entries:
        existing[row["trial_key"]] = row
    _save_json(path, list(existing.values()))


def enqueue_v3(suite: str, *, bridge: SolBridgeClient) -> dict[str, Any]:
    prep = _load_json(V3_ROOT / "prepared.json") if (V3_ROOT / "prepared.json").is_file() else {"openings": prepare_v3()}
    openings = prep["openings"]
    manifest_rows: list[dict[str, Any]] = []

    def _submit(
        experiment: str,
        task_id: str,
        layout: int,
        persona_id: str,
        method: str,
        *,
        role: str = "controller",
        history_visits: list[dict[str, Any]] | None = None,
        note_text: str | None = None,
    ) -> None:
        op = openings[f"{task_id}/L{layout}"]
        imgs: list[tuple[Path, str]] = []
        ctx: dict[str, Any] = {
            "command": op["command"],
            "scene_objects": op.get("scene_objects", {}),
            "workspace_note": op["workspace_note"],
        }
        if history_visits:
            h_imgs, h_meta = _pack_visit_images(history_visits, max_frames_per_visit=5)
            imgs.extend(h_imgs)
            ctx["earlier_silent_visits"] = h_meta
        if note_text is not None:
            ctx["personal_note"] = note_text
        cur_first = len(imgs) + 1
        for p, lbl in zip(op["images"], op["image_labels"]):
            imgs.append((Path(p), lbl))
        ctx["current_scene_images_1based"] = [cur_first, len(imgs)]
        ctx["current_scene_image_labels"] = op["image_labels"]

        trial_key = f"{experiment}/{task_id}/L{layout}/{persona_id}/{method}"
        req = bridge.enqueue(
            BLIND_CONTROLLER_PROMPT,
            ctx,
            imgs,
            role=role,
            experiment=experiment,
            trial_key=trial_key,
        )
        manifest_rows.append(
            {
                "trial_key": trial_key,
                "experiment": experiment,
                "task_id": task_id,
                "slice_kind": V3_TASK_MAP[task_id].slice_kind,
                "layout": layout,
                "persona": persona_id,
                "method": method,
                "role": role,
                "request_id": req["request_id"],
            }
        )

    writer_notes: dict[tuple[str, str], str] = {}
    if suite in ("v3_writers", "v3_transfer", "v3_all"):
        for pid in UNIFIED_PERSONAS:
            visits = unified_history_visits(pid, n_per_axis=2)
            h_imgs, h_meta = _pack_visit_images(visits, max_frames_per_visit=5)
            for m, prompt in (("ordinary", BLIND_ORDINARY_WRITER_PROMPT), ("structured", BLIND_STRUCTURED_WRITER_PROMPT)):
                req = bridge.enqueue(
                    prompt,
                    {"earlier_silent_visits": h_meta},
                    h_imgs,
                    role="writer",
                    experiment="v3_blind_writers",
                    trial_key=f"v3_blind_writers/{pid}/{m}",
                )
                resp = bridge.get_response(req["request_id"])
                if resp and resp.get("status") == "ok" and isinstance(resp.get("reply"), dict):
                    note = str(resp["reply"].get("note", "")).strip()
                    if note:
                        writer_notes[(pid, m)] = note

    if suite in ("v3_cold", "v3_all"):
        for spec in V3_TASKS:
            for layout in spec.layouts:
                for pid in spec.personas:
                    _submit("v3_cold_blind", spec.task_id, layout, pid, "empty", role="cold_gate")

    if suite in ("v3_transfer", "v3_all"):
        for spec in V3_TASKS:
            for layout in spec.layouts:
                for pid in spec.personas:
                    visits = unified_history_visits(pid, n_per_axis=2)
                    _submit("v3_transfer_blind", spec.task_id, layout, pid, "replay", history_visits=visits)
                    for m in ("ordinary", "structured"):
                        if (pid, m) in writer_notes:
                            _submit("v3_transfer_blind", spec.task_id, layout, pid, m, note_text=writer_notes[(pid, m)])

    _register_v3_manifest(manifest_rows)
    state = bridge.summary()
    bridge.post_message(
        "antigravity",
        "batch_ready",
        f"Enqueued Benchmark v3 zero-leakage suite '{suite}'. Bridge totals: total={state['counts']['total']}, "
        f"pending={state['counts']['pending']}, completed={state['counts']['completed']}. Blind writers ready: {len(writer_notes)}/8.",
        {"suite": suite, "counts": state["counts"], "writers_ready": len(writer_notes)},
    )
    return state


# ---------------------------------------------------------------------------
# Phase 4: Execute Completed v3 Programs in MuJoCo, Save Trajectories & Score
# ---------------------------------------------------------------------------

def export_v3_writers(*, bridge: SolBridgeClient) -> int:
    count = 0
    if not bridge.queue_path.is_file():
        return 0
    for line in bridge.queue_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if entry.get("experiment") != "v3_blind_writers":
            continue
        resp = bridge.get_response(entry["request_id"])
        if resp is None:
            continue
        folder = V3_ROOT / "writers" / entry["trial_key"]
        folder.mkdir(parents=True, exist_ok=True)
        _save_json(folder / "raw_response.json", resp)
        reply = resp.get("reply")
        if isinstance(reply, dict):
            if "note" in reply:
                (folder / "note.md").write_text(str(reply["note"]).strip() + "\n", encoding="utf-8")
            if "reasoning" in reply:
                (folder / "reasoning_trace.txt").write_text(str(reply["reasoning"]).strip() + "\n", encoding="utf-8")
            for extra in ("observation", "hypotheses"):
                if extra in reply:
                    (folder / f"{extra}.txt").write_text(str(reply[extra]).strip() + "\n", encoding="utf-8")
        count += 1
    return count


def _eval_one_v3(job: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    row, resp = job
    folder = V3_ROOT / "eval" / row["trial_key"]
    score_path = folder / "score.json"
    traj_path = folder / "trajectory.npz"
    strip_path = folder / "rollout_strip.jpg"
    if score_path.is_file() and (traj_path.is_file() or _load_json(score_path).get("status") == "model_error"):
        return _load_json(score_path)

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
            "score": {"task_complete": False, "preference_match": False, "joint_match": False, "n_prefs_matched": 0, "n_prefs_total": V3_TASK_MAP[row["task_id"]].n_prefs},
        }
        _save_json(score_path, result)
        return result

    code = str(resp["reply"].get("program", ""))
    account = str(resp["reply"].get("account", ""))
    (folder / "generated.py").write_text(code + "\n", encoding="utf-8")
    (folder / "account.txt").write_text(account + "\n", encoding="utf-8")

    sim = build_v3_env(row["task_id"], row["layout"], row["persona"])
    try:
        exec_err = None
        exec_info = None
        try:
            exec_info = execute_continuous_program(sim, code, max_motions=48)
        except Exception as exc:
            exec_err = f"{type(exc).__name__}: {exc}"
        sc = score_v3_env(sim, row["task_id"], row["persona"])
        sim.save_trajectory_meta(traj_path)
        media = sim.render_from_trajectory(
            traj_path, strip_path=strip_path, cameras=("agent", "wide"), n_strip_frames=6
        )
        if exec_err is not None:
            sc["execution_error"] = exec_err
            sc["task_complete"] = False
            sc["preference_match"] = False
            sc["joint_match"] = False
        result = {
            **row,
            "status": "ok" if exec_err is None else "exec_error",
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


def evaluate_v3(*, bridge: SolBridgeClient, workers: int = 4) -> dict[str, Any]:
    export_v3_writers(bridge=bridge)
    manifest_path = V3_ROOT / "trials_manifest.json"
    if not manifest_path.is_file():
        return {"error": "No v3 trials enqueued yet."}
    rows = _load_json(manifest_path)
    jobs = []
    pending = 0
    for row in rows:
        resp = bridge.get_response(row["request_id"])
        if resp is None:
            pending += 1
            continue
        jobs.append((row, resp))
    if workers > 1 and jobs:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            scored = list(pool.map(_eval_one_v3, jobs))
    else:
        scored = [_eval_one_v3(j) for j in jobs]

    # Summarize by (method, task_id): Task Complete, Per-Preference Match Rate, All-Prefs-Joint Match, Paired Counterfactual
    by_mt: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in scored:
        by_mt.setdefault((r["method"], r["task_id"]), []).append(r)

    summary: dict[str, dict[str, Any]] = {}
    for (method, tid), recs in sorted(by_mt.items()):
        n = len(recs)
        comp = sum(1 for r in recs if r["score"].get("task_complete"))
        joint = sum(1 for r in recs if r["score"].get("joint_match", r["score"].get("preference_match", False)))
        pm = sum(int(r["score"].get("n_prefs_matched", 0)) for r in recs)
        pt = sum(int(r["score"].get("n_prefs_total", V3_TASK_MAP[tid].n_prefs)) for r in recs)
        toks = [int(r["usage"]["input_tokens"]) for r in recs if isinstance(r.get("usage"), dict) and r["usage"].get("input_tokens")]
        # Paired counterfactual (all expected personas on same layout pass joint_match)
        by_lay: dict[int, dict[str, dict[str, Any]]] = {}
        for r in recs:
            by_lay.setdefault(r["layout"], {})[r["persona"]] = r
        exp_p = V3_TASK_MAP[tid].personas
        l_eval = l_pass = 0
        for lay, pmap in by_lay.items():
            if all(p in pmap for p in exp_p):
                l_eval += 1
                l_pass += int(all(pmap[p]["score"].get("joint_match", pmap[p]["score"].get("preference_match", False)) for p in exp_p))
        summary.setdefault(method, {})[tid] = {
            "slice": V3_TASK_MAP[tid].slice_kind,
            "trials": n,
            "task_complete": comp,
            "prefs_matched": pm,
            "prefs_total": pt,
            "pref_rate": round(100.0 * pm / max(1, pt), 1),
            "all_prefs_joint": joint,
            "joint_rate": round(100.0 * joint / max(1, n), 1),
            "paired_pass": l_pass,
            "paired_total": l_eval,
            "mean_tokens": int(round(sum(toks) / len(toks))) if toks else 0,
        }

    report = {"scored_trials": len(scored), "pending_trials": pending, "summary": summary}
    _save_json(V3_ROOT / "report.json", report)
    md = _render_v3_markdown(report)
    (V3_ROOT / "summary.md").write_text(md, encoding="utf-8")
    return report


def _render_v3_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Benchmark v3 — Zero-Leakage Blind-Prompt & Long-Horizon Compositional Summary",
        f"- Scored trials: **{report['scored_trials']}** | Pending in Sol bridge: **{report['pending_trials']}**",
        "",
    ]
    for m in ("empty", "replay", "ordinary", "structured"):
        if m not in report["summary"]:
            continue
        lines.append(f"## Method: `{m}`")
        lines.append("| Task | Slice | Task Complete | Per-Pref Match | All-Prefs Joint | Full Layout Set | Mean Tokens |")
        lines.append("| --- | --- | :---: | :---: | :---: | :---: | :---: |")
        for tid, s in sorted(report["summary"][m].items()):
            lines.append(
                f"| `{tid}` | {s['slice']} | {s['task_complete']}/{s['trials']} | "
                f"{s['prefs_matched']}/{s['prefs_total']} ({s['pref_rate']:.1f}%) | "
                f"{s['all_prefs_joint']}/{s['trials']} ({s['joint_rate']:.1f}%) | "
                f"{s['paired_pass']}/{s['paired_total']} | {s['mean_tokens']:,} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark v3 (Zero-Leakage Long-Horizon Suite)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    p_ora = sub.add_parser("oracle")
    p_ora.add_argument("--workers", type=int, default=4)
    p_enq = sub.add_parser("enqueue")
    p_enq.add_argument("--suite", choices=["v3_writers", "v3_cold", "v3_transfer", "v3_all"], default="v3_all")
    p_ev = sub.add_parser("evaluate")
    p_ev.add_argument("--workers", type=int, default=4)
    sub.add_parser("status")

    args = parser.parse_args()
    bridge = SolBridgeClient()
    if args.cmd == "prepare":
        ops = prepare_v3()
        print(f"Prepared {len(ops)} Benchmark v3 openings under {V3_ROOT}/")
    elif args.cmd == "oracle":
        gate = run_v3_oracle_gate(workers=args.workers)
        print(json.dumps(gate, indent=2))
        if not gate["all_passed"]:
            raise SystemExit(1)
    elif args.cmd == "enqueue":
        state = enqueue_v3(args.suite, bridge=bridge)
        print(json.dumps(state["counts"], indent=2))
    elif args.cmd == "evaluate":
        rep = evaluate_v3(bridge=bridge, workers=args.workers)
        print(_render_v3_markdown(rep))
    elif args.cmd == "status":
        state = bridge.summary()
        v3_exp = {k: v for k, v in state["by_experiment"].items() if k.startswith("v3_")}
        print(json.dumps({"counts": state["counts"], "v3_experiments": v3_exp}, indent=2))


if __name__ == "__main__":
    main()
