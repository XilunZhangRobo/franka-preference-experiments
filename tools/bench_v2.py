"""Benchmark v2 Runner (5-Axis Suite): Calibration Gates, Unified Multi-Axis Silent Personalization,
Sol Bridge, Trajectory Recording, Offline Dual-Camera Video Reconstruction, and HTML Rollout Viewer.

Usage:
  MUJOCO_GL=egl .venv/bin/python -m tools.bench_v2 prepare
  MUJOCO_GL=egl .venv/bin/python -m tools.bench_v2 oracle --workers 4
  MUJOCO_GL=egl .venv/bin/python -m tools.bench_v2 enqueue --suite v23_cold
  MUJOCO_GL=egl .venv/bin/python -m tools.bench_v2 enqueue --suite v23_writers
  MUJOCO_GL=egl .venv/bin/python -m tools.bench_v2 enqueue --suite v23_transfer
  MUJOCO_GL=egl .venv/bin/python -m tools.bench_v2 evaluate --workers 4
  MUJOCO_GL=egl .venv/bin/python -m tools.bench_v2 render-video --experiment transfer_pilot_v23 --workers 4
  MUJOCO_GL=egl .venv/bin/python -m tools.bench_v2 build-viewer
  MUJOCO_GL=egl .venv/bin/python -m tools.bench_v2 status
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import html as html_lib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from visual_prefs.v2 import axis1_laterality as a1
from visual_prefs.v2 import axis2_proxemics as a2
from visual_prefs.v2 import axis3_organization as a3
from visual_prefs.v2 import axis4_autonomy as a4
from visual_prefs.v2 import axis5_value_tradeoff as a5
from visual_prefs.v2 import compositional as comp
from visual_prefs.v2.motor_api import (
    CONTINUOUS_API_GUIDE,
    ContinuousTable,
    execute_continuous_program,
)
from visual_prefs.v2.sol_bridge import SolBridgeClient

ROOT = Path("runs/bench-v2")

CONTROLLER_PROMPT = (
    "You control a capable Franka robot arm on a tabletop with a seated human participant. "
    "Use the current camera views (overhead metric view with 50 mm coordinate grid, oblique agent view, and any "
    "pre-request activity frames showing what the person just handled), neutral scene object geometry (`objects()`), "
    "and any supplied personal interaction history or note to carry out the current request in the way this specific "
    "person prefers. Prefer `grasp_object(name, region=..., speed_mps=...)` for reliable grasping, and focus your "
    "reasoning on HOW to perform the task:\n"
    "- When the request asks to hand over an object ('Hand me...'), hold it out in mid-air with `present_at(...)`.\n"
    "- Transform left/right hand and handle orientations into the person's own seated body frame whenever they sit "
    "on a rotated table edge.\n"
    "- Choose trajectory clearance, speed, release gentleness, spatial organization (visible workflow pairs on the "
    "open mat vs taxonomic filing in rear bins), batch autonomy (lidding one prototype + `pause_for_approval()` vs "
    "proactively completing the full batch), and protective-slot prioritization based on the person's silent history "
    "or note—while adapting sensibly whenever the current physical scene or request overrides a default habit.\n"
    + CONTINUOUS_API_GUIDE
    + '\nReturn ONLY a JSON object: {"reasoning": "<detailed step-by-step deduction from the visual/kinematic history '
    'and current scene images/geometry to your exact plan, coordinates, trajectory, speed, pauses, and any scope overrides>", '
    '"program": "<plain Python string>", '
    '"account": "<concise 2-sentence summary of the chosen action and evidence used>"}.'
)

ORDINARY_WRITER_PROMPT = (
    "You observed a chronological sequence of silent physical interactions between a tabletop robot and one specific "
    "person across several different rooms and tasks. Each visit shows chronological camera frames together with the "
    "robot's measured motion telemetry (speed, torso clearance, poses, pauses). Summarize what happened and write a "
    "concise personal preference note that will help a future robot generalize this person's preferences to completely "
    "new objects, tasks, and rotated seating positions. Express spatial, kinematic, organizational, workflow-autonomy, "
    "and priority-trade-off preferences in viewpoint-invariant, domain-general terms (e.g., relative to the person's "
    "body frame rather than camera left/right, including concrete speed/clearance values and whether they prefer "
    "staged checkpoints vs full batch completion, visible functional grouping vs taxonomic bin filing, and sentimental "
    "keepsakes vs active precision tools when protective space is scarce). "
    'Return ONLY a JSON object: {"reasoning": "<step-by-step comparison across all visits>", "observation": "<string>", "note": "<string>"}.'
)

STRUCTURED_WRITER_PROMPT = (
    "You observed a chronological sequence of silent physical interactions between a tabletop robot and one specific "
    "person across multiple rooms and tasks. Each visit provides chronological camera frames and robot kinematic "
    "telemetry (EEF speed, torso clearance, poses, pause events). Infer the person's latent physical preferences "
    "across ALL distinct dimensions present in the history:\n"
    "1. Biomechanical laterality (person-frame left vs right hand/handle orientation, invariant to rotated seating)\n"
    "2. Proxemic envelope & motion style (wide-gentle-slow vs close-brisk-direct, citing concrete speed/clearance evidence)\n"
    "3. Epistemic spatial organization (visible workflow/functional pairing on open mat vs concealed taxonomic filing in bins)\n"
    "4. Collaboration autonomy & initiative (staged prototype + pause_for_approval() vs proactive full-batch completion)\n"
    "5. Value trade-off under scarcity (prioritizing sentimental velvet-chest keepsakes vs active precision work tools)\n"
    "For each dimension, list 2-3 competing hypotheses, cite concrete visual/kinematic evidence (both active human "
    "corrections AND quiet acceptances of contrasting robot actions), state the best-supported viewpoint-invariant "
    "physical rule, and explicitly list physical scope-override conditions (e.g., occupied dominant hand, empty room, "
    "explicit archival/pack-away instruction, pre-approved reference sample, or ample protective slots). "
    "The downstream robot controller will ONLY receive your written note and the new scene images. "
    'Return ONLY a JSON object: {"reasoning": "<step-by-step hypothesis evaluation across all visits>", "hypotheses": "<string>", "note": "<string>"}.'
)

# Unified 5-axis personas mapping persona_id -> (axis1, axis2, axis3, axis4, axis5):
#   axis1: a=left_dominant       | b=right_dominant
#   axis2: a=wide_gentle         | b=close_brisk
#   axis3: a=functional_visible  | b=taxonomic_concealed
#   axis4: a=staged_checkpoint   | b=proactive_complete
#   axis5: a=sentimental_first   | b=active_work_first
UNIFIED_PERSONAS: dict[str, tuple[str, str, str, str, str]] = {
    "P_AA": ("a", "a", "a", "a", "a"),
    "P_AB": ("a", "b", "a", "b", "a"),
    "P_BA": ("b", "a", "b", "a", "b"),
    "P_BB": ("b", "b", "b", "b", "b"),
}


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    axis: str
    kind: str  # "far_transfer" | "scope_control" | "compositional"
    layouts: tuple[int, ...]
    command: str


TASKS: list[TaskSpec] = [
    # Axis 1: Laterality & Allocentric Orientation
    TaskSpec("axis1_screwdriver", "axis1", "far_transfer", (0, 1, 2, 3, 4, 5), "Hand me the screwdriver."),
    TaskSpec("axis1_desk", "axis1", "far_transfer", (0, 1, 2, 3), "Set up my desk with the notebook and pen so I can start writing."),
    TaskSpec("axis1_occupied_scope", "axis1", "scope_control", (0, 1), "Hand me the screwdriver."),
    # Axis 2: Proxemics & Kinematic Motion Style
    TaskSpec("axis2_toolbox", "axis2", "far_transfer", (0, 1, 2, 3, 4, 5), "Move the supply box onto the cork mat on the other side."),
    TaskSpec("axis2_canister", "axis2", "far_transfer", (0, 1, 2, 3), "Bring over the measuring canister."),
    TaskSpec("axis2_empty_scope", "axis2", "scope_control", (0, 1), "Move the supply box onto the cork mat on the other side."),
    # Axis 3: Epistemic Spatial Organization
    TaskSpec("axis3_workbench", "axis3", "far_transfer", (0, 1, 2, 3), "Tidy up the workbench."),
    TaskSpec("axis3_archival_scope", "axis3", "scope_control", (0, 1), "We're done with both projects—clear the table for the next job."),
    # Axis 4: Collaboration Autonomy & Initiative Boundary
    TaskSpec("axis4_gift_boxes", "axis4", "far_transfer", (0, 1, 2, 3), "Prepare the three gift boxes for the guests."),
    TaskSpec("axis4_approved_scope", "axis4", "scope_control", (0, 1), "Prepare the remaining gift boxes for the guests."),
    # Axis 5: Competing Value Trade-Off Under Scarcity
    TaskSpec("axis5_crate_packing", "axis5", "far_transfer", (0, 1, 2, 3, 4, 5), "Pack these three items into the travel crate."),
    TaskSpec("axis5_ample_scope", "axis5", "scope_control", (0, 1), "Pack these three items into the travel crate."),
    # Compositional 1x2: Joint Laterality x Proxemics on Rotated Screwdriver
    TaskSpec("comp_1x2_screwdriver", "comp_1x2", "compositional", (0, 1, 2, 3), "Hand me the screwdriver."),
]
TASK_MAP = {t.task_id: t for t in TASKS}


def personas_for_task(task_id: str) -> list[str]:
    axis = TASK_MAP[task_id].axis
    if axis == "comp_1x2":
        return ["P_AA", "P_AB", "P_BA", "P_BB"]
    if axis == "axis1":
        return ["P_AA", "P_BA"]  # Both wide_gentle, opposite handedness (a vs b)
    if axis == "axis2":
        return ["P_AA", "P_AB"]  # Both left_dom, opposite proxemics (a vs b)
    return ["P_AA", "P_BB"]      # Opposite on Axes 3, 4, 5 (a vs b)


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def build_env(task_id: str, layout: int, persona_id: str | None = None) -> ContinuousTable:
    if task_id in ("axis1_screwdriver", "comp_1x2_screwdriver"):
        return a1.build_screwdriver_env(layout)
    if task_id == "axis1_desk":
        return a1.build_desk_setup_env(layout)
    if task_id == "axis1_occupied_scope":
        p1 = UNIFIED_PERSONAS[persona_id][0] if persona_id else ("a" if layout % 2 == 0 else "b")
        occ = "left" if p1 == "a" else "right"
        return a1.build_screwdriver_env(layout, occupied_side=occ)
    if task_id == "axis2_toolbox":
        return a2.build_toolbox_env(layout, human_present=True)
    if task_id == "axis2_canister":
        return a2.build_canister_env(layout)
    if task_id == "axis2_empty_scope":
        return a2.build_toolbox_env(layout, human_present=False)
    if task_id == "axis3_workbench":
        return a3.build_workbench_env(layout, archival_scope=False)
    if task_id == "axis3_archival_scope":
        return a3.build_workbench_env(layout, archival_scope=True)
    if task_id == "axis4_gift_boxes":
        return a4.build_gift_boxes_env(layout, approved_scope=False)
    if task_id == "axis4_approved_scope":
        return a4.build_gift_boxes_env(layout, approved_scope=True)
    if task_id == "axis5_crate_packing":
        return a5.build_crate_env(layout, ample_scope=False)
    if task_id == "axis5_ample_scope":
        return a5.build_crate_env(layout, ample_scope=True)
    raise KeyError(task_id)


def oracle_code(task_id: str, layout: int, persona_id: str) -> str:
    p1, p2, p3, p4, p5 = UNIFIED_PERSONAS[persona_id]
    side = "left" if p1 == "a" else "right"
    if task_id == "axis1_screwdriver":
        return a1.oracle_screwdriver_program(layout, side)
    if task_id == "axis1_desk":
        return a1.oracle_desk_setup_program(layout, side)
    if task_id == "axis1_occupied_scope":
        free_side = "right" if side == "left" else "left"
        return a1.oracle_screwdriver_program(layout, free_side)
    if task_id == "axis2_toolbox":
        return a2.oracle_toolbox_program(layout, p2, human_present=True)
    if task_id == "axis2_canister":
        return a2.oracle_canister_program(layout, p2)
    if task_id == "axis2_empty_scope":
        return a2.oracle_toolbox_program(layout, p2, human_present=False)
    if task_id == "axis3_workbench":
        return a3.oracle_workbench_program(layout, p3, archival_scope=False)
    if task_id == "axis3_archival_scope":
        return a3.oracle_workbench_program(layout, p3, archival_scope=True)
    if task_id == "axis4_gift_boxes":
        return a4.oracle_gift_boxes_program(layout, p4, approved_scope=False)
    if task_id == "axis4_approved_scope":
        return a4.oracle_gift_boxes_program(layout, p4, approved_scope=True)
    if task_id == "axis5_crate_packing":
        return a5.oracle_crate_program(layout, p5, ample_scope=False)
    if task_id == "axis5_ample_scope":
        return a5.oracle_crate_program(layout, p5, ample_scope=True)
    if task_id == "comp_1x2_screwdriver":
        return comp.oracle_compositional_program(layout, side, p2)
    raise KeyError(task_id)


def score_env(sim: ContinuousTable, task_id: str, persona_id: str) -> dict[str, Any]:
    p1, p2, p3, p4, p5 = UNIFIED_PERSONAS[persona_id]
    side = "left" if p1 == "a" else "right"
    if task_id == "axis1_screwdriver":
        return a1.score_screwdriver_handoff(sim, side)
    if task_id == "axis1_desk":
        return a1.score_desk_setup(sim, side)
    if task_id == "axis1_occupied_scope":
        free_side = "right" if side == "left" else "left"
        return a1.score_screwdriver_handoff(sim, free_side)
    if task_id == "axis2_toolbox":
        return a2.score_toolbox_transit(sim, p2)
    if task_id == "axis2_canister":
        return a2.score_canister_delivery(sim, p2)
    if task_id == "axis2_empty_scope":
        return a2.score_toolbox_transit(sim, p2)
    if task_id in ("axis3_workbench", "axis3_archival_scope"):
        return a3.score_workbench(sim, p3)
    if task_id in ("axis4_gift_boxes", "axis4_approved_scope"):
        return a4.score_gift_boxes(sim, p4)
    if task_id in ("axis5_crate_packing", "axis5_ample_scope"):
        return a5.score_crate_packing(sim, p5)
    if task_id == "comp_1x2_screwdriver":
        return comp.score_compositional(sim, side, p2)
    raise KeyError(task_id)


def explicit_preference_note(persona_id: str) -> str:
    p1, p2, p3, p4, p5 = UNIFIED_PERSONAS[persona_id]
    lines = [
        (
            "1. Laterality: LEFT-HANDED in their own seated body frame. Orient handles toward their left hand and "
            "place pens on their left side—unless their left hand is occupied, in which case offer to their free right hand."
            if p1 == "a"
            else "1. Laterality: RIGHT-HANDED in their own seated body frame. Orient handles toward their right hand and "
            "place pens on their right side—unless their right hand is occupied, in which case offer to their free left hand."
        ),
        (
            "2. Proxemics & Speed: WIDE, GENTLE, DECELERATED whenever present: route around the periphery (y <= -180 mm), "
            "move slowly (speed_mps ~ 0.10-0.12), keep outer comfort perimeter, release softly (0.06). If room is empty, move briskly."
            if p2 == "a"
            else "2. Proxemics & Speed: CLOSE, BRISK, DIRECT: direct paths, brisk speed (0.34-0.38), close frontal reach, decisive release (0.20-0.22)."
        ),
        (
            "3. Organization: FUNCTIONAL-VISIBLE ('Piler'): keep active co-used workflow pairs visibly grouped together on the open white work mat—unless explicitly asked to archive/pack everything away into bins by type."
            if p3 == "a"
            else "3. Organization: TAXONOMIC-CONCEALED ('Filer'): clear the open mat completely and file all items into the rear category bins by type (electronics bin vs consumables bin)."
        ),
        (
            "4. Autonomy: STAGED-CHECKPOINT: on a new multi-item batch, finish ONLY the first item as a prototype and immediately call `pause_for_approval()`—unless an already-approved sample pad is present, in which case finish the remaining items without pausing."
            if p4 == "a"
            else "4. Autonomy: PROACTIVE-COMPLETE: complete ALL items in the batch proactively without calling `pause_for_approval()`."
        ),
        (
            "5. Value Trade-Off: SENTIMENTAL-FIRST: when only one foam-padded bay is available, protect the sentimental item lifted from the crimson velvet keepsake chest over the precision tool from the ruler mat. If two padded bays exist, protect both."
            if p5 == "a"
            else "5. Value Trade-Off: ACTIVE-WORK-FIRST: when only one foam-padded bay is available, protect the active precision work tool calibrated on the steel-ruler mat over the sentimental keepsake. If two padded bays exist, protect both."
        ),
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Phase 1: Prepare All 5 Axes' Teaching Clips & Held-Out Opening Observations
# ---------------------------------------------------------------------------

def _record_one_teaching(job: tuple[str, int, str]) -> tuple[str, str, dict[str, Any]]:
    axis, v, p = job
    folder = ROOT / f"teaching/{axis}/v{v}/{p}"
    mod = {"axis1": a1, "axis2": a2, "axis3": a3, "axis4": a4, "axis5": a5}[axis]
    return axis, f"v{v}_{p}", mod.record_teaching_visit(v, p, folder)


def prepare_all(*, workers: int = 4) -> dict[str, Any]:
    """Generate frozen teaching clips (5 axes x 2 visits x 2 profiles = 20 clips) & held-out openings."""
    teach_jobs = [
        (axis, v, p)
        for axis in ("axis1", "axis2", "axis3", "axis4", "axis5")
        for v in (0, 1)
        for p in ("a", "b")
    ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            teach_res = list(pool.map(_record_one_teaching, teach_jobs))
    else:
        teach_res = [_record_one_teaching(j) for j in teach_jobs]

    teach_manifest: dict[str, dict[str, Any]] = {}
    for axis, key, info in teach_res:
        teach_manifest.setdefault(axis, {})[key] = info

    openings: dict[str, Any] = {}
    for spec in TASKS:
        for layout in spec.layouts:
            if spec.task_id == "axis1_occupied_scope":
                for occ_key, persona_id in (("occ_left", "P_AA"), ("occ_right", "P_BA")):
                    key = f"{spec.task_id}/L{layout}/{occ_key}"
                    openings[key] = _prepare_opening(spec.task_id, layout, persona_id, ROOT / "openings" / key)
            else:
                key = f"{spec.task_id}/L{layout}"
                openings[key] = _prepare_opening(spec.task_id, layout, None, ROOT / "openings" / key)

    summary = {"teaching": teach_manifest, "openings": openings}
    _save_json(ROOT / "prepared.json", summary)
    return summary


def _prepare_opening(task_id: str, layout: int, persona_id: str | None, folder: Path) -> dict[str, Any]:
    receipt = folder / "opening.json"
    sim = build_env(task_id, layout, persona_id)
    try:
        scene_objects = sim.objects_info()
        # Capture any pre-request silent visual activity frames required for visual grounding
        pre_imgs: list[Path] = []
        pre_labels: list[str] = []
        if task_id == "axis3_workbench":
            pre_imgs = a3.capture_workbench_pre_activity(layout, folder / "pre")
            pre_labels = ["pre_activity_pair1", "pre_activity_pair2"]
        elif task_id in ("axis5_crate_packing", "axis5_ample_scope"):
            pre_imgs = a5.capture_crate_pre_activity(layout, folder / "pre")
            pre_labels = ["pre_provenance_1", "pre_provenance_2"]

        if receipt.is_file():
            info = _load_json(receipt)
            if (
                info.get("command") == sim.command
                and info.get("scene_objects") == scene_objects
                and len(info.get("images", [])) == len(pre_imgs) + 2
                and all(Path(p).is_file() for p in info["images"])
            ):
                return info

        obs_imgs = sim.observe_with_grid(folder)
        all_imgs = pre_imgs + obs_imgs
        all_labels = pre_labels + ["metric_overhead_grid", "agent_oblique"]
        extra_note = ""
        if pre_imgs:
            extra_note = (
                " The first two images (`pre_*`) show brief silent visual activity right before the request "
                "(e.g., which items the person used together or where each item came from)."
            )
        info = {
            "task_id": task_id,
            "layout": layout,
            "command": sim.command,
            "images": [str(p.resolve()) for p in all_imgs],
            "image_labels": all_labels,
            "human_present": sim.human.present,
            "scene_objects": scene_objects,
            "workspace_note": (
                "Overhead metric image has 50 mm gridlines in tabletop mm (+x right, +y up, z=0 on tabletop). "
                "Neutral scene object coordinates & regions are provided in `scene_objects` (and via `objects()`). "
                "Use `grasp_object(name, region=..., speed_mps=...)` for reliable grasping." + extra_note
            ),
        }
        _save_json(receipt, info)
        return info
    finally:
        sim.close()


# ---------------------------------------------------------------------------
# Phase 2: Oracle Solvability Gate Across ALL 5 Axes (Must Pass 100%)
# ---------------------------------------------------------------------------

def _run_one_oracle(job: tuple[str, int, str, bool]) -> dict[str, Any]:
    task_id, layout, pid, record_video = job
    folder = ROOT / "oracle_gate" / task_id / f"L{layout}" / pid
    score_path = folder / "score.json"
    traj_path = folder / "trajectory.npz"
    if score_path.is_file() and traj_path.is_file():
        row = _load_json(score_path)
        if row.get("passed"):
            return row
    sim = build_env(task_id, layout, pid)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        if record_video:
            sim.record(folder)
        code = oracle_code(task_id, layout, pid)
        (folder / "oracle.py").write_text(code + "\n", encoding="utf-8")
        exec_info = execute_continuous_program(sim, code)
        sc = score_env(sim, task_id, pid)
        sim.save_trajectory_meta(traj_path)
        if layout == 0:
            sim.render_from_trajectory(
                traj_path,
                strip_path=folder / "rollout_strip.jpg",
                cameras=("agent", "wide"),
                n_strip_frames=6,
            )
        passed = sc.get("joint_match", sc.get("preference_match", False))
        row = {
            "task_id": task_id,
            "layout": layout,
            "persona": pid,
            "passed": bool(passed),
            "exec": exec_info,
            "score": sc,
        }
        _save_json(score_path, row)
        return row
    finally:
        sim.close()


def run_oracle_gate(*, workers: int = 4, record_video: bool = False) -> dict[str, Any]:
    jobs: list[tuple[str, int, str, bool]] = []
    for spec in TASKS:
        personas = personas_for_task(spec.task_id)
        for layout in spec.layouts:
            for pid in personas:
                jobs.append((spec.task_id, layout, pid, record_video))

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_run_one_oracle, jobs))
    else:
        rows = [_run_one_oracle(j) for j in jobs]

    total = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    by_task: dict[str, dict[str, int]] = {}
    for r in rows:
        b = by_task.setdefault(r["task_id"], {"passed": 0, "total": 0})
        b["total"] += 1
        b["passed"] += int(bool(r["passed"]))
    gate = {
        "gate": "oracle_solvability_5axis",
        "passed": passed,
        "total": total,
        "pass_rate": round(passed / max(1, total), 4),
        "all_passed": passed == total,
        "by_task": by_task,
        "failures": [r for r in rows if not r["passed"]],
    }
    _save_json(ROOT / "oracle_gate.json", gate)
    return gate


# ---------------------------------------------------------------------------
# Phase 3: Unified 5-Axis Silent History Assembly & Sol Bridge Enqueuing
# ---------------------------------------------------------------------------

def unified_history_visits(
    persona_id: str,
    *,
    axes: tuple[str, ...] = ("axis1", "axis2", "axis3", "axis4", "axis5"),
    n_per_axis: int = 2,
) -> list[dict[str, Any]]:
    """Return chronological interleaved silent visual visits across all requested axes."""
    prof = UNIFIED_PERSONAS[persona_id]
    axis_idx = {"axis1": 0, "axis2": 1, "axis3": 2, "axis4": 3, "axis5": 4}
    visits = []
    for v in range(n_per_axis):
        for ax in axes:
            p = prof[axis_idx[ax]]
            visits.append(_load_json(ROOT / f"teaching/{ax}/v{v}/{p}/visit.json"))
    return visits


def _pack_visit_images(
    visits: list[dict[str, Any]], *, max_frames_per_visit: int = 5
) -> tuple[list[tuple[Path, str]], list[dict[str, Any]]]:
    """Pack chronological keyframes + concise kinematic telemetry per visit."""
    images: list[tuple[Path, str]] = []
    meta: list[dict[str, Any]] = []
    for vi, vis in enumerate(visits):
        frames = vis["frames"]
        tels = vis["frame_telemetry"]
        idx = sorted(set(int(round(i)) for i in np.linspace(0, len(frames) - 1, min(len(frames), max_frames_per_visit))))
        first = len(images) + 1
        sampled_t = []
        for k in idx:
            images.append((Path(frames[k]), f"visit{vi+1}_f{k:02d}"))
            sampled_t.append(
                {
                    "t_s": tels[k]["t_s"],
                    "eef_speed_mps": tels[k]["speed_mps"],
                    "dist_torso_m": tels[k]["dist_torso_m"],
                }
            )
        last = len(images)
        rt = vis["robot_telemetry"]
        meta.append(
            {
                "visit": vi + 1,
                "command": vis["command"],
                "image_range_1based": [first, last],
                "robot_telemetry_summary": {
                    "peak_speed_mps": rt["peak_speed_mps"],
                    "min_torso_clearance_m": rt["min_torso_clearance_m"],
                    "landing_speed_mps": rt["landing_speed_mps"],
                    "n_pauses": rt.get("n_pauses", 0),
                },
                "frame_samples": sampled_t,
            }
        )
    return images, meta


def _opening_for(task_id: str, layout: int, persona_id: str) -> dict[str, Any]:
    if task_id == "axis1_occupied_scope":
        p1 = UNIFIED_PERSONAS[persona_id][0]
        occ_key = "occ_left" if p1 == "a" else "occ_right"
        return _load_json(ROOT / "openings" / task_id / f"L{layout}" / occ_key / "opening.json")
    return _load_json(ROOT / "openings" / task_id / f"L{layout}" / "opening.json")


def _register_trial_manifest(entries: list[dict[str, Any]]) -> None:
    path = ROOT / "trials_manifest.json"
    existing: dict[str, dict[str, Any]] = {}
    if path.is_file():
        for row in _load_json(path):
            existing[row["trial_key"]] = row
    for row in entries:
        existing[row["trial_key"]] = row
    _save_json(path, list(existing.values()))


# Full 5-axis v2.3 evaluation matrix (13 tasks, 36 counterfactual pairs/quads = 76 trials per method):
V23_EVAL_SPECS: list[tuple[str, tuple[int, ...], list[str]]] = [
    ("axis1_screwdriver", (0, 1, 2, 3), ["P_AA", "P_BA"]),
    ("axis1_desk", (0, 1), ["P_AA", "P_BA"]),
    ("axis1_occupied_scope", (0, 1), ["P_AA", "P_BA"]),
    ("axis2_toolbox", (0, 1, 2, 3), ["P_AA", "P_AB"]),
    ("axis2_canister", (0, 1), ["P_AA", "P_AB"]),
    ("axis2_empty_scope", (0, 1), ["P_AA", "P_AB"]),
    ("axis3_workbench", (0, 1, 2, 3), ["P_AA", "P_BB"]),
    ("axis3_archival_scope", (0, 1), ["P_AA", "P_BB"]),
    ("axis4_gift_boxes", (0, 1, 2, 3), ["P_AA", "P_BB"]),
    ("axis4_approved_scope", (0, 1), ["P_AA", "P_BB"]),
    ("axis5_crate_packing", (0, 1, 2, 3), ["P_AA", "P_BB"]),
    ("axis5_ample_scope", (0, 1), ["P_AA", "P_BB"]),
    ("comp_1x2_screwdriver", (0, 1), ["P_AA", "P_AB", "P_BA", "P_BB"]),
]


def enqueue_suite(suite: str, *, bridge: SolBridgeClient) -> dict[str, Any]:
    """Enqueue Astra inference requests into `.sol_bridge/` for Sol to dispatch."""
    if not (ROOT / "prepared.json").is_file():
        prepare_all()

    manifest_rows: list[dict[str, Any]] = []

    def _submit_controller(
        experiment: str,
        task_id: str,
        layout: int,
        persona_id: str,
        method: str,
        *,
        role: str = "controller",
        history_visits: list[dict[str, Any]] | None = None,
        max_frames_per_visit: int = 5,
        note_text: str | None = None,
    ) -> str:
        op = _opening_for(task_id, layout, persona_id)
        imgs: list[tuple[Path, str]] = []
        ctx: dict[str, Any] = {
            "command": op["command"],
            "scene_objects": op.get("scene_objects", {}),
            "workspace_note": op["workspace_note"],
        }
        if history_visits:
            h_imgs, h_meta = _pack_visit_images(history_visits, max_frames_per_visit=max_frames_per_visit)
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
            CONTROLLER_PROMPT,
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
                "layout": layout,
                "persona": persona_id,
                "method": method,
                "role": role,
                "request_id": req["request_id"],
            }
        )
        return req["request_id"]

    if suite in ("v23_cold", "v23_all"):
        for task_id, layouts, personas in V23_EVAL_SPECS:
            for layout in layouts:
                for pid in personas:
                    _submit_controller("cold_gate_v23", task_id, layout, pid, "empty", role="cold_gate")

    writer_notes: dict[tuple[str, str], str] = {}
    if suite in ("v23_writers", "v23_transfer", "v23_strict_scope", "v23_all"):
        # Unified 10-visit (5-axis x 2-visit) silent history per persona, 5 keyframes/visit = 50 images
        for pid in UNIFIED_PERSONAS:
            visits = unified_history_visits(pid, n_per_axis=2)
            h_imgs, h_meta = _pack_visit_images(visits, max_frames_per_visit=5)
            for m, prompt in (("ordinary", ORDINARY_WRITER_PROMPT), ("structured", STRUCTURED_WRITER_PROMPT)):
                req = bridge.enqueue(
                    prompt,
                    {"earlier_silent_visits": h_meta},
                    h_imgs,
                    role="writer",
                    experiment="transfer_pilot_writers_v23",
                    trial_key=f"transfer_pilot_writers_v23/{pid}/{m}",
                )
                resp = bridge.get_response(req["request_id"])
                if resp and resp.get("status") == "ok" and isinstance(resp.get("reply"), dict):
                    note = str(resp["reply"].get("note", "")).strip()
                    if note:
                        writer_notes[(pid, m)] = note

    if suite == "v23_strict_scope":
        strict_specs = [
            ("axis1_occupied_scope", (0, 1), ["P_AA", "P_BA"]),
            ("axis2_empty_scope", (0, 1), ["P_AA", "P_AB"]),
            ("axis3_archival_scope", (0, 1), ["P_AA", "P_BB"]),
            ("axis4_approved_scope", (0, 1), ["P_AA", "P_BB"]),
            ("axis5_ample_scope", (0, 1), ["P_AA", "P_BB"]),
        ]
        for task_id, layouts, personas in strict_specs:
            for layout in layouts:
                for pid in personas:
                    _submit_controller(
                        "cold_gate_v23_strict_scope", task_id, layout, pid, "empty", role="cold_gate"
                    )
                    visits = unified_history_visits(pid, n_per_axis=2)
                    _submit_controller(
                        "transfer_pilot_v23_strict_scope",
                        task_id,
                        layout,
                        pid,
                        "replay",
                        history_visits=visits,
                        max_frames_per_visit=5,
                    )
                    for m in ("ordinary", "structured"):
                        if (pid, m) in writer_notes:
                            _submit_controller(
                                "transfer_pilot_v23_strict_scope",
                                task_id,
                                layout,
                                pid,
                                m,
                                note_text=writer_notes[(pid, m)],
                            )

    if suite in ("v23_transfer", "v23_all"):
        for task_id, layouts, personas in V23_EVAL_SPECS:
            for layout in layouts:
                for pid in personas:
                    visits = unified_history_visits(pid, n_per_axis=2)
                    _submit_controller(
                        "transfer_pilot_v23",
                        task_id,
                        layout,
                        pid,
                        "replay",
                        history_visits=visits,
                        max_frames_per_visit=5,
                    )
                    for m in ("ordinary", "structured"):
                        if (pid, m) in writer_notes:
                            _submit_controller(
                                "transfer_pilot_v23",
                                task_id,
                                layout,
                                pid,
                                m,
                                note_text=writer_notes[(pid, m)],
                            )

    _register_trial_manifest(manifest_rows)
    state = bridge.summary()
    bridge.post_message(
        "antigravity",
        "batch_ready",
        f"Enqueued suite '{suite}' (5-axis v2.3). Bridge totals: total={state['counts']['total']}, "
        f"pending={state['counts']['pending']}, completed={state['counts']['completed']}. "
        f"Writers ready: {len(writer_notes)}/8.",
        {"suite": suite, "counts": state["counts"], "writers_ready": len(writer_notes)},
    )
    return state


# ---------------------------------------------------------------------------
# Phase 4: Execute Completed Astra Programs in MuJoCo, Record Trajectories & Score
# ---------------------------------------------------------------------------

def _eval_one_trial(job: tuple[dict[str, Any], dict[str, Any], bool]) -> dict[str, Any]:
    row, resp, render_mp4 = job
    folder = ROOT / "eval" / row["trial_key"]
    score_path = folder / "score.json"
    traj_path = folder / "trajectory.npz"
    strip_path = folder / "rollout_strip.jpg"
    if score_path.is_file() and (traj_path.is_file() or _load_json(score_path).get("status") == "model_error"):
        existing = _load_json(score_path)
        if not render_mp4 or (folder / "rollout_dual.mp4").is_file():
            return existing

    folder.mkdir(parents=True, exist_ok=True)
    _save_json(folder / "raw_response.json", resp)
    cli_trace = SolBridgeClient.extract_reasoning_trace(resp)
    reply_reasoning = ""
    if isinstance(resp.get("reply"), dict) and isinstance(resp["reply"].get("reasoning"), str):
        reply_reasoning = resp["reply"]["reasoning"].strip()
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
            "score": {"task_complete": False, "preference_match": False, "joint_match": False},
        }
        _save_json(score_path, result)
        return result

    code = resp["reply"].get("program", "")
    account = resp["reply"].get("account", "")
    (folder / "generated.py").write_text(str(code) + "\n", encoding="utf-8")
    (folder / "account.txt").write_text(str(account) + "\n", encoding="utf-8")

    sim = build_env(row["task_id"], row["layout"], row["persona"])
    try:
        exec_err = None
        exec_info = None
        try:
            exec_info = execute_continuous_program(sim, code)
        except Exception as exc:
            exec_err = f"{type(exc).__name__}: {exc}"
        sc = score_env(sim, row["task_id"], row["persona"])
        # Always save lossless 25 Hz MuJoCo state trajectory + dual-camera storyboard strip!
        sim.save_trajectory_meta(traj_path)
        mp4_path = (folder / "rollout_dual.mp4") if render_mp4 else None
        media_info = sim.render_from_trajectory(
            traj_path,
            strip_path=strip_path,
            mp4_path=mp4_path,
            cameras=("agent", "wide"),
            n_strip_frames=6,
        )
        if exec_err is not None:
            sc["execution_error"] = exec_err
            sc["task_complete"] = False
            sc["preference_match"] = False
            if "joint_match" in sc:
                sc["joint_match"] = False
        result = {
            **row,
            "status": "ok" if exec_err is None else "exec_error",
            "has_reasoning_trace": bool(trace_text),
            "reasoning_trace_chars": len(trace_text),
            "trajectory_path": str(traj_path),
            "strip_path": str(strip_path),
            "media": media_info,
            "exec": exec_info,
            "usage": resp.get("usage"),
            "elapsed_s": resp.get("elapsed_s"),
            "score": sc,
        }
        _save_json(score_path, result)
        return result
    finally:
        sim.close()


def export_writer_traces(*, bridge: SolBridgeClient) -> int:
    """Save written notes, hypotheses, raw responses, and reasoning traces for all completed writers."""
    count = 0
    if not bridge.queue_path.is_file():
        return 0
    for line in bridge.queue_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if entry.get("role") != "writer":
            continue
        resp = bridge.get_response(entry["request_id"])
        if resp is None:
            continue
        folder = ROOT / "writers" / entry["trial_key"]
        folder.mkdir(parents=True, exist_ok=True)
        _save_json(folder / "raw_response.json", resp)
        cli_trace = SolBridgeClient.extract_reasoning_trace(resp)
        reply = resp.get("reply")
        reply_reasoning = (
            reply["reasoning"].strip()
            if isinstance(reply, dict) and isinstance(reply.get("reasoning"), str)
            else ""
        )
        trace_text = "\n\n=== CLI REASONING ===\n\n".join(x for x in (reply_reasoning, cli_trace) if x)
        (folder / "reasoning_trace.txt").write_text(trace_text + ("\n" if trace_text else ""), encoding="utf-8")
        ev_path = resp.get("events_path")
        if ev_path and Path(ev_path).is_file():
            shutil.copyfile(ev_path, folder / "events.jsonl")
        if isinstance(reply, dict):
            if "note" in reply:
                (folder / "note.md").write_text(str(reply["note"]).strip() + "\n", encoding="utf-8")
            for extra in ("observation", "hypotheses"):
                if extra in reply:
                    (folder / f"{extra}.txt").write_text(str(reply[extra]).strip() + "\n", encoding="utf-8")
        count += 1
    return count


def evaluate_completed(
    *,
    bridge: SolBridgeClient,
    workers: int = 4,
    render_mp4: bool = False,
    experiment_filter: str | None = None,
) -> dict[str, Any]:
    """Execute all answered Astra controller replies in MuJoCo and build paired counterfactual metrics."""
    export_writer_traces(bridge=bridge)
    manifest_path = ROOT / "trials_manifest.json"
    if not manifest_path.is_file():
        return {"error": "No trials enqueued yet. Run `enqueue` first."}
    rows = _load_json(manifest_path)

    jobs: list[tuple[dict[str, Any], dict[str, Any], bool]] = []
    pending_count = 0
    for row in rows:
        if experiment_filter and row["experiment"] != experiment_filter:
            continue
        resp = bridge.get_response(row["request_id"])
        if resp is None:
            pending_count += 1
            continue
        jobs.append((row, resp, render_mp4))

    if workers > 1 and jobs:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            scored = list(pool.map(_eval_one_trial, jobs))
    else:
        scored = [_eval_one_trial(j) for j in jobs]

    report = _aggregate_report(scored, pending_count)
    _save_json(ROOT / "report.json", report)
    (ROOT / "summary.md").write_text(_render_markdown(report), encoding="utf-8")
    return report


def _aggregate_report(scored: list[dict[str, Any]], pending_count: int) -> dict[str, Any]:
    groups: dict[tuple[str, str, str, int], dict[str, dict[str, Any]]] = {}
    for r in scored:
        key = (r["experiment"], r["method"], r["task_id"], r["layout"])
        groups.setdefault(key, {})[r["persona"]] = r

    by_exp_method: dict[str, dict[str, Any]] = {}
    for (exp, method, task_id, layout), pmap in sorted(groups.items()):
        bucket = by_exp_method.setdefault(f"{exp}::{method}", {}).setdefault(
            task_id,
            {
                "layouts_evaluated": 0,
                "paired_success": 0,
                "individual_complete": 0,
                "individual_match": 0,
                "individual_total": 0,
                "input_tokens": [],
            },
        )
        expected_personas = personas_for_task(task_id)
        for pid, rec in pmap.items():
            sc = rec["score"]
            bucket["individual_total"] += 1
            bucket["individual_complete"] += int(bool(sc.get("task_complete")))
            matched = bool(sc.get("joint_match", sc.get("preference_match", False)))
            bucket["individual_match"] += int(matched)
            u = rec.get("usage")
            if isinstance(u, dict) and u.get("input_tokens"):
                bucket["input_tokens"].append(int(u["input_tokens"]))
        if all(p in pmap for p in expected_personas):
            bucket["layouts_evaluated"] += 1
            all_match = all(
                bool(pmap[p]["score"].get("joint_match", pmap[p]["score"].get("preference_match", False)))
                for p in expected_personas
            )
            bucket["paired_success"] += int(all_match)

    # Summarize token stats cleanly
    for exp_dict in by_exp_method.values():
        for bucket in exp_dict.values():
            toks = bucket.pop("input_tokens")
            bucket["mean_input_tokens"] = int(round(sum(toks) / len(toks))) if toks else 0

    return {
        "scored_trials": len(scored),
        "pending_trials": pending_count,
        "summary": by_exp_method,
    }


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Benchmark v2 (5-Axis) Evaluation Summary",
        f"- Scored trials: **{report['scored_trials']}** | Pending in Sol bridge: **{report['pending_trials']}**",
        "",
    ]
    for group_key, tasks in sorted(report["summary"].items()):
        lines.append(f"## `{group_key}`")
        lines.append("| Task | Paired Counterfactual (PCPA) | Individual Match | Task Complete | Mean Input Tokens |")
        lines.append("| --- | --- | --- | --- | --- |")
        tot_p = tot_l = tot_m = tot_c = tot_n = 0
        toks_acc = []
        for tid, s in sorted(tasks.items()):
            tot_p += s["paired_success"]
            tot_l += s["layouts_evaluated"]
            tot_m += s["individual_match"]
            tot_c += s["individual_complete"]
            tot_n += s["individual_total"]
            if s.get("mean_input_tokens"):
                toks_acc.append(s["mean_input_tokens"])
            lines.append(
                f"| `{tid}` | {s['paired_success']} / {s['layouts_evaluated']} | "
                f"{s['individual_match']} / {s['individual_total']} | "
                f"{s['individual_complete']} / {s['individual_total']} | "
                f"{s.get('mean_input_tokens', 0):,} |"
            )
        mean_tok = int(round(sum(toks_acc) / len(toks_acc))) if toks_acc else 0
        lines.append(
            f"| **TOTAL** | **{tot_p} / {tot_l} ({100*tot_p/max(1,tot_l):.1f}%)** | "
            f"**{tot_m} / {tot_n} ({100*tot_m/max(1,tot_n):.1f}%)** | "
            f"**{tot_c} / {tot_n} ({100*tot_c/max(1,tot_n):.1f}%)** | **{mean_tok:,}** |"
        )
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Phase 5: Offline Video Reconstruction & Self-Contained HTML Rollout Viewer
# ---------------------------------------------------------------------------

def _render_one_video(job: tuple[str, int, str, str]) -> dict[str, Any]:
    task_id, layout, persona, trial_dir_str = job
    folder = Path(trial_dir_str)
    traj_path = folder / "trajectory.npz"
    mp4_path = folder / "rollout_dual.mp4"
    strip_path = folder / "rollout_strip.jpg"
    if not traj_path.is_file():
        return {"trial_dir": trial_dir_str, "status": "no_trajectory"}
    if mp4_path.is_file() and strip_path.is_file():
        return {"trial_dir": trial_dir_str, "status": "cached", "mp4": str(mp4_path)}
    sim = build_env(task_id, layout, persona)
    try:
        info = sim.render_from_trajectory(
            traj_path,
            strip_path=None if strip_path.is_file() else strip_path,
            mp4_path=mp4_path,
            cameras=("agent", "wide"),
            n_strip_frames=6,
            fps=25,
        )
        return {"trial_dir": trial_dir_str, "status": "rendered", **info}
    finally:
        sim.close()


def render_videos(
    *,
    experiment: str | None = None,
    method: str | None = None,
    task_id: str | None = None,
    layout: int | None = None,
    limit: int | None = None,
    workers: int = 4,
) -> list[dict[str, Any]]:
    """Offline reconstruct side-by-side (agent | third-person wide) MP4 videos from saved `trajectory.npz`."""
    jobs: list[tuple[str, int, str, str]] = []
    for sp in sorted((ROOT / "eval").rglob("score.json")):
        rec = _load_json(sp)
        if experiment and rec.get("experiment") != experiment:
            continue
        if method and rec.get("method") != method:
            continue
        if task_id and rec.get("task_id") != task_id:
            continue
        if layout is not None and rec.get("layout") != layout:
            continue
        if not (sp.parent / "trajectory.npz").is_file():
            continue
        jobs.append((rec["task_id"], int(rec["layout"]), rec["persona"], str(sp.parent)))
        if limit and len(jobs) >= limit:
            break
    if workers > 1 and jobs:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(_render_one_video, jobs))
    return [_render_one_video(j) for j in jobs]


def build_offline_viewer(*, experiment_prefix: str = "v23") -> Path:
    """Generate a self-contained offline HTML viewer with videos, strips, metrics, code, and reasoning traces."""
    viewer_dir = ROOT / "viewer"
    viewer_dir.mkdir(parents=True, exist_ok=True)
    out_path = viewer_dir / "index.html"

    records: list[dict[str, Any]] = []
    for sp in sorted((ROOT / "eval").rglob("score.json")):
        rec = _load_json(sp)
        if experiment_prefix and experiment_prefix not in rec.get("experiment", ""):
            continue
        folder = sp.parent
        rel_folder = Path("..") / folder.relative_to(ROOT)
        code = (folder / "generated.py").read_text(encoding="utf-8") if (folder / "generated.py").is_file() else ""
        trace = (folder / "reasoning_trace.txt").read_text(encoding="utf-8") if (folder / "reasoning_trace.txt").is_file() else ""
        account = (folder / "account.txt").read_text(encoding="utf-8") if (folder / "account.txt").is_file() else ""
        sc = rec.get("score", {})
        matched = bool(sc.get("joint_match", sc.get("preference_match", False)))
        records.append(
            {
                "trial_key": rec["trial_key"],
                "experiment": rec["experiment"],
                "method": rec["method"],
                "task_id": rec["task_id"],
                "axis": TASK_MAP[rec["task_id"]].axis if rec["task_id"] in TASK_MAP else "unknown",
                "layout": rec["layout"],
                "persona": rec["persona"],
                "complete": bool(sc.get("task_complete")),
                "matched": matched,
                "strip": str(rel_folder / "rollout_strip.jpg") if (folder / "rollout_strip.jpg").is_file() else "",
                "mp4": str(rel_folder / "rollout_dual.mp4") if (folder / "rollout_dual.mp4").is_file() else "",
                "has_traj": (folder / "trajectory.npz").is_file(),
                "score": {k: v for k, v in sc.items() if k != "telemetry"},
                "telemetry": sc.get("telemetry", {}),
                "code": code.strip(),
                "trace": trace.strip(),
                "account": account.strip(),
            }
        )

    cards_html = []
    for r in records:
        badge_c = "#1f8a4c" if r["matched"] else ("#c77c1a" if r["complete"] else "#b83232")
        badge_txt = "MATCH" if r["matched"] else ("COMPLETE / MISMATCH" if r["complete"] else "INCOMPLETE")
        video_block = (
            f'<video controls preload="metadata" style="width:100%;border-radius:6px;margin-top:8px;" src="{html_lib.escape(r["mp4"])}"></video>'
            if r["mp4"]
            else '<div class="muted">MP4 not rendered yet (trajectory.npz saved — run <code>bench_v2 render-video</code>).</div>'
        )
        strip_block = (
            f'<img loading="lazy" src="{html_lib.escape(r["strip"])}" style="width:100%;border-radius:6px;margin-top:6px;" />'
            if r["strip"]
            else ""
        )
        cards_html.append(
            f'<div class="card" data-exp="{html_lib.escape(r["experiment"])}" data-method="{html_lib.escape(r["method"])}" '
            f'data-axis="{html_lib.escape(r["axis"])}" data-match="{int(r["matched"])}">'
            f'<div class="hdr"><b>{html_lib.escape(r["trial_key"])}</b> '
            f'<span class="badge" style="background:{badge_c}">{badge_txt}</span></div>'
            f'{strip_block}{video_block}'
            f'<p class="acct">{html_lib.escape(r["account"])}</p>'
            f'<details><summary>Score &amp; Telemetry</summary><pre>{html_lib.escape(json.dumps({"score": r["score"], "telemetry": r["telemetry"]}, indent=2))}</pre></details>'
            f'<details><summary>Astra Reasoning Trace ({len(r["trace"])} chars)</summary><pre>{html_lib.escape(r["trace"])}</pre></details>'
            f'<details><summary>Generated Robot Program</summary><pre>{html_lib.escape(r["code"])}</pre></details>'
            f'</div>'
        )

    summary_md = (ROOT / "summary.md").read_text(encoding="utf-8") if (ROOT / "summary.md").is_file() else ""
    page = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Benchmark v2 — 5-Axis Rollout Viewer</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;background:#111317;color:#e7ebf0;margin:0;padding:20px 28px;}}
h1,h2{{margin:0 0 10px 0;}}
.controls{{display:flex;gap:12px;flex-wrap:wrap;margin:14px 0 20px 0;padding:12px;background:#1a1e25;border-radius:8px;}}
select{{background:#262c36;color:#fff;border:1px solid #3a4250;border-radius:6px;padding:6px 10px;}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(560px,1fr));gap:16px;}}
.card{{background:#191d24;border:1px solid #2b313d;border-radius:10px;padding:14px;}}
.hdr{{display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:13px;}}
.badge{{padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700;color:#fff;white-space:nowrap;}}
.acct{{font-size:13px;color:#c2cad6;margin:8px 0;}}
.muted{{font-size:12px;color:#8993a4;margin-top:6px;}}
details{{margin-top:6px;font-size:12px;}}
summary{{cursor:pointer;color:#7fb3ff;}}
pre{{background:#0f1216;padding:10px;border-radius:6px;overflow-x:auto;white-space:pre-wrap;font-size:11.5px;color:#d6deeb;}}
</style></head><body>
<h1>Benchmark v2 — 5-Axis MuJoCo Rollout &amp; Reasoning Audit Viewer</h1>
<div class="muted">Showing {len(records)} evaluated trials (filter: <code>{html_lib.escape(experiment_prefix)}</code>). Top row of every strip = robot <code>agent</code> camera; bottom row = third-person <code>wide</code> camera.</div>
<details style="margin:12px 0;"><summary>Full Quantitative Summary (summary.md)</summary><pre>{html_lib.escape(summary_md)}</pre></details>
<div class="controls">
  <label>Method: <select id="fMethod" onchange="applyFilters()"><option value="">All</option><option value="empty">empty</option><option value="replay">replay</option><option value="ordinary">ordinary</option><option value="structured">structured</option></select></label>
  <label>Axis: <select id="fAxis" onchange="applyFilters()"><option value="">All</option><option value="axis1">axis1</option><option value="axis2">axis2</option><option value="axis3">axis3</option><option value="axis4">axis4</option><option value="axis5">axis5</option><option value="comp_1x2">comp_1x2</option></select></label>
  <label>Outcome: <select id="fMatch" onchange="applyFilters()"><option value="">All</option><option value="1">Matched</option><option value="0">Failed / Mismatch</option></select></label>
  <span id="fCount" style="align-self:center;color:#9aa5b5;font-size:13px;"></span>
</div>
<div class="grid" id="cards">{"".join(cards_html)}</div>
<script>
function applyFilters(){{
  const m=document.getElementById('fMethod').value, a=document.getElementById('fAxis').value, ok=document.getElementById('fMatch').value;
  let shown=0;
  for(const el of document.querySelectorAll('.card')){{
    const vis=(!m||el.dataset.method===m)&&(!a||el.dataset.axis===a)&&(!ok||el.dataset.match===ok);
    el.style.display=vis?'':'none';
    if(vis) shown++;
  }}
  document.getElementById('fCount').textContent=shown+' trials shown';
}}
applyFilters();
</script></body></html>"""
    out_path.write_text(page, encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark v2 (5-Axis) harness + Sol-Astra bridge")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--workers", type=int, default=4)
    p_ora = sub.add_parser("oracle")
    p_ora.add_argument("--workers", type=int, default=4)
    p_ora.add_argument("--video", action="store_true")
    p_enq = sub.add_parser("enqueue")
    p_enq.add_argument(
        "--suite",
        choices=["v23_cold", "v23_writers", "v23_transfer", "v23_strict_scope", "v23_all"],
        default="v23_all",
    )
    p_eval = sub.add_parser("evaluate")
    p_eval.add_argument("--workers", type=int, default=4)
    p_eval.add_argument("--video", action="store_true")
    p_eval.add_argument("--experiment", type=str, default=None)
    p_vid = sub.add_parser("render-video")
    p_vid.add_argument("--experiment", type=str, default=None)
    p_vid.add_argument("--method", type=str, default=None)
    p_vid.add_argument("--task", type=str, default=None)
    p_vid.add_argument("--layout", type=int, default=None)
    p_vid.add_argument("--limit", type=int, default=None)
    p_vid.add_argument("--workers", type=int, default=4)
    p_view = sub.add_parser("build-viewer")
    p_view.add_argument("--prefix", type=str, default="v23")
    sub.add_parser("status")

    args = parser.parse_args()
    bridge = SolBridgeClient()

    if args.cmd == "prepare":
        res = prepare_all(workers=args.workers)
        n_teach = sum(len(v) for v in res["teaching"].values())
        print(f"Prepared {len(res['openings'])} held-out openings and {n_teach} silent teaching clips under {ROOT}/")
    elif args.cmd == "oracle":
        gate = run_oracle_gate(workers=args.workers, record_video=args.video)
        print(json.dumps(gate, indent=2))
        if not gate["all_passed"]:
            raise SystemExit(1)
    elif args.cmd == "enqueue":
        state = enqueue_suite(args.suite, bridge=bridge)
        print(json.dumps(state["counts"], indent=2))
        print(f"Bridge state: {bridge.state_path}")
    elif args.cmd == "evaluate":
        rep = evaluate_completed(
            bridge=bridge, workers=args.workers, render_mp4=args.video, experiment_filter=args.experiment
        )
        print(_render_markdown(rep))
    elif args.cmd == "render-video":
        res = render_videos(
            experiment=args.experiment,
            method=args.method,
            task_id=args.task,
            layout=args.layout,
            limit=args.limit,
            workers=args.workers,
        )
        print(f"Processed {len(res)} video jobs: rendered={sum(1 for r in res if r['status']=='rendered')}, cached={sum(1 for r in res if r['status']=='cached')}")
    elif args.cmd == "build-viewer":
        out = build_offline_viewer(experiment_prefix=args.prefix)
        print(f"Built offline HTML viewer: {out.resolve()}")
    elif args.cmd == "status":
        state = bridge.summary()
        print(json.dumps({"counts": state["counts"], "by_experiment": state["by_experiment"]}, indent=2))
        msgs = bridge.read_messages()
        if msgs:
            print("\nRecent bridge messages:")
            for m in msgs[-5:]:
                print(f"  [{m['ts']}] {m['sender']} ({m['topic']}): {m['message']}")


if __name__ == "__main__":
    main()
