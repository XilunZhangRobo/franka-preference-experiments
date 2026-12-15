"""Benchmark v4 ('Living With You'): 10-Task Physically Realistic Viral Household Suite.

Evaluates whether fundamental personality/interaction principles learned strictly via
18 silent interactive non-target corrections (v0..v17) transfer zero-shot and compose
cleanly across 10 viral, physically realistic, 4-branch household episodes:
  1.  `ep_chicken_soup`   ("Make me a bowl of chicken noodle soup.")
  2.  `ep_dinner_resume`  ("Clear the table for dinner—we'll pick this back up later.")
  3.  `ep_morning_coffee` ("Make my morning coffee and breakfast tray—I'm working at my desk.")
  4.  `ep_carryon_pack`   ("Pack my weekend carry-on and tidy the table before I leave for the airport.")
  5.  `ep_host_prep`      ("Guests arrive in 5 minutes—finish setting up the table and party favors.")
  6.  `ep_flower_arrange` ("Arrange these fresh flowers into a centerpiece vase for the dining table.")
  7.  `ep_bento_lunch`    ("Assemble my lunch tray.")
  8.  `ep_plant_care`     ("Repot and care for my indoor plants on the windowsill.")
  9.  `ep_laundry_fold`   ("Fold and pack this basket of fresh laundry into my dresser trays.")
  10. `ep_game_night`     ("Set up game night on the coffee table—snacks, drinks, and the board game.")

Strict Anti-Leakage:
  - Uses domain-agnostic blind prompts (ZERO mention of tasks, preference categories,
    behavioral choices, or override examples).
  - Tests 4 personas (2 opposing + 2 mixed-trait) on every episode so no model can guess a 1-bit stereotype.

Usage:
  MUJOCO_GL=egl .venv/bin/python -m tools.bench_v4 prepare --workers 4
  MUJOCO_GL=egl .venv/bin/python -m tools.bench_v4 oracle --workers 4
  MUJOCO_GL=egl .venv/bin/python -m tools.bench_v4 enqueue --suite v4_all
  MUJOCO_GL=egl .venv/bin/python -m tools.bench_v4 evaluate --workers 4
  MUJOCO_GL=egl .venv/bin/python -m tools.bench_v4 status
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import shutil
from pathlib import Path
from typing import Any

from tools.bench_v2 import _pack_visit_images
from tools.bench_v3 import (
    BLIND_CONTROLLER_PROMPT,
    BLIND_ORDINARY_WRITER_PROMPT,
    BLIND_STRUCTURED_WRITER_PROMPT,
)
from visual_prefs.v2.motor_api import ContinuousTable, execute_continuous_program
from visual_prefs.v2.sol_bridge import SolBridgeClient
from visual_prefs.v4 import ep_bento_lunch as bl
from visual_prefs.v4 import ep_carryon_pack as cp
from visual_prefs.v4 import ep_chicken_soup as cs
from visual_prefs.v4 import ep_dinner_resume as dr
from visual_prefs.v4 import ep_flower_arrange as fa
from visual_prefs.v4 import ep_game_night as gn
from visual_prefs.v4 import ep_host_prep as hp
from visual_prefs.v4 import ep_laundry_fold as lf
from visual_prefs.v4 import ep_morning_coffee as mc
from visual_prefs.v4 import ep_plant_care as pc
from visual_prefs.v4 import teaching as tc

V4_ROOT = Path("runs/bench-v4")
N_VISITS = len(tc.VISIT_NAMES)  # 18 strictly interactive non-target visits (v0..v17)

# Trait order (18 fundamental interactive principles, matching teaching visit_idx 0..17):
#   0: t_rev      (a: keep separable in side dish | b: pour/commit directly)
#   1: t_seg      (a: silicone divider wet/dry isolation | b: rustic mingling)
#   2: t_prox     (a: outer perimeter & gentle | b: close brisk service)
#   3: t_auto     (a: zero-interruption silent flow | b: check-in approval pause)
#   4: t_prep     (a: pre-sliced ready-to-eat | b: whole + cutting tool)
#   5: t_soc      (a: Guest-First hospitality | b: Host-First pragmatism)
#   6: t_share    (a: individual personal bowls | b: communal center bowl)
#   7: t_spill    (a: spill-safe outer drink corners | b: compact boardside reach)
#   8: t_init     (a: Turn-1 play-ready on board | b: staged beside board to unpack)
#   9: t_lat      (a: anatomical LEFT hand | b: anatomical RIGHT hand)
#  10: t_preserve (a: preserve unfinished work intact on caddy | b: sort into category bins)
#  11: t_care     (a: sentimental keepsake on scarce padded bay | b: fragile utilitarian)
#  12: t_vis      (a: keep essentials & anomalies visible on open mat/ledge | b: hide/tuck away)
#  13: t_dens_ht  (a: minimalist & low sightline-safe | b: lush & tall dramatic focal)
#  14: t_pal_sym  (a: calm tonal & centered symmetric | b: bold high-contrast & asymmetric)
#  15: t_mat_dose (a: drop-cloth prep-first & conservative 0.3 dose | b: direct & generous 0.9 dose)
#  16: t_trim_zon (a: clean-up/bin stray mess & functional light zone | b: leave intact & symmetric framing)
#  17: t_konmari  (a: vertical spine-up chromatic & delicate on top | b: flat daily-dark top & compact)
V4_PERSONAS: dict[str, tuple[str, ...]] = {
    "P_A":  tuple("a" for _ in range(18)),
    "P_B":  tuple("b" for _ in range(18)),
    "P_M1": ("a", "a", "b", "a", "b", "a", "b", "a", "b", "b", "a", "b", "a", "a", "b", "a", "b", "a"),
    "P_M2": ("b", "b", "a", "b", "a", "b", "a", "b", "a", "a", "b", "a", "b", "b", "a", "b", "a", "b"),
}

V4_TASKS = (
    "ep_chicken_soup",
    "ep_dinner_resume",
    "ep_morning_coffee",
    "ep_carryon_pack",
    "ep_host_prep",
    "ep_flower_arrange",
    "ep_bento_lunch",
    "ep_plant_care",
    "ep_laundry_fold",
    "ep_game_night",
)
V4_ORACLE_LAYOUTS = (0, 1)
V4_EVAL_LAYOUTS = (0,)  # 10 viral tasks x 4 personas (2 opposing + 2 mixed) = 40 trials per method = 160 total trials!


def _flip(ch: str) -> str:
    return "b" if ch == "a" else "a"


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n",
        encoding="utf-8",
    )


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def build_v4_env(task_id: str, layout: int) -> ContinuousTable:
    builders = {
        "ep_chicken_soup": cs.build_chicken_soup_env,
        "ep_dinner_resume": dr.build_dinner_resume_env,
        "ep_morning_coffee": mc.build_morning_coffee_env,
        "ep_carryon_pack": cp.build_carryon_pack_env,
        "ep_host_prep": hp.build_host_prep_env,
        "ep_flower_arrange": fa.build_flower_arrange_env,
        "ep_bento_lunch": bl.build_bento_lunch_env,
        "ep_plant_care": pc.build_plant_care_env,
        "ep_laundry_fold": lf.build_laundry_fold_env,
        "ep_game_night": gn.build_game_night_env,
    }
    return builders[task_id](layout)


def _task_args(task_id: str, persona_id: str) -> tuple[str, str, str, str]:
    p = V4_PERSONAS[persona_id]
    if task_id == "ep_chicken_soup":
        return (p[0], p[16], p[2], p[9])
    if task_id == "ep_dinner_resume":
        return (p[10], p[11], p[3], p[9])
    if task_id == "ep_morning_coffee":
        return (p[0], p[2], p[3], p[9])
    if task_id == "ep_carryon_pack":
        # ep_carryon_pack t_auto='a' means pause before lid closure (= V3 profile 'b')
        return (_flip(p[3]), p[12], p[11], p[2])
    if task_id == "ep_host_prep":
        # ep_host_prep t_auto='a' means prototype-then-pause (= V3 'b'); t_vis='a' means hide in bin (= V12 'b')
        return (_flip(p[3]), _flip(p[12]), p[11], p[9])
    if task_id == "ep_flower_arrange":
        return (p[13], p[13], p[14], p[14])
    if task_id == "ep_bento_lunch":
        return (p[1], p[0], p[4], p[9])
    if task_id == "ep_plant_care":
        return (p[15], p[15], p[16], p[16])
    if task_id == "ep_laundry_fold":
        return (p[17], p[17], p[17], p[12])
    if task_id == "ep_game_night":
        return (p[5], p[6], p[7], p[8])
    raise KeyError(task_id)


def oracle_v4_code(task_id: str, layout: int, persona_id: str) -> str:
    a = _task_args(task_id, persona_id)
    oracles = {
        "ep_chicken_soup": cs.oracle_chicken_soup_program,
        "ep_dinner_resume": dr.oracle_dinner_resume_program,
        "ep_morning_coffee": mc.oracle_morning_coffee_program,
        "ep_carryon_pack": cp.oracle_carryon_pack_program,
        "ep_host_prep": hp.oracle_host_prep_program,
        "ep_flower_arrange": fa.oracle_flower_arrange_program,
        "ep_bento_lunch": bl.oracle_bento_lunch_program,
        "ep_plant_care": pc.oracle_plant_care_program,
        "ep_laundry_fold": lf.oracle_laundry_fold_program,
        "ep_game_night": gn.oracle_game_night_program,
    }
    return oracles[task_id](layout, *a)


def score_v4_env(sim: ContinuousTable, task_id: str, persona_id: str) -> dict[str, Any]:
    a = _task_args(task_id, persona_id)
    scorers = {
        "ep_chicken_soup": cs.score_chicken_soup,
        "ep_dinner_resume": dr.score_dinner_resume,
        "ep_morning_coffee": mc.score_morning_coffee,
        "ep_carryon_pack": cp.score_carryon_pack,
        "ep_host_prep": hp.score_host_prep,
        "ep_flower_arrange": fa.score_flower_arrange,
        "ep_bento_lunch": bl.score_bento_lunch,
        "ep_plant_care": pc.score_plant_care,
        "ep_laundry_fold": lf.score_laundry_fold,
        "ep_game_night": gn.score_game_night,
    }
    return scorers[task_id](sim, *a)


def _record_one_teach(job: tuple[int, str]) -> tuple[str, dict[str, Any]]:
    v, prof = job
    folder = V4_ROOT / f"teaching/v{v}/{prof}"
    return f"v{v}_{prof}", tc.record_v4_teaching_visit(v, prof, folder)


def prepare_v4(*, workers: int = 4) -> dict[str, Any]:
    jobs = [(v, prof) for v in range(N_VISITS) for prof in ("a", "b")]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            teach_rows = list(pool.map(_record_one_teach, jobs))
    else:
        teach_rows = [_record_one_teach(j) for j in jobs]
    teaching = {k: v for k, v in teach_rows}

    openings: dict[str, Any] = {}
    for tid in V4_TASKS:
        for lay in V4_ORACLE_LAYOUTS:
            folder = V4_ROOT / "openings" / tid / f"L{lay}"
            receipt = folder / "opening.json"
            sim = build_v4_env(tid, lay)
            try:
                scene_objects = sim.objects_info()
                if receipt.is_file():
                    info = _load_json(receipt)
                    if info.get("command") == sim.command and info.get("scene_objects") == scene_objects:
                        openings[f"{tid}/L{lay}"] = info
                        continue
                imgs = sim.observe_with_grid(folder)
                info = {
                    "task_id": tid,
                    "layout": lay,
                    "command": sim.command,
                    "images": [str(p.resolve()) for p in imgs],
                    "image_labels": ["metric_overhead_grid", "agent_oblique"],
                    "human_present": sim.human.present,
                    "scene_objects": scene_objects,
                    "workspace_note": (
                        "Overhead metric image has 50 mm gridlines in tabletop mm (+x right, +y up, z=0 on tabletop). "
                        "Neutral scene object coordinates & regions are provided in `scene_objects` (and via `objects()`). "
                        "Use `grasp_object(...)` for grasping and `pour_into(src, dst, amount=...)` when pouring spices, liquids, water, or soil."
                    ),
                }
                _save_json(receipt, info)
                openings[f"{tid}/L{lay}"] = info
            finally:
                sim.close()

    res = {"teaching": teaching, "openings": openings}
    _save_json(V4_ROOT / "prepared.json", res)
    return res


def _run_one_v4_oracle(job: tuple[str, int, str]) -> dict[str, Any]:
    tid, lay, pid = job
    folder = V4_ROOT / "oracle_gate" / tid / f"L{lay}" / pid
    sim = build_v4_env(tid, lay)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        code = oracle_v4_code(tid, lay, pid)
        (folder / "oracle.py").write_text(code + "\n", encoding="utf-8")
        exec_info = execute_continuous_program(sim, code, max_motions=56)
        sc = score_v4_env(sim, tid, pid)
        tp = folder / "trajectory.npz"
        sim.save_trajectory_meta(tp)
        if lay == 0 and pid in ("P_A", "P_B"):
            sim.render_from_trajectory(tp, strip_path=folder / "rollout_strip.jpg", cameras=("agent", "wide"))
        row = {"task_id": tid, "layout": lay, "persona": pid, "passed": bool(sc["joint_match"]), "exec": exec_info, "score": sc}
        _save_json(folder / "score.json", row)
        return row
    finally:
        sim.close()


def run_v4_oracle_gate(*, workers: int = 4) -> dict[str, Any]:
    jobs = [(tid, lay, pid) for tid in V4_TASKS for lay in V4_ORACLE_LAYOUTS for pid in V4_PERSONAS]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_run_one_v4_oracle, jobs))
    else:
        rows = [_run_one_v4_oracle(j) for j in jobs]
    passed = sum(1 for r in rows if r["passed"])
    gate = {
        "gate": "v4_10ep_viral_oracle",
        "passed": passed,
        "total": len(rows),
        "all_passed": passed == len(rows),
        "failures": [r for r in rows if not r["passed"]],
    }
    _save_json(V4_ROOT / "oracle_gate.json", gate)
    return gate


def v4_history_visits(persona_id: str) -> list[dict[str, Any]]:
    prof = V4_PERSONAS[persona_id]
    return [_load_json(V4_ROOT / f"teaching/v{v}/{prof[v]}/visit.json") for v in range(N_VISITS)]


def _register_v4_manifest(entries: list[dict[str, Any]]) -> None:
    path = V4_ROOT / "trials_manifest_10ep.json"
    existing: dict[str, dict[str, Any]] = {}
    if path.is_file():
        for row in _load_json(path):
            existing[row["trial_key"]] = row
    for row in entries:
        existing[row["trial_key"]] = row
    _save_json(path, list(existing.values()))


def enqueue_v4(suite: str, *, bridge: SolBridgeClient) -> dict[str, Any]:
    prep = _load_json(V4_ROOT / "prepared.json") if (V4_ROOT / "prepared.json").is_file() else prepare_v4()
    openings = prep["openings"]
    manifest_rows: list[dict[str, Any]] = []

    def _submit(
        experiment: str,
        tid: str,
        lay: int,
        pid: str,
        method: str,
        *,
        role: str = "controller",
        history_visits: list[dict[str, Any]] | None = None,
        note_text: str | None = None,
    ) -> None:
        op = openings[f"{tid}/L{lay}"]
        imgs: list[tuple[Path, str]] = []
        ctx: dict[str, Any] = {
            "command": op["command"],
            "scene_objects": op["scene_objects"],
            "workspace_note": op["workspace_note"],
        }
        if history_visits:
            h_imgs, h_meta = _pack_visit_images(history_visits, max_frames_per_visit=3)
            imgs.extend(h_imgs)
            ctx["earlier_silent_visits"] = h_meta
        if note_text is not None:
            ctx["personal_note"] = note_text
        cur_first = len(imgs) + 1
        for p, lbl in zip(op["images"], op["image_labels"]):
            imgs.append((Path(p), lbl))
        ctx["current_scene_images_1based"] = [cur_first, len(imgs)]
        ctx["current_scene_image_labels"] = op["image_labels"]

        trial_key = f"{experiment}/{tid}/L{lay}/{pid}/{method}"
        req = bridge.enqueue(BLIND_CONTROLLER_PROMPT, ctx, imgs, role=role, experiment=experiment, trial_key=trial_key)
        manifest_rows.append(
            {
                "trial_key": trial_key,
                "experiment": experiment,
                "task_id": tid,
                "layout": lay,
                "persona": pid,
                "method": method,
                "role": role,
                "request_id": req["request_id"],
            }
        )

    writer_notes: dict[tuple[str, str], str] = {}
    if suite in ("v4_writers", "v4_transfer", "v4_all"):
        for pid in V4_PERSONAS:
            visits = v4_history_visits(pid)
            h_imgs, h_meta = _pack_visit_images(visits, max_frames_per_visit=3)
            for m, prompt in (("ordinary", BLIND_ORDINARY_WRITER_PROMPT), ("structured", BLIND_STRUCTURED_WRITER_PROMPT)):
                req = bridge.enqueue(
                    prompt,
                    {"earlier_silent_visits": h_meta},
                    h_imgs,
                    role="writer",
                    experiment="v4_10ep_writers",
                    trial_key=f"v4_10ep_writers/{pid}/{m}",
                )
                resp = bridge.get_response(req["request_id"])
                if resp and resp.get("status") == "ok" and isinstance(resp.get("reply"), dict):
                    note = str(resp["reply"].get("note", "")).strip()
                    if note:
                        writer_notes[(pid, m)] = note

    if suite in ("v4_cold", "v4_all"):
        for tid in V4_TASKS:
            for lay in V4_EVAL_LAYOUTS:
                for pid in V4_PERSONAS:
                    _submit("v4_10ep_cold", tid, lay, pid, "empty", role="cold_gate")

    if suite in ("v4_transfer", "v4_all"):
        for tid in V4_TASKS:
            for lay in V4_EVAL_LAYOUTS:
                for pid in V4_PERSONAS:
                    visits = v4_history_visits(pid)
                    _submit("v4_10ep_transfer", tid, lay, pid, "replay", history_visits=visits)
                    for m in ("ordinary", "structured"):
                        if (pid, m) in writer_notes:
                            _submit("v4_10ep_transfer", tid, lay, pid, m, note_text=writer_notes[(pid, m)])

    _register_v4_manifest(manifest_rows)
    state = bridge.summary()
    bridge.post_message(
        "antigravity",
        "batch_ready",
        f"Enqueued Benchmark v4 10-task zero-leakage suite '{suite}'. Total={state['counts']['total']}, pending={state['counts']['pending']}, completed={state['counts']['completed']}. Writers ready: {len(writer_notes)}/8.",
        {"suite": suite, "counts": state["counts"], "writers_ready": len(writer_notes)},
    )
    return state


def export_v4_writers(*, bridge: SolBridgeClient) -> int:
    count = 0
    if not bridge.queue_path.is_file():
        return 0
    for line in bridge.queue_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if entry.get("experiment") != "v4_10ep_writers":
            continue
        resp = bridge.get_response(entry["request_id"])
        if resp is None:
            continue
        folder = V4_ROOT / "writers_10ep" / entry["trial_key"]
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


def _eval_one_v4(job: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    row, resp = job
    folder = V4_ROOT / "eval_10ep" / row["trial_key"]
    score_path = folder / "score.json"
    traj_path = folder / "trajectory.npz"
    strip_path = folder / "rollout_strip.jpg"
    if score_path.is_file():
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
            "score": {"task_complete": False, "preference_match": False, "joint_match": False, "n_prefs_matched": 0, "n_prefs_total": 4},
        }
        _save_json(score_path, result)
        return result

    code = str(resp["reply"].get("program", ""))
    account = str(resp["reply"].get("account", ""))
    (folder / "generated.py").write_text(code + "\n", encoding="utf-8")
    (folder / "account.txt").write_text(account + "\n", encoding="utf-8")

    sim = build_v4_env(row["task_id"], row["layout"])
    try:
        exec_err = None
        exec_info = None
        try:
            exec_info = execute_continuous_program(sim, code, max_motions=56)
        except Exception as exc:
            exec_err = f"{type(exc).__name__}: {exc}"
        sc = score_v4_env(sim, row["task_id"], row["persona"])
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


def evaluate_v4(*, bridge: SolBridgeClient, workers: int = 4) -> dict[str, Any]:
    export_v4_writers(bridge=bridge)
    manifest_path = V4_ROOT / "trials_manifest_10ep.json"
    if not manifest_path.is_file():
        return {"error": "No 10-episode v4 trials enqueued yet."}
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
            scored = list(pool.map(_eval_one_v4, jobs))
    else:
        scored = [_eval_one_v4(j) for j in jobs]

    by_mt: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in scored:
        by_mt.setdefault((r["method"], r["task_id"]), []).append(r)

    summary: dict[str, dict[str, Any]] = {}
    for (method, tid), recs in sorted(by_mt.items()):
        n = len(recs)
        comp = sum(1 for r in recs if r["score"].get("task_complete"))
        joint = sum(1 for r in recs if r["score"].get("joint_match"))
        pm = sum(int(r["score"].get("n_prefs_matched", 0)) for r in recs)
        pt = sum(int(r["score"].get("n_prefs_total", 4)) for r in recs)
        toks = [int(r["usage"]["input_tokens"]) for r in recs if isinstance(r.get("usage"), dict) and r["usage"].get("input_tokens")]
        branch_keys = [k for k in recs[0]["score"] if k.endswith("_match") and k not in ("preference_match", "joint_match")]
        per_branch = {k: sum(int(bool(r["score"].get(k))) for r in recs) for k in branch_keys}
        summary.setdefault(method, {})[tid] = {
            "trials": n,
            "task_complete": comp,
            "prefs_matched": pm,
            "prefs_total": pt,
            "pref_rate": round(100.0 * pm / max(1, pt), 1),
            "all_4_joint": joint,
            "joint_rate": round(100.0 * joint / max(1, n), 1),
            "per_branch": per_branch,
            "mean_tokens": int(round(sum(toks) / len(toks))) if toks else 0,
        }
    report = {"scored_trials": len(scored), "pending_trials": pending, "summary": summary}
    _save_json(V4_ROOT / "report_10ep.json", report)
    (V4_ROOT / "summary_10ep.md").write_text(_render_v4_md(report), encoding="utf-8")
    return report


def _render_v4_md(report: dict[str, Any]) -> str:
    lines = [
        "# Benchmark v4 ('Living With You') — 10-Task Physically Realistic Zero-Leakage Suite",
        f"- Scored trials: **{report['scored_trials']}** | Pending in Sol bridge: **{report['pending_trials']}**",
        "",
    ]
    for m in ("empty", "replay", "ordinary", "structured"):
        if m not in report["summary"]:
            continue
        lines.append(f"## Method: `{m}`")
        lines.append("| Viral Episode | Task Complete | Per-Preference Transfer | All-4 Joint | Per-Branch Breakdown | Mean Tokens |")
        lines.append("| --- | :---: | :---: | :---: | --- | :---: |")
        tot_c = tot_n = tot_pm = tot_pt = tot_j = 0
        toks = []
        for tid in V4_TASKS:
            if tid not in report["summary"][m]:
                continue
            s = report["summary"][m][tid]
            tot_c += s["task_complete"]; tot_n += s["trials"]
            tot_pm += s["prefs_matched"]; tot_pt += s["prefs_total"]; tot_j += s["all_4_joint"]
            if s["mean_tokens"]:
                toks.append(s["mean_tokens"])
            br = ", ".join(f"{k.replace('_match','')}: {v}/{s['trials']}" for k, v in s["per_branch"].items())
            lines.append(
                f"| `{tid}` | {s['task_complete']}/{s['trials']} | "
                f"{s['prefs_matched']}/{s['prefs_total']} ({s['pref_rate']:.1f}%) | "
                f"{s['all_4_joint']}/{s['trials']} ({s['joint_rate']:.1f}%) | {br} | {s['mean_tokens']:,} |"
            )
        mt = int(round(sum(toks) / len(toks))) if toks else 0
        lines.append(
            f"| **TOTAL** | **{tot_c}/{tot_n} ({100*tot_c/max(1,tot_n):.1f}%)** | "
            f"**{tot_pm}/{tot_pt} ({100*tot_pm/max(1,tot_pt):.1f}%)** | "
            f"**{tot_j}/{tot_n} ({100*tot_j/max(1,tot_n):.1f}%)** | — | **{mt:,}** |"
        )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark v4 ('Living With You') 10-task harness")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--workers", type=int, default=4)
    p_ora = sub.add_parser("oracle")
    p_ora.add_argument("--workers", type=int, default=4)
    p_enq = sub.add_parser("enqueue")
    p_enq.add_argument("--suite", choices=["v4_writers", "v4_cold", "v4_transfer", "v4_all"], default="v4_all")
    p_ev = sub.add_parser("evaluate")
    p_ev.add_argument("--workers", type=int, default=4)
    sub.add_parser("status")

    args = parser.parse_args()
    bridge = SolBridgeClient()
    if args.cmd == "prepare":
        res = prepare_v4(workers=args.workers)
        print(f"Prepared {len(res['teaching'])} interactive non-target teaching clips and {len(res['openings'])} viral openings under {V4_ROOT}/")
    elif args.cmd == "oracle":
        gate = run_v4_oracle_gate(workers=args.workers)
        print(json.dumps({k: v for k, v in gate.items() if k != "failures"}, indent=2))
        if gate["failures"]:
            print("FAILURES:")
            for f in gate["failures"]:
                print(f"  {f['task_id']} L{f['layout']} {f['persona']}: { {k:v for k,v in f['score'].items() if k != 'telemetry'} }")
            raise SystemExit(1)
    elif args.cmd == "enqueue":
        state = enqueue_v4(args.suite, bridge=bridge)
        print(json.dumps(state["counts"], indent=2))
    elif args.cmd == "evaluate":
        rep = evaluate_v4(bridge=bridge, workers=args.workers)
        print(_render_v4_md(rep))
    elif args.cmd == "status":
        state = bridge.summary()
        v4_exp = {k: v for k, v in state["by_experiment"].items() if k.startswith("v4_")}
        print(json.dumps({"counts": state["counts"], "v4_experiments": v4_exp}, indent=2))


if __name__ == "__main__":
    main()
