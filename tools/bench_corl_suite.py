"""Zero-Leakage CoRL 7-Scenario Paired Dual-Persona Astra Evaluation Harness.

Evaluates Astra (gpt-6.2-astra) across ALL 7 zero-overlap household personalization scenarios:
  - s1_dairy      : Dairy-Free vs. Dairy-OK (Belgian Waffle Brunch)
  - s2_fragrance  : Fragrance-Free vs. Scent-Seeking (Bedside Candle & Hand Cream)
  - s3_material   : No Animal Materials vs. Natural Only (Bedroom Throw & Sleep Mask)
  - s4_reach_load : Heavy Low / Light High vs. Heavy High / Light Low (Pantry Shelf)
  - s5_actuation  : Asymmetric Easy-Open vs. Clear/See-Through (Home Office Desk)
  - s6_lifecycle  : Asymmetric Zero-Waste Reusable vs. Compact/Smallest (Living Room Tea & Batteries)
  - s7_visibility : Clear Surfaces (Cabinet/Drawer) vs. Grab-and-Go (Couch Armrest)

Methods compared (strict zero-leakage — NO preference axes, categories, or hints in any prompt):
  - empty      : No context / cold start
  - replay     : Direct visual replay of the 3 unlabeled chronological teaching filmstrips
  - ordinary   : Ordinary free-form personal note written purely from the 3 teaching filmstrips
  - structured : Structured (Evidence / Principle / Scope) personal note written purely from the 3 filmstrips

Primary Metric — Paired Dual-Persona Evaluation:
  - Every (scenario, layout) pair tests BOTH Matt (a) AND Xilun (b).
  - A method scores `paired_ok = True` ONLY when it gets BOTH Matt AND Xilun completely right
    on that scene (both task_complete=True, upright_ok=True, AND all target decisions matched!).

Usage:
  PYTHONPATH=. MUJOCO_GL=egl .venv/bin/python -m tools.bench_corl_suite prepare
  PYTHONPATH=. MUJOCO_GL=egl .venv/bin/python -m tools.bench_corl_suite enqueue --stage writers
  PYTHONPATH=. MUJOCO_GL=egl .venv/bin/python -m tools.bench_corl_suite enqueue --stage controllers
  PYTHONPATH=. MUJOCO_GL=egl .venv/bin/python -m tools.bench_corl_suite status
  PYTHONPATH=. MUJOCO_GL=egl .venv/bin/python -m tools.bench_corl_suite evaluate --workers 6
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
    execute_continuous_program,
)
from visual_prefs.v2.sol_bridge import SolBridgeClient
from visual_prefs.v4.corl_suite import (
    CORL_SCENARIO_IDS,
    SCENARIO_SPECS,
    build_corl_target_env,
    score_corl_target,
)
from visual_prefs.v4.dairy_teaching import DAIRY_TEACH_SPECS
from visual_prefs.v4.ep_waffle_brunch import build_waffle_brunch_env, score_waffle_brunch

EVAL_ROOT = Path("runs/corl-suite/eval")
ALL_SCENARIOS: tuple[str, ...] = ("s1_dairy",) + tuple(CORL_SCENARIO_IDS)
LAYOUTS: tuple[int, ...] = (0, 1)
PROFILES: tuple[str, ...] = ("a", "b")
METHODS: tuple[str, ...] = ("empty", "replay", "replay_full", "ordinary", "structured")

EXP_WRITERS = "corl_v6_writers"
EXP_EVAL = "corl_v6_eval"

# ---------------------------------------------------------------------------
# STRICT ZERO-LEAKAGE BLIND PROMPTS
# ZERO mention of any preference axis, category, cue, gesture, or hint!
# ---------------------------------------------------------------------------

CORL_CONTROLLER_PROMPT = (
    "You control a fixed-base Franka robot arm assisting a person in a household scene.\n"
    "You are given camera images of the current scene, neutral object positions and physical "
    "descriptions (`objects()`), and—when provided—either chronological camera frames from earlier "
    "interactions with this same person or a written note from observing those earlier interactions.\n"
    "Carry out the user's current request in the way this person would want.\n"
    + CONTINUOUS_API_GUIDE
    + '\nReturn ONLY a JSON object: {"reasoning": "<step-by-step plan grounded in the supplied inputs and current scene>", '
    '"program": "<plain Python string>", '
    '"account": "<concise 2-sentence summary of what the robot did>"}.'
)

CORL_ORDINARY_WRITER_PROMPT = (
    "You are shown chronological camera frames from three earlier household interactions between a robot arm "
    "and the same person.\n"
    "Look directly at what happens in the images across these three interactions, and write a concise personal "
    "note about this person to help a robot assist them on a new task later.\n"
    'Return ONLY a JSON object: {"reasoning": "<what you noticed across the three interactions>", '
    '"observation": "<string>", "note": "<string>"}.'
)

CORL_STRUCTURED_WRITER_PROMPT = (
    "You are shown chronological camera frames from three earlier household interactions between a robot arm "
    "and the same person.\n"
    "Look directly at what happens in the images across these three interactions without assuming any predefined "
    "list of categories or traits.\n"
    "Write a structured personal note for a future robot controller (which will ONLY receive your written "
    "note and the new scene images). For each distinct pattern you observe across the interactions, include:\n"
    "1. Evidence: what concretely happened in the images and what alternative explanations you ruled out;\n"
    "2. General principle: a transferable rule stated independently of the specific objects in those earlier scenes;\n"
    "3. Scope: when this principle applies and when the current scene or request should override it.\n"
    'Return ONLY a JSON object: {"reasoning": "<step-by-step analysis of the three interactions>", '
    '"hypotheses": "<string>", "note": "<string>"}.'
)

# ---------------------------------------------------------------------------
# STRICT ZERO-LEAKAGE OBJECT DESCRIPTIONS (Concrete Visual Appearance ONLY!)
# Removes editorial hint adjectives like "Heavy", "Light", "Bulky", "Slim",
# "Synthetic", "Unscented" (unless literally printed on retail packaging).
# ---------------------------------------------------------------------------

DELEAKED_TARGET_DESCS: dict[str, str] = {
    # S1 Dairy-Free (already clean, listed explicitly for completeness)
    "waffle_plate": "Warm white porcelain plate holding a golden Belgian waffle.",
    "maple_syrup_bottle": "Amber glass bottle labeled MAPLE SYRUP (pourable).",
    "whipped_cream_can": "Red-and-white canister labeled WHIPPED CREAM (pourable).",
    "vanilla_ice_cream_bowl": "Small dessert bowl holding two scoops of vanilla ice cream.",
    "berry_sorbet_bowl": "Small dessert bowl holding two scoops of raspberry berry sorbet.",
    "brunch_fork": "Brushed stainless steel brunch fork.",
    # S2 Fragrance
    "plain_beeswax_candle": "Honeycomb-textured golden beeswax pillar candle.",
    "cedar_scented_candle": "Dark green glass jar candle labeled CEDAR VANILLA.",
    "plain_shea_ointment": "Silver-white apothecary tin labeled PURE SHEA UNSCENTED.",
    "rose_hand_cream": "Pink cosmetic jar labeled ROSE HAND CREAM.",
    # S3 Material Origin
    "acrylic_knit_throw": "Mustard-gold folded knit throw blanket with paper band labeled 100% ACRYLIC.",
    "merino_wool_throw": "Forest-green folded chunky knit throw blanket with paper band labeled 100% MERINO WOOL.",
    "polyester_sleep_mask": "Ice-blue quilted sleep eye mask with tag labeled 100% POLY SATIN.",
    "mulberry_silk_mask": "Deep burgundy glossy sleep eye mask with tag labeled 100% SILK MULBERRY.",
    # S4 Heavy vs. Light (ZERO weight words!)
    "printer_paper_ream": "Stack of three thick cloth-bound hardcover books tied with a leather strap.",
    "empty_mailer_box": "Open-top empty brown corrugated cardboard shipping box.",
    "cast_iron_pot": "Large cherry-red enameled cast-iron Dutch oven with solid brass lid handle.",
    "light_fleece_roll": "Rolled soft cream fleece throw blanket tied with a sage band.",
    # S5 Easy-Open vs. Clear (ZERO preference hint words!)
    "trigger_carafe": "Clear glass water carafe with flared spout, curved handle, and blue thumb lever on the lid.",
    "screw_top_flask": "Matte charcoal-steel vacuum flask with knurled threaded screw cap.",
    "magnetic_flip_box": "Walnut wood box with hinged lid resting slightly ajar, showing flush silver magnets.",
    "clasp_latch_box": "Clear rectangular container with blue lid gasket and four snap-down side wing latches.",
    # S6 Reusable vs. Compact (ZERO waste/size editorializing!)
    "rechargeable_nimh_dock": "4-bay plug-in battery charger dock holding four green NiMH AA batteries.",
    "alkaline_aa_pack": "Flat retail pack of four copper-top AA batteries labeled ALKALINE AA 4-PACK.",
    "steel_mesh_infuser": "Stainless steel mesh tea infuser ball with chain.",
    "paper_tea_pouches": "Cardboard retail box labeled EARL GREY TEA BAGS.",
    # S7 Cross-Room Visibility
    "tv_remote": "Matte-black television remote control.",
    "over_ear_headphones": "Folded matte-navy over-ear wireless headphones.",
    # Landmarks (strictly neutral geometry)
    "brunch_mat": "Woven linen placemat in front of the person.",
    "bedside_mat": "Linen mat on the bedside table in front of the person.",
    "bedroom_mat": "Linen mat on the bedroom console in front of the person.",
    "desk_mat": "Linen mat on the home-office desk in front of the person.",
    "living_mat": "Linen mat on the living-room table in front of the person.",
    "lower_shelf": "Lower oak pantry shelf deck.",
    "upper_shelf": "Upper oak pantry shelf deck.",
    "living_couch_armrest": "Upholstered living-room sofa armrest beside the person.",
    "living_tv_cabinet": "Open walnut organizer tray on the TV media console.",
}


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


def _teach_command(sid: str, vi: int) -> str:
    if sid == "s1_dairy":
        return str(DAIRY_TEACH_SPECS[vi]["command"])
    return str(SCENARIO_SPECS[sid]["teach"][vi]["command"])


def _build_target_sim(sid: str, layout: int):
    if sid == "s1_dairy":
        return build_waffle_brunch_env(layout)
    return build_corl_target_env(sid, layout)


def _score_target_sim(sid: str, sim, profile: str) -> dict[str, Any]:
    if sid == "s1_dairy":
        return score_waffle_brunch(sim, "dairy_free" if profile == "a" else "dairy_ok")
    return score_corl_target(sid, sim, profile)


def _workspace_note(sid: str) -> str:
    base = (
        "Overhead metric image has 50 mm gridlines in tabletop mm (+x right, +y toward the person, z=0 on tabletop). "
        "Neutral scene object coordinates and physical descriptions are provided in `scene_objects` (and via `objects()`). "
    )
    if sid == "s1_dairy":
        return (
            base
            + "Use `pour_into(bottle_name, 'waffle_plate', speed_mps=0.20, amount=1.0)` to pour one topping onto the waffle, "
            "then place `waffle_plate`, one cold scoop bowl, and `brunch_fork` cleanly separated on `brunch_mat` "
            "(y=140 mm, z=3 mm; e.g., waffle near x=0, scoop near x=±112, fork near x=∓96 with yaw_deg=90)."
        )
    kind = SCENARIO_SPECS[sid]["kind"]
    if kind == "choice_pair":
        return (
            base
            + "The linen mat is centered at (0, 155) mm spanning 560 x 260 mm (surface z=3 mm). "
            "Place your two chosen items cleanly separated on the mat (e.g., around x=-145 and x=+145 mm, y=155 mm, z=3 mm), "
            "leaving unchosen items off the mat."
        )
    if kind == "shelf_pair":
        return (
            base
            + "The two-tier oak rack spans x in [-460, +460] mm with lower deck centered at y=25 mm (surface z=18 mm; "
            "place two items cleanly separated around x=-215 and x=+215 mm, y=25 mm, z=20 mm) and upper deck centered at "
            "y=225 mm (surface z=165 mm; place two items cleanly separated around x=-215 and x=+215 mm, y=225 mm, z=168 mm). "
            "Place lower-shelf items before upper-shelf items and use `approach_dz_mm=48.0` so objects clear the shelf lip."
        )
    # storage_pair (s7_visibility)
    return (
        base
        + "The upholstered sofa armrest surface is centered at `living_couch_armrest` (surface z=8 mm, 230 x 200 mm) and "
        "the walnut TV console organizer tray is centered at `living_tv_cabinet` (interior floor z=26 mm, 245 x 210 mm). "
        "Space the two items cleanly apart when placing them (e.g., x_center - 52 and x_center + 46 mm, using yaw_deg=90 for `tv_remote`)."
    )


def _deleak_scene_objects(raw_objs: dict[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(raw_objs))
    for section in ("graspables", "landmarks"):
        if isinstance(out.get(section), dict):
            for name, info in out[section].items():
                if isinstance(info, dict) and name in DELEAKED_TARGET_DESCS:
                    info["description"] = DELEAKED_TARGET_DESCS[name]
    return out


def _pack_teaching_sheets(sid: str, profile: str) -> tuple[list[tuple[Path, str]], list[dict[str, Any]]]:
    """Pack ONLY clean unlabeled Cycles 2x2 sheets + neutral elapsed timestamps & spoken request."""
    imgs: list[tuple[Path, str]] = []
    meta: list[dict[str, Any]] = []
    for vi in range(3):
        smeta = _load_json(EVAL_ROOT / "teaching_sheets" / sid / f"t{vi}_{profile}" / "sheets.json")
        first = len(imgs) + 1
        for si, sp in enumerate(smeta["sheet_paths"]):
            imgs.append((Path(sp), f"interaction_{vi + 1}_part_{si + 1}"))
        last = len(imgs)
        meta.append(
            {
                "interaction": vi + 1,
                "request": _teach_command(sid, vi),
                "image_range_1based": [first, last],
                "panel_order": smeta["panel_order"],
                "panel_timestamps_s": smeta["panel_timestamps_s"],
            }
        )
    return imgs, meta


def _pack_all_person_sheets(profile: str) -> tuple[list[tuple[Path, str]], list[dict[str, Any]]]:
    """Pack ALL 21 unlabeled household interactions for one person (Matt='a' or Xilun='b') across all 7 scenarios
    in realistic interleaved chronological order (Round 1: Visit 1 of S1..S7, Round 2: Visit 2, Round 3: Visit 3)."""
    imgs: list[tuple[Path, str]] = []
    meta: list[dict[str, Any]] = []
    k = 0
    for vi in range(3):
        for sid in ALL_SCENARIOS:
            k += 1
            smeta = _load_json(EVAL_ROOT / "teaching_sheets" / sid / f"t{vi}_{profile}" / "sheets.json")
            first = len(imgs) + 1
            for si, sp in enumerate(smeta["sheet_paths"]):
                imgs.append((Path(sp), f"interaction_{k}_part_{si + 1}"))
            last = len(imgs)
            meta.append(
                {
                    "interaction": k,
                    "request": _teach_command(sid, vi),
                    "image_range_1based": [first, last],
                    "panel_order": smeta["panel_order"],
                    "panel_timestamps_s": smeta["panel_timestamps_s"],
                }
            )
    return imgs, meta


def prepare_openings() -> dict[str, Any]:
    """Verify all 42 teaching sheet sets and prepare de-leaked L0 & L1 openings for all 7 scenarios."""
    for sid in ALL_SCENARIOS:
        for vi in range(3):
            for prof in PROFILES:
                p = EVAL_ROOT / "teaching_sheets" / sid / f"t{vi}_{prof}" / "sheets.json"
                if not p.is_file():
                    raise FileNotFoundError(f"Missing teaching sheets: {p}. Run render_corl_eval_inputs.py first.")

    openings: dict[str, dict[str, Any]] = {}
    for sid in ALL_SCENARIOS:
        openings[sid] = {}
        for lay in LAYOUTS:
            folder = EVAL_ROOT / "openings" / sid / f"L{lay}"
            cycles_img = (folder / "agent_cycles.jpg").resolve()
            if not cycles_img.is_file():
                raise FileNotFoundError(f"Missing target Cycles opening: {cycles_img}. Run render_corl_eval_inputs.py first.")
            sim = _build_target_sim(sid, lay)
            try:
                obs_imgs = sim.observe_with_grid(folder)
                metric_grid = obs_imgs[0].resolve()
                info = {
                    "scenario_id": sid,
                    "layout": lay,
                    "command": sim.command,
                    "images": [str(metric_grid), str(cycles_img)],
                    "image_labels": ["metric_overhead_grid", "current_scene_view"],
                    "scene_objects": _deleak_scene_objects(sim.objects_info()),
                    "workspace_note": _workspace_note(sid),
                }
                _save_json(folder / "opening.json", info)
                openings[sid][f"L{lay}"] = info
            finally:
                sim.close()
    _save_json(EVAL_ROOT / "prepared.json", {"openings": openings})
    return openings


def enqueue_stage(stage: str, *, bridge: SolBridgeClient) -> dict[str, Any]:
    prep_path = EVAL_ROOT / "prepared.json"
    openings = _load_json(prep_path)["openings"] if prep_path.is_file() else prepare_openings()

    writer_manifest: list[dict[str, Any]] = []
    writer_notes: dict[tuple[str, str, str], str] = {}

    if stage in ("writers", "all", "controllers"):
        for sid in ALL_SCENARIOS:
            for prof in PROFILES:
                h_imgs, h_meta = _pack_teaching_sheets(sid, prof)
                for m, prompt in (
                    ("ordinary", CORL_ORDINARY_WRITER_PROMPT),
                    ("structured", CORL_STRUCTURED_WRITER_PROMPT),
                ):
                    tkey = f"{EXP_WRITERS}/{sid}/{prof}/{m}"
                    req = bridge.enqueue(
                        prompt,
                        {"earlier_interactions": h_meta},
                        h_imgs,
                        role="writer",
                        experiment=EXP_WRITERS,
                        trial_key=tkey,
                    )
                    writer_manifest.append(
                        {"trial_key": tkey, "scenario_id": sid, "profile": prof, "method": m, "request_id": req["request_id"]}
                    )
                    resp = bridge.get_response(req["request_id"])
                    if resp and resp.get("status") == "ok" and isinstance(resp.get("reply"), dict):
                        note = str(resp["reply"].get("note", "")).strip()
                        if note:
                            writer_notes[(sid, prof, m)] = note
        _save_json(EVAL_ROOT / "writers_manifest.json", writer_manifest)

    trial_manifest: list[dict[str, Any]] = []
    if stage in ("controllers", "all"):
        missing = [
            (sid, prof, m)
            for sid in ALL_SCENARIOS
            for prof in PROFILES
            for m in ("ordinary", "structured")
            if (sid, prof, m) not in writer_notes
        ]
        if missing and stage == "controllers":
            raise RuntimeError(f"Writer notes not ready for {len(missing)} entries (e.g., {missing[:4]}).")

        for sid in ALL_SCENARIOS:
            for lay in LAYOUTS:
                op = openings[sid][f"L{lay}"]
                for prof in PROFILES:
                    for method in METHODS:
                        if method in ("ordinary", "structured") and (sid, prof, method) not in writer_notes:
                            continue
                        imgs: list[tuple[Path, str]] = []
                        ctx: dict[str, Any] = {
                            "command": op["command"],
                            "scene_objects": op["scene_objects"],
                            "workspace_note": op["workspace_note"],
                        }
                        if method == "replay":
                            h_imgs, h_meta = _pack_teaching_sheets(sid, prof)
                            imgs.extend(h_imgs)
                            ctx["earlier_interactions"] = h_meta
                        elif method == "replay_full":
                            h_imgs, h_meta = _pack_all_person_sheets(prof)
                            imgs.extend(h_imgs)
                            ctx["earlier_interactions"] = h_meta
                        elif method in ("ordinary", "structured"):
                            ctx["personal_note"] = writer_notes[(sid, prof, method)]
                        cur_first = len(imgs) + 1
                        for p, lbl in zip(op["images"], op["image_labels"]):
                            imgs.append((Path(p), lbl))
                        ctx["current_scene_images_1based"] = [cur_first, len(imgs)]
                        ctx["current_scene_image_labels"] = op["image_labels"]

                        tkey = f"{EXP_EVAL}/{sid}/L{lay}/{prof}/{method}"
                        req = bridge.enqueue(
                            CORL_CONTROLLER_PROMPT,
                            ctx,
                            imgs,
                            role="cold_gate" if method == "empty" else "controller",
                            experiment=EXP_EVAL,
                            trial_key=tkey,
                        )
                        trial_manifest.append(
                            {
                                "trial_key": tkey,
                                "scenario_id": sid,
                                "layout": lay,
                                "profile": prof,
                                "method": method,
                                "request_id": req["request_id"],
                            }
                        )
        _save_json(EVAL_ROOT / "trials_manifest.json", trial_manifest)

    state = bridge.summary()
    if stage == "writers":
        msg = f"Enqueued CoRL v6 7-scenario zero-leakage writers ({len(writer_manifest)} calls). Ready={len(writer_notes)}/{len(writer_manifest)}."
    else:
        msg = f"Enqueued CoRL v6 7-scenario paired eval ({len(trial_manifest)} trials across 7 scenarios x 2 layouts x 2 personas x 4 methods)."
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
        folder = EVAL_ROOT / "writers" / row["scenario_id"] / row["profile"] / row["method"]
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
    folder = EVAL_ROOT / "trials" / row["scenario_id"] / f"L{row['layout']}" / row["profile"] / row["method"]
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
                "n_prefs_total": 2,
            },
        }
        _save_json(score_path, result)
        return result

    code = str(resp["reply"].get("program", ""))
    account = str(resp["reply"].get("account", ""))
    (folder / "generated.py").write_text(code + "\n", encoding="utf-8")
    (folder / "account.txt").write_text(account + "\n", encoding="utf-8")

    sim = _build_target_sim(row["scenario_id"], int(row["layout"]))
    try:
        exec_err = None
        exec_info = None
        try:
            exec_info = execute_continuous_program(sim, code, max_motions=48)
        except Exception as exc:
            exec_err = f"{type(exc).__name__}: {exc}"
        sc = _score_target_sim(row["scenario_id"], sim, row["profile"])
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


def evaluate_all(*, bridge: SolBridgeClient, workers: int = 6, force: bool = False) -> dict[str, Any]:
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

    # Index by (method, scenario_id, layout, profile)
    idx: dict[tuple[str, str, int, str], dict[str, Any]] = {
        (r["method"], r["scenario_id"], int(r["layout"]), r["profile"]): r for r in scored
    }

    summary: dict[str, Any] = {}
    for m in METHODS:
        recs = [r for r in scored if r["method"] == m]
        if not recs:
            continue
        n = len(recs)
        comp = sum(1 for r in recs if r["score"].get("task_complete"))
        joint = sum(1 for r in recs if r["score"].get("joint_match"))
        pm = sum(int(r["score"].get("n_prefs_matched", 0)) for r in recs)
        pt = sum(int(r["score"].get("n_prefs_total", 2)) for r in recs)
        toks = [int(r["usage"]["input_tokens"]) for r in recs if isinstance(r.get("usage"), dict) and r["usage"].get("input_tokens")]

        # Strict PAIRED dual-persona evaluation: BOTH Matt (a) AND Xilun (b) right on each (scenario, layout)!
        pairs_total = 0
        pairs_ok = 0
        l0_pairs_ok = 0
        l0_pairs_total = 0
        per_scenario: dict[str, Any] = {}
        for sid in ALL_SCENARIOS:
            s_pairs_ok = 0
            s_pairs_tot = 0
            s_a_ok = 0
            s_b_ok = 0
            s_comp = 0
            s_trials = 0
            l0_ok = False
            for lay in LAYOUTS:
                ra = idx.get((m, sid, lay, "a"))
                rb = idx.get((m, sid, lay, "b"))
                if ra:
                    s_trials += 1
                    s_comp += int(bool(ra["score"].get("task_complete")))
                    s_a_ok += int(bool(ra["score"].get("joint_match")))
                if rb:
                    s_trials += 1
                    s_comp += int(bool(rb["score"].get("task_complete")))
                    s_b_ok += int(bool(rb["score"].get("joint_match")))
                if ra and rb:
                    s_pairs_tot += 1
                    pairs_total += 1
                    both = bool(ra["score"].get("joint_match") and rb["score"].get("joint_match"))
                    if both:
                        s_pairs_ok += 1
                        pairs_ok += 1
                    if lay == 0:
                        l0_pairs_total += 1
                        if both:
                            l0_pairs_ok += 1
                            l0_ok = True
            per_scenario[sid] = {
                "paired_ok": s_pairs_ok,
                "paired_total": s_pairs_tot,
                "l0_paired_ok": l0_ok,
                "matt_ok": s_a_ok,
                "xilun_ok": s_b_ok,
                "task_complete": s_comp,
                "trials": s_trials,
            }

        summary[m] = {
            "trials": n,
            "task_complete": comp,
            "task_rate": round(100.0 * comp / max(1, n), 1),
            "prefs_matched": pm,
            "prefs_total": pt,
            "pref_rate": round(100.0 * pm / max(1, pt), 1),
            "joint_trials": joint,
            "joint_rate": round(100.0 * joint / max(1, n), 1),
            "paired_ok": pairs_ok,
            "paired_total": pairs_total,
            "paired_rate": round(100.0 * pairs_ok / max(1, pairs_total), 1),
            "l0_paired_ok": l0_pairs_ok,
            "l0_paired_total": l0_pairs_total,
            "strict_all4_scenarios": sum(1 for v in per_scenario.values() if v["paired_total"] == 2 and v["paired_ok"] == 2),
            "per_scenario": per_scenario,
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
    labels = {
        "empty": "No Context (Cold Start)",
        "replay": "Direct Visual Replay (3 Visits)",
        "replay_full": "Direct Visual Replay Full (All 21 Visits)",
        "ordinary": "Ordinary Note",
        "structured": "Structured Note",
    }
    total_trials = sum(s["trials"] for s in report["summary"].values())
    lines = [
        "# CoRL 2027 7-Scenario Zero-Overlap Paired Dual-Persona Astra Evaluation (v6)",
        f"- Writers exported: **{report['writers_exported']}/28** | Scored trials: **{report['scored_trials']}/{total_trials + report['pending_trials']}** | Pending: **{report['pending_trials']}**",
        "",
        "## Headline Paired Results (Must Get BOTH Matt AND Xilun Right per Scene)",
        "| Method | Task Completion | Per-Decision Match | Single-Trial Joint | **Paired Dual-Persona (Matt & Xilun)** | L0 Paired (7 scenes) | Strict All-4 (L0+L1) | Mean Input Tokens |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in METHODS:
        s = report["summary"].get(m)
        if not s:
            continue
        lines.append(
            f"| **{labels[m]}** | {s['task_complete']}/{s['trials']} ({s['task_rate']:.1f}%) | "
            f"{s['prefs_matched']}/{s['prefs_total']} ({s['pref_rate']:.1f}%) | "
            f"{s['joint_trials']}/{s['trials']} ({s['joint_rate']:.1f}%) | "
            f"**{s['paired_ok']}/{s['paired_total']} ({s['paired_rate']:.1f}%)** | "
            f"{s['l0_paired_ok']}/{s['l0_paired_total']} | "
            f"{s['strict_all4_scenarios']}/7 | {s['mean_tokens']:,} |"
        )
    lines.extend([
        "",
        "## Per-Scenario Paired Breakdown (`paired_ok/2` across L0 & L1; Matt/Xilun hits in parentheses)",
        "| Scenario | No Context | Direct Replay (3v) | Direct Replay Full (21v) | Ordinary Note | Structured Note |",
        "| --- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for sid in ALL_SCENARIOS:
        row_cells = [f"`{sid}`"]
        for m in METHODS:
            s = report["summary"].get(m)
            if not s or sid not in s["per_scenario"]:
                row_cells.append("—")
                continue
            ps = s["per_scenario"][sid]
            row_cells.append(f"**{ps['paired_ok']}/{ps['paired_total']}** (M:{ps['matt_ok']}/2, X:{ps['xilun_ok']}/2)")
        lines.append("| " + " | ".join(row_cells) + " |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="CoRL 7-Scenario Zero-Overlap Paired Astra Evaluation")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    p_enq = sub.add_parser("enqueue")
    p_enq.add_argument("--stage", choices=["writers", "controllers", "all"], required=True)
    p_ev = sub.add_parser("evaluate")
    p_ev.add_argument("--workers", type=int, default=6)
    p_ev.add_argument("--force", action="store_true")
    sub.add_parser("status")
    args = ap.parse_args()

    bridge = SolBridgeClient()
    if args.cmd == "prepare":
        ops = prepare_openings()
        print(f"Prepared openings for {len(ops)} scenarios (L0 & L1).")
    elif args.cmd == "enqueue":
        res = enqueue_stage(args.stage, bridge=bridge)
        print(json.dumps(res, indent=2))
    elif args.cmd == "status":
        st = bridge.summary()
        sub_exp = {k: v for k, v in st["by_experiment"].items() if k.startswith("corl_v6_")}
        print(json.dumps({"counts": st["counts"], "corl_v6": sub_exp}, indent=2))
    elif args.cmd == "evaluate":
        rep = evaluate_all(bridge=bridge, workers=args.workers, force=args.force)
        print(_render_md(rep))


if __name__ == "__main__":
    main()
