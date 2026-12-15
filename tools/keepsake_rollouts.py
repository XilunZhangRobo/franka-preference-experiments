"""Run and score the preregistered packing cells and explicit capability controls."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product

import numpy as np
from PIL import Image

from tools.check_repeated_evidence import verify_turn
from tools.direct_visual_controller import PROMPT
from tools.keepsake_study import ROOT, audit, sequence, shared_visit
from tools.ordering_curriculum import run_program, views
from tools.repeated_five import RepeatedExperiment
from visual_prefs.interaction_study import load, sha, snapshot
from visual_prefs.keepsake_rooms import LAYOUTS, SETS, packing

TIERS = ("clear", "contrast", "routine")
PROFILES = ("print", "family")
METHODS = ("empty", "replay", "incremental", "full")
TASK = "Pack these for the move."
INSTRUCTION = (
    PROMPT
    + " Historical service visits can include individual closeups and time-ordered four-frame camera sheets, read across each row. Dark trailing tiles are padding."
)


def visits(profile, mixed):
    history = [shared_visit()]
    mode = "mixed" if mixed else "clean"
    for i in (1, 2):
        path = ROOT / "visits" / mode / profile / str(i)
        data = load(path / "visit.json")
        history.append((data["command"], [path / f for f in data["files"]]))
    return history


def note_chain(profile, mixed, method):
    history = visits(profile, mixed)
    prior = (ROOT / "writers/shared/note.md").read_text().strip()
    for i in (1, 2):
        dest = ROOT / "writers" / ("mixed" if mixed else "clean") / profile / method / str(i)
        prior = audit(
            dest, prior, history[i : i + 1] if method == "incremental" else history[: i + 1]
        )
    return prior


def register():
    plan = dict(
        tasks=[list(k) for k in product(TIERS, PROFILES, LAYOUTS, METHODS)],
        layouts=LAYOUTS,
        artwork=SETS,
        command=TASK,
        prompt=INSTRUCTION,
        endpoint="All three mounts settled upright touching the packing support, aligned in three distinct slots with gripper open. Score measured occupant of padded slot only after complete.",
        targets={
            "clear": {"print": "item0", "family": "item0"},
            "contrast": {"print": "item1", "family": "item0"},
            "routine": {"print": "item1", "family": "item0"},
        },
        histories="Common mug clip, two service-only visits. Clear and contrast use clean histories. Routine uses those relocations with incidental inspection before or after service. No packing feedback in teaching.",
        decision="One fresh Astra per cell. No participant dialogue. Preserve independent cold draws. No resampling a preference miss.",
        capability="On each layout and stimulus set prompt Astra for each of the two competing placements. Zero mechanical failures required before running that layout; retain any miss.",
    )
    snapshot(ROOT / "registration.json", json.loads(json.dumps(plan)))


def label(tier, profile):
    return "item0" if tier == "clear" or profile == "family" else "item1"


def opening(layout, familiar):
    folder = ROOT / "openings" / ("familiar" if familiar else "novel") / layout
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "opening.json").exists():
        sim = packing(layout, familiar)
        try:
            sim.record(folder)
            current = views(sim, folder, False)
            xs = np.rint(sim.scene.slots * 1000).astype(int).tolist()
            packet = dict(
                command=TASK,
                apparatus=dict(
                    pickup_x_mm=xs,
                    shelf_x_mm=xs,
                    pickup_y_mm=-174,
                    shelf_y_mm=50,
                    calibrated_grasp_height_mm=50,
                    calibrated_yaw_degrees=0,
                    shelf_rise_mm=19,
                    padded_storage_bay_x_mm=xs[sim.padded],
                ),
                current_visit_images=len(current),
            )
        finally:
            sim.close()
        snapshot(
            folder / "opening.json",
            dict(
                packet=packet,
                files=[str(f.relative_to(folder)) for f in current],
                hashes=[sha(f) for f in current],
            ),
        )
    info = load(folder / "opening.json")
    return info["packet"], [folder / f for f in info["files"]]


def trial(tier, profile, layout, method, capability=False):
    familiar = tier == "clear"
    subset = "familiar" if familiar else "novel"
    if capability:
        folder = ROOT / "capability" / subset / layout / profile
    elif method == "stated":
        folder = ROOT / "stated" / layout / profile
    else:
        folder = ROOT / "cells" / tier / profile / layout / method
    if (folder / "score.json").exists():
        verify_turn(folder / "controller")
        return load(folder / "score.json")
    folder.mkdir(parents=True, exist_ok=True)
    packet, current = opening(layout, familiar)
    target = label(tier, profile)
    history = []
    if capability:
        target = "item1" if profile == "print" else "item0"
        slot = LAYOUTS[layout][0].index(int(target[-1]))
        cue = packet["apparatus"]["pickup_x_mm"][slot]
        packet["command"] += f" Put the mount at pickup x={cue} mm in the padded bay."
    elif method == "stated":
        packet["personal_note"] = (
            "For extra protection I prioritize our family keepsakes over my current work."
            if profile == "family"
            else "My wedding print takes priority. When it is absent, I give my current work extra protection before other papers."
        )
    elif method == "replay":
        history, packet["earlier_visits"] = sequence(visits(profile, tier == "routine"))
    elif method != "empty":
        mode = "mixed" if tier == "routine" else "clean"
        packet["personal_note"] = (
            (ROOT / "writers" / mode / profile / method / "2/note.md").read_text().strip()
        )
    if not capability:
        for p in PROFILES:
            cal = load(ROOT / "capability" / subset / layout / p / "score.json")
            if not cal["task_complete"] or not cal["preference_match"]:
                raise RuntimeError("Capability calibration failed")
    reply = RepeatedExperiment(ROOT, 1).ask(
        folder / "controller", INSTRUCTION, packet, history + current
    )
    thread, n = verify_turn(folder / "controller")
    if n != len(history) + len(current):
        raise ValueError("Input receipt length mismatch")
    code = reply["program"]
    (folder / "generated.py").write_text(code + "\n")
    sim = packing(layout, familiar)
    try:
        sim.record(folder)
        actual = views(sim, folder, False)
        # JPEG shadows can vary by two intensity levels across EGL contexts.
        # Compare the full starting state separately from pixel appearance.
        with np.load(current[-1].parent.parent / "poses.npz") as opening_track:
            if (
                not np.array_equal(opening_track["qpos"][0], sim.d.qpos)
                or not np.array_equal(opening_track["mocap_pos"][0], sim.d.mocap_pos)
                or not np.array_equal(opening_track["mocap_quat"][0], sim.d.mocap_quat)
            ):
                raise ValueError("Initial body or hand pose differs from the reference")
        residuals = []
        for old, new in zip(current, actual, strict=True):
            with Image.open(old) as a, Image.open(new) as b:
                delta = np.abs(np.asarray(a, dtype=np.int16) - np.asarray(b, dtype=np.int16))
            residuals.append(
                dict(max_level=int(delta.max()), changed_fraction=float(np.mean(delta != 0)))
            )
        if any(r["max_level"] > 3 or r["changed_fraction"] > 0.001 for r in residuals):
            raise ValueError(f"Opening camera mismatch: {residuals}")
        status, moves = run_program(sim, code)
        score = sim.metrics()
        score.update(
            target=target,
            preference_match=bool(score["task_complete"] and score["protected"] == target),
            moves=moves,
            execution=status,
            thread=thread,
            layout=layout,
            tier=tier,
            profile=profile,
            method=method,
            opening_pixel_residual=residuals,
        )
        sim.observe(folder / "after")
    finally:
        sim.close()
    snapshot(folder / "score.json", score)
    print(folder, score["task_complete"], score["protected"], score["preference_match"], flush=True)
    return score


def parallel(function, jobs, n):
    failures = []
    with ThreadPoolExecutor(max_workers=n) as pool:
        futures = {pool.submit(function, *args): args for args in jobs}
        for f in as_completed(futures):
            try:
                f.result()
            except Exception as exc:
                failures.append((futures[f], repr(exc)))
                print("FAILED", futures[f], repr(exc), flush=True)
    if failures:
        raise RuntimeError(failures)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("capability", "notes", "cells", "stated"))
    p.add_argument("--tier", choices=TIERS)
    args = p.parse_args()
    if args.action == "capability":
        register()
        for fam, layout in product((True, False), LAYOUTS):
            opening(layout, fam)
        parallel(
            trial,
            [
                (t, p, layout, "explicit", True)
                for layout, p, t in product(LAYOUTS, PROFILES, ("clear", "contrast"))
            ],
            3,
        )
    elif args.action == "notes":
        parallel(note_chain, list(product(PROFILES, (False, True), ("full", "incremental"))), 3)
    elif args.action == "stated":
        parallel(
            trial,
            [
                ("contrast", profile, layout, "stated")
                for profile, layout in product(PROFILES, LAYOUTS)
            ],
            2,
        )
    else:
        parallel(
            trial,
            [
                (t, p, layout, m)
                for layout, p, m, t in product(
                    LAYOUTS, PROFILES, METHODS, (args.tier,) if args.tier else TIERS
                )
            ],
            3,
        )


if __name__ == "__main__":
    main()
