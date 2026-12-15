"""Write or replay one autonomous Astra program for the simulated watering-can transfer."""

import argparse
from pathlib import Path

from visual_prefs.cartesian_camera import DepthView
from visual_prefs.cartesian_pilot import validate
from visual_prefs.cartesian_program import PROGRAM_GUIDE, execute
from visual_prefs.five_study import Experiment
from visual_prefs.interaction_study import load, save, sha, snapshot
from visual_prefs.native_suite_env import LIMITS, SEEDS, NativeTable
from visual_prefs.program_study import BASE, pixel_ruler

INSTRUCTION = (
    "Write one complete Python program to perform the supplied user task with the parallel gripper of a simulated Franka. "
    "You see the 640x480 overhead and oblique images, in that order. Cyan rulers are raw pixels. "
    "White overhead grid is in mm at tabletop height; perspective displaces elevated objects. "
    "Use surface(camera,u,v) in your program if useful to find the observed surface XYZ in mm. Use at most 24 "
    "pixels. You may query neighboring pixels in bounded loops, accounting for occlusion or background. "
    "Sensor reads are of the initial images. Coordinates x increase to the right of overhead, y up, "
    "z is height above tabletop. Use absolute fingertip-center targets and aperture in mm, angles in degrees. "
    "At zero rotation the gripper points down and closes along y; zero gap commands closure. "
    "Your code can branch on measured pose and jaw gap from move or state. The simulation runs your program once, "
    "with up to 12 motions. No new model reply during execution. "
    + PROGRAM_GUIDE
    + ' Return only {"program":"your code"}.'
)


def main(out, source=None):
    if out.exists() and any(out.iterdir()) and not (out / "plan.json").exists():
        raise ValueError("Output must be new or a prior run of this example")
    out.mkdir(parents=True, exist_ok=True)
    family, phase = "photo", "transfer"
    sim = NativeTable(family, phase, SEEDS[phase])
    note = (BASE / family / "personal-note.md").read_text()
    policy = {
        "command": sim.command,
        "personal_note": note,
        "bounds_min_max": LIMITS.tolist(),
        "current_gripper_state": sim.state().round(2).tolist(),
    }
    plan = {
        "phase": phase,
        "family": family,
        "seed": SEEDS[phase],
        "instruction": INSTRUCTION,
        "context": policy,
        "script_sha256": sha(Path(__file__)),
        "model": "gpt-6.2-astra" if source is None else None,
        "supplied_program_sha256": sha(source) if source else None,
        "design": "One model call from the initial cameras and historical note, or execute the supplied source for deterministic replay. One execution; no model feedback or repairs.",
    }
    try:
        snapshot(out / "plan.json", plan)
        sim.record(out)
        images = sim.observe(out / "images")
        pixel_ruler(images)
        if source:
            code = source.read_text()
        else:
            payload = Experiment(out, 1).ask(out / "model", INSTRUCTION, policy, images)
            code = payload["program"]
        (out / "maneuver.py").write_text(code)
        depth = DepthView(sim)
        for cam in ("metric", "agent"):
            depth.sample(cam, 0, 0)
        samples, points = [], []

        def sense(cam, u, v):
            if len(samples) >= 24:
                raise ValueError("At most 24 pixel samples")
            val = depth.sample(cam, u, v)
            point = [round(float(n), 2) for n in val] if val is not None else None
            samples.append({"pixel": [cam, u, v], "xyz": point})
            return point

        def move(*pose):
            validate({"waypoints": [list(pose)], "done": False}, LIMITS)
            measured = sim.move(pose)
            points.append({"command": list(pose), "achieved": measured})
            return measured

        error = None
        try:
            result = execute(
                code, move=move, surface=sense, state=lambda: sim.state().round(2).tolist()
            )
        except ValueError as e:
            result = {"moves": len(points), "log": []}
            error = str(e)
        sim.advance(250)
        sim.observe(out / "final")
        physical = sim.metrics()
        final = {
            "matched": bool(
                physical["preference_match"] and physical["task_complete"] and error is None
            ),
            "error": error,
            "measures": physical,
            "samples": samples,
            "motion": points,
            "program_result": result,
        }
    finally:
        sim.close()
    if (out / "result.json").exists() and load(out / "result.json") != final:
        raise ValueError("Existing result differs from replay")
    save(out / "result.json", final)
    print("Matched", final["matched"], "moves", len(points), "error", error, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--program", type=Path, help="Replay the given Astra program without another model call"
    )
    args = parser.parse_args()
    main(args.out.resolve(), args.program)
