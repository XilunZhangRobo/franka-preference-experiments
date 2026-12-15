"""Re-run board transfer with the spectator's hands clear of the work surface."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

from visual_prefs import native_suite as suite
from visual_prefs.interaction_study import load, save, sha, snapshot
from visual_prefs.scene import Scene

ROOT = Path(__file__).resolve().parents[1]
PRIMARY = ROOT / "runs/native-five-v1"
OUT = ROOT / "runs/native-game-clear-v1"
ARMS = ("cold", "matched", "direct")
SETBACK = 0.34
original_person = Scene.person


def setback(scene, x=0, y=0.44, yaw=0):
    return original_person(scene, x=x, y=y + SETBACK, yaw=yaw)


def bounds(sim):
    av = sim.scene.avatar
    ys = []
    for side in ("left", "right"):
        joints, weights, rel = av.pads[side]
        verts = av.pos[joints] + np.einsum("nkij,nkj->nki", av.rot[joints], rel)
        world = np.einsum("nk,nki->ni", weights, verts) @ av.yaw.T + av.origin
        ys.append(float(np.min(world[:, 1])))
    return ys


def freeze():
    primary = load(PRIMARY / "plan.json")
    for f, expected in primary["sources"].items():
        if sha(ROOT / "visual_prefs" / f) != expected:
            raise ValueError(f"Source changed: {f}")
    folder = OUT / "game"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("personal-note.md", "no-feedback-note.md"):
        data = (PRIMARY / "game" / name).read_bytes()
        if (folder / name).exists() and (folder / name).read_bytes() != data:
            raise ValueError("Stored note differs")
        (folder / name).write_bytes(data)
    phase = "transfer"
    seed = suite.SEEDS[phase]
    baseline = suite.NativeTable("game", phase, seed)
    try:
        with patch.object(Scene, "person", setback):
            sim = suite.NativeTable("game", phase, seed)
        try:
            if not all(np.allclose(baseline.initial[k], v) for k, v in sim.initial.items()):
                raise ValueError("Moving the participant altered initial object poses")
            before, after = bounds(baseline), bounds(sim)
            if min(after) < 0.27:
                raise ValueError("At least one hand remains above the tabletop")
            sim.module.calibration(sim, phase)
            sim.advance(250)
            measured = sim.metrics()
            if not (measured["task_complete"] and measured["preference_match"]):
                raise ValueError("Physical calibration failed")
            snapshot(
                folder / "calibration.json",
                {"transfer": {"seed": seed, "command": sim.command, "final": measured}},
            )
            snapshot(
                OUT / "plan.json",
                {
                    "design": "Post-inspection sensitivity check on the original game transfer layout. The spectator is seated 340 mm farther back; no other change to scene, commands, notes or scoring. Compare three fresh draws with the corresponding primary arms.",
                    "jobs": [
                        {
                            "family": "game",
                            "phase": phase,
                            "arm": a,
                            "seed": seed,
                            "command": suite.DIRECT["game"] if a == "direct" else sim.command,
                            "rule": suite.rule("game", phase),
                        }
                        for a in ARMS
                    ],
                    "table_rear_y_m": 0.27,
                    "closest_hand_surface_y_m": {"original": before, "setback": after},
                    "sources": primary["sources"],
                    "source_sha256": sha(Path(__file__)),
                    "primary_sha256": sha(PRIMARY / "plan.json"),
                    "model": primary["model"],
                    "prompt": suite.PROMPT,
                },
            )
        finally:
            sim.close()
    finally:
        baseline.close()


def trial(arm):
    with patch.object(Scene, "person", setback):
        r = suite.episode(OUT, "game", "transfer", arm)
    print(arm, r["matched"], r["waypoints"], r["stop"], flush=True)
    return r


if __name__ == "__main__":
    freeze()
    with ProcessPoolExecutor(max_workers=3) as pool:
        save(OUT / "results.json", list(pool.map(trial, ARMS)))
