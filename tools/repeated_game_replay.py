"""Diagnostic: replay a valid controller-local function named like an internal VM primitive."""

import argparse
import ast
from pathlib import Path

from tools.accessible_game_code import PREFIX
from tools.repeated_fabric_game import start, stop
from tools.repeated_game_scene import probe
from visual_prefs.cartesian_camera import DepthView
from visual_prefs.cartesian_program import execute
from visual_prefs.interaction_study import load, save
from visual_prefs.native_suite_env import pose_path


def run(trial, seed):
    original = load(trial / "score.json")
    if original["execution"].get("error") != "Invalid helper definition":
        raise ValueError("This diagnostic only addresses a public local-function collision")
    tree = ast.parse((trial / "program.py").read_text())
    if not any(isinstance(n, ast.FunctionDef) and n.name == "move" for n in ast.walk(tree)):
        raise ValueError("No conflicting local helper")
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    unused = "controller_local_move"
    while unused in names:
        unused += "_local"
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name == "move":
            n.name = unused
        if isinstance(n, ast.Name) and n.id == "move":
            n.id = unused
    dest = trial / "diagnostic-local-name"
    if dest.exists():
        raise FileExistsError(dest)
    sim = probe(seed)
    try:
        start(sim, dest)
        depth = DepthView(sim)
        for cam in ("metric", "agent"):
            depth.sample(cam, 0, 0)

        def drive(x, y, z, a, b, c, pad):
            if (
                not all(-250 <= v <= 250 for v in (x, y, a, b))
                or not 16 <= z <= 78
                or not -5 <= c <= 65
                or pad != 0
            ):
                raise ValueError("Outside tabletop carry limits")
            pose_path(
                sim, (x, y), (a, b), z - 15, release_height=max(3, c + 19), open_gap=55, lift=105
            )
            return sim.state().tolist()

        source = ast.unparse(tree)
        (dest / "program.py").write_text(source)
        try:
            outcome = execute(
                PREFIX + source,
                move=drive,
                surface=depth.sample,
                state=lambda: sim.state().tolist(),
                max_moves=8,
            )
        except ValueError as exc:
            outcome = {"error": str(exc)}
        sim.advance(150)
        save(
            dest / "diagnostic.json",
            dict(
                label="post hoc mechanical replay; excluded from primary scoring",
                execution=outcome,
                score=sim.score(),
            ),
        )
    finally:
        stop(sim)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("seed", type=int)
    a = p.parse_args()
    run(a.folder, a.seed)
