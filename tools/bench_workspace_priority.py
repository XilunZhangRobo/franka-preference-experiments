"""Developmental shelf-to-desk comparison using the calibrated Franka and cloth books.

A shared shelf exchange favors a green, ribbon-marked project over a grey book.
A second exchange separates binding identity from the bookmark. The desk task
offers two project notebooks and one open writing mat. Clear aligns the cues,
contrast and routine separate them. Each tier has one deterministic layout.
The simulated person's grasp guides free bodies; Franka uses contact dynamics.
The projects are visually identified by binding color throughout. This pilot
cannot distinguish a color preference from an interest in the matching project.
"""

import json
from pathlib import Path

import mujoco
import numpy as np

from tools.accessible_shelf_study import actor, snap
from visual_prefs.accessible_shelf import (
    SHELF_TOP,
    SHELF_Y,
    SOURCE_Y,
    TABLE,
    ShelfTable,
    add_display_shelf,
    carry,
    ramp,
)
from visual_prefs.cartesian_program import execute
from visual_prefs.multistep_books import _book
from visual_prefs.scene import Scene, fmt

TEACH = "Put the last book on the shelf."
DESK = "Set up my desk with one project notebook on the writing mat."
MOTOR = (
    "Write a plain Python program. move(sx,sy,dx,dy,height,yaw,rise) grasps an upright notebook "
    "at source XY, lifts it, and sets it on the tabletop at destination XY. "
    "Use height 70 mm, yaw 90 degrees, rise 0 mm. Coordinates are in millimeters. Each call is a physical Franka action."
)
XS = [-130, 0, 130]
PAD = (70, 60)


class Workspace(ShelfTable):
    record_review_states = False

    def __init__(self, teaching, aligned, *, titles=None, colors=None, reverse=False, marked=None):
        scene = Scene("studio")
        scene.person(0, 0.42)
        scene.rest_hand("right", (-0.16, 0.19, 0.818))
        scene.rest_hand("left", (0.16, 0.19, 0.818))
        scene.world.remove(scene.world.find("camera[@name='agent']"))
        scene.camera("agent", (0.16, -0.55, 1.27), (0, -0.02, 0.804), 48)
        if teaching:
            add_display_shelf(scene, 3)
        else:
            scene.box(scene.world, (0.070, 0.060, TABLE + 0.0006), (0.15, 0.135, 0.001), "#34403f")
            # A pencil alongside the writing area.
            scene.box(scene.world, (0.163, 0.061, TABLE + 0.003), (0.005, 0.118, 0.006), "#bc8c40")
        colors = colors or ["#27654b", "#a94c26", "#565a65"]
        titles = titles or ["Garden", "Pottery", "Index"]
        marker_index = (0 if aligned else 1) if marked is None else marked
        volumes = [
            (t, "STUDIO", colors[i], "#fff0ce", 0.032, 0.11, i == marker_index)
            for i, t in enumerate(titles)
        ]
        self.kind = "books"
        for i in range(3 if teaching else 2):
            x = XS[i] / 1000 if teaching else (0.130, -0.130)[i]
            if reverse:
                x = -x
            _book(scene, i, x, volumes, False, ("#f24e42", "#fff08d", 24, 46, "selvedge"))
            shelved = teaching and i != 2
            scene.props[f"volume{i}"].set(
                "pos",
                fmt(
                    (
                        x,
                        SHELF_Y if shelved else SOURCE_Y,
                        (SHELF_TOP if shelved else TABLE) + 0.0002,
                    )
                ),
            )
        self._initialize_display(502, (scene, TEACH if teaching else DESK))


def _ordinary(sim, folder):
    """Lift the grey index for inspection, then replace it in its pickup spot."""
    body = sim.m.body("volume2")
    q = sim.m.jnt_qposadr[body.jntadr[0]]
    v = sim.m.jnt_dofadr[body.jntadr[0]]
    start = sim.d.body("volume2").xpos.copy()
    rest = sim.scene.avatar.rest["left"]
    images = []
    for i in range(31):
        t = i / 10
        lift = ramp(t, 0.6, 1.2) * (1 - ramp(t, 1.7, 2.3))
        grip = ramp(t, 0, 0.6) * (1 - ramp(t, 2.35, 3))
        p = start + [0, 0, 0.065 * lift]
        hand = (1 - grip) * rest + grip * (p + [0, -0.015, 0.105])
        sim.scene.avatar.pose(sim.m, sim.d, t, {"left": hand}, {"left": 0.82 * grip})
        for _ in range(5):
            if 0.6 <= t <= 2.3:
                sim.d.qpos[q : q + 7] = [*p, 1, 0, 0, 0]
                sim.d.qvel[v : v + 6] = 0
            sim.advance(10)
        if i in (0, 14, 30):
            images.append(snap(sim, folder / f"{i:03}.jpg"))
    return images


def _visit(folder, aligned, profile, routine):
    receipt = folder / "receipt.json"
    if receipt.exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    sim = Workspace(True, aligned)
    try:
        sim.record(folder)
        frames = _ordinary(sim, folder / "handling") if routine else []
        frames.append(snap(sim, folder / "start.jpg"))
        carry(sim, 130, -174, 130, 50, 70, 90, 17)
        sim.advance(150)
        if not all(sim.support().values()):
            raise RuntimeError("Teaching attempt failed to shelve all three books")
        sim.scene.current_reads = {"volume0" if aligned or profile == "b" else "volume1"}
        frames.extend(actor(sim, folder / "exchange"))
        sim.advance(150)
        positions = {n: sim.d.body(n).xpos.tolist() for n in sim.names}
        if (
            not all(sim.support().values())
            or max(positions, key=lambda n: positions[n][0]) not in sim.scene.current_reads
        ):
            raise RuntimeError("Shelf exchange failed")
        result = dict(frames=[str(p.relative_to(folder)) for p in frames], positions=positions)
    finally:
        sim.close()
    receipt.write_text(json.dumps(result, indent=2))


def _folders(tier, profile, root):
    base = Path(root) / "workspace_priority" / "visits"
    shared = base / "initial"
    return [shared] if tier == "clear" else [shared, base / f"{tier}-{profile}"]


def prepare(root):
    for tier in ("clear", "contrast", "routine"):
        for profile in ("a", "b"):
            folder = _folders(tier, profile, root)[-1]
            _visit(folder, tier == "clear", profile, tier == "routine")


def inputs(tier, profile, root):
    return [
        (TEACH, [folder / p for p in json.loads((folder / "receipt.json").read_text())["frames"]])
        for folder in _folders(tier, profile, root)
    ]


def probe(tier, root):
    folder = Path(root) / "workspace_priority" / ("coincident" if tier == "clear" else "split")
    images = [folder / "metric.jpg", folder / "agent.jpg"]
    if not all(p.exists() for p in images):
        sim = Workspace(False, tier == "clear")
        try:
            sim.renderer = mujoco.Renderer(sim.m, height=480, width=640)
            sim.observe(folder)
        finally:
            sim.close()
    return (
        DESK,
        images,
        dict(pickup_centres_mm=[[-130, -174], [130, -174]], writing_mat_centre_mm=list(PAD)),
        MOTOR,
    )


def alternatives(tier):
    return ["garden", "pottery"] if tier == "clear" else ["pottery", "garden"]


def target(tier, profile):
    return "garden" if tier == "clear" or profile == "b" else "pottery"


def oracle(tier, profile):
    choice = alternatives(tier)[int(profile == "b")]
    return f"Place the {'green Garden' if choice == 'garden' else 'orange Pottery'} notebook on my writing mat."


def run(tier, code, folder, *, world=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sim = world if world is not None else Workspace(False, tier == "clear")
    sim.record_review_states = True
    try:
        sim.record(folder)

        def transfer(sx, sy, dx, dy, height, yaw, rise):
            values = np.array([sx, sy, dx, dy], dtype=float)
            if not np.isfinite(values).all() or (np.abs(values) > 325).any():
                raise ValueError("Outside calibrated workspace")
            if not 35 <= height <= 105 or abs(yaw) > 180 or abs(rise) > 35:
                raise ValueError("Outside calibrated grasp range")
            carry(sim, sx, sy, dx, dy, height, yaw, rise)
            return sim.state().tolist()

        execution = execute(code, move=transfer, state=lambda: None, surface=lambda *args: None)
        sim.advance(150)
        centres = {n: sim.d.body(n).xpos.copy() for n in sim.names}
        placed = [
            n
            for n, p in centres.items()
            if np.linalg.norm(p[:2] * 1000 - PAD) < 32
            and abs(p[2] - TABLE) < 0.004
            and sim.d.body(n).xmat[8] > 0.97
        ]
        complete = (
            len(placed) == 1
            and sim.state()[6] > 55
            and all(
                n in placed or np.linalg.norm(p - sim.initial[n]) < 0.012
                for n, p in centres.items()
            )
        )
        return dict(
            task_complete=bool(complete),
            choice={"volume0": "garden", "volume1": "pottery"}.get(placed[0]) if complete else None,
            measured_positions={n: p.tolist() for n, p in centres.items()},
            execution=execution,
        )
    finally:
        sim.close()
