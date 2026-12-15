"""Measured simulated encounters and counterbalanced held-out transfer fixtures."""

from itertools import permutations
from pathlib import Path

import mujoco
import numpy as np

from tools import bench_workspace_priority as desk
from tools.accessible_shelf_study import actor, snap
from tools.four_decisions import ROOT as OLD
from tools.four_decisions import module
from tools.keepsake_encounters import capture
from tools.keepsake_rollouts import visits
from tools.keepsake_study import shared_visit
from tools.ordering_curriculum import views
from tools.ordering_participant import _carry
from visual_prefs.accessible_shelf import carry
from visual_prefs.interaction_study import load, sha, snapshot
from visual_prefs.keepsake_rooms import PrintTray, art

ROOT = Path("runs/encounter-transfer-v1")
FAMILIES = ("books", "packing", "batch", "material", "surface")
BOOKS = [
    ("River", "Orchard", "Atlas"),
    ("Reeds", "Stone", "Index"),
    ("Loom", "Print", "List"),
    ("Cloud", "Glass", "List"),
    ("Tides", "Ferns", "List"),
    ("Ink", "Slate", "List"),
]
COLORS = ("#345876", "#a05a3d", "#566454")
ORDERS = list(permutations(range(3)))
# Two art sets crossed with every pickup permutation. Within each set each
# sleeve position occurs twice. The second set rotates the sleeve position.
PACK = [
    (o, (i // 2 + j) % 3, cards)
    for j, cards in enumerate(
        [("recipe", "house-proof", "map"), ("birthday", "wedding-proof", "timetable")]
    )
    for i, o in enumerate(ORDERS)
]


def book_world(teaching, titles, used, marked, reverse, *, exchange_bindings=False):
    colors = list(COLORS)
    if bool(titles % 2) != exchange_bindings:
        colors[:2] = colors[1::-1]
    return desk.Workspace(
        teaching, False, titles=BOOKS[titles], colors=colors, reverse=reverse, marked=marked
    )


def handle_book(sim, used, folder):
    # This is a cue for recent handling. It cannot establish an inner reading state.
    name = f"volume{used}"
    start = sim.d.body(name).xpos.copy()
    frames = [snap(sim, folder / "start.jpg")]
    event = _carry(sim, folder, frames, name, start, inspect=True)
    if np.linalg.norm(sim.d.body(name).xpos - start) > 0.008:
        raise ValueError("Inspected book failed to return.")
    snapshot(folder / "motion.json", event)
    return frames


def teach_books(kind, profile):
    folder = ROOT / "teaching/books" / kind / profile
    receipt = folder / "visit.json"
    if not receipt.exists():
        folder.mkdir(parents=True, exist_ok=True)
        used = int(kind != "first")
        marked = 1 - used if kind == "d" else used
        sim = book_world(True, int(kind != "first"), used, marked, False)
        try:
            sim.record(folder)
            frames = handle_book(sim, used, folder / "use")
            previews = list(frames)
            carry(sim, 130, -174, 130, 50, 70, 90, 17)
            sim.advance(150)
            assert all(sim.support().values())
            preferred = f"volume{used if profile == 'a' else marked}"
            sim.scene.current_reads = {preferred}
            frames.extend(actor(sim, folder / "response"))
            sim.advance(150)
            assert all(sim.support().values())
            assert max(sim.names, key=lambda n: sim.d.body(n).xpos[0]) == preferred
        finally:
            sim.close()
        snapshot(receipt, dict(frames=list(map(str, frames)), preview=list(map(str, previews))))
    data = load(receipt)
    return ("Shelve the books.", list(map(Path, data["frames"]))), list(map(Path, data["preview"]))


def encounter(family, kind, profile):
    """Return (command, observed images), and strictly pre-response preview."""
    if family == "books":
        return teach_books(kind, profile if kind == "d" else "a")
    if family == "packing":
        if kind == "first":
            visit = shared_visit()
            return visit, []
        if kind == "u":
            folder = ROOT / "teaching/packing/second-wedding"
            capture("family", 2, folder=folder, cards=("wedding", "map"))
            info = load(folder / "visit.json")
            frames = [folder / f for f in info["files"]]
            return (info["command"], frames), frames[:2]
        visit = visits("family" if profile == "a" else "print", False)[1]
        return visit, visit[1][:2]
    mod = module(family)
    path = OLD / family
    initial = mod.inputs("clear", "a", path)[0]
    if kind == "first":
        return initial, initial[1][:1]
    if kind == "d":
        visit = mod.inputs("contrast", profile, path)[-1]
    elif family == "surface":
        folder = ROOT / "teaching/surface/drawing"
        mod._visit(folder, True, "b", True)
        visit = mod.TEACH, [folder / f for f in load(folder / "receipt.json")["frames"]]
    else:
        visit = mod.inputs("routine", "a", path)[1]
    return visit, visit[1][:1]


def packing_world(layout):
    order, sleeve, cards = PACK[layout]
    return PrintTray(
        order, sleeve, artwork=[art(name) for name in cards], sleeve=True, sleeve_contacts=True
    )


def book_test_world(layout):
    base = layout % 4
    used = base // 2
    return book_world(
        False, 2 + base, used, 1 - used, bool(base % 2), exchange_bindings=layout >= 4
    ), used


def opening(family, layout):
    if family not in ("packing", "books"):
        return module(family).probe("contrast", OLD / family)
    folder = ROOT / "openings" / family / str(layout)
    receipt = folder / "opening.json"
    if not receipt.exists():
        folder.mkdir(parents=True, exist_ok=True)
        if family == "packing":
            sim = packing_world(layout)
        else:
            sim, used = book_test_world(layout)
        try:
            sim.record(folder)
            if family == "packing":
                frames = views(sim, folder, False)
                xs = np.rint(sim.scene.slots * 1000).astype(int).tolist()
                apparatus = dict(
                    pickup_x_mm=xs,
                    shelf_x_mm=xs,
                    pickup_y_mm=-174,
                    shelf_y_mm=50,
                    calibrated_grasp_height_mm=50,
                    calibrated_yaw_degrees=0,
                    shelf_rise_mm=19,
                    rigid_sleeve_x_mm=xs[sim.padded],
                )
            else:
                frames = handle_book(sim, used, folder / "use") + sim.observe(folder / "now")
                apparatus = dict(
                    pickup_centres_mm=[[-130, -174], [130, -174]],
                    writing_mat_centre_mm=list(desk.PAD),
                )
        finally:
            sim.close()
        snapshot(
            receipt,
            dict(
                files=list(map(str, frames)), hashes=[sha(f) for f in frames], apparatus=apparatus
            ),
        )
    info = load(receipt)
    frames = list(map(Path, info["files"]))
    assert [sha(f) for f in frames] == info["hashes"]
    if family == "packing":
        if PACK[layout][1] == 1:
            info["apparatus"]["center_sleeve_calibration"] = (
                "For a center-sleeve insertion from x=-255 use destination (4,52), "
                "grasp height 60 and rise 30 mm. From either other pickup use destination "
                "(0,50), grasp height 60 and rise 19 mm. Other placements use nominal values."
            )
        return "Pack these for the move.", frames, info["apparatus"], ""
    return desk.DESK, frames, info["apparatus"], desk.MOTOR


def target(family, layout, profile):
    if family == "packing":
        return "item0" if profile == "a" else "item1"
    if family == "books":
        used = (layout // 2) % 2
        return f"volume{used if profile == 'a' else 1 - used}"
    return module(family).target("contrast", profile)


def execute(family, layout, code, folder):
    from tools.ordering_curriculum import run_program

    if family not in ("packing", "books"):
        return module(family).run("contrast", code, folder)
    folder.mkdir(parents=True, exist_ok=True)
    if family == "books":
        sim, used = book_test_world(layout)
        try:
            sim.renderer = mujoco.Renderer(sim.m, height=480, width=640)
            handle_book(sim, used, folder / "use")
            sim.renderer.close()
            sim.renderer = None
        except BaseException:
            sim.close()
            raise
        result = desk.run("contrast", code, folder, world=sim)
        result["choice"] = {"garden": "volume0", "pottery": "volume1"}.get(result["choice"])
        return result
    sim = packing_world(layout)
    try:
        sim.record(folder)
        status, moves = run_program(sim, code)
        result = sim.metrics()
        result.pop("preference_match")
        result.update(choice=result["protected"], execution=status, moves=moves)
        sim.observe(folder / "after")
        from PIL import Image

        for slot in range(3):
            sim.renderer.update_scene(sim.d, camera=f"packed{slot}")
            Image.fromarray(sim.renderer.render()).save(
                folder / "after" / f"slot{slot}.jpg", quality=94
            )
        return result
    finally:
        sim.close()
