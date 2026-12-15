"""Two tabbed swatches and a lipped comparison tray, adapted from accessible_fabric.

The setting changes from choosing fabric to choosing stationery. Native camera films
show a simulated Franka transporting rigid sample boards. Hand slides use a
contact-gated tangential spring after a rendered hand pad reaches the board tab.
Segmentation at the final presentation measures ticket visibility from the
participant's seat. It does not measure legibility, attention or prior exposure.
"""

import json
from pathlib import Path

import mujoco
from PIL import Image

from tools.accessible_fabric import parse
from tools.bench_material_hand import slide
from visual_prefs.accessible_fabric import SampleTable, build

COLOR = "Set out the two swatches so I can pick a color for the cushions."
FABRIC = "Set out the two upholstery samples so I can choose one for the chair."
PAPER = "Set out the two paper finishes so I can choose one for the invitations."
ROUTINE = "Set the two samples on the tray for me."
MOTOR = (
    "Use place(sample, slot, inset_mm) with literal integers, one call per line. "
    "The two boards are numbered 0 and 1 from left to right in the overhead view. "
    "The three tray slots are numbered 0, 1, 2 from left to right. "
    "The last argument sets how far the board slides under the wooden lip. "
    "At 0 mm the printed ticket remains exposed and at 38 mm it fits underneath. "
    "The sample surface remains visible at both ends of travel."
)


def scene(seed, paper):
    model, command = build(seed, paper)
    for i in range(2, 6):
        name = f"sample{i}"
        model.world.remove(model.props.pop(name))
        model.grasps.pop(name)
    return SampleTable(seed, prepared=(model, command))


def settle_placements(sim, commands):
    # A later pickup can brush a previously placed tab. Check the requested
    # final locations and physically regrasp boards with more than 8 mm slip.
    desired = {sample: (slot, inset) for sample, slot, inset in commands}
    for sample, (slot, inset) in desired.items():
        y_mm = 1000 * sim.d.body(f"sample{sample}").xpos[1]
        if abs(y_mm - (106 + inset)) > 8:
            sim.place_sample(sample, slot, inset)


def snap(sim, path, camera="matt"):
    sim.renderer.update_scene(sim.d, camera=camera)
    Image.fromarray(sim.renderer.render()).save(path)


def _visit(folder, seed, depths, board, delta):
    folder.mkdir(parents=True, exist_ok=True)
    sim = scene(seed, False)
    try:
        sim.record(folder)
        for i, inset in enumerate(depths):
            sim.place_sample(i, i, inset)
        rows = sim.evaluate(folder)
        snap(sim, folder / "01.jpg")
        event = slide(sim, board, delta, lambda: snap(sim, folder / "02.jpg"))
        after = sim.evaluate(folder)
        snap(sim, folder / "03.jpg")
        (folder / "evidence.json").write_text(json.dumps(dict(before=rows, after=after, hand=event)))
        assert (folder / "02.jpg").exists() and abs(event["final"][delta[0]] - event["initial"][delta[0]]) > 0.007
        assert all(r["on_counter"] and r["face_px"] > 800 for r in after)
        if delta[0] == 1:
            assert (after[board]["label_px"] < 70 if delta[1] > 0 else after[board]["label_px"] > 800), after
    finally:
        sim.close()


def prepare(root):
    root = Path(root)
    for name, seed, depths, board, delta in [
        ("one", 203, [0, 38], 0, (1, .049)),
        ("two-a", 219, [0, 38], 0, (1, .049)),
        ("two-b", 219, [0, 38], 1, (1, -.042)),
        ("three", 225, [0, 38], 0, (0, .021)),
    ]:
        folder = root / name
        if not (folder / "ready").exists():
            _visit(folder, seed, depths, board, delta)
            (folder / "ready").touch()
    for tier in ("clear", "contrast"):
        folder = root / ("opening-" + tier)
        folder.mkdir(parents=True, exist_ok=True)
        sim = scene(257 if tier == "clear" else 261, tier != "clear")
        try:
            with mujoco.Renderer(sim.m, height=480, width=640) as renderer:
                sim.renderer = renderer
                sim.observe(folder)
                sim.renderer = None
        finally:
            sim.close()


def inputs(tier, profile, root):
    visits = [(COLOR, "one")]
    if tier == "routine":
        visits.append((ROUTINE, "three"))
    if tier != "clear":
        visits.append((FABRIC, f"two-{profile}"))
    return [(cmd, [Path(root) / visit / f"{i:02d}.jpg" for i in (1, 2, 3)]) for cmd, visit in visits]


def probe(tier, root):
    clear = tier == "clear"
    folder = Path(root) / ("opening-clear" if clear else "opening-contrast")
    return (COLOR if clear else PAPER, [folder / "metric.jpg", folder / "agent.jpg"],
            {"samples": 2, "tray_slots": 3, "inset_range_mm": [0, 38]}, MOTOR)


def target(tier, profile):
    return "covered" if tier == "clear" or profile == "a" else "exposed"


def oracle(tier, profile):
    if profile == "a":
        return "I want to see the samples with both printed tickets covered while I choose."
    return "I want to see both printed tickets alongside the samples while I choose."


def run(tier, code, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sim = scene(257 if tier == "clear" else 261, tier != "clear")
    error = None
    try:
        sim.record(folder)
        try:
            commands = parse(code)
            for sample, slot, inset in commands:
                if sample > 1:
                    raise ValueError("Only two boards are present.")
                sim.place_sample(sample, slot, inset)
            settle_placements(sim, commands)
        except (SyntaxError, ValueError, TypeError) as exc:
            error = str(exc)
        rows = sim.evaluate(folder)
        complete = bool(all(r["pinched"] and r["on_counter"] and r["face_px"] >= 800 for r in rows)
                        and len({round(r["position"][0] / .139) for r in rows}) == 2)
        choice = None
        if complete:
            if all(r["label_px"] <= 70 for r in rows):
                choice = "covered"
            elif all(r["label_px"] >= 800 for r in rows):
                choice = "exposed"
        return dict(task_complete=complete, choice=choice, rows=rows, error=error)
    finally:
        sim.close()
