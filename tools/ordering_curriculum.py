"""Four physical ordering tasks with one sequential personal note."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from tools.repeated_books import AUDIT
from tools.repeated_five import RepeatedExperiment, finish_recording
from visual_prefs.accessible_shelf import RECORDS, ShelfTable, carry
from visual_prefs.cartesian_program import execute
from visual_prefs.interaction_study import load, save, snapshot

ROOT = Path("runs/ordering-curriculum-v1")
SOURCE = Path("runs/repeated-five-v1/books/source/note.md")
KINDS = ("records", "folders", "seeds", "paints", "shared")
SLOTS = ((), (0, 3), (1, 3), (0, 2), ())
RESERVED = ((), (1, 4), (0, 4), (1, 3), ())
CONTROLLER = (
    "Use the camera images, request, available note and apparatus information to operate the Franka. "
    "Return JSON with program (plain Python) and account (what you observed and how you used it). "
    "Write a complete placement program. move(sx,sy,dx,dy,h,yaw,rise) grasps at a source XY and "
    "height, lifts, carries to a destination XY, lowers to h+rise, opens and retracts. All distances "
    "are millimetres. move does not select or identify anything. Use the marked pickup and shelf "
    "positions. You can use simple variables, lists, indexing, arithmetic and bounded for loops. "
    "The last two images are the present overhead and oblique views. The three before them are "
    "simultaneous closeups of the pickup row, in increasing world x. Any earlier images are "
    "chronological observations from immediately before the request."
)


def chapter(i):
    return ROOT / f"{i + 1:02}-{KINDS[i]}"


def make_sim(i, seed, slots):
    kind = KINDS[i]
    if kind in ("shared", "records"):
        sim = ShelfTable(kind, seed, detail=True)
        return sim, {sim.scene.played}, 56, 0
    from visual_prefs.ordering_scenes import OrderingTable

    sim = OrderingTable(kind, seed, active_slots=slots)
    return sim, sim.scene.current_reads, sim.grip_mm, sim.grip_yaw


def views(sim, folder, playback):
    earlier = sim.prelude(folder / "playback") if playback else []
    current = sim.observe(folder / "before")
    closeups = []
    for i in range(3):
        sim.renderer.update_scene(sim.d, camera=f"detail{i}")
        f = folder / "before" / f"detail{i}.jpg"
        Image.fromarray(sim.renderer.render()).save(f, quality=95)
        closeups.append(f)
    return [*earlier, *closeups, *current]


def run_program(sim, code):
    moves = []

    def transfer(sx, sy, dx, dy, h, angle, rise):
        values = [sx, sy, dx, dy, h, angle, rise]
        if (
            not np.isfinite(values).all()
            or max(abs(v) for v in values[:4]) > 330
            or not 12 <= h <= 125
            or abs(angle) > 180
            or abs(rise) > 40
        ):
            raise ValueError("Transfer outside apparatus bounds")
        carry(sim, *values)
        moves.append(values)

    def unavailable(*args):
        raise ValueError("Unknown operation")

    try:
        status = execute(code, move=transfer, state=unavailable, surface=unavailable)
    except (ValueError, ArithmeticError, TypeError, SyntaxError) as exc:
        status = {"error": str(exc)}
    sim.advance(150)
    return status, moves


def assess(sim, metadata, active, note, status, moves):
    result = sim.metrics()
    target = (
        sorted(sim.names, key=lambda n: RECORDS[int(n[6:])][0])
        if sim.kind == "shared"
        else sorted(active)
    )
    return dict(
        **result,
        **metadata,
        target=target,
        command=sim.command,
        received_note=note,
        execution=status,
        moves=moves,
    )


def feedback(i, sim, folder, note, score, response, pics):
    from tools.ordering_participant import respond

    dest = chapter(i)
    fb = dest / "feedback"
    fb.mkdir(exist_ok=True)
    if not score["task_complete"]:
        raise RuntimeError(
            "Incomplete physical placement before feedback; inspect the saved trial."
        )
    active = {sim.scene.played} if i == 0 else sim.scene.current_reads
    sim.record(fb)
    try:
        frames = respond(sim, fb / "images", active, already_correct=score["preference_match"])
        sim.advance(150)
        corrected = sim.metrics()
        if not corrected["task_complete"] or not corrected["preference_match"]:
            raise RuntimeError("Physical demonstration did not reach the intended arrangement")
    finally:
        finish_recording(sim)
    # Limit temporal redundancy. Include evidence of the current activity before
    # the shelving attempt, its achieved order, and Matt's subsequent actions.
    indices = np.unique(np.linspace(0, len(frames) - 1, min(12, len(frames))).round().astype(int))
    prelude = pics[:11] if i == 0 else []
    images = ([prelude[k] for k in (0, 3, 5, 7, 10)] if prelude else []) + [
        *pics[-5:],
        folder / "after/agent.jpg",
        *[frames[k] for k in indices],
    ]
    packet = {
        "previous_note": note,
        "previous_request": sim.command,
        "previous_program": response["program"],
        "previous_account": response.get("account", ""),
        "image_sequence": "Activity if visible, three pickup closeups, two starting views, the achieved shelf, then the person's actions in time order.",
    }
    obs = {
        "feedback_type": "inspect-and-return" if score["preference_match"] else "direct-exchange",
        "before": score,
        "after": corrected,
        "review_paths": [str(im) for im in images],
    }
    snapshot(dest / "encounter.json", obs)
    answer = RepeatedExperiment(ROOT, 1).ask(dest / "review", AUDIT, packet, images)
    written = answer["note"].strip()
    (dest / "note-after.md").write_text((written or note) + "\n")


def trial(i, condition, seed, slots, note, *, teach=False, source=None):
    dest = chapter(i)
    folder = dest / condition
    folder.mkdir(parents=True, exist_ok=True)
    desc = {"kind": KINDS[i], "seed": seed, "active_slots": list(slots)}
    snapshot(folder / "trial.json", desc)
    if source:
        prior = load(source / "score.json")
        if (
            prior["received_note"] != note
            or prior["seed"] != seed
            or prior["kind"] != KINDS[i]
            or prior["active_slots"] != list(slots)
        ):
            raise RuntimeError("Prior call does not match requested note and layout")
        snapshot(folder / "reuse.json", {"source": str(source)})
        return
    done = folder / "score.json"
    if done.exists() and (not teach or (dest / "note-after.md").exists()):
        if load(done)["received_note"] != note:
            raise ValueError("Frozen note changed")
        return
    sim, active, h, yaw = make_sim(i, seed, slots)
    try:
        # Native recordings are finalized before scoring the subsequent correction.
        sim.record(folder)
        pics = views(sim, folder, i in (0, 4))
        xs = np.rint(sim.scene.slots * 1000).astype(int).tolist()
        packet = {
            "command": sim.command,
            "apparatus": {
                "pickup_x_mm": xs,
                "shelf_x_mm": xs,
                "pickup_y_mm": -174,
                "shelf_y_mm": 50,
                "calibrated_grasp_height_mm": h,
                "calibrated_yaw_degrees": yaw,
                "shelf_rise_mm": 19,
            },
        }
        if note:
            packet["personal_note"] = note
        reply = RepeatedExperiment(ROOT, 1).ask(folder / "controller", CONTROLLER, packet, pics)
        code = reply["program"]
        (folder / "generated.py").write_text(code + "\n")
        status, moves = run_program(sim, code)
        result = assess(sim, desc, active, note, status, moves)
        sim.observe(folder / "after")
        finish_recording(sim)
        snapshot(done, result)
        if teach:
            feedback(i, sim, folder, note, result, reply, pics)
    finally:
        sim.close()


def note_text(path):
    return path.read_text().strip()


def run_chain():
    note = note_text(SOURCE)
    for i in range(4):
        dest = chapter(i)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "note-before.md").write_text(note + "\n")
        trial(i, "encounter", 9040 + i, SLOTS[i], note, teach=True)
        note = note_text(dest / "note-after.md")


def comparisons(i, group):
    dest = chapter(i)
    seed = 9040 + i
    opening = note_text(SOURCE)
    if i == 4:
        note = "" if group == "empty" else note_text(chapter(3) / "note-after.md")
        trial(i, "empty" if group == "empty" else "final-note", 9060, (), note)
        return
    if group == "empty":
        trial(i, "empty", seed, SLOTS[i], "")
        trial(i, "new-layout-empty", 9050 + i, RESERVED[i], "")
        return
    incoming = note_text(dest / "note-before.md")
    updated = note_text(dest / "note-after.md")
    # Reusing the same deterministic model packet as a paired reference is explicit.
    existing = {"encounter": incoming}
    for label, value in (
        ("books-only", opening),
        ("books-and-records", note_text(chapter(0) / "note-after.md")),
        ("after-guidance", updated),
    ):
        if i == 0 and label == "books-and-records":
            continue
        same = next((dest / k for k, v in existing.items() if v == value), None)
        trial(i, label, seed, SLOTS[i], value, source=same)
        if same is None:
            existing[label] = value
    trial(i, "new-layout", 9050 + i, RESERVED[i], updated)


def capabilities(i):
    """Check that actual contact moves can realize Matt's target and release every item."""
    for seed, slots in ((9040 + i, SLOTS[i]), (9050 + i, RESERVED[i])) if i < 4 else [(9060, ())]:
        sim, active, h, yaw = make_sim(i, seed, slots)
        folder = ROOT / "capability" / f"{KINDS[i]}-{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        try:
            if i in (0, 4):
                sim.renderer = mujoco.Renderer(sim.m, height=480, width=640)
                sim.prelude(folder / "playback")
            row = sorted(sim.names, key=lambda n: sim.d.body(n).xpos[0])
            order = (
                sorted(row, key=lambda n: RECORDS[int(n[6:])][0])
                if i == 4
                else sorted(row, key=lambda n: n not in active)
            )
            xs = np.rint(sim.scene.slots * 1000).astype(int).tolist()
            program = "\n".join(
                f"move({xs[row.index(n)]},-174,{x},50,{h},{yaw},19)"
                for x, n in zip(reversed(xs), order, strict=True)
            )
            status, moves = run_program(sim, program)
            score = assess(
                sim,
                {"kind": KINDS[i], "seed": seed, "active_slots": list(slots)},
                active,
                "",
                status,
                moves,
            )
            save(folder / "score.json", score)
            if not score["preference_match"]:
                raise RuntimeError(f"Calibration failed: {folder}")
        finally:
            sim.close()


def followups():
    """Replay the two separately registered post-hoc diagnostics using frozen notes."""
    for label, source in (
        ("empty", None),
        ("after-records", chapter(0)),
        ("final", chapter(3)),
    ):
        note = note_text(source / "note-after.md") if source else ""
        trial(0, "other-album-" + label, 9059, (), note)
    for label, seed, slots, writer in (
        ("after-folders-teach", 9043, SLOTS[3], 1),
        ("after-folders-reserved", 9053, RESERVED[3], 1),
        ("after-seeds-reserved", 9053, RESERVED[3], 2),
        ("after-records-reserved", 9053, RESERVED[3], 0),
    ):
        trial(3, "paint-" + label, seed, slots, note_text(chapter(writer) / "note-after.md"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["learn", "empty", "notes", "mechanics", "followups"])
    parser.add_argument("kind", nargs="?", choices=KINDS)
    args = parser.parse_args()
    if args.action == "learn":
        run_chain()
    elif args.action == "followups":
        followups()
    elif args.action == "mechanics":
        capabilities(KINDS.index(args.kind))
    else:
        comparisons(KINDS.index(args.kind), args.action)
