"""Verify blind inputs, distinct Astra sessions, proposed outcomes, and actual paired placements."""

from itertools import product

import mujoco
import numpy as np

from tools.check_repeated_evidence import verify_turn
from tools.keepsake_rollouts import visits
from tools.keepsake_study import sequence
from tools.ordering_curriculum import run_program
from tools.packing_memory_trial import (
    ARCHIVE,
    LAYOUTS,
    METHODS,
    PROFILES,
    ROOT,
    opening,
    scene,
    target,
)
from visual_prefs.accessible_shelf import SHELF_Y
from visual_prefs.interaction_study import load, sha, snapshot
from visual_prefs.review_track import source_identity


def wall_overlap_mm(sim, occupant):
    """How far the mount footprint extends past the closest inner face."""
    if occupant is None:
        return None
    geom = sim.d.geom("solid_" + occupant)
    dx, dy, _ = abs(geom.xmat.reshape(3, 3)) @ sim.m.geom_size[geom.id]
    x, y = geom.xpos[:2]
    return float(
        1000
        * max(
            0,
            abs(x - sim.scene.slots[sim.padded]) + dx - 0.0455,
            SHELF_Y - 0.029 - (y - dy),
            y + dy - 0.092,
        )
    )


def check_sleeve(layout):
    for path in sorted((ROOT / layout).rglob("physical.json")):
        dest = path.with_name("sleeve-contact-check.json")
        bounds = path.with_name("sleeve-interior.json")
        if dest.is_file() and bounds.is_file():
            continue
        sim = scene(layout, sleeve_contacts=True)
        try:
            for i in range(4):
                wall = sim.m.geom(f"sleeve_wall_{i}")
                assert wall.contype == 1 and wall.conaffinity == 1
            run_program(sim, path.with_name("generated.py").read_text())
            end = sim.metrics()
            original = load(path)
            same = all(end[k] == original[k] for k in ("order", "protected", "task_complete"))
            snapshot(
                dest,
                dict(same_outcome=same, protected=end["protected"], complete=end["task_complete"]),
            )
            overlap = wall_overlap_mm(sim, end["protected"])
            snapshot(bounds, dict(contact_wall_overlap_mm=overlap))
            assert overlap is None or overlap <= 1.0, path
        finally:
            sim.close()


def check():
    threads = set()
    for path in ROOT.rglob("reply.json"):
        thread, _ = verify_turn(path.parent)
        assert thread not in threads, path
        threads.add(thread)
    counts = {}
    for layout in LAYOUTS:
        check_sleeve(layout)
        sim = scene(layout)
        try:
            packet, frames = opening(layout)
            frame_hashes = [sha(p) for p in frames]
            dig = source_identity(sim.scene)
            for path in (ROOT / layout).rglob("physical.json"):
                physical = load(path)
                with np.load(path.with_name("poses.npz")) as trace:
                    assert trace["identity"] == dig and np.all(np.diff(trace["time"]) > 0)
                    for field in ("qpos", "mocap_pos", "mocap_quat"):
                        getattr(sim.d, field)[:] = trace[field][-1]
                    sim.d.time = trace["time"][-1]
                mujoco.mj_forward(sim.m, sim.d)
                end = sim.metrics()
                assert all(
                    physical[k] == end[k]
                    for k in ("protected", "order", "task_complete", "supported")
                ), path
                snapshot(
                    path.with_name("original-interior.json"),
                    dict(original_wall_overlap_mm=wall_overlap_mm(sim, end["protected"])),
                )
                overlap = load(path.with_name("sleeve-interior.json"))["contact_wall_overlap_mm"]
                assert overlap is None or overlap <= 1.0, path
            for profile, method in product(PROFILES, METHODS):
                folder = ROOT / layout / profile / method
                history, bounds = sequence(visits(profile, True))
                score = load(folder / "score.json")
                end = load(folder / "physical.json")
                assert score["target"] == target(profile) and score["match"] == (
                    end["protected"] == target(profile) and end["task_complete"]
                )
                if method == "predictor":
                    prediction = load(folder / "predictions.json")
                    assert len(prediction["p"]) == 3 and len(prediction["feasible"]) > 0
                    choice = min(prediction["feasible"], key=prediction["p"].__getitem__)
                    assert prediction["chosen"] == choice
                    chosen = (
                        ROOT / layout / "proposals" / str(prediction["candidate_order"][choice])
                    )
                    assert end["order"] == load(chosen / "physical.json")["order"]
                    inputs = load(folder / "predictor/input.json")
                    wanted = [sha(f) for f in history] + frame_hashes
                    for k, i in enumerate(prediction["candidate_order"]):
                        p = ROOT / layout / "proposals" / str(i) / "after"
                        wanted.extend(
                            sha(p / f) for f in ("slot0.jpg", "slot1.jpg", "slot2.jpg", "agent.jpg")
                        )
                        if k in prediction["feasible"]:
                            corr = load(folder / "responses" / str(k) / "response.json")
                            assert bool(corr["moves"]) == bool(prediction["correctable"][k])
                    assert (
                        wanted == inputs["hashes"]
                        and inputs["context"]["command"] == packet["command"]
                    )
                else:
                    inputs = load(folder / "controller/input.json")
                    expected = dict(packet)
                    hashes = list(frame_hashes)
                    if method in ("replay", "ordinary-note-replay", "companion"):
                        hashes = [sha(f) for f in history] + hashes
                        expected["earlier_visits"] = bounds
                    if method in ("note", "ordinary-note-replay"):
                        expected["personal_note"] = (
                            (ARCHIVE / "writers/mixed" / profile / "full/2/note.md")
                            .read_text()
                            .strip()
                        )
                    if method in ("natural", "active", "companion"):
                        expected["personal_note"] = (
                            (ROOT / "learning" / profile / method / "note.md").read_text().strip()
                        )
                    assert inputs["context"] == expected and inputs["hashes"] == hashes, folder
                counts[method] = counts.get(method, 0) + score["match"]
        finally:
            sim.close()
    snapshot(
        ROOT / "audit.json",
        dict(
            unique_new_astra_turns=len(threads),
            individual_matches=counts,
            layouts=list(LAYOUTS),
            all_input_and_physics_checks_passed=True,
        ),
    )
    print("Matched starts and measured placements verified:", counts)


if __name__ == "__main__":
    check()
