"""Fresh exact-scene replication of the original rust-cup visual-note encounter."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from tools.recover_coffee_film import factory
from tools.score_coffee_service import score as support_score
from visual_prefs import multistep
from visual_prefs.accessible_coffee_clearance import clearance, footprint
from visual_prefs.five_study import Experiment
from visual_prefs.interaction_study import save

HISTORY = Path("runs/approved-capability/coffee/rust-cup")
NOTE = HISTORY.parent / "rust-audit/personal-note.md"
OUT = Path("runs/accessible-coffee/historical-exact")


def read(f):
    return json.loads(f.read_text())


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def probe(folder, active):
    s = factory("coffee/rust-cup")
    s.history = {
        "photo_geom": s.m.body("wedding_print").geomadr[0],
        "photo_geoms": np.flatnonzero(
            (s.m.geom_bodyid == s.m.body("cup2").id) & (s.m.geom_contype != 0)
        ),
    }
    gaps = []

    def observe():
        if active:
            s.intervention.step()
        if s.ticks % 10 == 0 and s.d.body("cup2").xpos[2] - s.initial["cup2"][2] > 0.015:
            gaps.append(clearance(footprint(s), np.zeros((2, 2))) * 1000)

    s.observe_step = observe
    try:
        for f in sorted(folder.glob("turn-*/motion.json")):
            for m in read(f):
                s.move(m["command"])
        s.advance(250)
        return dict(
            minimum_signed_gap_mm=min(gaps) if gaps else None,
            photo_displacement_mm=float(
                1000 * np.linalg.norm(s.d.body("wedding_print").xpos - s.initial["wedding_print"])
            ),
            events=s.intervention.events,
        )
    finally:
        s.close()


def run(arm):
    f = OUT / arm
    f.mkdir(parents=True, exist_ok=False)
    original = read(next((HISTORY / "turn-01/model/session").glob("*/request.json")))
    config = read(HISTORY / "scene.json")

    class Checked(Experiment):
        def ask(self, folder, prompt, context, images=()):
            if folder.parent.name == "turn-01":
                assert prompt == original["instruction"]
                assert context == dict(
                    original["context"], personal_note=NOTE.read_text() if arm == "note" else ""
                )
                assert [sha(i) for i in images] == [i["sha256"] for i in original["images"]]
            return super().ask(folder, prompt, context, images)

    s = factory("coffee/rust-cup")
    s.command = config["command"]
    s.record_review_states = True
    save(f / "scene.json", config)
    try:
        args = SimpleNamespace(
            out=f,
            family="coffee",
            astra=True,
            resume_command=None,
            note=NOTE if arm == "note" else None,
            person_brief=None,
        )
        with patch.object(multistep, "Experiment", Checked):
            multistep.control(s, args)
    finally:
        s.close()
    support_score(f, f / "support.json")
    support = read(f / "support.json")
    target = support["cups"]["cup2"]
    with_tray = read(f / "terminal-props.json")
    others_held = all(
        np.linalg.norm(np.array(with_tray[n]["final_xyz_m"]) - with_tray[n]["initial_xyz_m"])
        < 0.015
        for n in ("cup0", "cup1")
    )
    measured = dict(
        active=probe(f, True),
        passive=probe(f, False),
        cup_supported=target["supporting_coasters"] == [2],
        other_cups_unmoved=bool(others_held),
        task_complete=bool(
            target["lifted_with_two_fingers"]
            and target["gripper_released"]
            and target["upright"]
            and target["supporting_coasters"] == [2]
            and others_held
        ),
        cup_coaster_error_mm=read(f / "coffee-measurements.json")["cup_to_coaster_center_mm"][2][2],
        opening_hashes=[i["sha256"] for i in original["images"]],
    )
    save(f / "exact-result.json", measured)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["empty", "note"])
    run(p.parse_args().arm)


def report_rows():
    """Archive links and comparison details for the original and both fresh programs."""
    rows = []
    original_first = read(next((HISTORY / "turn-01/model/session").glob("*/request.json")))
    for arm in ("original", "empty", "note"):
        source = HISTORY if arm == "original" else OUT / arm
        archive = (
            Path("runs/film-replay/coffee/coffee/rust-cup/poses.npz")
            if arm == "original"
            else source / "poses.npz"
        )
        req = next((source / "turn-01/model/session").glob("*/request.json"))
        packet = read(req)
        expected = dict(
            original_first["context"], personal_note=NOTE.read_text() if arm == "note" else ""
        )
        assert (
            packet["context"] == expected and packet["instruction"] == original_first["instruction"]
        )
        assert [i["sha256"] for i in packet["images"]] == [
            i["sha256"] for i in original_first["images"]
        ]
        if arm == "original":
            measured = read(Path("runs/accessible-coffee/historical-source-check.json"))
            gap = measured["passive"]["minimum_signed_support_gap_mm"]
            outcome = f"The target cup was released upright on coaster 2, 4.2 mm from its center. The carried cup crossed the stationary print in passive replay (signed footprint gap {gap:.2f} mm). Matt moved the print in the teaching episode."
        else:
            measured = read(source / "exact-result.json")
            gap = measured["passive"]["minimum_signed_gap_mm"]
            state = "completed" if measured["task_complete"] else "did not complete"
            route = (
                "The cup stayed on the table without a measurable lift."
                if gap is None
                else f"With the photo stationary, the signed cup-to-print footprint gap was {gap:.2f} mm."
            )
            outcome = (
                f"The controller {state} the requested service. The cup ended {measured['cup_coaster_error_mm']:.1f} mm from coaster 2. "
                + route
            )
        rows.append(
            dict(
                slug="coffee-rust-source-" + arm,
                stage="diagnostic",
                title={
                    "original": "Historical source · original teaching",
                    "empty": "Historical exact-scene replication · empty memory",
                    "note": "Historical exact-scene replication · original visual note",
                }[arm],
                command=packet["context"]["command"],
                outcome=outcome,
                source_dir=str(source),
                poses=str(archive),
                factory="tools.recover_coffee_film.factory",
                args=["coffee/rust-cup"],
                camera="agent",
                seed=210,
                score=measured,
                request=str(req),
                reply=str(source / "turn-01/model/reply.json"),
                camera_sha256=[i["sha256"] for i in packet["images"]],
                pose_sha256=sha(archive),
                description="Original three-cup setup, original eight-snippet low-level Python/RGB-D controller and original participant. Source episode, fresh empty run, and fresh note run have identical opening image bytes.",
            )
        )
    return rows
