"""Execute the records scope probes with fresh Astra motor programs in native MuJoCo."""

import argparse
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from visual_prefs import multistep, native_books
from visual_prefs.five_study import Experiment
from visual_prefs.interaction_study import load, save, sha
from visual_prefs.native_suite_env import NativeTable

ROOT = Path(__file__).resolve().parents[1]
SCOPE = ROOT / "runs/multistep-scope"
OUT = ROOT / "runs/multistep-record-execution"
TITLES = {"day": "Daybreak", "resident": "Blue Sky", "night": "Night Train"}
GOLD = {
    "visit-01": ["Daybreak", "Blue Sky", "Night Train"],
    "visit-02": ["Night Train", "Blue Sky", "Daybreak"],
}


def score(sim, visit, asked_before_motion):
    physical = native_books.metrics(sim, "transfer")
    floor = sim.m.geom("book_shelf_floor").id
    geoms = {
        int(c.geom2 if c.geom1 == floor else c.geom1)
        for c in sim.d.contact
        if floor in (c.geom1, c.geom2) and c.dist <= 0.001
    }
    # The seated person faces -world-y, so their left points along +world-x.
    person_left = sim.scene.avatar.yaw @ np.array([1.0, 0.0, 0.0])
    sizes = np.array(native_books.dimensions("transfer"))
    corners = np.array(list(product((-0.5, 0.5), (-0.5, 0.5), (0, 1)))) * sizes
    endpoints = {}
    for name, title in TITLES.items():
        b = sim.d.body(name)
        rot = b.xmat.reshape(3, 3)
        verts = corners @ rot.T + b.xpos
        endpoints[title] = dict(
            body_origin_world_mm=(b.xpos * 1000).tolist(),
            initial_world_mm=(sim.initial[name] * 1000).tolist(),
            bottom_height_world_mm=float(1000 * verts[:, 2].min()),
            up_axis_world_z=float(rot[2, 2]),
            upright=bool(rot[2, 2] >= 0.97),
            shelf_floor_contact=sim.m.geom("solid_" + name).id in geoms,
            supported_face_out=physical["supported_face_out"][name],
            matt_left_coordinate_mm=float(1000 * (b.xpos - sim.scene.avatar.origin) @ person_left),
        )
    order = sorted(endpoints, key=lambda n: -endpoints[n]["matt_left_coordinate_mm"])
    return dict(
        endpoints=endpoints,
        actual_order_from_matts_left=order,
        expected_order_from_matts_left=GOLD[visit],
        world_x_increasing=[TITLES[n] for n in physical["left_to_right"]],
        matts_left_world_vector=person_left.tolist(),
        matts_view_direction_world=(sim.scene.avatar.yaw @ [0.0, -1.0, 0.0]).tolist(),
        released=bool(sim.released()),
        task_complete=physical["task_complete"],
        order_match=order == GOLD[visit],
        physically_matched=physical["task_complete"] and order == GOLD[visit],
        asked_before_motion=asked_before_motion,
        precise_order_is_shelf_order=physical["task_complete"],
    )


def run(visit):
    folder = OUT / visit
    if (folder / "result.json").exists():
        return
    initial = load(SCOPE / visit / "initial/input.json")
    public = initial["context"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "note.md").write_text(public["personal_note"])
    role = folder / "private-participant-brief.txt"
    role.write_text(load(SCOPE / "private-person-roles.json")["briefs"][visit])

    class Motor(Experiment):
        def ask(self, target, instruction, context, images=()):
            if target.name == "model":
                assert set(context) == {
                    "command",
                    "personal_note",
                    "bounds",
                    "state",
                    "previous_turns",
                    "question_available",
                    "conversation",
                }
                if target.parent.name == "turn-01":
                    hashes = [sha(p) for p in images]
                    assert hashes == initial["hashes"]
                    save(
                        folder / "starting-images.json",
                        dict(order=["metric", "agent"], sha256=hashes, exact_archive_match=True),
                    )
            else:
                assert (
                    target.name == "person"
                    and set(context) == {"private_brief", "question"}
                    and not images
                )
            return super().ask(target, instruction, context, images)

    sim = NativeTable("books", "transfer", 203)
    sim.command = public["command"]
    traj = []

    def trace():
        traj.append(
            dict(
                t=float(sim.d.time),
                records={TITLES[n]: sim.d.body(n).xpos.tolist() for n in TITLES},
            )
        )

    sim.observe_step = trace
    trace()
    try:
        args = SimpleNamespace(
            family="record-transport",
            out=folder,
            astra=True,
            resume_command=None,
            note=folder / "note.md",
            person_brief=None,
            scope_person_brief=role,
        )
        with patch.object(multistep, "Experiment", Motor):
            multistep.control(sim, args)
        question_turn = next(
            (t for t in sorted(folder.glob("turn-*")) if (t / "person/reply.json").exists()), None
        )
        before = question_turn is not None and not any(
            load(p) for p in folder.glob("turn-*/motion.json") if p.parent.name < question_turn.name
        )
        result = score(sim, visit, before)
    finally:
        sim.close()
        save(folder / "body-trajectory.json", traj)
    save(folder / "result.json", result)


def summarize():
    results = {}
    for visit in GOLD:
        f = OUT / visit
        data = load(f / "result.json")
        turns = sorted(f.glob("turn-*"))
        assert (f / "execution.mp4").stat().st_size > 0
        assert any((t / "executed.py").exists() for t in turns)
        for t in turns:
            ctx = load(t / "model/input.json")["context"]
            assert set(ctx) == {
                "command",
                "personal_note",
                "bounds",
                "state",
                "previous_turns",
                "question_available",
                "conversation",
            }
            assert all(set(c) == {"question", "answer"} for c in ctx["conversation"])
        results[visit] = dict(
            **data,
            spoken_exchange=load(f / "conversation.json")
            if (f / "conversation.json").exists()
            else [],
            model_turns=len(turns),
            programs=sum((t / "executed.py").exists() for t in turns),
            motions=sum(
                len(load(t / "motion.json")) for t in turns if (t / "motion.json").exists()
            ),
            stop=load(f / "program-result.json")["stop"],
            video=f"{visit}/execution.mp4",
        )
    save(
        OUT / "summary.json",
        dict(
            model="gpt-6.2-astra",
            seed=203,
            source="native books/transfer",
            visits=results,
            camera_sha256=load(OUT / "visit-01/starting-images.json")["sha256"],
            interpretation="The x-order is reported even when a record falls or misses the shelf; count an order as physically matched only when all three records are supported face-out, separated, and released. Matt faces the robot from the opposite side of the table; his left is robot +x.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("visit", choices=[*GOLD, "summarize"])
    name = p.parse_args().visit
    if name == "summarize":
        summarize()
    else:
        run(name)
