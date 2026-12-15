"""Verify paired inputs, note lineage and physical outcomes for submitted programs."""

from collections import defaultdict
from pathlib import Path

import mujoco
import numpy as np

from tools.ordering_curriculum import KINDS, ROOT, SOURCE, chapter, make_sim, note_text
from visual_prefs.interaction_study import load, save
from visual_prefs.review_track import source_identity


def check_pose(sim, identity, track, expected):
    with np.load(track, allow_pickle=False) as saved:
        if str(saved["identity"]) != identity:
            raise ValueError(f"Unmatched simulator version at {track}")
        for k in ("qpos", "mocap_pos", "mocap_quat"):
            getattr(sim.d, k)[:] = saved[k][-1]
        sim.d.time = saved["time"][-1]
    mujoco.mj_forward(sim.m, sim.d)
    new = sim.metrics()
    for key in ("order_from_Matts_left", "task_complete", "preference_match", "supported"):
        if new[key] != expected[key]:
            raise ValueError(f"Endpoint did not reproduce {key} for {track}")
    return new


def main():
    starts = {}
    outcomes = {}
    note = note_text(SOURCE)
    counts = defaultdict(int)
    for i, kind in enumerate(KINDS):
        d = chapter(i)
        if i < 4:
            assert note_text(d / "note-before.md") == note
            audit = load(d / "review/input.json")["context"]
            reply = load(d / "encounter/controller/reply.json")
            assert (
                audit["previous_note"],
                audit["previous_program"],
                audit["previous_account"],
            ) == (note, reply["program"], reply["account"])
            note = note_text(d / "note-after.md")
            assert note == load(d / "review/reply.json")["note"].strip()
        groups = defaultdict(list)
        for p in d.glob("*/score.json"):
            s = load(p)
            groups[(s["seed"], tuple(s["active_slots"]))].append((p.parent, s))
        for (seed, slots), entries in groups.items():
            sim, _, _, _ = make_sim(i, seed, slots)
            try:
                identity = source_identity(sim.scene)
                for directory, s in entries:
                    packet = load(directory / "controller/input.json")
                    context = packet["context"].copy()
                    text = context.pop("personal_note", "")
                    assert s["received_note"] == text
                    assert context["command"] == sim.command
                    assert set(context) == {"apparatus", "command"}
                    start = (packet["instruction"], context, packet["hashes"])
                    if starts.setdefault((kind, seed), start) != start:
                        raise ValueError(f"Comparison inputs differ at {directory}")
                    if (directory / "generated.py").read_text().rstrip() != load(
                        directory / "controller/reply.json"
                    )["program"].rstrip():
                        raise ValueError(f"Program differs from original reply at {directory}")
                    check_pose(sim, identity, directory / "poses.npz", s)
                    counts["executed_programs"] += 1
                    counts["complete_tasks"] += s["task_complete"]
                    if directory.name == "encounter":
                        check_pose(
                            sim,
                            identity,
                            d / "feedback/poses.npz",
                            load(d / "encounter.json")["after"],
                        )
                        counts["participant_responses"] += 1
            finally:
                sim.close()
        conditions = (
            ["empty", "final-note"]
            if i == 4
            else [
                "empty",
                "books-only",
                "encounter",
                "after-guidance",
                "new-layout-empty",
                "new-layout",
            ]
        )
        if 0 < i < 4:
            conditions.append("books-and-records")
        conditions += sorted(
            p.name
            for p in d.iterdir()
            if p.is_dir() and p.name.startswith(("other-album-", "paint-after-"))
        )
        outcomes[kind] = {}
        for condition in conditions:
            folder = d / condition
            ref = folder / "reuse.json"
            source = Path(load(ref)["source"]) if ref.exists() else folder
            assert source.parent == d
            s = load(source / "score.json")
            outcomes[kind][condition] = dict(
                score=str(source / "score.json"),
                reused=ref.exists(),
                matched=s["preference_match"],
                completed=s["task_complete"],
            )
    counts["distinct_starting_scenes"] = len(starts)
    save(ROOT / "verification.json", dict(counts))
    save(ROOT / "summary.json", outcomes)
    print(dict(counts))


if __name__ == "__main__":
    main()
