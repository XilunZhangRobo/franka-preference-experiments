"""Diagnose the observed after-second lift separately from the before-second endpoint."""

import argparse

import numpy as np

from tools.accessible_jars import OUT
from tools.approved_fabric_preserve_score import JarScore, contacts
from visual_prefs.accessible_jars import JarTable
from visual_prefs.interaction_study import load, save


def check(folder):
    seed = load(folder / "episode.json")["seed"]
    sim = JarTable(seed)
    score = JarScore(sim)
    events = []
    try:
        for a in load(folder / "actions.json"):
            args = a["args"]
            if a["operation"] == "place":
                sim.place(*args)
                continue
            n, height, seconds = args
            row = n // 3
            name = f"jar{row}_{n % 3}"
            supported = score.placements(contacts(sim))
            already_finished = [
                k for k, v in supported.items() if k.startswith(f"jar{row}_") and v["matching"]
            ]
            longest = 0
            current = 0
            peak = 0

            def sample():
                nonlocal peak, current, longest
                if sim.ticks % 25:
                    return
                jar = sim.d.body(name)
                raised = 1000 * (jar.xpos[2] - sim.initial[name][2])
                peak = max(peak, raised)
                touching = contacts(sim)
                on_lid = score.placements(touching).get(name, {})
                ok = (
                    raised >= 20
                    and on_lid.get("matching")
                    and np.linalg.norm(sim.d.joint(f"free_{name}").qvel[:3]) <= 0.025
                    and all(frozenset((sim.m.body(name).id, f)) in touching for f in sim.fingers)
                )
                current = current + 1 if ok else 0
                longest = max(current, longest)

            sim.observe_step = sample
            start = float(sim.d.time)
            sim.lift(*args)
            sim.observe_step = None
            events.append(
                dict(
                    jar=name,
                    already_finished=already_finished,
                    requested_mm=height,
                    requested_hold_s=seconds,
                    start_s=start,
                    end_s=float(sim.d.time),
                    peak_mm=round(peak, 2),
                    longest_still_supported_bilateral_s=round(
                        max(0, longest - 1) * 25 * sim.m.opt.timestep, 3
                    ),
                )
            )
        original = [v for p in sorted(folder.glob("turn-*/motion.json")) for v in load(p)]
        if sim.log != original:
            raise ValueError("Replayed waypoint times or measured gripper feedback diverged")
        for e in events:
            e["after_second_before_third"] = (
                len(e["already_finished"]) == 2 and e["jar"] in e["already_finished"]
            )
        save(
            folder / "observed-timing.json",
            dict(post_hoc=True, source_waypoints_exact=True, lifts=events),
        )
    finally:
        sim.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    check(OUT / "trials" / p.parse_args().run)
