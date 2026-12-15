"""Replay the simulated participant's response after each frozen VLM prediction."""

import numpy as np

from tools.ordering_curriculum import run_program
from tools.ordering_participant import _carry
from tools.packing_memory_trial import LAYOUTS, PROFILES, ROOT, scene, target
from visual_prefs.accessible_shelf import TABLE
from visual_prefs.interaction_study import load, snapshot


def check(layout, profile):
    folder = ROOT / layout / profile / "predictor"
    prediction = load(folder / "predictions.json")
    observed = []
    for k in prediction["feasible"]:
        i = prediction["candidate_order"][k]
        candidate = ROOT / layout / "proposals" / str(i)
        dest = folder / "responses" / str(k)
        receipt = dest / "response.json"
        if not receipt.exists():
            dest.mkdir(parents=True, exist_ok=True)
            sim = scene(layout)
            try:
                run_program(sim, (candidate / "generated.py").read_text())
                before = sim.metrics()
                assert (
                    before["task_complete"]
                    and before["order"] == load(candidate / "physical.json")["order"]
                )
                sim.record(dest)
                sim.move(sim.observation_pose)
                want = target(profile)
                other = before["protected"]
                moves = []
                if other != want:
                    a = sim.d.body(other).xpos.copy()
                    b = sim.d.body(want).xpos.copy()
                    park = np.asarray([a[0], -0.084, TABLE + 0.0002])
                    for name, where in [(other, park), (want, a), (other, b)]:
                        moves.append(_carry(sim, dest / "camera", [], name, where))
                sim.advance(150)
                after = sim.metrics()
                if not after["task_complete"] or after["protected"] != want:
                    raise ValueError(f"Unverified participant response {dest}")
            finally:
                sim.close()
            snapshot(
                receipt, dict(before=before["protected"], after=after["protected"], moves=moves)
            )
        observed.append(int(bool(load(receipt)["moves"])))
    expected = [prediction["correctable"][i] for i in prediction["feasible"]]
    if expected != observed:
        raise ValueError("Observed scripted corrections differ from the scored labels")
    print(layout, profile, "physical responses", observed, flush=True)


if __name__ == "__main__":
    for layout in LAYOUTS:
        for profile in PROFILES:
            check(layout, profile)
