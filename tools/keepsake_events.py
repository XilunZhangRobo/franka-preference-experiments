"""Blind temporal readback of the ten filmed service encounters."""

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from tools.check_repeated_evidence import verify_turn
from tools.keepsake_study import ROOT
from tools.repeated_five import RepeatedExperiment
from visual_prefs.interaction_study import load, snapshot

PROMPT = (
    "Describe each occasion when the person handles an object. Decide whether it appears "
    "to be feedback about the robot's action, ordinary activity, or unclear. "
    "The first two images are object closeups. The rest are the full encounter at two frames "
    "per second, four frames per sheet, row-major, starting at zero seconds. Last black tiles "
    "are padding. Return JSON with events as a list of {time_s, kind, observation}, using "
    "the time when the object was visibly in the hand. Use feedback, ordinary, or unclear for kind."
)


def readback(path):
    visit = load(path)
    folder = ROOT / "readbacks" / path.relative_to(ROOT / "visits").parent
    imgs = [path.parent / f for f in visit["files"]]
    reply = RepeatedExperiment(ROOT, 1).ask(folder, PROMPT, dict(command=visit["command"]), imgs)
    verify_turn(folder)
    with np.load(path.parent / "poses.npz") as poses:
        origin = float(poses["time"][0])
    expected = []
    for op, stroke in visit["strokes"]:
        expected.append(
            dict(
                start=stroke["start_s"] - origin,
                end=stroke["end_s"] - origin,
                kind="ordinary" if op == "inspect" else "feedback",
            )
        )
    events = reply["events"]
    candidates = []
    for j, e in enumerate(events):
        t = float(e["time_s"])
        if not math.isfinite(t) or e["kind"] not in ("ordinary", "feedback", "unclear"):
            raise ValueError(e)
        for i, g in enumerate(expected):
            # A one-sample tolerance on either edge at the delivered 2 Hz.
            if g["start"] - 0.5 <= t <= g["end"] + 0.5:
                candidates.append((abs(t - (g["start"] + g["end"]) / 2), i, j))
    matches = {}
    used = set()
    for _, i, j in sorted(candidates):
        if i not in matches and j not in used:
            matches[i] = j
            used.add(j)
    results = [
        dict(**g, predicted=events[matches[i]]["kind"] if i in matches else "missed")
        for i, g in enumerate(expected)
    ]
    snapshot(
        folder / "assessment.json",
        dict(matched=results, extra=[e for j, e in enumerate(events) if j not in used]),
    )


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(readback, sorted((ROOT / "visits").glob("*/*/*/visit.json"))))
