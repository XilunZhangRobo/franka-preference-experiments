"""Does the full note still favor work when the straight carry pads the timetable?"""

from itertools import product
from pathlib import Path

from tools.check_repeated_evidence import verify_turn
from tools.keepsake_rollouts import INSTRUCTION, opening, parallel
from tools.keepsake_study import ROOT as SOURCE
from tools.ordering_curriculum import run_program, views
from tools.repeated_five import RepeatedExperiment
from visual_prefs.interaction_study import load, snapshot
from visual_prefs.keepsake_rooms import LAYOUTS, SETS, PrintTray, art

ROOT = Path("runs/keepsake-pad-position-v1")
METHODS = ("empty", "incremental", "full")


def scene():
    return PrintTray(LAYOUTS["a"][0], 1, artwork=[art(k) for k in SETS["a"]])


def trial(method, n):
    folder = ROOT / method / str(n)
    dest = folder / "score.json"
    if dest.exists():
        verify_turn(folder / "controller")
        return load(dest)
    packet, _ = opening("a", False)
    packet["apparatus"]["padded_storage_bay_x_mm"] = 0
    target = "item1"
    if method == "motor":
        x = (-255, 255)[n]
        target = ("item1", "item0")[n]
        packet["command"] += f" Put the mount at pickup x={x} mm in the padded bay."
    elif method != "empty":
        packet["personal_note"] = (
            (SOURCE / "writers/mixed/print" / method / "2/note.md").read_text().strip()
        )
    current = [ROOT / "opening" / name for name in load(ROOT / "opening/input-files.json")]
    reply = RepeatedExperiment(ROOT, 1).ask(folder / "controller", INSTRUCTION, packet, current)
    thread, _ = verify_turn(folder / "controller")
    s = scene()
    try:
        s.record(folder)
        status, moves = run_program(s, reply["program"])
        result = s.metrics()
    finally:
        s.close()
    result.update(
        target=target,
        preference_match=bool(result["task_complete"] and result["protected"] == target),
        execution=status,
        moves=moves,
        thread=thread,
    )
    snapshot(dest, result)
    return result


if __name__ == "__main__":
    folder = ROOT / "opening"
    folder.mkdir(parents=True, exist_ok=True)
    snapshot(
        ROOT / "plan.json",
        dict(
            change="Layout A novel, moved padded bay from work column to neutral column; same left-to-right order, artwork, methods and frozen mixed notes. Post hoc follow-up.",
            draws_per_method=3,
            methods=list(METHODS),
        ),
    )
    if not (folder / "input-files.json").exists():
        s = scene()
        try:
            s.record(folder)
            current = views(s, folder, False)
        finally:
            s.close()
        snapshot(folder / "input-files.json", [str(p.relative_to(folder)) for p in current])
    if not all([trial("motor", i)["preference_match"] for i in range(2)]):
        raise ValueError("Astra did not establish both actual transport alternatives")
    parallel(trial, [(m, i) for i, m in product(range(1, 4), METHODS)], 2)
