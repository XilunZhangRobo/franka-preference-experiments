"""Compare direct visual replay, a frozen note and empty memory under identical motor instructions."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from tools.check_repeated_evidence import verify_turn
from tools.ordering_curriculum import (
    CONTROLLER,
    RESERVED,
    SLOTS,
    chapter,
    make_sim,
    run_program,
    views,
)
from tools.preference_scope_pilot import OUT as SCOPE
from tools.preference_scope_pilot import read_archived
from tools.preference_scope_report import check_endpoint
from tools.print_scope_trials import TEST
from tools.repeated_five import RepeatedExperiment
from visual_prefs.accessible_shelf import ShelfTable
from visual_prefs.interaction_study import load, sha, snapshot
from visual_prefs.print_packing import PrintTray

OUT = Path("runs/direct-visual-controller-v1")
BOOK = Path("runs/accessible_shelf/trials/books-203-teach")
ARMS = ("empty", "note", "visual")
PROMPT = (
    "Use the current camera views and any supplied history to infer this person's preferences "
    "and carry out the current request. "
    + CONTROLLER[CONTROLLER.index("Return JSON") : CONTROLLER.index("The last two images")]
    + "Earlier visits, if present, are listed in order. The remaining images are from the "
    "current visit. Its last two images are the current overhead and oblique views. When "
    "provided, the three closeups immediately before them show the pickup row in increasing "
    "world x. Any preceding images within the current visit show activity before the request."
)


@dataclass(frozen=True)
class Scene:
    name: str
    layout: str
    stage: int
    source: Path
    kind: int = -1
    seed: int = 0
    slots: tuple = ()
    played: int = -1

    def simulation(self):
        if self.name == "books":
            return ShelfTable("books", 203)
        if self.name == "prints":
            return PrintTray(*TEST[self.layout])
        sim, _, _, _ = make_sim(self.kind, self.seed, self.slots)
        if self.played >= 0:
            sim.scene.played = f"record{self.played}"
        return sim

    @property
    def writer(self):
        family = "photos" if self.name == "prints" else "ordering"
        return SCOPE / family / f"note-{self.stage}"


def scenes():
    yield Scene("books", "a", 0, BOOK)
    for i, name in enumerate(("records", "folders", "seeds", "paints")):
        for label, seed, slots, tag in (
            ("a", 9040 + i, SLOTS[i], "empty"),
            ("b", 9050 + i, RESERVED[i], "new-layout-empty"),
        ):
            yield Scene(name, label, i + 1, chapter(i) / tag, i, seed, slots)
    for label in TEST:
        yield Scene("prints", label, 3, SCOPE / "photos" / f"probe-{label}-0")
    for index in (3, 4):
        source = SCOPE / "playback-control" / f"record-{index}-note-0"
        yield Scene("changed-album", str(index), 4, source, 0, 8252, (), index)
    yield Scene("shared-shelf", "a", 4, chapter(4) / "empty", 4, 9060)


def source_receipts():
    result = {}
    for s in scenes():
        files = [s.source / "score.json", s.source / "controller/input.json"]
        if s.stage:
            files += [s.writer / p for p in ("input.json", "note.md", "reply.json")]
        if s.name in ("paints", "prints"):
            previous = SCOPE / ("ordering" if s.name == "paints" else "photos")
            if s.name == "paints":
                files.append(previous / f"probe-{s.layout}-4.json")
            else:
                files.append(previous / f"probe-{s.layout}-3/score.json")
        for p in files:
            result[str(p)] = sha(p)
    return result


def run(s, arm, root=OUT):
    folder = root / f"{s.name}-{s.layout}" / arm
    done = folder / "score.json"
    if done.exists():
        verify_turn(folder / "controller")
        return load(done)
    folder.mkdir(parents=True, exist_ok=True)
    baseline = s.source / "controller"
    packet = dict(load(baseline / "input.json")["context"])
    allowed = {"command", "apparatus", "calibration", "proprioception"}
    if set(packet) - allowed:
        raise ValueError(f"Unexpected current-scene input: {set(packet) - allowed}")
    current = read_archived(baseline)
    historical = []
    if arm == "visual":
        historical = read_archived(s.writer)
        packet["earlier_visits"] = load(s.writer / "input.json")["context"]["visits"]
        assert packet["earlier_visits"][-1]["last"] == len(historical)
    if arm == "note":
        packet["personal_note"] = (s.writer / "note.md").read_text().strip()
    packet["current_visit_images"] = len(current)
    response = RepeatedExperiment(OUT, 1).ask(
        folder / "controller", PROMPT, packet, historical + current
    )
    thread, count = verify_turn(folder / "controller")
    if count != len(historical) + len(current):
        raise ValueError("Incomplete controller packet")
    program = response["program"]
    (folder / "generated.py").write_text(program + "\n")
    sim = s.simulation()
    try:
        sim.record(folder)
        opening = (
            sim.observe(folder / "before")
            if s.name == "books"
            else views(sim, folder, s.kind in (0, 4))
        )
        if [sha(p) for p in opening] != [sha(p) for p in current]:
            raise ValueError(f"Opening pixels differ from controller's view: {folder}")
        execution, moves = run_program(sim, program)
        measurements = sim.metrics()
        sim.observe(folder / "after")
    finally:
        sim.close()
    check_endpoint(sim, folder, measurements)
    score = dict(
        **measurements,
        scene=s.name,
        layout=s.layout,
        arm=arm,
        stage=s.stage,
        current_images=len(current),
        historical_images=len(historical),
        thread=thread,
        execution=execution,
        moves=moves,
    )
    snapshot(done, score)
    return score


def main():
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repeat",
        action="store_true",
        help="Second independent controller draw on both layouts of three diagnostic tasks",
    )
    args = parser.parse_args()
    root = OUT / "repeat" if args.repeat else OUT
    jobs = [(s, a) for s in scenes() for a in (ARMS if s.stage else ("empty",))]
    if args.repeat:
        jobs = [(s, a) for s, a in jobs if s.name in ("records", "paints", "changed-album")]
    snapshot(
        root / "registration.json",
        dict(
            instruction=PROMPT,
            jobs=[[s.name, s.layout, a] for s, a in jobs],
            protocol="Frozen, chronological teaching visits. One fresh Astra per cell, no feedback from a probe. Identical current-camera bytes, command and calibration in every matched cell. Score via settled physical state, including support. All placements and misses retained. No questions or participant replies in this comparison.",
            source_sha256=source_receipts(),
        ),
    )
    failures = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        # Put the first transfer and paint decision near the front for early inspection.
        ranked = sorted(
            jobs,
            key=lambda j: (
                [
                    "books",
                    "paints",
                    "records",
                    "folders",
                    "seeds",
                    "prints",
                    "changed-album",
                    "shared-shelf",
                ].index(j[0].name),
                j[0].layout,
            ),
        )
        futures = {pool.submit(run, s, a, root): (s.name, s.layout, a) for s, a in ranked}
        for future in as_completed(futures):
            key = futures[future]
            try:
                r = future.result()
                print(*key, r["task_complete"], r["preference_match"], flush=True)
            except Exception as exc:
                failures.append((key, repr(exc)))
                print("ERROR", *key, repr(exc), file=sys.stderr, flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} incomplete cells: {failures}")
    assert source_receipts() == load(root / "registration.json")["source_sha256"]


if __name__ == "__main__":
    main()
