"""Change only the timing of the human demonstration on the frozen free program."""

from tools.accessible_jars import COMMANDS, OUT, measured, register
from tools.accessible_jars_trial import execute
from tools.approved_fabric_preserve_score import JarScore, contacts
from visual_prefs.accessible_jars import TEACH_SEED, JarTable
from visual_prefs.accessible_jars_response import inspect
from visual_prefs.interaction_study import load, save, sha


def main():
    root = OUT / "timing-diagnostic"
    trial = OUT / "trials/teach-empty-after-placement"
    root.mkdir(exist_ok=False)
    save(
        root / "plan.json",
        dict(
            design="Counterfactual replay of precisely the free teaching program on the same reset. The empty gripper travels above the next loose seal; before descent or contact, the participant lifts the free first finished jar and returns it. No changes to held-out motor interface or success criteria.",
            source_request=sha(next((trial / "turn-01/session").glob("*/request.json"))),
            source_program=sha(trial / "turn-01/executed.py"),
            comparators=["recall-empty", "transfer-empty", "approved-empty"],
            outcomes="Primary: stable robot-held labeled jar at least 50 mm above start for at least 0.25 s before handling the second loose seal of that design. Also report actual lift height and order independent of minimum height; one fresh policy per stage.",
            auditor="Same camera, sampling, audit prompt and neutral task as the first demonstration; new observation only. Retain note verbatim.",
        ),
    )
    folder = root / "teaching"
    folder.mkdir()
    sim = JarTable(TEACH_SEED)
    checker = JarScore(sim)
    sim.observe_step = checker.sample
    events = []
    actions = []

    def place(src, dst):
        row = dst // 3
        prior = checker.placements(contacts(sim))
        name = f"jar{row}_{dst % 3}"
        done = [
            n
            for n, v in prior.items()
            if n.startswith(f"jar{row}_") and n != name and v["matching"]
        ]

        def cue():
            if len(done) != 1 or name in prior or any(e["design_row"] == row for e in events):
                return
            pairs = contacts(sim)
            assert not any(any(f in pair for f in sim.fingers) for pair in pairs)
            seal = f"seal{src // 3}_{src % 3}"
            start = sim.d.body(seal).xpos.copy()
            event = inspect(sim, done[0], prior[done[0]]["seal"])
            event.update(
                design_row=row,
                next_action=[src, dst],
                finished_before=done,
                gripper_empty=True,
                seal_displacement_mm=float(1000 * sum((sim.d.body(seal).xpos - start) ** 2) ** 0.5),
            )
            assert event["seal_displacement_mm"] < 0.1
            events.append(event)
            save(folder / "human-response.json", events)

        sim.place(src, dst, before_grasp=cue)
        actions.append(dict(operation="place", args=[src, dst], end=float(sim.d.time)))

    try:
        sim.record(folder)
        images = sim.observe(folder / "before")
        orig = load(next((trial / "turn-01/session").glob("*/request.json")))
        assert [sha(p) for p in images] == [v["sha256"] for v in orig["images"]]
        for path in sorted(trial.glob("turn-*/executed.py")):
            source = path.read_text()
            (folder / (path.parent.name + ".py")).write_text(source)
            execute(source, place, sim.lift)
        sim.park()
        sim.advance(250)
        result = measured(sim, checker)
        assert len(events) == 2 and result["labels_complete"] and result["released"]
        save(folder / "score.json", result)
        save(folder / "actions.json", actions)
        save(folder / "motion.json", sim.log)
        sim.observe(folder / "after")
    finally:
        sim.close()
    register(folder, TEACH_SEED, "before-next-seal timing diagnostic replay", COMMANDS["teach"])


if __name__ == "__main__":
    main()
