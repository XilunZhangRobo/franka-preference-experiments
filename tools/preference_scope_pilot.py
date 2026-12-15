"""Freeze and replay a tentative preference as physical evidence accumulates."""

import argparse
from pathlib import Path

from tools.check_repeated_evidence import verify_turn
from tools.ordering_curriculum import RESERVED, SLOTS, trial
from tools.ordering_curriculum import ROOT as ORDERING
from tools.repeated_five import RepeatedExperiment
from visual_prefs.interaction_study import load, sha, snapshot

OUT = Path("runs/preference-scope-pilot-v1")
BOOKS = Path("runs/repeated-five-v1/books/source/review")
COFFEE = Path("runs/accessible-coffee/teach-85-empty/visual-review/model")
PROMPT = (
    "What did the person change? What preference might explain it? Where does it seem to apply? "
    "Write one tentative, reusable rule for similar situations. Revise the same rule as evidence "
    "accumulates. Keep any important uncertainty. Return JSON with observation and note."
)


def design():
    snapshot(
        OUT / "design.json",
        dict(
            questions=PROMPT,
            writer="One fresh gpt-6.2-astra writer at each visit. Previous note and all visual visits to date. No task-specific instructions, scores, prior model explanations, or spoken preferences.",
            ordering="Books, then records, folders and seeds. Test paints on layouts 9043 and 9053 before any paint evidence. Compare empty, first, and final notes. Both in-use pots must occupy Matt's first two positions and every pot must be supported.",
            photos="Start with the archived cup and wedding print. Replay two positive, physical comparisons in a print-packing tray. One padded bay is available among three ordinary-sized slots. Matt gives that bay to the wedding print over the coast or portrait. Two held-out layouts permute the prints and bay. Score all mounts supported and the wedding print in the padded bay; either order for the other two. These choices do not imply that crossing other prints with a cup is desirable.",
            criteria="A change in scope requires comparing what the first and later notes actually say. Behavioral improvement requires a changed physical choice on matched views. Report first-note successes and base successes. Two fixed layouts, one writer chain per family. No resampling for a preference miss.",
        ),
    )


def read_archived(folder):
    verify_turn(folder)
    packet = load(folder / "input.json")
    for f in sorted((folder / "session").glob("*/request.json")):
        images = [f.parent / im["file"] for im in load(f)["images"]]
        if [sha(im) for im in images] == packet["hashes"]:
            return images
    raise ValueError(folder)


def write_note(family, visits):
    folder = OUT / family / f"note-{len(visits)}"
    prior = (
        ""
        if len(visits) == 1
        else (folder.parent / f"note-{len(visits) - 1}/note.md").read_text().strip()
    )
    images = []
    sequences = []
    for task, frames, description in visits:
        sequences.append(
            dict(
                request=task,
                first=len(images) + 1,
                last=len(images) + len(frames),
                sequence=description,
            )
        )
        images.extend(frames)
    packet = dict(previous_note=prior, visits=sequences)
    reply = RepeatedExperiment(OUT, 1).ask(folder, PROMPT, packet, images)
    verify_turn(folder)
    if not isinstance(reply["note"], str):
        raise ValueError(folder)
    (folder / "note.md").write_text(reply["note"].strip() + "\n")
    return reply["note"].strip()


def ordering_notes():
    visits = []
    for p in [
        BOOKS,
        *(
            ORDERING / f"{i:02}-{k}/review"
            for i, k in enumerate(("records", "folders", "seeds"), 1)
        ),
    ]:
        context = load(p / "input.json")["context"]
        visits.append(
            (context["previous_request"], read_archived(p), "Chronological camera observations.")
        )
        write_note("ordering", visits)


def photo_source():
    packet = load(COFFEE / "input.json")["context"]
    return (packet["command"], read_archived(COFFEE), packet["recording"])


def ordering_probe(layout, stage):
    seed, slots = (9043, SLOTS[3]) if layout == "a" else (9053, RESERVED[3])
    label = "empty" if layout == "a" else "new-layout-empty"
    if stage:
        note = (OUT / "ordering" / f"note-{stage}/note.md").read_text().strip()
        label = f"scope-v1-{layout}-note-{stage}"
        trial(3, label, seed, slots, note)
    source = ORDERING / "04-paints" / label
    baseline = ORDERING / "04-paints" / ("empty" if layout == "a" else "new-layout-empty")
    for p in (source, baseline):
        verify_turn(p / "controller")
    data = load(source / "controller/input.json")
    base = load(baseline / "controller/input.json")
    if (
        data["hashes"] != base["hashes"]
        or data["instruction"] != base["instruction"]
        or {k: v for k, v in data["context"].items() if k != "personal_note"} != base["context"]
    ):
        raise ValueError("Unmatched paint inputs")
    score = load(source / "score.json")
    snapshot(OUT / "ordering" / f"probe-{layout}-{stage}.json", dict(source=str(source), **score))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["ordering-notes", "photo-start", "ordering-probe"])
    parser.add_argument("--layout", choices=["a", "b"])
    parser.add_argument("--stage", type=int, choices=[0, 1, 4])
    args = parser.parse_args()
    design()
    if args.action == "ordering-notes":
        ordering_notes()
    elif args.action == "photo-start":
        write_note("photos", [photo_source()])
    else:
        ordering_probe(args.layout, args.stage)
