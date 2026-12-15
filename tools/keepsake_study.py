"""Paired visual-history experiment for the Franka packing fixture."""

from pathlib import Path

from tools.check_repeated_evidence import verify_turn
from tools.preference_scope_pilot import photo_source
from tools.repeated_five import RepeatedExperiment

ROOT = Path("runs/keepsake-tiers-v1")
WRITER = (
    "What happened? What preference might explain it? When would it matter again? "
    "Review the person's visible actions in context. Write or revise one brief, tentative "
    "personal note. Retain the previous note if the interaction adds no personal evidence. "
    "An empty note is allowed. Return JSON with observation and note."
)


def audit(folder, prior, visits):
    images, segments = sequence(visits)
    result = RepeatedExperiment(ROOT, 1).ask(
        folder, WRITER, dict(previous_note=prior, visits=segments), images
    )
    verify_turn(folder)
    if not isinstance(result["note"], str):
        raise ValueError("Missing note")
    (folder / "note.md").write_text(result["note"].strip() + "\n")
    return result["note"].strip()


def sequence(visits):
    images = []
    bounds = []
    for command, frames in visits:
        bounds.append(dict(command=command, first=len(images) + 1, last=len(images) + len(frames)))
        images.extend(frames)
    return images, bounds


def shared_visit():
    command, images, _ = photo_source()
    return command, images


def first_note():
    return audit(ROOT / "writers/shared", "", [shared_visit()])


if __name__ == "__main__":
    first_note()
