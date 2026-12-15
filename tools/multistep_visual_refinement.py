"""Revisit one personal Markdown file after each physically demonstrated intervention."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from tools.multistep_cue_readback import contact_sheets
from visual_prefs.five_study import Experiment
from visual_prefs.interaction_study import save, snapshot

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/multistep-visual-refinement"


def audit(video, folder, previous=""):
    folder.mkdir(parents=True, exist_ok=True)
    images, count = contact_sheets(video, folder)
    policy = json.loads((ROOT / "docs/note-policies/decision-scope-v1.json").read_text())["audit"]
    policy = policy.split("Leave a question for later", 1)[0] + (
        "Only an observable response by the person is evidence for a personal note. "
        "Use the existing note, if any, together with the new observation. Preserve earlier "
        "supported evidence when revising the same file. Group by a shared decision only "
        "when the observations support it. Treat uncertain interpretations as uncertain. "
        "If the new observation warrants no change, leave title and note empty. "
        "Return JSON with string fields observation, interpretation, title and note."
    )
    context = dict(
        existing_note=previous,
        recording=f"{count} chronological camera frames at two frames per second. Each sheet "
        "is read from upper left to lower right. Black trailing tiles are padding.",
    )
    reply = Experiment(folder, 1).ask(folder / "model", policy, context, images)
    if any(
        not isinstance(reply.get(k), str)
        for k in ("title", "note", "observation", "interpretation")
    ):
        raise ValueError("Incomplete visual audit")
    if bool(reply["title"].strip()) != bool(reply["note"].strip()):
        raise ValueError("An updated personal note needs a title and body")
    updated = f"# {reply['title']}\n\n{reply['note']}\n" if reply["note"].strip() else previous
    snapshot(
        folder / "source.json",
        dict(
            video_sha256=sha256(video.read_bytes()).hexdigest(),
            frames=count,
            prior_md_sha256=sha256(previous.encode()).hexdigest(),
        ),
    )
    save(folder / "result.json", reply)
    return updated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("first", "second", "second-only"))
    parser.add_argument(
        "--reviewed",
        action="store_true",
        help="Use the reviewed mirrored camera packet and its versioned library",
    )
    args = parser.parse_args()
    library = OUT / "reviewed" if args.reviewed else OUT
    first = OUT / "after-first.md"
    if args.phase == "first":
        video = ROOT / "runs/multistep-coffee-check/direct/execution.mp4"
    else:
        video = library / "letter-direct/execution.mp4"
    previous = first.read_text() if args.phase == "second" else ""
    result = audit(video, library / args.phase, previous)
    dest = library / f"after-{args.phase}.md"
    temp = dest.with_suffix(".tmp")
    temp.write_text(result)
    temp.replace(dest)
    if (
        args.phase == "second"
        or args.phase == "first"
        and not (library / "after-second.md").exists()
    ):
        working = library / "personal-note.tmp"
        working.write_text(result)
        working.replace(library / "personal-note.md")


if __name__ == "__main__":
    main()
