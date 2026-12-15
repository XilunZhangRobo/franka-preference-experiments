"""Use visual evidence and an existing note to test the disagreement-only question rule."""

import argparse
from pathlib import Path

from tools.multistep_cue_readback import contact_sheets
from visual_prefs.five_study import Experiment
from visual_prefs.visual_preference import update


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous-note", type=Path)
    parser.add_argument("--person-brief", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frames, count = contact_sheets(args.video, args.output)
    update(
        Experiment(args.output, 1),
        args.output,
        frames,
        args.previous_note.read_text() if args.previous_note else "",
        f"{count} chronological camera frames at 2 Hz, read each sheet from upper "
        "left to lower right. Any final black tiles are padding.",
        args.person_brief.read_text() if args.person_brief else None,
    )


if __name__ == "__main__":
    main()
