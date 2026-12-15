"""Review one anonymous sequence of public camera frames in a fresh session."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from visual_prefs.five_study import Experiment

QUESTION = (
    "What happened in these images, and which item was involved? Describe what "
    "you can see in time order, including any identifying marks. Say where "
    "the images leave you uncertain. Return a JSON object with a description."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    entries = json.loads(args.manifest.read_text())["frames"]
    frames = []
    hashes = []
    args.output.mkdir(exist_ok=True, parents=True)
    for index, entry in enumerate(entries):
        source = args.manifest.parent / entry["file"]
        target = args.output / f"frame-{index:03d}{source.suffix}"
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if entry.get("sha256", digest) != digest:
            raise ValueError("Source frame hash differs from manifest")
        shutil.copyfile(source, target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError("Frame changed during copying")
        hashes.append(digest)
        frames.append(target)
    if not frames:
        raise ValueError("Empty image packet")
    (args.output / "hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    if args.submit:
        Experiment(args.output, 1).ask(
            args.output / "review", QUESTION, {"order": "chronological"}, frames
        )


if __name__ == "__main__":
    main()
