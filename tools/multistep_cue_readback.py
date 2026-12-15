"""Ask fresh auditors what is visible in each complete scripted coffee recording."""

import argparse
import json
from pathlib import Path

import imageio_ffmpeg
from PIL import Image

from visual_prefs.five_study import Experiment
from visual_prefs.interaction_study import save


def contact_sheets(video, output):
    """Sample uniformly at 2 Hz. Keep source resolution inside each chronological sheet."""
    reader = imageio_ffmpeg.read_frames(str(video), pix_fmt="rgb24")
    sheets = []
    try:
        metadata = next(reader)
        w, h = metadata["size"]
        frame_rate = metadata["fps"]
        if frame_rate < 2:
            raise ValueError("Sampling at 2 Hz requires at least two source frames per second")
        count = 0
        for index, pixels in enumerate(reader):
            if index != round(count * frame_rate / 2):
                continue
            tile = count % 4
            if tile == 0:
                sheet = Image.new("RGB", (2 * w, 2 * h))
            sheet.paste(Image.frombytes("RGB", (w, h), pixels), (tile % 2 * w, tile // 2 * h))
            count += 1
            if tile == 3:
                sheets.append(output / f"sheet-{len(sheets) + 1:02}.jpg")
                sheet.save(sheets[-1], quality=94)
        if count % 4:
            sheets.append(output / f"sheet-{len(sheets) + 1:02}.jpg")
            sheet.save(sheets[-1], quality=94)
        return sheets, count
    finally:
        reader.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--require-person-response",
        action="store_true",
        help="Development ablation requiring evidence of a human response before saving a preference",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    policy = json.loads((root / "docs/note-policies/decision-scope-v1.json").read_text())["audit"]
    if args.require_person_response:
        policy += (
            " A new personal note requires an observable response from the person. "
            "If the only evidence is the task request or the robot's own actions, "
            "leave title and note empty."
        )
    for route in ("direct", "bypass"):
        dest = args.output / route
        dest.mkdir(parents=True, exist_ok=True)
        frames, count = contact_sheets(args.recordings / route / "execution.mp4", dest)
        context = dict(
            command="Serve the three coffees on the coasters, then place the empty tray at the back.",
            existing_notes=[],
            recording=f"{count} camera frames, two per second, in chronological sheets. "
            "Read each sheet from upper left to lower right. Trailing black tiles are padding.",
        )
        answer = Experiment(dest, 1).ask(dest / "model", policy, context, frames)
        save(dest / "audit.json", answer)
        if answer["note"]:
            (dest / "personal-note.md").write_text(f"# {answer['title']}\n\n{answer['note']}\n")


if __name__ == "__main__":
    main()
