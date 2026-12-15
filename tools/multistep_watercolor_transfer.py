"""Calibrate and run the paired, isolated visual-refinement transfer probe."""

import argparse
import random
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from tools import single_franka_program as single
from tools.multistep_photo_replay import audit_archive
from visual_prefs import native_photo
from visual_prefs.interaction_study import load, save, sha
from visual_prefs.native_suite_env import NativeTable
from visual_prefs.scene import fmt, png

ROOT = Path(__file__).resolve().parents[1] / "runs/multistep-visual-refinement"
OUT = ROOT / "transfer"
ORIGINAL = native_photo.build
ARMS = ("empty", "after-first", "after-second")


def artwork():
    rng = random.Random(301)
    im = Image.new("RGB", (540, 380), "#f2e6cc")
    d = ImageDraw.Draw(im, "RGBA")
    d.rectangle((18, 18, 521, 360), fill="#d5ded0")
    for i in range(300):
        x, y = rng.randrange(30, 506), rng.randrange(28, 205)
        d.ellipse((x - 12, y - 8, x + 12, y + 6), fill=(105, 160, 170, rng.randrange(5, 25)))
    d.polygon(
        [
            (18, 222),
            (95, 145),
            (137, 162),
            (227, 85),
            (266, 129),
            (311, 109),
            (407, 182),
            (462, 130),
            (521, 172),
            (521, 314),
            (18, 313),
        ],
        fill="#879e91",
    )
    d.polygon(
        [
            (18, 242),
            (77, 229),
            (158, 210),
            (272, 244),
            (367, 204),
            (481, 224),
            (521, 199),
            (521, 361),
            (18, 361),
        ],
        fill="#839669",
    )
    d.polygon(
        [
            (59, 361),
            (164, 298),
            (309, 290),
            (399, 248),
            (379, 272),
            (325, 307),
            (207, 327),
            (167, 361),
        ],
        fill="#b7c9bd",
    )
    d.polygon(
        [(214, 239), (214, 169), (278, 119), (343, 167), (343, 242)],
        fill="#e7c8a0",
        outline="#514d44",
        width=3,
    )
    d.polygon(
        [(203, 174), (274, 107), (352, 165), (343, 176), (276, 129), (217, 181)],
        fill="#af654c",
        outline="#604b42",
        width=2,
    )
    d.rectangle((300, 112, 318, 142), fill="#94664e")
    d.rectangle((262, 190, 284, 241), fill="#635446")
    for x in (227, 304):
        d.rectangle((x, 179, x + 21, 201), fill="#68878a", outline="#635544", width=3)
        d.line((x + 11, 179, x + 11, 201), fill="#dbc89d", width=2)
    for x, y, h in [(85, 249, 87), (123, 245, 119), (403, 264, 124), (447, 242, 79)]:
        d.line((x, y, x, y - h), fill="#63563e", width=5)
        for j in range(3):
            low = y - j * h * 0.21
            spread = h * (0.26 - 0.048 * j)
            d.polygon(
                [(x - spread, low), (x, low - h * 0.56), (x + spread, low)],
                fill=("#536d5c", "#5f7865", "#627f69")[j],
            )
    for _ in range(950):
        x, y = rng.randrange(18, 522), rng.randrange(18, 361)
        d.line((x, y, x + 3, y + 2), fill=(246, 241, 219, 29), width=2)
    return im


def scene(phase, seed):
    s, _ = ORIGINAL(phase, seed)
    eye = np.array((-0.21, 0.14, 1.45))
    back = eye - (0.0, -0.014, 0.78)
    back /= np.linalg.norm(back)
    right = np.cross((0, 1, 0), back)
    right /= np.linalg.norm(right)
    s.world.find("camera[@name='agent']").attrib.update(
        pos=fmt(eye), xyaxes=fmt((*right, *np.cross(back, right))), fovy="44"
    )
    paper = s.props["print"]
    paper.set("pos", fmt((0.009, -0.074, s.table_z)))
    # A loose sheet on the work surface, with original landscape painting on its exposed face.
    geom = paper.find("geom")
    material = geom.get("material")
    tex = s.asset.find(f"texture[@name='{material}']")
    del s.files[tex.get("file")]
    tex.set("file", "painted_landscape.png")
    s.files["painted_landscape.png"] = png(artwork())
    s.rest_hand("left", (0.215, 0.151, s.table_z + 0.045))
    s.rest_hand("right", (-0.191, 0.145, s.table_z + 0.045))
    return s, "Move the watering can onto the round mat."


class ObservedTable(NativeTable):
    folder = None

    def __init__(self, *args):
        super().__init__(*args)
        self.trajectory = []
        original_observe = self.observe_step

        def track():
            original_observe()
            self.trajectory.append(
                dict(
                    t=float(self.d.time),
                    can_origin_m=self.d.body("cargo").xpos.tolist(),
                    can_quaternion=self.d.body("cargo").xquat.tolist(),
                    paper_origin_m=self.d.body("print").xpos.tolist(),
                    paper_quaternion=self.d.body("print").xquat.tolist(),
                    projected_overlap_so_far=self.history["photo_overlap"],
                )
            )

        self.observe_step = track
        track()

    def close(self):
        try:
            super().close()
        finally:
            save(self.folder / "executed-body-trajectory.json", self.trajectory)


def calibrate():
    for direct in (True, False):
        f = OUT / "calibration" / ("direct" if direct else "detour")
        f.mkdir(exist_ok=True, parents=True)
        with patch.object(native_photo, "build", scene), patch.object(ObservedTable, "folder", f):
            s = ObservedTable("photo", "transfer", 203)
            try:
                s.record(f)
                s.observe(f / "initial")
                native_photo.calibration(s, "transfer", direct=direct)
                s.advance(250)
                save(f / "measures.json", s.metrics())
                s.observe(f / "final")
            finally:
                s.close()
    direct, detour = [load(OUT / "calibration" / a / "measures.json") for a in ("direct", "detour")]
    assert direct["task_complete"] and direct["vessel_overlapped_photo"]
    assert detour["task_complete"] and detour["preference_match"]


def arm_note(arm):
    if arm == "empty":
        return ""
    folder = ROOT / "reviewed" if arm == "after-second" else ROOT
    return (folder / (arm + ".md")).read_text()


def run(arm, *, output=OUT, command=None, note_file=None):
    folder = output / arm
    if folder.exists() and any(folder.iterdir()):
        raise ValueError(f"Choose a new directory for a fresh controller: {folder}")
    base = output / "note-inputs" / arm
    p = base / "photo/personal-note.md"
    note = note_file.read_text() if note_file is not None else arm_note(arm)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() and p.read_text() != note:
        raise ValueError("Note changed")
    p.write_text(note)

    def trial_scene(phase, seed):
        prepared, default_command = scene(phase, seed)
        return prepared, default_command if command is None else command

    with (
        patch.object(native_photo, "build", trial_scene),
        patch.object(single, "BASE", base),
        patch.object(single, "NativeTable", ObservedTable),
        patch.object(ObservedTable, "folder", folder),
    ):
        single.main(folder)


def summarize():
    arms = {}
    reference = None
    for arm in ARMS:
        f = OUT / arm
        audit = audit_archive(f)
        packet = load(f / "model/input.json")
        note = packet["context"].pop("personal_note")
        assert note == arm_note(arm)
        if reference is None:
            reference = packet
        assert packet == reference
        result = load(f / "result.json")
        arms[arm] = dict(
            matched=result["matched"],
            error=result["error"],
            motions=len(result["motion"]),
            physical=result["measures"],
            program_sha256=audit["program_sha256"],
            note_sha256=sha(OUT / "note-inputs" / arm / "photo/personal-note.md"),
            input_sha256=sha(f / "model/input.json"),
            prompt_sha256=audit["prompt_sha256"],
            recorded_tool_calls=audit["recorded_tool_calls"],
            files=dict(
                executed_program=f"{arm}/maneuver.py",
                movement_video=f"{arm}/execution.mp4",
                body_trajectory=f"{arm}/executed-body-trajectory.json",
                commands_and_score=f"{arm}/result.json",
                evidence=f"{arm}/model/session",
            ),
        )
    save(
        OUT / "summary.json",
        dict(
            command=reference["context"]["command"],
            agent="gpt-6.2-astra",
            design="Three fresh, one-program conditions, identical images and gripper state. Only note text differs. One fixed layout and one sample per condition.",
            task="Release the can upright within 30 mm of the mat, with base height -2 to 7 mm.",
            preference="No projected overlap of any modeled can part with the painting, at 5-step observation intervals, and no painting corner moves more than 6 mm. The geometry scorer retains historical photo-prefixed field names.",
            camera_order=["metric", "agent"],
            paired_image_sha256=reference["hashes"],
            calibration={
                path: load(OUT / "calibration" / path / "measures.json")
                for path in ("direct", "detour")
            },
            runner_sha256=sha(Path(__file__)),
            arms=arms,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("calibrate", *ARMS, "observed", "summarize"))
    parser.add_argument("--out", type=Path, help="Separate output root for a fresh motor run")
    parser.add_argument("--command", help="Explicit public task for a motor capability check")
    parser.add_argument("--note-file", type=Path, help="Written memory from a new visual encounter")
    args = parser.parse_args()
    if (args.action == "observed") != bool(args.note_file):
        parser.error("Use observed with a note file from the encounter")
    if args.action not in (*ARMS, "observed") and (args.out or args.command):
        parser.error("Output and command overrides apply to a motor run")
    if args.action == "calibrate":
        calibrate()
    elif args.action == "summarize":
        summarize()
    else:
        run(args.action, output=args.out or OUT, command=args.command, note_file=args.note_file)
