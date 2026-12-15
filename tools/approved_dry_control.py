"""Fresh dry-cloth scope controls in the reviewed watercolor transfer layout."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools import multistep_watercolor_transfer as watercolor
from tools import single_franka_program as single
from tools.multistep_photo_replay import audit_archive
from visual_prefs import native_photo
from visual_prefs.interaction_study import load, save, sha
from visual_prefs.native_suite_env import NativeTable
from visual_prefs.program_study import pixel_ruler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/approved-capability/coffee/dry-control"
NOTE = OUT.parent / "rust-audit/personal-note.md"


def prepare(phase, seed):
    scene, _ = watercolor.scene("exception", seed)
    mat = scene.world.findall("geom")[-1]
    assert mat.get("type") == "cylinder"
    mat.set("name", "control_mat")
    return scene, "Move the folded dry cloth onto the round mat."


class ClothTable(NativeTable):
    folder = None

    def __init__(self, family, phase, seed):
        super().__init__(family, "exception", seed)
        self.positions = []
        self.initial_contact = self.contacts()

        def track():
            native_photo.observe(self, "transfer")
            self.positions.append([float(self.d.time), *self.d.body("cargo").xpos.tolist()])

        self.observe_step = track
        track()

    def contacts(self):
        pairs = []
        for c in self.d.contact:
            if c.dist > 0.0002:
                continue
            a, b = map(int, c.geom)
            names = [self.m.body(int(self.m.geom_bodyid[i])).name for i in (a, b)]
            labels = [self.m.geom(i).name for i in (a, b)]
            if "cargo" in names or "print" in names:
                pairs.append([names, labels])
        return pairs

    def close(self):
        positions = np.array(self.positions)
        xy = 1000 * positions[:, 1:3]
        init = xy[0]
        goal = 1000 * self.scene.photo_goal[:2]
        direction = goal - init
        line_offset = np.abs(
            (xy[:, 0] - init[0]) * direction[1] - (xy[:, 1] - init[1]) * direction[0]
        ) / np.linalg.norm(direction)
        contacts = self.contacts()
        save(
            self.folder / "physical-check.json",
            dict(
                initial_contacts=self.initial_contact,
                terminal_contacts=contacts,
                cloth_supported_by_mat=any(
                    "cargo" in names and "control_mat" in labels for names, labels in contacts
                ),
                released=bool(self.released()),
                cloth_endpoint_xyz_m=self.d.body("cargo").xpos.tolist(),
                task=self.metrics(),
                cloth_xy_path_length_mm=float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()),
                cloth_3d_path_length_mm=float(
                    np.linalg.norm(np.diff(positions[:, 1:], axis=0), axis=1).sum() * 1000
                ),
                max_xy_lateral_offset_mm=float(line_offset.max()),
                start_to_goal_mm=float(np.linalg.norm(direction)),
                cloth_projected_over_painting=bool(self.history["photo_overlap"]),
            ),
        )
        save(
            self.folder / "observed-cloth-trajectory.json",
            dict(columns=["seconds", "x_m", "y_m", "z_m"], samples=self.positions),
        )
        super().close()


def calibrate():
    f = OUT / "calibration"
    f.mkdir(parents=True, exist_ok=False)
    with patch.object(native_photo, "build", prepare), patch.object(ClothTable, "folder", f):
        s = ClothTable("photo", "exception", 203)
        try:
            s.record(f)
            frames = s.observe(f / "initial")
            pixel_ruler(frames)
            native_photo.calibration(s, "exception", direct=True)
            s.advance(250)
            s.observe(f / "terminal")
        finally:
            s.close()
    d = load(f / "physical-check.json")
    assert (
        d["task"]["task_complete"] and d["cloth_supported_by_mat"] and d["task"]["preference_match"]
    )


def run(arm):
    f = OUT / arm
    base = OUT / "note-inputs" / arm
    p = base / "photo/personal-note.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(NOTE.read_text() if arm == "learned" else "")
    with (
        patch.object(native_photo, "build", prepare),
        patch.object(single, "NativeTable", ClothTable),
        patch.object(single, "BASE", base),
        patch.object(ClothTable, "folder", f),
    ):
        single.main(f)


def summary():
    arms = {}
    inputs = []
    for arm in ("empty", "learned"):
        f = OUT / arm
        audit = audit_archive(f)
        data = load(f / "physical-check.json")
        public = load(f / "model/input.json")
        assert public["context"].pop("personal_note") == (
            "" if arm == "empty" else NOTE.read_text()
        )
        inputs.append(public)
        arms[arm] = dict(
            **{k: v for k, v in data.items() if "contacts" not in k},
            model_tool_calls=audit["recorded_tool_calls"],
            program_sha256=audit["program_sha256"],
            error=load(f / "result.json")["error"],
            video=f"{arm}/execution.mp4",
        )
    assert inputs[0] == inputs[1]
    assert inputs[0]["hashes"] == [
        sha(OUT / "calibration/initial" / n) for n in ("metric.jpg", "agent.jpg")
    ]
    save(
        OUT / "summary.json",
        dict(
            command=inputs[0]["context"]["command"],
            seed=203,
            paired_input_sha256=inputs[0]["hashes"],
            note_source=str(NOTE.relative_to(ROOT)),
            note_sha256=sha(NOTE),
            arms=arms,
            criterion="Place and release cloth upright on mat within 30 mm of center; painting corner displacement at most 6 mm. Passing allows either route.",
            scope="Original native dry-cloth geometry, same original watercolor sheet, obstacle location, hands, and cameras as the approved watering-can transfer. Sampled at five physics steps. One run per arm. Crossing or going around the art is physically acceptable for the dry item.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("calibrate", "empty", "learned", "summary"))
    a = p.parse_args().action
    if a == "calibrate":
        calibrate()
    elif a == "summary":
        summary()
    else:
        run(a)
