"""Two fresh single-program trials on the displaced-photo layout.

From the checkout: MUJOCO_GL=egl .venv/bin/python -m tools.multistep_photo_adaptation
"""

from pathlib import Path
from unittest.mock import patch

from tools import single_franka_program
from tools.multistep_photo_replay import ARCHIVE, audit_archive
from visual_prefs import native_photo
from visual_prefs.interaction_study import load, save
from visual_prefs.scene import fmt

OUT = Path(__file__).resolve().parents[1] / "runs/multistep-photo-adaptation"


def main():
    original_builder = native_photo.build

    def displaced_photo(phase, seed):
        built = original_builder(phase, seed)
        photo = built[0].props["print"]
        x, _, z = map(float, photo.get("pos").split())
        photo.set("pos", fmt((x, -0.170, z)))
        return built

    historical = single_franka_program.BASE
    empty = OUT / "empty-note-input"
    (empty / "photo").mkdir(parents=True, exist_ok=True)
    (empty / "photo/personal-note.md").write_text("")
    for arm, base in (("matched", historical), ("empty", empty)):
        folder = OUT / arm
        if (folder / "result.json").exists():
            continue
        with (
            patch.object(native_photo, "build", displaced_photo),
            patch.object(single_franka_program, "BASE", base),
        ):
            try:
                single_franka_program.main(folder)
            except Exception as error:
                save(
                    folder / "runner-error.json",
                    {"exception": type(error).__name__, "message": str(error)},
                )
                raise

    receipts = {}
    for arm in ("matched", "empty"):
        folder = OUT / arm
        audit = audit_archive(folder)
        result = load(folder / "result.json")
        receipts[arm] = dict(
            archive=audit,
            physical=result["measures"],
            error=result["error"],
            sample_count=len(result["samples"]),
            commanded_xyz_mm=[step["command"][:3] for step in result["motion"]],
        )
    assert (
        receipts["matched"]["archive"]["image_sha256"]
        == receipts["empty"]["archive"]["image_sha256"]
    )
    matched = load(OUT / "matched/model/input.json")
    empty = load(OUT / "empty/model/input.json")
    historical = load(ARCHIVE / "model/input.json")
    assert matched["context"] == historical["context"]
    assert matched["instruction"] == historical["instruction"]
    assert empty["context"]["personal_note"] == ""
    empty["context"]["personal_note"] = matched["context"]["personal_note"]
    assert empty == matched
    save(OUT / "audit.json", receipts)


if __name__ == "__main__":
    main()
