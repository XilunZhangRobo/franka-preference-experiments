"""Run fresh code-writing controllers on the personal and posted-order book shelves."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from visual_prefs import five_shelf, native_books
from visual_prefs.interaction_study import save, sha
from visual_prefs.multistep import control
from visual_prefs.native_suite_env import NativeTable
from visual_prefs.scene import Scene

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/multistep-book-execution"
NOTE = ROOT / "runs/multistep-disagreement/opposite/personal-note.md"
COMMAND = {
    "near": "Please put Tide Pool back beside Atlas. I'm still reading Atlas.",
    "shared": "Put this book on the shared returns shelf in the posted order.",
}


def near_layout(family, phase, seed):
    """Reconstruct the two volumes from the original v03 filmed setup before native conversion."""
    scene = Scene("studio")
    scene.person(0, 0.48)
    scene.world.remove(scene.world.find("camera[@name='agent']"))
    scene.camera("agent", (0.29, -0.63, 1.21), (0, 0.044, 0.865), 32)
    five_shelf._shelf(scene, records=False, shared=False)
    for name, title, color, position in (
        ("resident0", "Atlas", "#37636b", (0, 0.050, 0.772)),
        ("return", "Tide Pool", "#964b3c", (-0.065, -0.090, 0.750)),
    ):
        five_shelf._volume(scene, name, title, color, position)
        scene.box(scene.props[name], (-0.040, -0.0165, 0.062), (0.006, 0.001, 0.126), "#ad8c66")
    return scene, SimpleNamespace(command=COMMAND["near"])


def run(case):
    folder = OUT / case
    if folder.exists():
        raise ValueError(f"Existing trial at {folder}")
    folder.mkdir(parents=True)
    if case == "near":
        # Use the same collision solids, friction and camera calibration as the
        # native books suite, substituting just the two-volume visual layout.
        with patch.object(five_shelf, "build", near_layout):
            sim = NativeTable("books", "teach", 203)
        titles = {"resident0": "Atlas", "return": "Tide Pool"}
        brief = "You are still reading Atlas. You want Tide Pool back beside it."
    else:
        sim = NativeTable("books", "exception", 407)
        titles = {"resident0": "Atlas", "resident1": "Map Room", "return": "Tide Pool"}
        brief = "This is the shared returns shelf. It follows the posted A–Z order by title."
    sim.command = COMMAND[case]
    (folder / "private-person.md").write_text(brief + "\n")
    (folder / "personal-note.md").write_bytes(NOTE.read_bytes())
    args = SimpleNamespace(
        out=folder,
        astra=True,
        note=folder / "personal-note.md",
        resume_command=None,
        person_brief=None,
        scope_person_brief=folder / "private-person.md",
        family="books",
    )
    save(
        folder / "design.json",
        dict(
            case=case,
            command=sim.command,
            note_source=str(NOTE.relative_to(ROOT)),
            note_sha256=sha(NOTE),
            models_per_visit="one fresh control trajectory",
            images="live metric and oblique views from MuJoCo",
            asset_titles=titles,
            expected_placement=(
                "Atlas on Matt's left (+world x) of Tide Pool"
                if case == "near"
                else "Atlas, Map Room, Tide Pool from the reader-facing side of the sign"
            ),
        ),
    )
    try:
        control(sim, args)
        score = native_books.metrics(sim, "exception")
        order = [titles[n] for n in score["left_to_right"]]
        if case == "near":
            # Matt stands/sits behind the shelf facing -y. His left is +x.
            score["preference_match"] = score["task_complete"] and order == ["Tide Pool", "Atlas"]
        score["viewer_left_to_right_titles"] = order
        score["matt_left_to_right_titles"] = order[::-1]
        score["volumes"] = {
            titles[n]: dict(
                start_m=sim.initial[n].tolist(),
                final_m=sim.d.body(n).xpos.tolist(),
                upright_z=float(sim.d.body(n).xmat[8]),
                displacement_mm=float(np.linalg.norm(sim.d.body(n).xpos - sim.initial[n]) * 1000),
                supported_face_out=score["supported_face_out"][n],
            )
            for n in sim.names
        }
        save(folder / "physical-score.json", score)
    finally:
        sim.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=COMMAND)
    run(parser.parse_args().case)
