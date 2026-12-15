"""Render three book placements. Only opaque RGB clips are learner inputs.

Run from the checkout with MUJOCO_GL=egl .venv/bin/python -m tools.multistep_disagreement.
"""

import json
from itertools import chain
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image

from visual_prefs.episode import Motion
from visual_prefs.five_shelf import _shelf, _volume
from visual_prefs.playback import Playback
from visual_prefs.scene import Scene

ROOT = Path("runs/multistep-disagreement")
FPS = 15


def render(identifier, current_read, start_x):
    scene = Scene("studio")
    scene.person(0.00, 0.48)
    scene.world.remove(scene.world.find("camera[@name='agent']"))
    scene.camera("agent", (0.29, -0.63, 1.21), (0, 0.044, 0.865), 32)
    _shelf(scene, records=False, shared=False)
    for key, title, color, origin in (
        ("a", "Atlas", "#37636b", (0, 0.050, 0.772)),
        ("b", "Tide Pool", "#964b3c", (start_x, -0.090, 0.750)),
    ):
        _volume(scene, key, title, color, origin)
        # An uncovered contrasting cloth spine and a readable face stamp identify
        # the volume from this oblique view. Neither book has a bookmark.
        scene.box(scene.props[key], (-0.040, -0.0165, 0.062), (0.006, 0.001, 0.126), "#ad8c66")
    scene.human_grasps["b"] = (0.0, 0.022, 0.177)
    playback = Playback(scene, FPS)
    renderer = mujoco.Renderer(playback.model, 480, 640)
    path = ROOT / "observations" / f"{identifier}.mp4"
    writer = imageio_ffmpeg.write_frames(str(path), (640, 480), fps=FPS, codec="libx264", quality=8)
    writer.send(None)
    # Matt faces -y; his left is world +x. The same book starts off the shelf
    # each time, so only its destination changes with the private reading state.
    destination = (0.132 if current_read == "Tide Pool" else -0.132, 0.050, 0.772)
    initial = {k: playback.data.mocap_pos[idx].tolist() for k, idx in playback.ids.items()}
    distances = []
    palm_positions = []
    motions = chain(
        playback.pause(0.8), playback.move(Motion("human", "b", destination)), playback.pause(1.2)
    )
    frames = 0
    try:
        for sample in motions:
            renderer.update_scene(playback.data, camera="agent")
            pixels = renderer.render()
            writer.send(pixels.tobytes())
            if sample.action == "transport":
                avatar = scene.avatar
                joints, weights, rel = avatar.pads["right"]
                skin = (
                    np.einsum(
                        "nk,nki->ni",
                        weights,
                        avatar.pos[joints] + np.einsum("nkij,nkj->nki", avatar.rot[joints], rel),
                    )
                    @ avatar.yaw.T
                    + avatar.origin
                )
                origin = playback.data.mocap_pos[playback.ids["b"]]
                gap = np.max(
                    np.abs(skin - (origin + [0, 0, 0.063])) - [0.044, 0.016, 0.063], axis=1
                )
                distances.append(float(gap.min()))
                palm_positions.append(skin.mean(axis=0))
            if frames == 0 or sample.action == "transport" and len(distances) == 6:
                Image.fromarray(pixels).save(ROOT / f"{identifier}-{sample.action}.jpg")
            frames += 1
        Image.fromarray(pixels).save(ROOT / f"{identifier}-terminal.jpg")
    finally:
        writer.close()
        renderer.close()
    return dict(
        clip=str(path),
        current_read=current_read,
        rule="Current read on Matt's left (+world x).",
        titles={"a": "Atlas", "b": "Tide Pool"},
        initial_xyz_m=initial,
        terminal_xyz_m={
            k: playback.data.mocap_pos[idx].tolist() for k, idx in playback.ids.items()
        },
        frames=frames,
        fps=FPS,
        transport_frames=len(distances),
        hand_centroid_displacement_during_transport_m=float(
            np.linalg.norm(palm_positions[-1] - palm_positions[0])
        ),
        nearest_hand_vertex_signed_box_gap_range_m=[min(distances), max(distances)],
    )


def main():
    (ROOT / "observations").mkdir(parents=True, exist_ok=True)
    rows = [
        render(k, title, x)
        for k, title, x in (
            ("v01", "Tide Pool", -0.037),
            ("v02", "Atlas", -0.037),
            ("v03", "Tide Pool", -0.065),
        )
    ]
    (ROOT / "private-manifest.json").write_text(
        json.dumps(
            dict(
                episodes=rows,
                contact_model="Human IK and kinematic attached transport, no force model. Signed gap is max-axis distance to book bounding box; negative means penetration.",
                learner_inputs="Only the opaque silent RGB MP4 files under observations/.",
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
