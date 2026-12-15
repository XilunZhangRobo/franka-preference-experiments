"""Render the paired, visual-only human playback prelude from the native shelf assets."""

import argparse
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image

from visual_prefs.native_books import build

FPS = 15
SAMPLES = [3, 13, 28, 41, 53, 65, 75, 84, 99, 112]


def ramp(t, a, b):
    u = np.clip((t - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def mix(a, b, u):
    return (1 - u) * np.asarray(a) + u * np.asarray(b)


def prepare(seed):
    scene, _ = build("transfer", seed)
    scene.world.find("body[@name='link0']").set("pos", "-0.95 -0.50 .75")
    # The human uses the table before the shelf is set up for the robot.
    # Remove its boards and resident volume so the arms have free approach space.
    scene.world.remove(scene.props.pop("resident"))
    for geom in list(scene.world.findall("geom")):
        if (
            geom.get("contype") == "1"
            and geom.get("conaffinity") == "1"
            and geom.get("type") == "box"
        ):
            center = np.fromstring(geom.get("pos", ""), sep=" ")
            if center.shape == (3,) and 0.75 < center[2] < 0.85 and center[1] > 0:
                scene.world.remove(geom)
    scene.root.remove(scene.root.find("keyframe"))
    scene.root.find("visual/quality").attrib.update(shadowsize="1024", offsamples="2")
    scene.camera("cue", (0.046, -0.72, 1.27), (0, -0.112, 0.825), 32)
    deck = (0, -0.105, 0.765)
    scene.box(scene.world, deck, (0.224, 0.160, 0.030), "#6a4636")
    scene.box(scene.world, (0, -0.105, 0.782), (0.218, 0.154, 0.006), "#414344")
    platter = (-0.023, -0.108, 0.790)
    scene.cyl(scene.world, platter, 0.062, 0.010, "#b5b6ab")
    scene.cyl(scene.world, (*platter[:2], 0.796), 0.061, 0.003, "#303238")
    scene.cyl(scene.world, (*platter[:2], 0.798), 0.002, 0.009, "#aaa99f")
    for x, y in ((0.087, -0.16), (0.068, -0.16)):
        scene.cyl(scene.world, (x, y, 0.787), 0.005, 0.006, "#b8b8ac")
    scene.cyl(scene.world, (0.077, -0.061, 0.791), 0.009, 0.014, "#929596")
    arm = scene.prop("tonearm", (0.077, -0.061, 0.801))
    scene.rod(arm, (0, 0, 0), (-0.021, -0.062, 0.004), 0.002, "#d5d3c7")
    scene.rod(arm, (-0.021, -0.062, 0.004), (-0.061, -0.073, 0), 0.002, "#d5d3c7")
    scene.box(arm, (-0.061, -0.073, 0), (0.013, 0.008, 0.005), "#646265")
    lp = scene.prop("vinyl", (*platter[:2], 0.800))
    scene.cyl(lp, (0, 0, 0), 0.055, 0.002, "#1a1a20")
    for i in range(1, 6):
        scene.cyl(
            lp,
            (0, 0, 0.001 + i * 0.00005),
            0.055 - i * 0.004,
            0.00016,
            ("#25252a", "#202025")[i % 2],
        )
    scene.cyl(lp, (0, 0, 0.0017), 0.018, 0.0007, "#c39465")
    scene.box(lp, (0.007, 0.004, 0.0023), (0.010, 0.002, 0.0004), "#513e38")
    scene.cyl(lp, (0, 0, 0.0025), 0.0017, 0.0005, "#262629")
    return scene


def render(seed, choice, output):
    scene = prepare(seed)
    model = mujoco.MjModel.from_xml_string(ET.tostring(scene.root, encoding="unicode"), scene.files)
    data = mujoco.MjData(model)
    data.qpos[:7] = [0.8, 0.16, 0, -1.95, 0, 2.11, 0.65]
    data.qpos[7:9] = 0.038
    target = np.fromstring(scene.props[choice].get("pos"), sep=" ")
    lp_id = model.body("vinyl").mocapid[0]
    arm_id = model.body("tonearm").mocapid[0]
    side = "left" if target[0] > 0 else "right"
    other = "right" if side == "left" else "left"
    sgn = np.sign(target[0])
    start = np.array([-0.023, -0.108, 0.800])
    above = target + [0, 0, 0.187]
    finish = target + [0, 0, 0.063]
    folder = output / f"seed-{seed}" / choice
    folder.mkdir(parents=True, exist_ok=False)
    frames = []
    writer = imageio_ffmpeg.write_frames(
        str(folder / "clip.mp4"),
        (768, 512),
        fps=FPS,
        codec="libx264",
        output_params=["-crf", "19", "-movflags", "+faststart"],
    )
    writer.send(None)
    scene.avatar.supports = []
    try:
        with mujoco.Renderer(model, 512, 768) as renderer:
            for i in range(117):
                t = i / FPS
                park = ramp(t, 1.05, 1.78)
                a = park * 1.14
                data.mocap_quat[arm_id] = [math.cos(a / 2), 0, 0, math.sin(a / 2)]
                data.mocap_pos[arm_id, 2] = 0.801 + 0.009 * math.sin(park * math.pi)
                pos = mix(start, start + [0, 0, 0.090], ramp(t, 2.45, 3.34))
                pos = mix(pos, above, ramp(t, 3.36, 4.43))
                pos = mix(pos, finish, ramp(t, 4.65, 6.12))
                tilt = ramp(t, 2.87, 4.09) * math.pi / 2
                spin = math.pi * 1.10 * min(t, 1.80)
                q = np.array([math.cos(tilt / 2), math.sin(tilt / 2), 0, 0])
                c, b = math.cos(spin / 2), math.sin(spin / 2)
                data.mocap_pos[lp_id] = pos
                data.mocap_quat[lp_id] = [q[0] * c, q[1] * c, -q[1] * b, q[0] * b]
                # Transfer the thumb/fingertip target around the rim as the LP rotates upright.
                rim = pos + [sgn * 0.032, 0.044 * math.cos(tilt), 0.044 * math.sin(tilt)]
                # Release at the jacket mouth and let the last 18 mm slide in.
                rim[2] = max(rim[2], target[2] + 0.128)
                hand = mix(
                    scene.avatar.rest[side], rim, ramp(t, 1.62, 2.45) * (1 - ramp(t, 5.96, 7.05))
                )
                arm_tip = np.array(
                    [
                        0.077 - 0.061 * math.cos(a) + 0.073 * math.sin(a),
                        -0.061 - 0.061 * math.sin(a) - 0.073 * math.cos(a),
                        0.82,
                    ]
                )
                assist = mix(
                    scene.avatar.rest[other],
                    arm_tip,
                    ramp(t, 0.64, 1.06) * (1 - ramp(t, 1.78, 2.33)),
                )
                scene.avatar.pose(
                    model,
                    data,
                    t,
                    {side: hand, other: assist},
                    {side: 0.72 * ramp(t, 2.12, 2.45) * (1 - ramp(t, 5.89, 6.2)), other: 0.4},
                )
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera="cue")
                rgb = renderer.render()
                writer.send(rgb.tobytes())
                if i in SAMPLES:
                    f = f"frame-{len(frames):03}.jpg"
                    Image.fromarray(rgb).save(folder / f, quality=92)
                    frames.append(dict(file=f, time_s=round(t, 4), video_frame=i))
    finally:
        writer.close()
    sheet = Image.new("RGB", (5 * 240, 2 * 160))
    for n, frame in enumerate(frames):
        photo = Image.open(folder / frame["file"]).resize((240, 160))
        sheet.paste(photo, ((n % 5) * 240, (n // 5) * 160))
    sheet.save(folder / "strip.jpg", quality=90)
    (folder / "frames.json").write_text(json.dumps(dict(fps=FPS, frames=frames), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=203)
    args = parser.parse_args()
    for choice in ("day", "night"):
        render(args.seed, choice, args.output)
