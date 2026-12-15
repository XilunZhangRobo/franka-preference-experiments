"""Animate a silent simulated participant's correction from an actual free trial."""

import argparse

import mujoco
import numpy as np
from PIL import Image

from tools.accessible_game import OUT, Experiment, Game, OBJECTS, SHIPS
from visual_prefs.interaction_study import save


def animate(seed):
    source = OUT / f"teach-{seed}-empty"
    dest = source / "feedback"
    dest.mkdir(exist_ok=True)
    state = np.load(source / "terminal.npz")
    sim = Game(seed, "Put the game away.")
    sim.d.qpos[:] = state["qpos"]
    sim.d.qvel[:] = state["qvel"]
    sim.d.ctrl[:] = state["ctrl"]
    mujoco.mj_forward(sim.m, sim.d)
    from visual_prefs.cartesian_pilot import START

    park = dest / "arm-retreat"
    park.mkdir(exist_ok=True)
    sim.record_review_states = True
    sim.record(park)
    sim.move(START)
    sim.observe(park)
    sim.close()
    sim.renderer = sim.writer = None
    av = sim.scene.avatar
    b = sim.d.body("board")
    targets = {
        n: b.xpos.copy() + state["initial"][i] - state["initial"][0]
        for i, n in enumerate(OBJECTS)
        if i
    }
    changed = [n for n in SHIPS if np.linalg.norm(sim.d.body(n).xpos - targets[n]) > 0.018]
    if not changed:
        sim.close()
        return
    from visual_prefs.review_track import ReviewTrack

    sim.d.time = 0
    track = ReviewTrack(sim, dest)
    timed = []
    renderer = mujoco.Renderer(sim.m, height=480, width=640)
    import imageio_ffmpeg

    writer = imageio_ffmpeg.write_frames(
        str(dest / "execution.mp4"),
        (640, 480),
        fps=12,
        codec="libx264",
        output_params=["-threads", "1"],
    )
    writer.send(None)
    pose = dict(av.rest)
    keyframes = []
    for name in changed:
        side = "left" if sim.d.body(name).xpos[0] > 0 else "right"
        rest = np.array(av.rest[side])
        origin = sim.d.body(name).xpos.copy()
        end = targets[name]
        grip = np.array([0, 0, 0.02])
        adr = sim.m.joint("free_" + name).qposadr[0]
        for a, c, carry, close in [
            (rest, origin + grip, False, 0),
            (origin + grip, origin + grip + [0, 0, 0.065], True, 0.72),
            (origin + grip + [0, 0, 0.065], end + grip + [0, 0, 0.065], True, 0.72),
            (end + grip + [0, 0, 0.065], end + grip, True, 0.72),
            (end + grip, rest, False, 0),
        ]:
            for t in np.linspace(0, 1, 10):
                hand = a + (c - a) * (t * t * (3 - 2 * t))
                pose[side] = hand
                if carry:
                    sim.d.qpos[adr : adr + 3] = hand - grip
                av.pose(
                    sim.m,
                    sim.d,
                    len(timed) / 12,
                    pose,
                    {
                        "left": close if side == "left" else 0,
                        "right": close if side == "right" else 0,
                    },
                )
                mujoco.mj_forward(sim.m, sim.d)
                renderer.update_scene(sim.d, camera="agent")
                pixels = renderer.render()
                writer.send(pixels.tobytes())
                if t == 1:
                    path = dest / f"frame-{len(keyframes):03d}.jpg"
                    Image.fromarray(pixels).save(path, quality=95)
                    keyframes.append(path)
                sim.d.time = len(timed) / 12
                track.capture(sim)
                timed.append(
                    (
                        len(timed) / 12,
                        sim.d.qpos.copy(),
                        sim.d.mocap_pos.copy(),
                        sim.d.mocap_quat.copy(),
                    )
                )
    track.close(sim)
    writer.close()
    renderer.close()
    np.savez_compressed(
        dest / "trajectory.npz",
        **dict(zip(("time", "qpos", "mocap_pos", "mocap_quat"), map(np.array, zip(*timed)))),
    )
    save(
        dest / "receipt.json",
        {
            "objects": changed,
            "start_source": "../terminal.npz",
            "avatar": "scripted grasp attachment and hand IK, not measured human contact dynamics",
            "frames": len(timed),
        },
    )
    sim.close()


def learn(seed):
    source = OUT / f"teach-{seed}-empty"
    if not (source / "feedback/receipt.json").is_file():
        return
    frames = [
        source / "camera/agent.jpg",
        source / "end/agent.jpg",
        source / "feedback/arm-retreat/agent.jpg",
        *sorted((source / "feedback").glob("frame-*.jpg")),
    ]
    prompt = "Describe what changed and how the person responded. If the visible response supports a preference, write a short tentative personal note about when it might matter. Return JSON with observation and note. Leave note empty if the evidence is insufficient."
    reply = Experiment(source, 1).ask(source / "audit", prompt, {"order": "chronological"}, frames)
    if reply.get("note"):
        (OUT / "note.txt").write_text(reply["note"].strip() + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("animate", "learn"))
    p.add_argument("seed", type=int)
    p.add_argument("--code", action="store_true")
    a = p.parse_args()
    if a.code:
        OUT = OUT / "code"
    (animate if a.mode == "animate" else learn)(a.seed)
