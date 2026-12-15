"""Scripted contact delivery. Run with MUJOCO_GL=egl python -m tools.multistep_fabric_delivery OUT."""

import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image

from visual_prefs.multistep import MultistepTable


def trial(out, covered, seed=203):
    out.mkdir(parents=True, exist_ok=True)
    sim = MultistepTable("fabrics", seed)
    m, d = sim.m, sim.d
    m.vis.quality.offsamples = 0
    tickets = [m.geom(f"supplier_ticket{i}").id for i in range(2)]
    fabrics = [m.body(f"sample{i}").geomadr[0] + 1 for i in range(2)]
    samples, motion = [], []
    phase = "start"
    sim.record(out)
    try:
        with mujoco.Renderer(m, height=480, width=640) as observer:
            observer.enable_segmentation_rendering()

            def capture():
                observer.update_scene(d, camera="matt")
                img = observer.render()
                valid = img[..., 1] == mujoco.mjtObj.mjOBJ_GEOM
                counts = [
                    int(np.count_nonzero((img[..., 0] == g) & valid)) for g in tickets + fabrics
                ]
                samples.append([round(d.time, 4), phase, *counts])

            capture()
            sim.observe_step = lambda: capture() if sim.ticks % 10 == 0 else None

            def move(x, y, z, gap):
                target = [float(x), float(y), float(z), 0, 0, 90, gap]
                measured = sim.move(target)
                motion.append(dict(phase=phase, command=target, achieved=measured))

            for i in range(2):
                if covered:
                    phase = f"cover{i}"
                    cx, cy, _ = sim.initial[f"strip{i}"] * 1000
                    tx, ty, _ = d.geom(tickets[i]).xpos.copy() * 1000
                    # These calibrated offsets account for the small rotation
                    # of the loose strip between the vertical fingertips.
                    for h, gap in ((100, 50), (16, 45), (16, 0), (110, 0)):
                        move(cx, cy, h, gap)
                    for h, gap in ((110, 0), (47, 0), (47, 60), (110, 60)):
                        move(tx, ty - 7.5, h, gap)

                phase = f"board{i}"
                x, y, z = sim.initial[f"sample{i}"] * 1000
                for h, gap in ((120, 62), (z - 750 + 24, 52), (z - 750 + 24, 0), (271, 0)):
                    move(x, y - 4, h, gap)
                for h, gap in ((271, 0), (249, 0), (249, 80), (271, 80)):
                    move(x, 188, h, gap)
                move(x, y - 4, 271, 80)
            phase = "settled"
            sim.advance(250)
            capture()
            sim.renderer.update_scene(d, camera="matt")
            Image.fromarray(sim.renderer.render()).save(out / "matt-final.png")
            support = m.geom("comparison_top").id
            supported = {
                m.geom_bodyid[c.geom2 if c.geom1 == support else c.geom1]
                for c in d.contact
                if support in (c.geom1, c.geom2) and c.dist <= 0
            }
            result = dict(
                seed=seed,
                covered=covered,
                kind="scripted contact replay",
                camera="matt",
                resolution=[640, 480],
                sample_interval_s=10 * m.opt.timestep,
                columns=["time_s", "phase", "ticket0_px", "ticket1_px", "fabric0_px", "fabric1_px"],
                ticks=sim.ticks,
                max_ticket_pixels=np.max([s[2:4] for s in samples], axis=0).tolist(),
                final_fabric_pixels=samples[-1][4:],
                final_ticket_pixels=samples[-1][2:4],
                board_supported_by_display=[m.body(f"sample{i}").id in supported for i in range(2)],
                motion=motion,
                samples=samples,
            )
            (out / "trace.json").write_text(json.dumps(result) + "\n")
            return {k: v for k, v in result.items() if k not in ("motion", "samples")}
    finally:
        sim.close()


def observer_video(folder):
    """Replay the exact recorded motions, checking feedback before saving Matt's video."""
    trace = json.loads((folder / "trace.json").read_text())
    sim = MultistepTable("fabrics", trace["seed"])
    writer = imageio_ffmpeg.write_frames(
        str(folder / "matt.mp4"),
        (640, 480),
        fps=10,
        codec="libx264",
        output_params=["-threads", "1", "-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        with mujoco.Renderer(sim.m, height=480, width=640) as renderer:

            def frame():
                renderer.update_scene(sim.d, camera="matt")
                writer.send(renderer.render().tobytes())

            sim.observe_step = lambda: frame() if sim.ticks % 50 == 0 else None
            frame()
            for step in trace["motion"]:
                achieved = sim.move(step["command"])
                if achieved != step["achieved"]:
                    raise ValueError("Observer replay diverged from the measured physical trial")
            sim.advance(250)
    finally:
        writer.close()
        sim.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=203)
    args = parser.parse_args()
    for covered in (True, False):
        print(
            trial(args.out / ("covered" if covered else "uncovered"), covered, args.seed),
            flush=True,
        )

        observer_video(args.out / ("covered" if covered else "uncovered"))
