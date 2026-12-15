"""Render photorealistic Blender 4.3 Cycles PBR videos and showcase page for the
Zero-Overlap Dairy-Free / Belgian Waffle Brunch Personalization Suite.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from visual_prefs.v4.cycles_studio import PhotorealCyclesStudio, _build_v4_sim

ROOT = Path(__file__).resolve().parents[1]
DAIRY_ROOT = ROOT / "runs/dairy-free"

JOBS: dict[str, dict[str, str]] = {
    "d0_a": {"task": "dairy_coffee", "traj": "teaching/d0_a/trajectory.npz", "out": "videos/d0_coffee_dairy_free.mp4", "banner": "Interaction 1 (Matt · Dairy-Free) · Coffee: Whole Milk vs. Oat Milk"},
    "d0_b": {"task": "dairy_coffee", "traj": "teaching/d0_b/trajectory.npz", "out": "videos/d0_coffee_dairy_ok.mp4", "banner": "Interaction 1 (Xilun · Dairy-OK) · Coffee: Whole Milk vs. Oat Milk"},
    "d1_a": {"task": "dairy_snack", "traj": "teaching/d1_a/trajectory.npz", "out": "videos/d1_snack_dairy_free.mp4", "banner": "Interaction 2 (Matt · Dairy-Free) · Crackers: Cheddar Cheese vs. Hummus"},
    "d1_b": {"task": "dairy_snack", "traj": "teaching/d1_b/trajectory.npz", "out": "videos/d1_snack_dairy_ok.mp4", "banner": "Interaction 2 (Xilun · Dairy-OK) · Crackers: Cheddar Cheese vs. Hummus"},
    "d2_a": {"task": "dairy_yogurt", "traj": "teaching/d2_a/trajectory.npz", "out": "videos/d2_yogurt_dairy_free.mp4", "banner": "Interaction 3 (Matt · Dairy-Free) · Granola: Greek Yogurt vs. Coconut Yogurt"},
    "d2_b": {"task": "dairy_yogurt", "traj": "teaching/d2_b/trajectory.npz", "out": "videos/d2_yogurt_dairy_ok.mp4", "banner": "Interaction 3 (Xilun · Dairy-OK) · Granola: Greek Yogurt vs. Coconut Yogurt"},
    "waffle_free": {"task": "ep_waffle_brunch", "traj": "oracles/L0_dairy_free/trajectory.npz", "out": "videos/waffle_oracle_dairy_free.mp4", "banner": "Generalization Target (Matt · Dairy-Free) · Belgian Waffle: Maple Syrup + Berry Sorbet"},
    "waffle_ok": {"task": "ep_waffle_brunch", "traj": "oracles/L0_dairy_ok/trajectory.npz", "out": "videos/waffle_oracle_dairy_ok.mp4", "banner": "Generalization Target (Xilun · Dairy-OK) · Belgian Waffle: Whipped Cream + Vanilla Ice Cream"},
}


def _font(size: int = 16):
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(cand).is_file():
            return ImageFont.truetype(cand, size)
    return ImageFont.load_default()


def _stamp_banner(img: Image.Image, text: str, t_s: float) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out, "RGBA")
    fnt = _font(14)
    label = f"{text} · t={t_s:.1f}s"
    bx0, by0, bx1, by1 = draw.textbbox((0, 0), label, font=fnt)
    tw, th = bx1 - bx0, by1 - by0
    draw.rounded_rectangle((10, 10, 10 + tw + 18, 10 + th + 10), radius=6, fill=(14, 18, 26, 195))
    draw.text((19, 14), label, fill=(244, 247, 252, 255), font=fnt)
    return out


def render_keys(keys: list[str], *, size=(768, 512), samples=16, n_frames=68, fps=16, threads=22) -> None:
    by_task: dict[str, list[str]] = {}
    for k in keys:
        by_task.setdefault(JOBS[k]["task"], []).append(k)

    for task, tkeys in by_task.items():
        sim = _build_v4_sim(task, 0)
        try:
            with tempfile.TemporaryDirectory() as td:
                td_path = Path(td)
                studio = PhotorealCyclesStudio(
                    sim,
                    camera_name="agent",
                    size=size,
                    samples=samples,
                    threads=threads,
                    temp_dir=td_path,
                    hero_angle=True,
                )
                tmp_png = td_path / "f.png"
                for k in tkeys:
                    cfg = JOBS[k]
                    data = np.load(DAIRY_ROOT / cfg["traj"])
                    ts = data["t"]
                    qpos_arr = data["qpos"]
                    mpos_arr = data["mocap_pos"]
                    mquat_arr = data["mocap_quat"]
                    idxs = sorted(set(int(round(i)) for i in np.linspace(0, len(ts) - 1, min(len(ts), n_frames))))
                    out_mp4 = DAIRY_ROOT / cfg["out"]
                    out_mp4.parent.mkdir(parents=True, exist_ok=True)
                    writer = imageio_ffmpeg.write_frames(
                        str(out_mp4), size, fps=fps, pix_fmt_in="rgb24", pix_fmt_out="yuv420p", macro_block_size=1
                    )
                    writer.send(None)
                    last_raw = None
                    last_clean = None
                    mid_img = None
                    try:
                        for fi, idx in enumerate(idxs):
                            sim.d.qpos[:] = qpos_arr[idx]
                            if mpos_arr.size:
                                sim.d.mocap_pos[:] = mpos_arr[idx]
                                sim.d.mocap_quat[:] = mquat_arr[idx]
                            mujoco.mj_forward(sim.m, sim.d)
                            studio.render_frame(tmp_png)
                            clean = Image.open(tmp_png).convert("RGB")
                            stamped = _stamp_banner(clean, cfg["banner"], float(ts[idx]))
                            raw = np.asarray(stamped, dtype=np.uint8).tobytes()
                            writer.send(raw)
                            last_raw = raw
                            last_clean = clean
                            if fi == len(idxs) // 2:
                                mid_img = stamped
                        if last_raw is not None:
                            for _ in range(18):
                                writer.send(last_raw)
                    finally:
                        writer.close()
                    if last_clean is not None:
                        last_clean.save(out_mp4.with_suffix(".jpg"), quality=92)
                    if mid_img is not None:
                        mid_img.save(out_mp4.with_name(out_mp4.stem + "_mid.jpg"), quality=90)
                    print(f"[done] {k} -> {out_mp4.name} ({len(idxs)} frames)", flush=True)
        finally:
            sim.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", required=True)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--n-frames", type=int, default=68)
    ap.add_argument("--threads", type=int, default=22)
    args = ap.parse_args()
    keys = [x.strip() for x in args.keys.split(",") if x.strip()]
    render_keys(keys, samples=args.samples, n_frames=args.n_frames, threads=args.threads)


if __name__ == "__main__":
    main()
