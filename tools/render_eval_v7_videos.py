"""Render photorealistic Blender 4.3 Cycles PBR rollout videos for the Visual Eval v7 Report
(14 L0 rollouts of Our Method across all 7 scenarios x Matt & Xilun + 1 Clean Miss waffle rollout).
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
RAG_ROOT = ROOT / "runs/corl-suite/eval/rag"
OUT_VIDS = ROOT / "runs/corl-suite/eval-v7/videos"

ALL_JOBS = [
    ("s1_dairy", "a", "living_visual_rag", "ep_waffle_brunch", "S1 Waffle · Matt · Our Method (Match 2/2)"),
    ("s1_dairy", "b", "living_visual_rag", "ep_waffle_brunch", "S1 Waffle · Xilun · Our Method (Match 2/2)"),
    ("s1_dairy", "a", "lodo_yolo", "ep_waffle_brunch", "S1 Waffle · Matt · Clean Miss (0 Clips -> Best Guess)"),
    ("s2_fragrance", "a", "living_visual_rag", "corl_target:s2_fragrance", "S2 Bedside · Matt · Our Method (Match 2/2)"),
    ("s2_fragrance", "b", "living_visual_rag", "corl_target:s2_fragrance", "S2 Bedside · Xilun · Our Method (Miss 0/2)"),
    ("s3_material", "a", "living_visual_rag", "corl_target:s3_material", "S3 Bedroom · Matt · Our Method (Match 2/2)"),
    ("s3_material", "b", "living_visual_rag", "corl_target:s3_material", "S3 Bedroom · Xilun · Our Method (Match 2/2)"),
    ("s4_reach_load", "a", "living_visual_rag", "corl_target:s4_reach_load", "S4 Pantry Shelf · Matt · Our Method (Match 2/2)"),
    ("s4_reach_load", "b", "living_visual_rag", "corl_target:s4_reach_load", "S4 Pantry Shelf · Xilun · Our Method (Pot Tipped)"),
    ("s5_actuation", "a", "living_visual_rag", "corl_target:s5_actuation", "S5 Desk · Matt · Our Method (Match 2/2)"),
    ("s5_actuation", "b", "living_visual_rag", "corl_target:s5_actuation", "S5 Desk · Xilun · Our Method (Partial 1/2)"),
    ("s6_lifecycle", "a", "living_visual_rag", "corl_target:s6_lifecycle", "S6 Living Room · Matt · Our Method (Match 2/2)"),
    ("s6_lifecycle", "b", "living_visual_rag", "corl_target:s6_lifecycle", "S6 Living Room · Xilun · Our Method (Match 2/2)"),
    ("s7_visibility", "a", "living_visual_rag", "corl_target:s7_visibility", "S7 Living Room · Matt · Our Method (Match 2/2)"),
    ("s7_visibility", "b", "living_visual_rag", "corl_target:s7_visibility", "S7 Living Room · Xilun · Our Method (Match 2/2)"),
]


def _font(size: int = 14):
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(cand).is_file():
            return ImageFont.truetype(cand, size)
    return ImageFont.load_default()


def _stamp(img: Image.Image, text: str, t_s: float) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out, "RGBA")
    fnt = _font(13)
    label = f"{text} · t={t_s:.1f}s"
    bx0, by0, bx1, by1 = draw.textbbox((0, 0), label, font=fnt)
    tw, th = bx1 - bx0, by1 - by0
    draw.rounded_rectangle((10, 10, 10 + tw + 16, 10 + th + 10), radius=6, fill=(14, 18, 26, 195))
    draw.text((18, 14), label, fill=(244, 247, 252, 255), font=fnt)
    return out


def render_subset(scenarios: list[str], *, size=(720, 480), samples=12, n_frames=46, fps=16, threads=22) -> None:
    OUT_VIDS.mkdir(parents=True, exist_ok=True)
    by_task: dict[str, list[tuple[str, str, str, str, str]]] = {}
    for job in ALL_JOBS:
        if job[0] in scenarios:
            by_task.setdefault(job[3], []).append(job)

    for task_id, jobs in by_task.items():
        sim = _build_v4_sim(task_id, 0)
        try:
            with tempfile.TemporaryDirectory() as td:
                td_path = Path(td)
                studio = PhotorealCyclesStudio(
                    sim, camera_name="agent", size=size, samples=samples, threads=threads, temp_dir=td_path, hero_angle=True
                )
                tmp_png = td_path / "f.png"
                for sid, prof, method, _, banner in jobs:
                    traj_path = RAG_ROOT / "trials" / sid / "L0" / prof / method / "trajectory.npz"
                    out_mp4 = OUT_VIDS / f"{sid}_L0_{prof}_{method}.mp4"
                    if out_mp4.is_file() and out_mp4.stat().st_size > 10_000:
                        print(f"[skip] {out_mp4.name}", flush=True)
                        continue
                    data = np.load(traj_path)
                    ts = data["t"]
                    idxs = sorted(set(int(round(i)) for i in np.linspace(0, len(ts) - 1, min(len(ts), n_frames))))
                    writer = imageio_ffmpeg.write_frames(
                        str(out_mp4), size, fps=fps, pix_fmt_in="rgb24", pix_fmt_out="yuv420p", macro_block_size=1
                    )
                    writer.send(None)
                    last_raw = None
                    last_clean = None
                    try:
                        for idx in idxs:
                            sim.d.qpos[:] = data["qpos"][idx]
                            if data["mocap_pos"].size:
                                sim.d.mocap_pos[:] = data["mocap_pos"][idx]
                                sim.d.mocap_quat[:] = data["mocap_quat"][idx]
                            mujoco.mj_forward(sim.m, sim.d)
                            studio.render_frame(tmp_png)
                            clean = Image.open(tmp_png).convert("RGB")
                            stamped = _stamp(clean, banner, float(ts[idx]))
                            raw = np.asarray(stamped, dtype=np.uint8).tobytes()
                            writer.send(raw)
                            last_raw = raw
                            last_clean = clean
                        if last_raw is not None:
                            for _ in range(16):
                                writer.send(last_raw)
                    finally:
                        writer.close()
                    if last_clean is not None:
                        last_clean.save(out_mp4.with_suffix(".jpg"), quality=92)
                    print(f"[video] {out_mp4.name} ({len(idxs)} frames)", flush=True)
        finally:
            sim.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--threads", type=int, default=22)
    args = ap.parse_args()
    render_subset([s.strip() for s in args.scenarios.split(",") if s.strip()], threads=args.threads)


if __name__ == "__main__":
    main()
