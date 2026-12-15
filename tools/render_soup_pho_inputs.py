"""Render clean, 100% unlabeled Blender 4.3 Cycles PBR visual inputs & rollout videos
for the Chicken Noodle Soup -> Vietnamese Pho zero-leakage Astra evaluation.

Zero Leakage Guarantee for Model Inputs:
  - Teaching 2x2 filmstrips contain ONLY uniform chronological camera frames and a tiny
    neutral clock (`t=21.4s`) in the corner of each panel.
  - ZERO titles, ZERO persona names, ZERO preference hints, ZERO motion telemetry overlays.

Usage (pinned Blender 4.3 runtime):
  PYTHONPATH=. OPENBLAS_NUM_THREADS=1 uv run --no-project --python 3.11 \
    --with bpy==4.3.0 --with 'numpy<2' --with mujoco==4.0.1 --with pillow --with imageio-ffmpeg \
    python -m tools.render_soup_pho_inputs --mode teaching --visits s0_a,s0_b,s1_a,s1_b --threads 22
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from visual_prefs.v4.cycles_studio import PhotorealCyclesStudio, _build_v4_sim

ROOT = Path(__file__).resolve().parents[1]
TEACH_ROOT = ROOT / "runs/soup-to-pho/teaching"
EVAL_ROOT = ROOT / "runs/soup-to-pho/eval"
ALL_VISITS = ("s0_a", "s0_b", "s1_a", "s1_b", "s2_a", "s2_b", "s3_a", "s3_b")


def _font(size: int = 16):
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(cand).is_file():
            return ImageFont.truetype(cand, size)
    return ImageFont.load_default()


def _stamp_clock(img: Image.Image, t_s: float) -> Image.Image:
    """Stamp ONLY a neutral elapsed-time clock (`t=21.4s`) in the top-left corner."""
    out = img.copy()
    draw = ImageDraw.Draw(out, "RGBA")
    text = f"t={t_s:.1f}s"
    fnt = _font(15)
    bx0, by0, bx1, by1 = draw.textbbox((0, 0), text, font=fnt)
    tw, th = bx1 - bx0, by1 - by0
    pad_x, pad_y = 8, 4
    draw.rounded_rectangle(
        (8, 8, 8 + tw + 2 * pad_x, 8 + th + 2 * pad_y),
        radius=5,
        fill=(14, 18, 24, 185),
    )
    draw.text((8 + pad_x, 8 + pad_y - 1), text, fill=(242, 246, 250, 255), font=fnt)
    return out


def render_teaching_sheets(
    visit_keys: list[str],
    *,
    n_frames: int = 24,
    panel_size: tuple[int, int] = (512, 384),
    samples: int = 16,
    threads: int = 22,
    force: bool = False,
) -> None:
    """Render uniform chronological Cycles PBR 2x2 sheets for each Soup teaching visit."""
    assert n_frames % 4 == 0, "n_frames must be divisible by 4 for 2x2 sheets"
    pw, ph = panel_size
    sim = _build_v4_sim("soup_teaching", 0)
    try:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            studio = PhotorealCyclesStudio(
                sim,
                camera_name="agent",
                size=panel_size,
                samples=samples,
                threads=threads,
                temp_dir=td_path,
                hero_angle=True,
            )
            tmp_png = td_path / "panel.png"
            for key in visit_keys:
                out_dir = EVAL_ROOT / "teaching_sheets" / key
                receipt = out_dir / "sheets.json"
                if receipt.is_file() and not force:
                    meta = json.loads(receipt.read_text(encoding="utf-8"))
                    if len(meta.get("sheet_paths", [])) == n_frames // 4 and all(
                        Path(p).is_file() for p in meta["sheet_paths"]
                    ):
                        print(f"[skip] {key} sheets already rendered", flush=True)
                        continue
                out_dir.mkdir(parents=True, exist_ok=True)
                traj_path = TEACH_ROOT / key / "trajectory.npz"
                data = np.load(traj_path)
                ts = data["t"]
                qpos_arr = data["qpos"]
                mpos_arr = data["mocap_pos"]
                mquat_arr = data["mocap_quat"]
                idxs = np.linspace(0, len(ts) - 1, n_frames).round().astype(int).tolist()

                panels: list[Image.Image] = []
                panel_ts: list[float] = []
                for idx in idxs:
                    sim.d.qpos[:] = qpos_arr[idx]
                    if mpos_arr.size:
                        sim.d.mocap_pos[:] = mpos_arr[idx]
                        sim.d.mocap_quat[:] = mquat_arr[idx]
                    mujoco.mj_forward(sim.m, sim.d)
                    studio.render_frame(tmp_png)
                    im = Image.open(tmp_png).convert("RGB")
                    t_val = round(float(ts[idx]), 2)
                    panels.append(_stamp_clock(im, t_val))
                    panel_ts.append(t_val)

                sheet_paths: list[str] = []
                sheet_ts: list[list[float]] = []
                gap = 4
                for si in range(n_frames // 4):
                    group = panels[si * 4 : (si + 1) * 4]
                    gts = panel_ts[si * 4 : (si + 1) * 4]
                    canvas = Image.new("RGB", (pw * 2 + gap, ph * 2 + gap), (18, 22, 28))
                    canvas.paste(group[0], (0, 0))
                    canvas.paste(group[1], (pw + gap, 0))
                    canvas.paste(group[2], (0, ph + gap))
                    canvas.paste(group[3], (pw + gap, ph + gap))
                    sp = (out_dir / f"sheet_{si}.jpg").resolve()
                    canvas.save(sp, quality=92)
                    sheet_paths.append(str(sp))
                    sheet_ts.append(gts)

                meta = {
                    "visit_key": key,
                    "n_frames": n_frames,
                    "panel_order": "top-left, top-right, bottom-left, bottom-right",
                    "duration_s": round(float(ts[-1]), 2),
                    "sheet_paths": sheet_paths,
                    "panel_timestamps_s": sheet_ts,
                }
                receipt.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
                print(f"[done] {key}: {len(sheet_paths)} sheets ({n_frames} uniform frames, dur={ts[-1]:.1f}s)", flush=True)
    finally:
        sim.close()


def render_pho_openings(
    layouts: list[int],
    *,
    size: tuple[int, int] = (768, 576),
    samples: int = 32,
    threads: int = 22,
    force: bool = False,
) -> None:
    """Render clean t=0 Cycles PBR agent-oblique openings for Pho L0 & L1."""
    for lay in layouts:
        out_jpg = (EVAL_ROOT / f"openings/L{lay}/agent_cycles.jpg").resolve()
        if out_jpg.is_file() and not force:
            print(f"[skip] Pho L{lay} opening already rendered", flush=True)
            continue
        out_jpg.parent.mkdir(parents=True, exist_ok=True)
        sim = _build_v4_sim("ep_pho_noodle", lay)
        try:
            with tempfile.TemporaryDirectory() as td:
                studio = PhotorealCyclesStudio(
                    sim,
                    camera_name="agent",
                    size=size,
                    samples=samples,
                    threads=threads,
                    temp_dir=Path(td),
                    hero_angle=True,
                )
                tmp_png = Path(td) / "open.png"
                studio.render_frame(tmp_png)
                Image.open(tmp_png).convert("RGB").save(out_jpg, quality=94)
            print(f"[done] Pho L{lay} opening -> {out_jpg}", flush=True)
        finally:
            sim.close()


def render_pho_rollouts_batch(
    jobs: list[dict[str, str | int]],
    *,
    size: tuple[int, int] = (720, 480),
    samples: int = 16,
    n_frames: int = 68,
    fps: int = 18,
    threads: int = 22,
    force: bool = False,
) -> None:
    """Render photorealistic Cycles PBR MP4 videos for a batch of Pho Astra rollouts (grouped by layout)."""
    by_lay: dict[int, list[dict[str, str | int]]] = {}
    for j in jobs:
        by_lay.setdefault(int(j["layout"]), []).append(j)

    for lay, ljobs in sorted(by_lay.items()):
        sim = _build_v4_sim("ep_pho_noodle", lay)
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
                for j in ljobs:
                    out_mp4 = Path(str(j["out_mp4"]))
                    traj_npz = Path(str(j["traj_npz"]))
                    poster_jpg = Path(str(j["poster_jpg"])) if j.get("poster_jpg") else None
                    if out_mp4.is_file() and (poster_jpg is None or poster_jpg.is_file()) and not force:
                        print(f"[skip] {out_mp4.name}", flush=True)
                        continue
                    data = np.load(traj_npz)
                    ts = data["t"]
                    qpos_arr = data["qpos"]
                    mpos_arr = data["mocap_pos"]
                    mquat_arr = data["mocap_quat"]
                    idxs = sorted(set(int(round(i)) for i in np.linspace(0, len(ts) - 1, min(len(ts), n_frames))))
                    out_mp4.parent.mkdir(parents=True, exist_ok=True)
                    writer = imageio_ffmpeg.write_frames(
                        str(out_mp4), size, fps=fps, pix_fmt_in="rgb24", pix_fmt_out="yuv420p", macro_block_size=1
                    )
                    writer.send(None)
                    last_img = None
                    try:
                        for idx in idxs:
                            sim.d.qpos[:] = qpos_arr[idx]
                            if mpos_arr.size:
                                sim.d.mocap_pos[:] = mpos_arr[idx]
                                sim.d.mocap_quat[:] = mquat_arr[idx]
                            mujoco.mj_forward(sim.m, sim.d)
                            studio.render_frame(tmp_png)
                            im = Image.open(tmp_png).convert("RGB")
                            last_img = im
                            writer.send(np.asarray(im, dtype=np.uint8).tobytes())
                        # Hold final frame briefly (~0.9s) so served plate is easy to inspect
                        if last_img is not None:
                            raw = np.asarray(last_img, dtype=np.uint8).tobytes()
                            for _ in range(16):
                                writer.send(raw)
                    finally:
                        writer.close()
                    if poster_jpg is not None and last_img is not None:
                        poster_jpg.parent.mkdir(parents=True, exist_ok=True)
                        last_img.save(poster_jpg, quality=92)
                    print(f"[done] L{lay} {out_mp4.name} ({len(idxs)} frames)", flush=True)
        finally:
            sim.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["teaching", "openings", "both", "rollouts"], required=True)
    ap.add_argument("--visits", default=",".join(ALL_VISITS))
    ap.add_argument("--layouts", default="0,1")
    ap.add_argument("--jobs-json", default="")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--n-frames", type=int, default=24)
    ap.add_argument("--threads", type=int, default=22)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.mode in ("teaching", "both"):
        visits = [v.strip() for v in args.visits.split(",") if v.strip()]
        render_teaching_sheets(visits, n_frames=args.n_frames, samples=args.samples, threads=args.threads, force=args.force)
    if args.mode in ("openings", "both"):
        lays = [int(x.strip()) for x in args.layouts.split(",") if x.strip()]
        render_pho_openings(lays, samples=max(args.samples, 28), threads=args.threads, force=args.force)
    if args.mode == "rollouts":
        jobs = json.loads(Path(args.jobs_json).read_text(encoding="utf-8"))
        render_pho_rollouts_batch(jobs, samples=args.samples, n_frames=args.n_frames, threads=args.threads, force=args.force)


if __name__ == "__main__":
    main()
