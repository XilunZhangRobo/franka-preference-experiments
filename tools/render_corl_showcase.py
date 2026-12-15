"""Render photorealistic Blender 4.3 Cycles PBR hero stills and rollout videos
for Scenarios 2–7 of the CoRL 2027 Timeless Embodied Personalization Suite.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from visual_prefs.v4.corl_suite import CORL_SCENARIO_IDS, SCENARIO_SPECS
from visual_prefs.v4.cycles_studio import PhotorealCyclesStudio, _build_v4_sim

ROOT = Path(__file__).resolve().parents[1]
CORL_ROOT = ROOT / "runs/corl-suite"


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


def _apply_frame(sim, data, idx: int) -> None:
    sim.d.qpos[:] = data["qpos"][idx]
    mpos = data["mocap_pos"]
    mquat = data["mocap_quat"]
    if mpos.size:
        sim.d.mocap_pos[:] = mpos[idx]
        sim.d.mocap_quat[:] = mquat[idx]
    mujoco.mj_forward(sim.m, sim.d)


def render_audit_stills(scenarios: list[str], *, size=(960, 640), samples=24, threads=40) -> None:
    """Render target opening + served A/B final stills AND visit-0 teaching still per scenario."""
    out_dir = CORL_ROOT / "audit_stills"
    out_dir.mkdir(parents=True, exist_ok=True)
    for sid in scenarios:
        # 1. Target scene: opening (t=0) + final served states for Person A & Person B
        sim = _build_v4_sim(f"corl_target:{sid}", 0)
        try:
            with tempfile.TemporaryDirectory() as td:
                td_path = Path(td)
                studio = PhotorealCyclesStudio(
                    sim, camera_name="agent", size=size, samples=samples, threads=threads, temp_dir=td_path, hero_angle=True
                )
                tmp_png = td_path / "f.png"
                da = np.load(CORL_ROOT / sid / "oracle_a/trajectory.npz")
                db = np.load(CORL_ROOT / sid / "oracle_b/trajectory.npz")
                for tag, d, idx in (("open", da, 0), ("final_a", da, len(da["t"]) - 1), ("final_b", db, len(db["t"]) - 1)):
                    _apply_frame(sim, d, idx)
                    studio.render_frame(tmp_png)
                    Image.open(tmp_png).convert("RGB").save(out_dir / f"{sid}_target_{tag}.jpg", quality=92)
                    print(f"[still] {sid}_target_{tag}.jpg", flush=True)
        finally:
            sim.close()

        # 2. Representative teaching visit 0 opening frame
        sim_t = _build_v4_sim(f"corl_teach:{sid}:0", 0)
        try:
            with tempfile.TemporaryDirectory() as td:
                td_path = Path(td)
                studio = PhotorealCyclesStudio(
                    sim_t, camera_name="agent", size=size, samples=samples, threads=threads, temp_dir=td_path, hero_angle=True
                )
                tmp_png = td_path / "f.png"
                dt0 = np.load(CORL_ROOT / sid / "teaching/t0_a/trajectory.npz")
                _apply_frame(sim_t, dt0, 0)
                studio.render_frame(tmp_png)
                Image.open(tmp_png).convert("RGB").save(out_dir / f"{sid}_teach0_open.jpg", quality=92)
                print(f"[still] {sid}_teach0_open.jpg", flush=True)
        finally:
            sim_t.close()


def _render_traj_video(
    sim,
    studio: PhotorealCyclesStudio,
    td_path: Path,
    traj_path: Path,
    out_mp4: Path,
    banner: str,
    *,
    size=(768, 512),
    n_frames=60,
    fps=16,
) -> None:
    data = np.load(traj_path)
    ts = data["t"]
    idxs = sorted(set(int(round(i)) for i in np.linspace(0, len(ts) - 1, min(len(ts), n_frames))))
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_png = td_path / "f.png"
    writer = imageio_ffmpeg.write_frames(
        str(out_mp4), size, fps=fps, pix_fmt_in="rgb24", pix_fmt_out="yuv420p", macro_block_size=1
    )
    writer.send(None)
    last_raw = None
    last_clean = None
    try:
        for idx in idxs:
            _apply_frame(sim, data, idx)
            studio.render_frame(tmp_png)
            clean = Image.open(tmp_png).convert("RGB")
            stamped = _stamp_banner(clean, banner, float(ts[idx]))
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
    print(f"[video] {out_mp4.relative_to(CORL_ROOT)} ({len(idxs)} frames)", flush=True)


def render_videos(
    scenarios: list[str],
    subset: str,
    *,
    size=(768, 512),
    samples=14,
    n_frames_target=52,
    n_frames_teach=44,
    fps=16,
    threads=22,
) -> None:
    for sid in scenarios:
        sc = SCENARIO_SPECS[sid]
        vdir = CORL_ROOT / sid / "videos"
        if subset in ("targets", "all"):
            sim = _build_v4_sim(f"corl_target:{sid}", 0)
            try:
                with tempfile.TemporaryDirectory() as td:
                    td_path = Path(td)
                    studio = PhotorealCyclesStudio(
                        sim, camera_name="agent", size=size, samples=samples, threads=threads, temp_dir=td_path, hero_angle=True
                    )
                    # Save clean Opening Arrangement still (t=0, before robot moves) for the 4th generalization test!
                    da0 = np.load(CORL_ROOT / sid / "oracle_a/trajectory.npz")
                    _apply_frame(sim, da0, 0)
                    vdir.mkdir(parents=True, exist_ok=True)
                    tmp_open = td_path / "open.png"
                    studio.render_frame(tmp_open)
                    Image.open(tmp_open).convert("RGB").save(vdir / "target_open.jpg", quality=93)
                    print(f"[still] {(vdir / 'target_open.jpg').relative_to(CORL_ROOT)}", flush=True)
                    for prof, who in (("a", sc["persona_a"].split("(")[0].strip()), ("b", sc["persona_b"].split("(")[0].strip())):
                        banner = f"{sc['target']['title'].split('·')[1].strip()} · {who}"
                        _render_traj_video(
                            sim, studio, td_path,
                            CORL_ROOT / sid / f"oracle_{prof}/trajectory.npz",
                            vdir / f"target_oracle_{prof}.mp4",
                            banner,
                            size=size, n_frames=n_frames_target, fps=fps,
                        )
            finally:
                sim.close()

        if subset in ("teaching", "all"):
            for vi, vspec in enumerate(sc["teach"]):
                sim_t = _build_v4_sim(f"corl_teach:{sid}:{vi}", 0)
                try:
                    with tempfile.TemporaryDirectory() as td:
                        td_path = Path(td)
                        studio = PhotorealCyclesStudio(
                            sim_t, camera_name="agent", size=size, samples=samples, threads=threads, temp_dir=td_path, hero_angle=True
                        )
                        for prof, who in (("a", "Matt"), ("b", "Xilun")):
                            banner = f"{vspec['title']} · {who}"
                            _render_traj_video(
                                sim_t, studio, td_path,
                                CORL_ROOT / sid / f"teaching/t{vi}_{prof}/trajectory.npz",
                                vdir / f"teach_t{vi}_{prof}.mp4",
                                banner,
                                size=size, n_frames=n_frames_teach, fps=fps,
                            )
                finally:
                    sim_t.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("stills", "videos"), required=True)
    ap.add_argument("--scenarios", default=",".join(CORL_SCENARIO_IDS))
    ap.add_argument("--subset", choices=("targets", "teaching", "all"), default="all")
    ap.add_argument("--samples", type=int, default=14)
    ap.add_argument("--threads", type=int, default=22)
    args = ap.parse_args()
    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    if args.mode == "stills":
        render_audit_stills(scenarios, samples=max(args.samples, 20), threads=args.threads)
    else:
        render_videos(scenarios, args.subset, samples=args.samples, threads=args.threads)


if __name__ == "__main__":
    main()
