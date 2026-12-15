"""Render 100% unlabeled Blender 4.3 Cycles PBR visual inputs for the CoRL 7-Scenario
Zero-Overlap Paired Dual-Persona Astra Evaluation.

Zero-Leakage Guarantee:
  - Teaching 2x2 filmstrips contain ONLY uniform chronological camera frames with a tiny
    neutral elapsed-time clock (`t=5.2s`) in the top-left corner.
  - ZERO titles, ZERO persona names, ZERO preference hints, ZERO motion telemetry overlays.
  - Target opening images (`L0` and `L1`) are raw t=0 Cycles PBR renders with zero text overlays.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from visual_prefs.v4.corl_suite import CORL_SCENARIO_IDS
from visual_prefs.v4.cycles_studio import PhotorealCyclesStudio, _build_v4_sim

ROOT = Path(__file__).resolve().parents[1]
CORL_ROOT = ROOT / "runs/corl-suite"
DAIRY_ROOT = ROOT / "runs/dairy-free"
EVAL_ROOT = CORL_ROOT / "eval"

ALL_SCENARIOS: tuple[str, ...] = ("s1_dairy",) + tuple(CORL_SCENARIO_IDS)


def _font(size: int = 15):
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(cand).is_file():
            return ImageFont.truetype(cand, size)
    return ImageFont.load_default()


def _stamp_clock(img: Image.Image, t_s: float) -> Image.Image:
    """Stamp ONLY a neutral elapsed-time clock (`t=5.2s`) in the top-left corner."""
    out = img.copy()
    draw = ImageDraw.Draw(out, "RGBA")
    text = f"t={t_s:.1f}s"
    fnt = _font(14)
    bx0, by0, bx1, by1 = draw.textbbox((0, 0), text, font=fnt)
    tw, th = bx1 - bx0, by1 - by0
    pad_x, pad_y = 7, 4
    draw.rounded_rectangle((8, 8, 8 + tw + 2 * pad_x, 8 + th + 2 * pad_y), radius=5, fill=(14, 18, 24, 185))
    draw.text((8 + pad_x, 8 + pad_y - 1), text, fill=(242, 246, 250, 255), font=fnt)
    return out


def _teach_task_and_traj(sid: str, vi: int, prof: str) -> tuple[str, Path]:
    if sid == "s1_dairy":
        tasks = ("dairy_coffee", "dairy_snack", "dairy_yogurt")
        return tasks[vi], DAIRY_ROOT / "teaching" / f"d{vi}_{prof}" / "trajectory.npz"
    return f"corl_teach:{sid}:{vi}", CORL_ROOT / sid / "teaching" / f"t{vi}_{prof}" / "trajectory.npz"


def _target_task(sid: str) -> str:
    return "ep_waffle_brunch" if sid == "s1_dairy" else f"corl_target:{sid}"


def render_teaching_sheets(
    scenarios: list[str],
    *,
    n_frames: int = 12,
    panel_size: tuple[int, int] = (512, 384),
    samples: int = 12,
    threads: int = 22,
    force: bool = False,
) -> None:
    """Render 3 uniform chronological 2x2 Cycles PBR sheets (12 frames) per teaching visit."""
    assert n_frames % 4 == 0
    pw, ph = panel_size
    for sid in scenarios:
        for vi in range(3):
            # Check if both profiles already rendered
            need = []
            for prof in ("a", "b"):
                out_dir = EVAL_ROOT / "teaching_sheets" / sid / f"t{vi}_{prof}"
                receipt = out_dir / "sheets.json"
                if receipt.is_file() and not force:
                    meta = json.loads(receipt.read_text(encoding="utf-8"))
                    if len(meta.get("sheet_paths", [])) == n_frames // 4 and all(
                        Path(p).is_file() for p in meta["sheet_paths"]
                    ):
                        continue
                need.append(prof)
            if not need:
                print(f"[skip] {sid} t{vi} sheets already rendered", flush=True)
                continue

            task_id, _ = _teach_task_and_traj(sid, vi, "a")
            sim = _build_v4_sim(task_id, 0)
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
                    for prof in need:
                        _, traj_path = _teach_task_and_traj(sid, vi, prof)
                        out_dir = EVAL_ROOT / "teaching_sheets" / sid / f"t{vi}_{prof}"
                        out_dir.mkdir(parents=True, exist_ok=True)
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
                            "scenario_id": sid,
                            "visit_idx": vi,
                            "profile": prof,
                            "n_frames": n_frames,
                            "panel_order": "top-left, top-right, bottom-left, bottom-right",
                            "duration_s": round(float(ts[-1]), 2),
                            "sheet_paths": sheet_paths,
                            "panel_timestamps_s": sheet_ts,
                        }
                        (out_dir / "sheets.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
                        print(f"[sheet] {sid}/t{vi}_{prof}: {len(sheet_paths)} sheets ({n_frames}f)", flush=True)
            finally:
                sim.close()


def render_target_openings(
    scenarios: list[str],
    layouts: list[int] = [0, 1],
    *,
    size: tuple[int, int] = (768, 512),
    samples: int = 18,
    threads: int = 22,
    force: bool = False,
) -> None:
    """Render clean t=0 Cycles PBR agent-oblique target openings for L0 & L1 across all scenarios."""
    for sid in scenarios:
        task_id = _target_task(sid)
        for lay in layouts:
            out_jpg = (EVAL_ROOT / "openings" / sid / f"L{lay}" / "agent_cycles.jpg").resolve()
            if out_jpg.is_file() and not force:
                print(f"[skip] {sid} L{lay} opening already rendered", flush=True)
                continue
            out_jpg.parent.mkdir(parents=True, exist_ok=True)
            sim = _build_v4_sim(task_id, lay)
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
                print(f"[open] {sid}/L{lay} -> {out_jpg.name}", flush=True)
            finally:
                sim.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Render zero-leakage Cycles PBR inputs for CoRL 7-scenario eval")
    ap.add_argument("--mode", choices=("teaching", "openings", "all"), default="all")
    ap.add_argument("--scenarios", default=",".join(ALL_SCENARIOS))
    ap.add_argument("--n-frames", type=int, default=12)
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--threads", type=int, default=22)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    if args.mode in ("teaching", "all"):
        render_teaching_sheets(scenarios, n_frames=args.n_frames, samples=args.samples, threads=args.threads, force=args.force)
    if args.mode in ("openings", "all"):
        render_target_openings(scenarios, [0, 1], samples=max(args.samples, 18), threads=args.threads, force=args.force)


if __name__ == "__main__":
    main()
