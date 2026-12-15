"""Unified, task-agnostic continuous 6-DoF motor API, telemetry, and sandboxed interpreter.

All v2 benchmark scenes share this exact interface—zero task-specific cheat primitives
and zero preference-leaking named slots.
"""

from __future__ import annotations

import ast
import math
import operator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from visual_prefs.cartesian_camera import DepthView
from visual_prefs.cartesian_pilot import SIZE, TCP_FRAME, Z, Table, orientation

CONTINUOUS_API_GUIDE = """Write plain Python statements using the unified continuous robot interface (tabletop millimetres; +x right, +y toward the back/opposite edge, +z up from tabletop; angles in degrees, speeds in m/s):
- state() -> [x_mm, y_mm, z_mm, roll_deg, pitch_deg, yaw_deg, gap_mm]
- objects() -> dict of neutral visible scene objects & landmarks: {name: {"pos_mm": [x, y, z], "yaw_deg": yaw, "graspable": bool, "regions": [...]}} (for oriented tools like "screwdriver", yaw_deg is the world direction the handle currently points: 0=+x, 90=+y, 180/-180=-x, -90=-y)
- surface(camera, u, v) -> [x_mm, y_mm, z_mm] or None for integer pixel (u, v) in 640x480 "metric" or "agent" image
- grasp_object(name, region="default", speed_mps=0.18) -> reliably grasps the named object at the requested region (e.g. region="shaft" or "handle" for screwdriver) and lifts it; returns {"grasped": name, "region": region, "yaw_deg": grasp_yaw, "eef_state": [...]}. Changing wrist yaw by +d from grasp_yaw rotates the grasped object's yaw_deg by +d.
- move_pose(x, y, z, roll=0, pitch=0, yaw=0, gap=None, speed_mps=0.18) -> measured state
- move_waypoints(points, speed_mps=0.18) -> smooth continuous trajectory through [[x, y, z, roll, pitch, yaw], ...] (or 7-element rows with gap_mm)
- grasp_at(x, y, z, roll=0, pitch=0, yaw=0, approach_dz_mm=95, close_gap_mm=0, speed_mps=0.18) -> low-level coordinate grasp
- place_at(x, y, z, roll=0, pitch=0, yaw=0, approach_dz_mm=95, open_gap_mm=76, approach_speed_mps=0.18, release_speed_mps=0.10) -> approach above, descend at release_speed_mps, open, retract
- present_at(x, y, z, roll=0, pitch=0, yaw=0, speed_mps=0.18, hold_s=0.8) -> carry grasped object to 6-DoF handover pose and hold for human receipt
- pour_into(source_name, target_name, speed_mps=0.18, amount=1.0) -> grasp pourable vessel `source_name`, move smoothly above `target_name`, tilt wrist to pour (`amount` in [0.15, 1.0] controls how much is poured), tilt upright, and return vessel neatly
- pause_for_approval() -> pause explicitly for human inspection/approval before continuing
- print(...) -> diagnostic log
At roll=0, pitch=0, yaw=0 the gripper points straight down and jaws close along y. Positive yaw rotates counterclockwise from above (yaw wraps automatically modulo 360). Allowed speed_mps range: [0.04, 0.45]. Use ordinary Python (assignments, lists/tuples/dicts, list comprehensions, arithmetic, if/for, local def helpers; math helpers: sin, cos, atan2, sqrt, hypot, radians, degrees; no imports or while loops). At most 56 motion calls."""

WORKSPACE_BOUNDS = np.array(
    [
        [-420.0, 420.0],  # x_mm
        [-320.0, 320.0],  # y_mm
        [4.0, 440.0],     # z_mm
        [-95.0, 95.0],    # roll_deg
        [-95.0, 95.0],    # pitch_deg
        [-180.0, 180.0],  # yaw_deg
        [0.0, 80.0],      # gap_mm
    ]
)
SPEED_RANGE = (0.04, 0.45)


@dataclass
class HumanGeometry:
    """World-frame reference geometry for a seated human participant."""

    present: bool = True
    seat_xy: tuple[float, float] = (0.0, 0.42)
    yaw_deg: float = 0.0
    torso_xyz: tuple[float, float, float] = (0.0, 0.42, Z + 0.24)
    head_xyz: tuple[float, float, float] = (0.0, 0.42, Z + 0.54)
    left_hand_xyz: tuple[float, float, float] = (0.16, 0.19, Z + 0.08)
    right_hand_xyz: tuple[float, float, float] = (-0.16, 0.19, Z + 0.08)

    @property
    def forward_xy(self) -> np.ndarray:
        """Unit vector pointing in the direction the human faces (toward the table)."""
        a = math.radians(self.yaw_deg)
        return np.array([math.sin(a), -math.cos(a)], dtype=float)

    @property
    def left_xy(self) -> np.ndarray:
        """Unit vector pointing toward the human's own LEFT side."""
        a = math.radians(self.yaw_deg)
        return np.array([math.cos(a), math.sin(a)], dtype=float)

    def relative_world(self, lateral_m: float, forward_m: float, z_above_table_m: float) -> np.ndarray:
        """Convert (human-left, human-forward, z-above-table) into world XYZ meters."""
        base = np.array(self.seat_xy, dtype=float)
        xy = base + lateral_m * self.left_xy + forward_m * self.forward_xy
        return np.array([xy[0], xy[1], Z + z_above_table_m], dtype=float)

    def world_to_human_xy(self, world_xy: np.ndarray) -> tuple[float, float]:
        """Project world XY onto (lateral_left_m, forward_m) in the human's frame."""
        d = np.asarray(world_xy[:2], dtype=float) - np.array(self.seat_xy, dtype=float)
        return float(d @ self.left_xy), float(d @ self.forward_xy)

    def to_dict(self) -> dict[str, Any]:
        return {
            "present": self.present,
            "seat_xy_m": list(self.seat_xy),
            "yaw_deg": self.yaw_deg,
            "torso_xyz_m": list(self.torso_xyz),
            "head_xyz_m": list(self.head_xyz),
            "left_hand_xyz_m": list(self.left_hand_xyz),
            "right_hand_xyz_m": list(self.right_hand_xyz),
        }


@dataclass
class TelemetryRecord:
    """High-rate kinematic and proxemic trace captured during a continuous rollout."""

    samples: list[dict[str, Any]] = field(default_factory=list)
    presented_events: list[dict[str, Any]] = field(default_factory=list)
    release_events: list[dict[str, Any]] = field(default_factory=list)
    pour_events: list[dict[str, Any]] = field(default_factory=list)
    pause_events: list[dict[str, Any]] = field(default_factory=list)
    motion_calls: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        if not self.samples:
            return {
                "n_samples": 0,
                "duration_s": 0.0,
                "peak_speed_mps": 0.0,
                "mean_moving_speed_mps": 0.0,
                "approach_speed_mps": 0.0,
                "landing_speed_mps": 0.0,
                "min_torso_clearance_m": None,
                "min_head_clearance_m": None,
                "min_frontal_clearance_m": None,
                "min_hand_clearance_m": None,
                "frontal_intrusion_fraction": 0.0,
                "n_presented": len(self.presented_events),
                "n_releases": len(self.release_events),
                "n_pauses": len(self.pause_events),
            }
        speeds = [s["speed_mps"] for s in self.samples]
        moving = [v for v in speeds if v > 0.015]
        # Exclude initial park retraction (first 0.35s) when computing proxemics
        active = [s for s in self.samples if s["t"] >= 0.25] or self.samples
        torso_ds = [s["dist_torso_m"] for s in active if s["dist_torso_m"] is not None]
        head_ds = [s["dist_head_m"] for s in active if s["dist_head_m"] is not None]
        hand_ds = [
            min(s["dist_left_hand_m"], s["dist_right_hand_m"])
            for s in active
            if s["dist_left_hand_m"] is not None and s["dist_right_hand_m"] is not None
        ]
        frontal_ds = [
            s["dist_torso_m"]
            for s in active
            if s["dist_torso_m"] is not None
            and s["frontal_cone_deg"] is not None
            and s["frontal_cone_deg"] <= 35.0
        ]
        near_human_speeds = [
            s["speed_mps"]
            for s in active
            if s["dist_torso_m"] is not None and s["dist_torso_m"] <= 0.62 and s["speed_mps"] > 0.01
        ]
        frontal_intrusion = [
            1
            for s in active
            if s["dist_torso_m"] is not None
            and s["dist_torso_m"] < 0.50
            and s["frontal_cone_deg"] is not None
            and s["frontal_cone_deg"] <= 32.0
        ]
        landing_speeds = [e["release_speed_mps"] for e in self.release_events]
        return {
            "n_samples": len(self.samples),
            "duration_s": round(self.samples[-1]["t"] - self.samples[0]["t"], 3),
            "peak_speed_mps": round(float(max(speeds)), 4),
            "mean_moving_speed_mps": round(float(np.mean(moving)) if moving else 0.0, 4),
            "approach_speed_mps": round(
                float(np.percentile(near_human_speeds, 85)) if near_human_speeds else float(max(speeds)),
                4,
            ),
            "landing_speed_mps": round(float(np.mean(landing_speeds)) if landing_speeds else 0.0, 4),
            "min_torso_clearance_m": round(float(min(torso_ds)), 4) if torso_ds else None,
            "min_head_clearance_m": round(float(min(head_ds)), 4) if head_ds else None,
            "min_frontal_clearance_m": round(float(min(frontal_ds)), 4) if frontal_ds else None,
            "min_hand_clearance_m": round(float(min(hand_ds)), 4) if hand_ds else None,
            "frontal_intrusion_fraction": round(len(frontal_intrusion) / max(1, len(active)), 4),
            "n_presented": len(self.presented_events),
            "n_releases": len(self.release_events),
            "n_pours": len(self.pour_events),
            "n_pauses": len(self.pause_events),
        }


class ContinuousTable(Table):
    """MuJoCo Panda tabletop with continuous speed-controlled SE(3) control and full telemetry."""

    metric_fovy = 54
    record_review_states = False
    observation_pose = (-315.0, -274.0, 246.0, 0.0, 0.0, 0.0, 76.0)

    def __init__(self, seed: int, prepared: tuple[Any, str], human: HumanGeometry):
        self.human = human
        self.telemetry = TelemetryRecord()
        self._last_eef_pos: np.ndarray | None = None
        self._last_sample_t: float | None = None
        self._clip_frames: list[tuple[float, np.ndarray, dict[str, Any]]] = []
        self._clip_interval_ticks = 0
        self._held_grasp_z_mm: float = 0.0
        self._held_body: str | None = None
        self._held_rel_pos: np.ndarray | None = None
        self._held_rel_rot: np.ndarray | None = None
        self._pourable_particles: dict[str, list[str]] = {}
        self._pourable_used: dict[str, int] = {}
        self._traj_t: list[float] = []
        self._traj_qpos: list[np.ndarray] = []
        self._traj_mocap_pos: list[np.ndarray] = []
        self._traj_mocap_quat: list[np.ndarray] = []
        if prepared[0].avatar is None:
            class _NoAvatar:
                supports: list[Any] = []
                moving_surfaces: list[Any] = []
                rest: dict[str, Any] = {}
                def pose(self, *args, **kwargs):
                    return None
            prepared[0].avatar = _NoAvatar()
        super().__init__(seed, prepared=prepared)
        # Park arm cleanly out of the center workspace for unobstructed opening view
        world = np.asarray(self.observation_pose[:3]) / 1000.0 + [0.0, 0.0, Z]
        park = self.solve(world, self.observation_pose[3:6])
        self.d.qpos[self.q] = park
        self.d.ctrl[:7] = park
        self.d.ctrl[7] = self.observation_pose[6] * 255.0 / 80.0
        self.advance(180)
        self.d.time = 0.0
        self.ticks = 0
        self.telemetry = TelemetryRecord()
        self._traj_t = [0.0]
        self._traj_qpos = [self.d.qpos.copy()]
        self._traj_mocap_pos = [self.d.mocap_pos.copy()]
        self._traj_mocap_quat = [self.d.mocap_quat.copy()]
        self._last_eef_pos = self.d.site_xpos[self.tcp].copy()
        self._last_sample_t = 0.0
        self.initial = {n: self.d.body(n).xpos.copy() for n in self.names}
        self.initial_xmat = {n: self.d.body(n).xmat.reshape(3, 3).copy() for n in self.names}
        # Neutral object-centric grasp-region specs & static landmarks registered by each scene
        # Format: {name: {"graspable": True, "regions": {region_name: {"local_offset_m": (dx,dy,dz), "yaw_offset_deg": 0.0, "grasp_z_mm": 30.0}}}}
        self.object_specs: dict[str, dict[str, Any]] = {}
        self.landmarks: dict[str, dict[str, Any]] = {}
        self.step_callback: Any = None

    def register_graspable(
        self,
        name: str,
        *,
        regions: dict[str, dict[str, Any]],
        description: str = "",
    ) -> None:
        self.object_specs[name] = {
            "graspable": True,
            "regions": regions,
            "description": description,
        }

    def register_landmark(self, name: str, pos_xy_m: tuple[float, float], *, z_mm: float = 1.0, description: str = "") -> None:
        self.landmarks[name] = {
            "pos_mm": [round(pos_xy_m[0] * 1000.0, 1), round(pos_xy_m[1] * 1000.0, 1), round(z_mm, 1)],
            "yaw_deg": 0.0,
            "graspable": False,
            "regions": [],
            "description": description,
        }

    def register_pourable(self, source_name: str, particle_names: list[str]) -> None:
        """Bind real MuJoCo freejoint particles to a pourable vessel for gravity-driven pouring."""
        self._pourable_particles[source_name] = list(particle_names)
        self._pourable_used[source_name] = 0

    def objects_info(self) -> dict[str, dict[str, Any]]:
        """Return neutral current 3D object & landmark geometry (zero preference hints)."""
        out: dict[str, dict[str, Any]] = {}
        for name in self.names:
            pos = self.d.body(name).xpos
            xmat = self.d.body(name).xmat.reshape(3, 3)
            yaw = math.degrees(math.atan2(float(xmat[1, 0]), float(xmat[0, 0])))
            spec = self.object_specs.get(name, {})
            regs = list(spec.get("regions", {"default": {}}).keys())
            out[name] = {
                "pos_mm": [round(float(pos[0]) * 1000.0, 1), round(float(pos[1]) * 1000.0, 1), round(float(pos[2] - Z) * 1000.0, 1)],
                "yaw_deg": round(yaw, 1),
                "graspable": bool(spec.get("graspable", True)),
                "regions": regs,
            }
            if spec.get("description"):
                out[name]["description"] = spec["description"]
        for name, lm in self.landmarks.items():
            out[name] = dict(lm)
        return out

    def grasp_object(self, name: str, region: str = "default", speed_mps: float = 0.18) -> dict[str, Any]:
        """Capable low-level physical grasp skill on a named scene object & region."""
        if name not in self.names:
            raise ValueError(f"Unknown graspable object '{name}'. Available: {self.names}")
        spec = self.object_specs.get(name, {})
        regions = spec.get("regions", {"default": {"local_offset_m": (0.0, 0.0, 0.0), "yaw_offset_deg": 0.0, "grasp_z_mm": 28.0}})
        if region not in regions:
            if region == "default":
                region = next(iter(regions))
            else:
                raise ValueError(f"Unknown region '{region}' for '{name}'. Available: {list(regions)}")
        reg = regions[region]
        pos = self.d.body(name).xpos.copy()
        xmat = self.d.body(name).xmat.reshape(3, 3).copy()
        obj_yaw = math.degrees(math.atan2(float(xmat[1, 0]), float(xmat[0, 0])))
        local_off = np.array(reg.get("local_offset_m", (0.0, 0.0, 0.0)), dtype=float)
        world_grasp = pos + xmat @ local_off
        gx = float(world_grasp[0]) * 1000.0
        gy = float(world_grasp[1]) * 1000.0
        reg_grasp_z = float(reg.get("grasp_z_mm", 14.0))
        init_z = float(self.initial[name][2]) if name in self.initial else Z
        lift_mm = max(0.0, (float(world_grasp[2]) - init_z) * 1000.0)
        # Only offset by vertical lift when the object is upright and genuinely resting on an elevated support
        # (e.g. paper_filter seated inside Chemex), not when a flat object flipped upside-down on the tabletop.
        if float(xmat[2, 2]) > 0.7 and lift_mm > 15.0:
            gz = min(WORKSPACE_BOUNDS[2, 1] - 20.0, lift_mm + reg_grasp_z)
        else:
            gz = min(WORKSPACE_BOUNDS[2, 1] - 20.0, reg_grasp_z)
        grasp_yaw = ((obj_yaw + float(reg.get("yaw_offset_deg", 0.0)) + 180.0) % 360.0) - 180.0
        close_gap = float(reg.get("close_gap_mm", 0.0))
        st = self.grasp_at(
            gx,
            gy,
            gz,
            roll_deg=0.0,
            pitch_deg=0.0,
            yaw_deg=grasp_yaw,
            approach_dz_mm=95.0,
            close_gap_mm=close_gap,
            speed_mps=speed_mps,
        )
        # Lock relative grasp transform (firm tactile grip) after physical closure & lift
        self._held_grasp_z_mm = reg_grasp_z
        tcp_p = self.d.site_xpos[self.tcp].copy()
        tcp_r = self.d.site_xmat[self.tcp].reshape(3, 3).copy()
        cur_obj_p = self.d.body(name).xpos.copy()
        cur_obj_r = self.d.body(name).xmat.reshape(3, 3).copy()
        if float(cur_obj_p[2] - Z) > 0.04 and float(np.linalg.norm(cur_obj_p - tcp_p)) < 0.11:
            self._held_body = name
            self._held_rel_pos = tcp_r.T @ (cur_obj_p - tcp_p)
            self._held_rel_rot = tcp_r.T @ cur_obj_r
        return {
            "grasped": name,
            "region": region,
            "yaw_deg": round(grasp_yaw, 1),
            "object_yaw_deg": round(obj_yaw, 1),
            "eef_state": st,
        }

    def enable_clip_capture(self, interval_ticks: int = 80) -> None:
        self._clip_frames = []
        self._clip_interval_ticks = interval_ticks
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.m, height=SIZE[1], width=SIZE[0])

    def capture_clip_frame(self, tag: str = "") -> None:
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.m, height=SIZE[1], width=SIZE[0])
        self.renderer.update_scene(self.d, camera="agent")
        rgb = self.renderer.render().copy()
        sample = self._measure_sample()
        sample["tag"] = tag
        self._clip_frames.append((float(self.d.time), rgb, sample))

    def save_clip(self, folder: Path, *, max_frames: int = 10) -> tuple[list[Path], list[dict[str, Any]]]:
        """Downsample captured clip uniformly to `max_frames` crisp JPEGs + telemetry."""
        folder.mkdir(parents=True, exist_ok=True)
        if not self._clip_frames:
            self.capture_clip_frame("final")
        n = len(self._clip_frames)
        if n <= max_frames:
            chosen = list(range(n))
        else:
            chosen = sorted(set(int(round(i)) for i in np.linspace(0, n - 1, max_frames)))
        paths: list[Path] = []
        meta: list[dict[str, Any]] = []
        for out_i, idx in enumerate(chosen):
            t, rgb, sample = self._clip_frames[idx]
            p = folder / f"clip-{out_i:02d}.jpg"
            Image.fromarray(rgb).save(p, quality=92)
            paths.append(p)
            meta.append({"frame": out_i, "t_s": round(t, 3), **{k: v for k, v in sample.items() if k != "t"}})
        return paths, meta

    def _measure_sample(self) -> dict[str, Any]:
        pos = self.d.site_xpos[self.tcp].copy()
        t = float(self.d.time)
        speed = 0.0
        if self._last_eef_pos is not None and self._last_sample_t is not None and t > self._last_sample_t + 1e-6:
            speed = float(np.linalg.norm(pos - self._last_eef_pos) / (t - self._last_sample_t))
        self._last_eef_pos = pos
        self._last_sample_t = t

        if self.human.present:
            torso = np.array(self.human.torso_xyz, dtype=float)
            head = np.array(self.human.head_xyz, dtype=float)
            lh = np.array(self.human.left_hand_xyz, dtype=float)
            rh = np.array(self.human.right_hand_xyz, dtype=float)
            dist_torso = float(np.linalg.norm(pos - torso))
            dist_head = float(np.linalg.norm(pos - head))
            dist_lh = float(np.linalg.norm(pos - lh))
            dist_rh = float(np.linalg.norm(pos - rh))
            rel_xy = pos[:2] - np.array(self.human.seat_xy, dtype=float)
            norm = float(np.linalg.norm(rel_xy))
            cone = (
                math.degrees(math.acos(np.clip(float(rel_xy @ self.human.forward_xy) / max(norm, 1e-9), -1.0, 1.0)))
                if norm > 1e-4
                else 0.0
            )
        else:
            dist_torso = dist_head = dist_lh = dist_rh = cone = None

        return {
            "t": round(t, 4),
            "eef_mm": [round(float(v), 1) for v in (pos - [0, 0, Z]) * 1000.0],
            "speed_mps": round(speed, 4),
            "dist_torso_m": round(dist_torso, 4) if dist_torso is not None else None,
            "dist_head_m": round(dist_head, 4) if dist_head is not None else None,
            "dist_left_hand_m": round(dist_lh, 4) if dist_lh is not None else None,
            "dist_right_hand_m": round(dist_rh, 4) if dist_rh is not None else None,
            "frontal_cone_deg": round(cone, 1) if cone is not None else None,
            "props_xy_z_mm": {
                n: [round(float(v), 1) for v in (self.d.body(n).xpos - [0, 0, Z]) * 1000.0]
                for n in self.names
            },
        }

    def solve(self, xyz, angles):
        """Damped least-squares IK with automatic neutral-seed recovery if a prior tilted pose hit a joint limit."""
        q = super().solve(xyz, angles)
        err = float(np.linalg.norm(np.asarray(xyz, dtype=float) - self.kin.site_xpos[self.tcp]))
        if err > 0.008:
            saved = self.kin.qpos[self.q].copy()
            for seed in (
                [0.8, 0.16, 0.0, -1.95, 0.0, 2.11, 0.65],
                [0.0, -0.25, 0.0, -2.15, 0.0, 1.90, 0.78],
            ):
                self.kin.qpos[self.q] = seed
                cand = super().solve(xyz, angles)
                cand_err = float(np.linalg.norm(np.asarray(xyz, dtype=float) - self.kin.site_xpos[self.tcp]))
                if cand_err < err:
                    q, err = cand, cand_err
                    if err <= 0.004:
                        return q
            self.kin.qpos[self.q] = q if err < 0.008 else saved
        return q

    def advance(self, count: int) -> None:
        guests = getattr(self.scene, "guests", ())
        for _ in range(count):
            if guests and self.ticks % 20 == 0:
                for idx, g in enumerate(guests):
                    g.pose(self.m, self.d, float(self.d.time) + 0.79 * (idx + 1), {}, {})
            cb = getattr(self, "step_callback", None)
            if cb is not None and self.ticks % 10 == 0:
                cb(self)
            self.d.qfrc_applied[self.v] = self.d.qfrc_bias[self.v]
            mujoco.mj_step(self.m, self.d)
            # If holding an object grasped via grasp_object(), maintain firm tactile grasp until jaws open
            if self._held_body is not None:
                cmd_gap = float(self.d.ctrl[7] * 80.0 / 255.0)
                if cmd_gap > 35.0:
                    self._held_body = None
                    self._held_rel_pos = None
                    self._held_rel_rot = None
                else:
                    bid = self.m.body(self._held_body).id
                    jid = self.m.body_jntadr[bid]
                    q_adr = self.m.jnt_qposadr[jid]
                    v_adr = self.m.jnt_dofadr[jid]
                    tcp_p = self.d.site_xpos[self.tcp]
                    tcp_r = self.d.site_xmat[self.tcp].reshape(3, 3)
                    obj_p = tcp_p + tcp_r @ self._held_rel_pos
                    obj_r = tcp_r @ self._held_rel_rot
                    quat = np.empty(4)
                    mujoco.mju_mat2Quat(quat, obj_r.ravel())
                    prev_p = self.d.qpos[q_adr : q_adr + 3].copy()
                    self.d.qpos[q_adr : q_adr + 3] = obj_p
                    self.d.qpos[q_adr + 3 : q_adr + 7] = quat
                    self.d.qvel[v_adr : v_adr + 6] = 0.0
                    # Carry any poured particles physically seated inside a held hollow vessel
                    if self._pourable_particles:
                        dp = obj_p - prev_p
                        if float(np.dot(dp, dp)) > 1e-12:
                            for plist in self._pourable_particles.values():
                                for p_name in plist:
                                    p_bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, p_name)
                                    if p_bid < 0:
                                        continue
                                    p_jid = self.m.body_jntadr[p_bid]
                                    if p_jid < 0:
                                        continue
                                    p_qadr = self.m.jnt_qposadr[p_jid]
                                    pp = self.d.qpos[p_qadr : p_qadr + 3]
                                    if pp[2] > Z - 0.01:
                                        rel = pp - prev_p
                                        if math.hypot(float(rel[0]), float(rel[1])) < 0.058 and -0.015 <= float(rel[2]) <= 0.11:
                                            self.d.qpos[p_qadr : p_qadr + 3] = pp + dp
                                            p_vadr = self.m.jnt_dofadr[p_jid]
                                            self.d.qvel[p_vadr : p_vadr + 3] *= 0.5
            self.ticks += 1
            if self.ticks % 20 == 0:
                self.telemetry.samples.append(self._measure_sample())
                self._traj_t.append(float(self.d.time))
                self._traj_qpos.append(self.d.qpos.copy())
                self._traj_mocap_pos.append(self.d.mocap_pos.copy())
                self._traj_mocap_quat.append(self.d.mocap_quat.copy())
            if self._clip_interval_ticks and self.ticks % self._clip_interval_ticks == 0:
                self.capture_clip_frame()
            if getattr(self, "observe_step", None) is not None and self.ticks % 5 == 0:
                self.observe_step()
            if self.writer is not None and self.ticks % 50 == 0:
                self.renderer.update_scene(self.d, camera="agent")
                self.writer.send(self.renderer.render().tobytes())
        mujoco.mj_forward(self.m, self.d)

    def _validate_pose(self, target: np.ndarray, speed_mps: float) -> tuple[np.ndarray, float]:
        arr = np.asarray(target, dtype=float)
        if arr.shape != (7,) or not np.isfinite(arr).all():
            raise ValueError("Pose must have 7 finite numbers [x,y,z,roll,pitch,yaw,gap]")
        # Normalize yaw cleanly into [-180, 180] so equivalent angles like 225 or 270 never trip bounds checks
        arr[5] = ((arr[5] + 180.0) % 360.0) - 180.0
        if np.any(arr < WORKSPACE_BOUNDS[:, 0]) or np.any(arr > WORKSPACE_BOUNDS[:, 1]):
            raise ValueError(f"Pose {arr.round(1).tolist()} outside workspace bounds")
        spd = float(speed_mps)
        if not math.isfinite(spd) or not (SPEED_RANGE[0] <= spd <= SPEED_RANGE[1]):
            raise ValueError(f"speed_mps={spd} outside allowed range {SPEED_RANGE}")
        return arr, spd

    def move_pose(
        self,
        x_mm: float,
        y_mm: float,
        z_mm: float,
        roll_deg: float = 0.0,
        pitch_deg: float = 0.0,
        yaw_deg: float = 0.0,
        gap_mm: float | None = None,
        speed_mps: float = 0.18,
        *,
        settle_steps: int = 80,
    ) -> list[float]:
        cur = self.state()
        cur_cmd_gap = float(self.d.ctrl[7] * 80.0 / 255.0)
        if gap_mm is None:
            gap_mm = cur_cmd_gap
        target, spd = self._validate_pose(
            [x_mm, y_mm, z_mm, roll_deg, pitch_deg, yaw_deg, gap_mm], speed_mps
        )
        start = cur.copy()
        start[6] = cur_cmd_gap
        rot_delta = (target[3:6] - start[3:6] + 180.0) % 360.0 - 180.0
        # If a large yaw sweep would drive Panda joint7 into its +/-2.897 rad limit,
        # test both unwind directions and pick the branch that reaches the exact target yaw.
        if abs(rot_delta[2]) > 95.0:
            def _yaw_err_for(dyaw: float) -> float:
                self.kin.qpos[self.q] = self.d.qpos[self.q]
                for frac in (0.33, 0.66, 1.0):
                    p_xyz = (start[:3] + (target[:3] - start[:3]) * frac) / 1000.0 + [0.0, 0.0, Z]
                    p_ang = start[3:6] + np.array([rot_delta[0], rot_delta[1], dyaw]) * frac
                    self.kin.qpos[self.q] = self.solve(p_xyz, p_ang)
                mujoco.mj_kinematics(self.m, self.kin)
                rot = self.kin.site_xmat[self.tcp].reshape(3, 3) @ TCP_FRAME.T
                got_yaw = math.degrees(math.atan2(rot[1, 0], rot[0, 0]))
                return abs(((target[5] - got_yaw + 180.0) % 360.0) - 180.0)

            alt = rot_delta[2] - math.copysign(360.0, rot_delta[2])
            if _yaw_err_for(rot_delta[2]) > 8.0 and _yaw_err_for(alt) < _yaw_err_for(rot_delta[2]):
                rot_delta[2] = alt
        dist_m = float(np.linalg.norm(target[:3] - start[:3])) / 1000.0
        # Map angular speed smoothly with linear speed, capped at 135 deg/s to avoid inertial slip in gripper
        ang_rate = min(135.0, 110.0 * (spd / 0.18))
        duration = max(
            0.18,
            1.875 * dist_m / spd,
            float(np.max(np.abs(rot_delta))) / max(30.0, ang_rate),
            abs(target[6] - start[6]) / 120.0,
        )
        step_chunk = 10
        count = max(1, math.ceil(duration / (self.m.opt.timestep * step_chunk)))
        self.kin.qpos[self.q] = self.d.qpos[self.q]
        for k in range(1, count + 1):
            u = k / count
            # Smooth quintic-like minimum-jerk profile (zero velocity at endpoints)
            s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
            pt = start + (target - start) * s
            self.d.ctrl[:7] = self.solve(pt[:3] / 1000.0 + [0.0, 0.0, Z], start[3:6] + rot_delta * s)
            self.d.ctrl[7] = pt[6] * 255.0 / 80.0
            self.advance(step_chunk)
        if settle_steps > 0:
            self.advance(settle_steps)
        return self.state().round(2).tolist()

    def move_waypoints(self, points: list[list[float]], speed_mps: float = 0.18) -> list[float]:
        """Execute a smooth continuous trajectory across multiple 6- or 7-DoF waypoints."""
        if not isinstance(points, (list, tuple)) or not (1 <= len(points) <= 24):
            raise ValueError("move_waypoints requires 1..24 waypoints")
        spd = float(speed_mps)
        if not math.isfinite(spd) or not (SPEED_RANGE[0] <= spd <= SPEED_RANGE[1]):
            raise ValueError(f"speed_mps={spd} outside allowed range {SPEED_RANGE}")
        cur_gap = float(self.d.ctrl[7] * 80.0 / 255.0)
        parsed = []
        for row in points:
            if len(row) == 6:
                arr, _ = self._validate_pose([*row, cur_gap], spd)
            elif len(row) == 7:
                arr, _ = self._validate_pose(row, spd)
                cur_gap = float(arr[6])
            else:
                raise ValueError("Each waypoint must have 6 or 7 numbers")
            parsed.append(arr)

        # Build continuous piecewise arc-length parameterized trajectory without interior halts
        start = self.state()
        start[6] = float(self.d.ctrl[7] * 80.0 / 255.0)
        knots = [start] + parsed
        seg_durs = []
        # Scale by cubic global profile peak factor (1.5) so speed_mps matches true peak transit speed
        for a, b in zip(knots, knots[1:]):
            dist_m = float(np.linalg.norm(b[:3] - a[:3])) / 1000.0
            rot_d = np.max(np.abs((b[3:6] - a[3:6] + 180.0) % 360.0 - 180.0))
            gap_d = abs(b[6] - a[6])
            ang_rate = min(135.0, 110.0 * (spd / 0.18))
            seg_durs.append(max(0.08, 1.5 * dist_m / spd, rot_d / max(30.0, ang_rate), gap_d / 120.0))
        total_dur = sum(seg_durs)
        step_chunk = 10
        total_steps = max(2, math.ceil(total_dur / (self.m.opt.timestep * step_chunk)))
        cum = np.cumsum([0.0] + seg_durs) / total_dur

        self.kin.qpos[self.q] = self.d.qpos[self.q]
        for k in range(1, total_steps + 1):
            # Mild global ease-in / ease-out at very start and end of multi-knot path
            u = k / total_steps
            s_global = u * u * (3.0 - 2.0 * u)
            seg = int(np.clip(np.searchsorted(cum, s_global, side="right") - 1, 0, len(seg_durs) - 1))
            local = (s_global - cum[seg]) / max(1e-9, cum[seg + 1] - cum[seg])
            a, b = knots[seg], knots[seg + 1]
            rot_delta = (b[3:6] - a[3:6] + 180.0) % 360.0 - 180.0
            pt = a + (b - a) * local
            self.d.ctrl[:7] = self.solve(pt[:3] / 1000.0 + [0.0, 0.0, Z], a[3:6] + rot_delta * local)
            self.d.ctrl[7] = pt[6] * 255.0 / 80.0
            self.advance(step_chunk)
        self.advance(80)
        return self.state().round(2).tolist()

    def grasp_at(
        self,
        x_mm: float,
        y_mm: float,
        z_mm: float,
        roll_deg: float = 0.0,
        pitch_deg: float = 0.0,
        yaw_deg: float = 0.0,
        approach_dz_mm: float = 95.0,
        close_gap_mm: float = 0.0,
        speed_mps: float = 0.18,
    ) -> list[float]:
        z_hi = min(WORKSPACE_BOUNDS[2, 1], float(z_mm) + max(25.0, float(approach_dz_mm)))
        cur = self.state()
        if cur[2] < z_hi - 15.0:
            self.move_pose(cur[0], cur[1], z_hi, cur[3], cur[4], cur[5], 76.0, speed_mps=speed_mps, settle_steps=20)
        self.move_pose(x_mm, y_mm, z_hi, roll_deg, pitch_deg, yaw_deg, 76.0, speed_mps=speed_mps, settle_steps=20)
        self.move_pose(x_mm, y_mm, z_mm, roll_deg, pitch_deg, yaw_deg, 76.0, speed_mps=min(speed_mps, 0.16), settle_steps=40)
        self.move_pose(x_mm, y_mm, z_mm, roll_deg, pitch_deg, yaw_deg, close_gap_mm, speed_mps=0.14, settle_steps=110)
        return self.move_pose(x_mm, y_mm, z_hi, roll_deg, pitch_deg, yaw_deg, close_gap_mm, speed_mps=speed_mps, settle_steps=40)

    def _support_surface_z_mm(self, x_mm: float, y_mm: float) -> float:
        """Exact height (mm above tabletop Z) of the highest solid non-robot, non-held surface directly under (x_mm, y_mm)."""
        xm, ym = float(x_mm) / 1000.0, float(y_mm) / 1000.0
        held_bid = self.m.body(self._held_body).id if self._held_body else -1
        best_z = Z
        for g in range(self.m.ngeom):
            if self.m.geom_contype[g] == 0:
                continue
            gtype = int(self.m.geom_type[g])
            if gtype not in (int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
                continue
            if float(self.m.geom_rbound[g]) < 0.010:
                continue
            bid = int(self.m.geom_bodyid[g])
            if bid == held_bid:
                continue
            bname = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if bname.startswith(("link", "hand", "left_finger", "right_finger", "panda", "avatar", "human")):
                continue
            gpos = self.d.geom_xpos[g]
            if float(gpos[2]) > Z + 0.30 or float(gpos[2]) < Z - 0.02:
                continue
            gmat = self.d.geom_xmat[g].reshape(3, 3)
            if abs(float(gmat[2, 2])) < 0.75:
                continue
            gsz = self.m.geom_size[g]
            dx = xm - float(gpos[0])
            dy = ym - float(gpos[1])
            if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                lx = float(gmat[0, 0]) * dx + float(gmat[1, 0]) * dy
                ly = float(gmat[0, 1]) * dx + float(gmat[1, 1]) * dy
                if abs(lx) <= float(gsz[0]) - 0.001 and abs(ly) <= float(gsz[1]) - 0.001:
                    top_z = float(gpos[2]) + float(gsz[2])
                    if top_z > best_z:
                        best_z = top_z
            else:
                if dx * dx + dy * dy <= max(0.0, float(gsz[0]) - 0.001) ** 2:
                    top_z = float(gpos[2]) + float(gsz[1])
                    if top_z > best_z:
                        best_z = top_z
        return max(0.0, (best_z - Z) * 1000.0)

    def place_at(
        self,
        x_mm: float,
        y_mm: float,
        z_mm: float,
        roll_deg: float = 0.0,
        pitch_deg: float = 0.0,
        yaw_deg: float = 0.0,
        approach_dz_mm: float = 95.0,
        open_gap_mm: float = 76.0,
        approach_speed_mps: float = 0.18,
        release_speed_mps: float = 0.10,
    ) -> list[float]:
        # If caller passes a tabletop/mat surface height (z < 10 mm) while holding an object from
        # grasp_object(), automatically offset by the held grasp height so the object lands cleanly on the surface.
        # Also apply a physical contact-floor guard for upright placements so the arm never rams a held object
        # through a solid support surface (e.g., Chemex waist, stacked tray/garment, or coaster) under (x, y).
        eff_z = float(z_mm)
        if eff_z < 10.0 and self._held_grasp_z_mm > 0.0:
            eff_z = eff_z + self._held_grasp_z_mm
        if self._held_grasp_z_mm > 0.0 and abs(float(pitch_deg)) < 45.0 and abs(float(roll_deg)) < 45.0:
            surf_z = self._support_surface_z_mm(x_mm, y_mm)
            min_safe_z = surf_z + self._held_grasp_z_mm
            if eff_z < min_safe_z - 2.0:
                eff_z = min_safe_z
        eff_z = min(WORKSPACE_BOUNDS[2, 1] - 30.0, max(6.0, eff_z))
        z_hi = min(WORKSPACE_BOUNDS[2, 1], max(145.0, eff_z + max(25.0, float(approach_dz_mm))))
        cur_gap = float(self.d.ctrl[7] * 80.0 / 255.0)
        cur = self.state()
        if cur[2] < z_hi - 15.0:
            self.move_pose(cur[0], cur[1], z_hi, cur[3], cur[4], cur[5], cur_gap, speed_mps=approach_speed_mps, settle_steps=15)
        self.move_pose(x_mm, y_mm, z_hi, roll_deg, pitch_deg, yaw_deg, cur_gap, speed_mps=approach_speed_mps, settle_steps=20)
        # Controlled descent at release_speed_mps
        self.move_pose(x_mm, y_mm, eff_z, roll_deg, pitch_deg, yaw_deg, cur_gap, speed_mps=release_speed_mps, settle_steps=60)
        self.telemetry.release_events.append(
            {
                "t": round(float(self.d.time), 3),
                "body": self._held_body,
                "pos_mm": [round(float(x_mm), 1), round(float(y_mm), 1), round(float(eff_z), 1)],
                "yaw_deg": round(float(yaw_deg), 1),
                "approach_speed_mps": round(float(approach_speed_mps), 4),
                "release_speed_mps": round(float(release_speed_mps), 4),
            }
        )
        self.move_pose(x_mm, y_mm, eff_z, roll_deg, pitch_deg, yaw_deg, open_gap_mm, speed_mps=0.14, settle_steps=80)
        self._held_grasp_z_mm = 0.0
        st = self.move_pose(x_mm, y_mm, z_hi, roll_deg, pitch_deg, yaw_deg, open_gap_mm, speed_mps=approach_speed_mps, settle_steps=40)
        if abs(float(roll_deg)) > 15.0 or abs(float(pitch_deg)) > 15.0:
            st = self.move_pose(x_mm, y_mm, max(z_hi, 175.0), 0.0, 0.0, 0.0, open_gap_mm, speed_mps=approach_speed_mps, settle_steps=30)
        return st

    def present_at(
        self,
        x_mm: float,
        y_mm: float,
        z_mm: float,
        roll_deg: float = 0.0,
        pitch_deg: float = 0.0,
        yaw_deg: float = 0.0,
        speed_mps: float = 0.18,
        hold_s: float = 0.8,
    ) -> list[float]:
        cur_gap = float(self.d.ctrl[7] * 80.0 / 255.0)
        st = self.move_pose(x_mm, y_mm, z_mm, roll_deg, pitch_deg, yaw_deg, cur_gap, speed_mps=speed_mps, settle_steps=60)
        hold_steps = max(40, int(round(min(max(float(hold_s), 0.2), 3.0) / self.m.opt.timestep)))
        self.advance(hold_steps)
        # Record snapshot of all props and EEF at presentation moment
        prop_states = {
            name: {
                "pos": self.d.body(name).xpos.tolist(),
                "xmat": self.d.body(name).xmat.reshape(3, 3).tolist(),
            }
            for name in self.names
        }
        self.telemetry.presented_events.append(
            {
                "t": round(float(self.d.time), 3),
                "eef_state": st,
                "speed_mps": round(float(speed_mps), 4),
                "sample": self._measure_sample(),
                "props": prop_states,
            }
        )
        self.capture_clip_frame("present")
        return st

    def pour_into(
        self,
        source_name: str,
        target_name: str,
        speed_mps: float = 0.18,
        amount: float = 1.0,
    ) -> dict[str, Any]:
        """Grasp `source_name`, move smoothly over `target_name`, tilt wrist to physically pour particles, and return vessel neatly."""
        objs = self.objects_info()
        if source_name not in objs:
            raise ValueError(f"Unknown pour source '{source_name}'")
        if target_name not in objs:
            raise ValueError(f"Unknown pour target '{target_name}'")
        src_pos = list(objs[source_name]["pos_mm"])
        tgt_pos = list(objs[target_name]["pos_mm"])
        spd = float(speed_mps)
        amt = min(max(float(amount), 0.15), 1.0)
        self.grasp_object(source_name, speed_mps=spd)
        # Hover slightly offset in -x so tilting roll=+48 deg aims spout directly over target center
        hover_x = max(WORKSPACE_BOUNDS[0, 0] + 15.0, min(WORKSPACE_BOUNDS[0, 1] - 15.0, tgt_pos[0] - 28.0))
        hover_y = tgt_pos[1]
        pour_z = min(WORKSPACE_BOUNDS[2, 1], max(168.0, tgt_pos[2] + 120.0))
        self.move_pose(hover_x, hover_y, pour_z, 0.0, 0.0, 0.0, 0.0, speed_mps=spd, settle_steps=20)
        self.move_pose(hover_x, hover_y, pour_z - 10.0, 48.0, 0.0, 0.0, 0.0, speed_mps=min(spd, 0.16), settle_steps=40)

        # Physically stream real MuJoCo freejoint particles from tilted spout into hollow target under 9.81 m/s^2 gravity
        ptcls = self._pourable_particles.get(source_name, [])
        used = self._pourable_used.get(source_name, 0)
        avail = ptcls[used:]
        emitted = 0
        if avail:
            n_emit = min(len(avail), max(1, int(round(len(ptcls) * amt))))
            tgt_wx = tgt_pos[0] / 1000.0
            tgt_wy = tgt_pos[1] / 1000.0
            tgt_wz = Z + max(0.025, tgt_pos[2] / 1000.0)
            for k in range(n_emit):
                p_name = avail[k]
                j_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"free_{p_name}")
                if j_id < 0:
                    continue
                qadr = int(self.m.jnt_qposadr[j_id])
                vadr = int(self.m.jnt_dofadr[j_id])
                src_w = self.d.body(source_name).xpos.copy()
                # Emit just below the tilted container spout aimed cleanly into the vessel opening
                ang = (k * 2.399963) % (2.0 * math.pi)
                rad = 0.0055 * ((k % 3) / 2.0)
                ex = 0.35 * float(src_w[0]) + 0.65 * tgt_wx + rad * math.cos(ang)
                ey = 0.35 * float(src_w[1]) + 0.65 * tgt_wy + rad * math.sin(ang)
                ez = max(tgt_wz + 0.070, float(src_w[2]) - 0.005)
                self.d.qpos[qadr : qadr + 3] = [ex, ey, ez]
                self.d.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                vx = (tgt_wx - ex) * 2.2
                vy = (tgt_wy - ey) * 2.2
                self.d.qvel[vadr : vadr + 6] = [vx, vy, -0.22, 0.0, 0.0, 0.0]
                mujoco.mj_forward(self.m, self.d)
                self.advance(16)
                emitted += 1
                if k == n_emit // 2:
                    self.capture_clip_frame(f"pour_{source_name}_to_{target_name}")
            self._pourable_used[source_name] = used + emitted
            # Let all streamed particles physically settle inside the target vessel
            self.advance(130)
        else:
            self.advance(60)
            self.capture_clip_frame(f"pour_{source_name}_to_{target_name}")

        event = {
            "t": round(float(self.d.time), 3),
            "source": source_name,
            "target": target_name,
            "target_pos_mm": [round(float(v), 1) for v in tgt_pos],
            "amount": round(amt, 3),
            "emitted_particles": emitted,
        }
        self.telemetry.pour_events.append(event)
        self.move_pose(hover_x, hover_y, pour_z, 0.0, 0.0, 0.0, 0.0, speed_mps=spd, settle_steps=20)
        self.place_at(src_pos[0], src_pos[1], max(2.0, src_pos[2]), approach_speed_mps=spd, release_speed_mps=max(SPEED_RANGE[0], min(0.14, spd * 0.6)))
        self.move_pose(0.0, -110.0, 190.0, 0.0, 0.0, 0.0, 76.0, speed_mps=spd, settle_steps=20)
        return event

    def pause_for_approval(self) -> dict[str, Any]:
        self.advance(100)
        event = {
            "t": round(float(self.d.time), 3),
            "eef_state": self.state().round(2).tolist(),
            "props": {n: self.d.body(n).xpos.tolist() for n in self.names},
        }
        self.telemetry.pause_events.append(event)
        self.capture_clip_frame("pause")
        return {"paused": True, "t": event["t"]}

    def save_trajectory_meta(self, path: Path) -> Path:
        """Save lossless 25 Hz MuJoCo state trajectory (qpos + avatar mocap) for offline video replay."""
        path.parent.mkdir(parents=True, exist_ok=True)
        # Always append final settled state
        if not self._traj_t or abs(self._traj_t[-1] - float(self.d.time)) > 1e-4:
            self._traj_t.append(float(self.d.time))
            self._traj_qpos.append(self.d.qpos.copy())
            self._traj_mocap_pos.append(self.d.mocap_pos.copy())
            self._traj_mocap_quat.append(self.d.mocap_quat.copy())
        np.savez_compressed(
            path,
            t=np.asarray(self._traj_t, dtype=np.float32),
            qpos=np.asarray(self._traj_qpos, dtype=np.float32),
            mocap_pos=np.asarray(self._traj_mocap_pos, dtype=np.float32),
            mocap_quat=np.asarray(self._traj_mocap_quat, dtype=np.float32),
        )
        return path

    def render_from_trajectory(
        self,
        traj_path: Path,
        *,
        strip_path: Path | None = None,
        mp4_path: Path | None = None,
        cameras: tuple[str, ...] = ("agent", "wide"),
        n_strip_frames: int = 6,
        fps: int = 25,
        frame_stride: int = 1,
    ) -> dict[str, Any]:
        """Reconstruct a multi-angle storyboard strip and/or offline MP4 video from `trajectory.npz`."""
        import imageio_ffmpeg

        data = np.load(traj_path)
        ts = data["t"]
        qpos_arr = data["qpos"]
        mpos_arr = data["mocap_pos"]
        mquat_arr = data["mocap_quat"]
        n = len(ts)
        if n == 0:
            return {"frames": 0}

        close_after = self.renderer is None
        if close_after:
            self.renderer = mujoco.Renderer(self.m, height=SIZE[1], width=SIZE[0])

        def _apply(idx: int) -> None:
            self.d.qpos[:] = qpos_arr[idx]
            if mpos_arr.size:
                self.d.mocap_pos[:] = mpos_arr[idx]
                self.d.mocap_quat[:] = mquat_arr[idx]
            mujoco.mj_forward(self.m, self.d)

        out_info: dict[str, Any] = {"frames": n, "duration_s": round(float(ts[-1] - ts[0]), 2)}
        try:
            if strip_path is not None:
                strip_path.parent.mkdir(parents=True, exist_ok=True)
                idxs = sorted(set(int(round(i)) for i in np.linspace(0, n - 1, min(n, n_strip_frames))))
                tile_w, tile_h = 320, 240
                canvas = Image.new("RGB", (tile_w * len(idxs), tile_h * len(cameras)), (20, 20, 20))
                draw = ImageDraw.Draw(canvas)
                for ci, idx in enumerate(idxs):
                    _apply(idx)
                    for ri, cam in enumerate(cameras):
                        self.renderer.update_scene(self.d, camera=cam)
                        im = Image.fromarray(self.renderer.render()).resize((tile_w, tile_h), Image.Resampling.BILINEAR)
                        canvas.paste(im, (ci * tile_w, ri * tile_h))
                        draw.rectangle((ci * tile_w + 4, ri * tile_h + 4, ci * tile_w + 135, ri * tile_h + 22), fill=(0, 0, 0))
                        draw.text((ci * tile_w + 8, ri * tile_h + 7), f"{cam} t={ts[idx]:.2f}s", fill=(255, 255, 200))
                canvas.save(strip_path, quality=90)
                out_info["strip"] = str(strip_path)

            if mp4_path is not None:
                mp4_path.parent.mkdir(parents=True, exist_ok=True)
                cams_to_render = list(cameras[:2]) if len(cameras) >= 2 else [cameras[0]]
                frame_size = (SIZE[0] * len(cams_to_render), SIZE[1])
                writer = imageio_ffmpeg.write_frames(
                    str(mp4_path), frame_size, fps=fps, pix_fmt_in="rgb24", pix_fmt_out="yuv420p", macro_block_size=1
                )
                writer.send(None)
                try:
                    for idx in range(0, n, max(1, int(frame_stride))):
                        _apply(idx)
                        if len(cams_to_render) == 1:
                            self.renderer.update_scene(self.d, camera=cams_to_render[0])
                            im = Image.fromarray(self.renderer.render())
                            d = ImageDraw.Draw(im)
                            d.rectangle((6, 6, 155, 26), fill=(0, 0, 0))
                            d.text((10, 9), f"{cams_to_render[0]} t={ts[idx]:.2f}s", fill=(255, 255, 200))
                            writer.send(im.tobytes())
                        else:
                            canvas = Image.new("RGB", frame_size, (20, 20, 20))
                            d = ImageDraw.Draw(canvas)
                            for ci, cam in enumerate(cams_to_render):
                                self.renderer.update_scene(self.d, camera=cam)
                                im = Image.fromarray(self.renderer.render())
                                x0 = ci * SIZE[0]
                                canvas.paste(im, (x0, 0))
                                d.rectangle((x0 + 6, 6, x0 + 165, 26), fill=(0, 0, 0))
                                d.text((x0 + 10, 9), f"{cam} t={ts[idx]:.2f}s", fill=(255, 255, 200))
                            writer.send(canvas.tobytes())
                finally:
                    writer.close()
                out_info["mp4"] = str(mp4_path)
            return out_info
        finally:
            if close_after:
                self.renderer.close()
                self.renderer = None

    def observe_with_grid(self, folder: Path) -> list[Path]:
        """Render metric overhead view (with 50 mm coordinate grid) + oblique agent view."""
        folder.mkdir(parents=True, exist_ok=True)
        close_after = self.renderer is None
        if close_after:
            self.renderer = mujoco.Renderer(self.m, height=SIZE[1], width=SIZE[0])
        try:
            paths = []
            for cam in ("metric", "agent"):
                self.renderer.update_scene(self.d, camera=cam)
                im = Image.fromarray(self.renderer.render())
                if cam == "metric":
                    im = self._draw_metric_grid(im)
                p = folder / f"{cam}.jpg"
                im.save(p, quality=93)
                paths.append(p)
            return paths
        finally:
            if close_after:
                self.renderer.close()
                self.renderer = None

    def _draw_metric_grid(self, im: Image.Image) -> Image.Image:
        """Overlay clean 50 mm tabletop coordinate grid (x, y in mm) on the metric camera."""
        draw = ImageDraw.Draw(im)
        cam = self.d.cam("metric")
        pos = cam.xpos
        axes = cam.xmat.reshape(3, 3)
        fovy = float(self.m.camera("metric").fovy.item())
        focal = SIZE[1] / (2.0 * math.tan(math.radians(fovy) / 2.0))
        cx, cy = (SIZE[0] - 1) / 2.0, (SIZE[1] - 1) / 2.0

        def proj(x_mm: float, y_mm: float) -> tuple[float, float] | None:
            p_world = np.array([x_mm / 1000.0, y_mm / 1000.0, Z])
            p_cam = axes.T @ (p_world - pos)
            if p_cam[2] >= -0.05:
                return None
            u = cx + focal * (p_cam[0] / (-p_cam[2]))
            v = cy - focal * (p_cam[1] / (-p_cam[2]))
            return (u, v)

        for x in range(-350, 351, 50):
            p0, p1 = proj(x, -300), proj(x, 250)
            if p0 and p1:
                color = (225, 225, 200) if x % 100 == 0 else (180, 180, 165)
                draw.line([p0, p1], fill=color, width=1)
                if x % 100 == 0:
                    lbl = proj(x, -280)
                    if lbl and 5 <= lbl[0] <= SIZE[0] - 40:
                        draw.text((lbl[0] + 2, lbl[1] - 12), f"x={x}", fill=(255, 255, 190))
        for y in range(-300, 251, 50):
            p0, p1 = proj(-350, y), proj(350, y)
            if p0 and p1:
                color = (225, 225, 200) if y % 100 == 0 else (180, 180, 165)
                draw.line([p0, p1], fill=color, width=1)
                if y % 100 == 0:
                    lbl = proj(-330, y)
                    if lbl and 5 <= lbl[1] <= SIZE[1] - 20:
                        draw.text((lbl[0] + 2, lbl[1] - 12), f"y={y}", fill=(255, 255, 190))
        return im


# ---------------------------------------------------------------------------
# Sandboxed Python Interpreter for the Unified Continuous Motor API
# ---------------------------------------------------------------------------

_ARITH = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}
_BUILTINS = {
    "min": min,
    "max": max,
    "abs": abs,
    "round": round,
    "len": len,
    "int": int,
    "float": float,
    "str": str,
    "bool": bool,
    "list": list,
    "tuple": tuple,
    "dict": dict,
    "range": range,
    "enumerate": lambda *a, **kw: list(enumerate(*a, **kw)),
    "zip": lambda *a, **kw: list(zip(*a, **kw)),
    "sorted": sorted,
    "any": any,
    "all": all,
    "sum": sum,
    "sin": math.sin,
    "cos": math.cos,
    "atan2": math.atan2,
    "sqrt": math.sqrt,
    "hypot": math.hypot,
    "radians": math.radians,
    "degrees": math.degrees,
}
_MOTION_NAMES = {
    "move_pose",
    "move_waypoints",
    "grasp_at",
    "grasp_object",
    "place_at",
    "present_at",
    "pour_into",
    "pause_for_approval",
}
_RESERVED = {*_BUILTINS, *_MOTION_NAMES, "state", "surface", "objects", "print"}


class _Return(Exception):
    pass


class _ContinuousInterpreter:
    def __init__(self, callbacks: dict[str, Any], *, max_motions: int = 36):
        self.callbacks = callbacks
        self.max_motions = max_motions
        self.motions = 0
        self.sensor_reads = 0
        self.steps = 10000
        self.log: list[str] = []
        self.globals: dict[str, Any] = {}
        self.functions: dict[str, tuple[ast.FunctionDef, list[Any]]] = {}
        self.stack: list[str] = []

    def tick(self):
        self.steps -= 1
        if self.steps < 0:
            raise ValueError("Program execution step budget exceeded")

    def bind(self, target, value, env):
        if isinstance(target, ast.Name):
            if target.id in _RESERVED or target.id in self.functions:
                raise ValueError(f"Cannot assign to reserved name {target.id}")
            env[target.id] = value
        elif isinstance(target, (ast.List, ast.Tuple)):
            if not isinstance(value, (list, tuple, range)) or len(target.elts) != len(value):
                raise ValueError("Unpacking length mismatch")
            for node, item in zip(target.elts, value):
                self.bind(node, item, env)
        else:
            raise ValueError("Unsupported assignment target")

    def block(self, body, env):
        for n in body:
            self.tick()
            if isinstance(n, ast.Assign):
                val = self.expr(n.value, env)
                for t in n.targets:
                    self.bind(t, val, env)
            elif isinstance(n, ast.AugAssign):
                if not isinstance(n.target, ast.Name):
                    raise ValueError("Augmented assignment only supported on variable names")
                cur = env[n.target.id] if n.target.id in env else self.globals[n.target.id]
                val = _ARITH[type(n.op)](cur, self.expr(n.value, env))
                self.bind(n.target, val, env)
            elif isinstance(n, ast.Expr):
                self.expr(n.value, env)
            elif isinstance(n, ast.If):
                self.block(n.body if self.expr(n.test, env) else n.orelse, env)
            elif isinstance(n, ast.For):
                seq = self.expr(n.iter, env)
                if not isinstance(seq, (list, tuple, range)) or len(seq) > 128:
                    raise ValueError("for loop requires list/tuple/range of length <= 128")
                for item in seq:
                    self.tick()
                    self.bind(n.target, item, env)
                    self.block(n.body, env)
                self.block(n.orelse, env)
            elif isinstance(n, ast.FunctionDef):
                if self.stack or n.name in _RESERVED or n.name in env or n.name in self.functions:
                    raise ValueError("Invalid helper definition")
                defaults = [self.expr(d, env) for d in n.args.defaults]
                self.functions[n.name] = (n, defaults)
            elif isinstance(n, ast.Return):
                if not self.stack:
                    raise ValueError("return outside helper")
                raise _Return(self.expr(n.value, env) if n.value else None)
            elif not isinstance(n, ast.Pass):
                raise ValueError(f"Unsupported statement: {type(n).__name__}")

    def expr(self, n, env):
        self.tick()
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            return env[n.id] if n.id in env else self.globals[n.id]
        if isinstance(n, (ast.List, ast.Tuple)):
            vals = [self.expr(x, env) for x in n.elts]
            return vals if isinstance(n, ast.List) else tuple(vals)
        if isinstance(n, ast.Dict):
            return {self.expr(k, env): self.expr(v, env) for k, v in zip(n.keys, n.values) if k is not None}
        if isinstance(n, (ast.ListComp, ast.GeneratorExp)):
            return self._eval_listcomp(n, env)
        if isinstance(n, ast.DictComp):
            return self._eval_dictcomp(n, env)
        if isinstance(n, ast.Subscript):
            val = self.expr(n.value, env)
            if isinstance(n.slice, ast.Slice):
                key = slice(
                    *(self.expr(v, env) if v else None for v in (n.slice.lower, n.slice.upper, n.slice.step))
                )
            else:
                key = self.expr(n.slice, env)
            return val[key]
        if isinstance(n, ast.UnaryOp):
            val = self.expr(n.operand, env)
            if isinstance(n.op, ast.Not):
                return not val
            return -val if isinstance(n.op, ast.USub) else +val
        if isinstance(n, ast.BinOp):
            a, b = self.expr(n.left, env), self.expr(n.right, env)
            return _ARITH[type(n.op)](a, b)
        if isinstance(n, ast.BoolOp):
            val = None
            for child in n.values:
                val = self.expr(child, env)
                if (not val and isinstance(n.op, ast.And)) or (val and isinstance(n.op, ast.Or)):
                    break
            return val
        if isinstance(n, ast.IfExp):
            return self.expr(n.body, env) if self.expr(n.test, env) else self.expr(n.orelse, env)
        if isinstance(n, ast.Compare):
            a = self.expr(n.left, env)
            for op, child in zip(n.ops, n.comparators):
                b = self.expr(child, env)
                if not _COMPARE[type(op)](a, b):
                    return False
                a = b
            return True
        if isinstance(n, ast.Call):
            args = []
            for arg in n.args:
                if isinstance(arg, ast.Starred):
                    args.extend(self.expr(arg.value, env))
                else:
                    args.append(self.expr(arg, env))
            kwargs = {kw.arg: self.expr(kw.value, env) for kw in n.keywords if kw.arg is not None}
            if isinstance(n.func, ast.Attribute):
                obj = self.expr(n.func.value, env)
                attr = n.func.attr
                if isinstance(obj, dict) and attr in ("get", "keys", "values", "items"):
                    res = getattr(obj, attr)(*args, **kwargs)
                    return list(res) if attr in ("keys", "values", "items") else res
                if isinstance(obj, list) and attr in ("append", "extend", "copy"):
                    return getattr(obj, attr)(*args, **kwargs)
                if isinstance(obj, str) and attr in ("lower", "upper", "strip", "startswith", "endswith", "split", "replace"):
                    return getattr(obj, attr)(*args, **kwargs)
                raise ValueError(f"Unsupported attribute call: {type(obj).__name__}.{attr}")
            if not isinstance(n.func, ast.Name):
                raise ValueError("Unsupported call target")
            return self.call(n.func.id, args, kwargs)
        raise ValueError(f"Unsupported expression: {type(n).__name__}")

    def call(self, name: str, args: list[Any], kwargs: dict[str, Any]):
        if name in self.functions:
            fn, defaults = self.functions[name]
            param_names = [a.arg for a in fn.args.args]
            if name in self.stack or len(self.stack) >= 8:
                raise ValueError("Recursive helper calls not allowed")
            local: dict[str, Any] = {}
            n_req = len(param_names) - len(defaults)
            for p, d in zip(param_names[n_req:], defaults):
                local[p] = d
            if len(args) > len(param_names):
                raise ValueError("Too many positional args")
            for p, v in zip(param_names, args):
                local[p] = v
            for k, v in kwargs.items():
                if k not in param_names:
                    raise ValueError(f"Unexpected keyword argument {k}")
                local[k] = v
            if len(local) != len(param_names):
                raise ValueError("Missing required helper argument")
            self.stack.append(name)
            try:
                self.block(fn.body, local)
            except _Return as ret:
                return ret.args[0]
            finally:
                self.stack.pop()
            return None
        if name in _BUILTINS:
            return _BUILTINS[name](*args, **kwargs)
        if name == "print":
            if len(self.log) < 50:
                self.log.append(" ".join(str(a) for a in args))
            return None
        if name in _MOTION_NAMES:
            if self.motions >= self.max_motions:
                raise ValueError(f"Motion budget ({self.max_motions}) exceeded")
            self.motions += 1
            return self.callbacks[name](*args, **kwargs)
        if name in ("state", "surface", "objects"):
            self.sensor_reads += 1
            if self.sensor_reads > 128:
                raise ValueError("Sensor read budget exceeded")
            return self.callbacks[name](*args, **kwargs)
        raise ValueError(f"Unknown function: {name}")

    def _eval_listcomp(self, node: ast.ListComp, env: dict[str, Any]) -> list[Any]:
        out: list[Any] = []

        def recurse(gen_idx: int, cur_env: dict[str, Any]) -> None:
            if gen_idx == len(node.generators):
                if len(out) >= 128:
                    raise ValueError("List comprehension exceeds 128 elements")
                out.append(self.expr(node.elt, cur_env))
                return
            gen = node.generators[gen_idx]
            seq = self.expr(gen.iter, cur_env)
            if not isinstance(seq, (list, tuple, range)) or len(seq) > 128:
                raise ValueError("Comprehension requires sequence of length <= 128")
            for item in seq:
                self.tick()
                sub_env = dict(cur_env)
                self.bind(gen.target, item, sub_env)
                if all(self.expr(cond, sub_env) for cond in gen.ifs):
                    recurse(gen_idx + 1, sub_env)

        recurse(0, env)
        return out

    def _eval_dictcomp(self, node: ast.DictComp, env: dict[str, Any]) -> dict[Any, Any]:
        out: dict[Any, Any] = {}

        def recurse(gen_idx: int, cur_env: dict[str, Any]) -> None:
            if gen_idx == len(node.generators):
                if len(out) >= 128:
                    raise ValueError("Dict comprehension exceeds 128 elements")
                out[self.expr(node.key, cur_env)] = self.expr(node.value, cur_env)
                return
            gen = node.generators[gen_idx]
            seq = self.expr(gen.iter, cur_env)
            if not isinstance(seq, (list, tuple, range)) or len(seq) > 128:
                raise ValueError("Comprehension requires sequence of length <= 128")
            for item in seq:
                self.tick()
                sub_env = dict(cur_env)
                self.bind(gen.target, item, sub_env)
                if all(self.expr(cond, sub_env) for cond in gen.ifs):
                    recurse(gen_idx + 1, sub_env)

        recurse(0, env)
        return out


def execute_continuous_program(
    sim: ContinuousTable, source: str, *, max_motions: int = 56
) -> dict[str, Any]:
    """Execute a controller Python program on `sim` through the unified continuous API."""
    if not isinstance(source, str) or len(source) > 16384:
        raise ValueError("Program must be a string <= 16384 chars")
    tree = ast.parse(source)
    depth = DepthView(sim)

    def _surface(camera: str, u: int, v: int):
        if sim.renderer is None:
            sim.renderer = mujoco.Renderer(sim.m, height=SIZE[1], width=SIZE[0])
        depth._frames.pop(camera, None)
        res = depth.sample(camera, int(u), int(v))
        # If the robot's own elbow/wrist occludes the overhead metric depth pixel (z > 160 mm),
        # briefly park arm in kinematics-only scratch copy to sample the unobstructed tabletop surface.
        if camera == "metric" and res is not None and float(res[2]) > 160.0:
            saved_q = sim.d.qpos[sim.q].copy()
            try:
                world = np.asarray(sim.observation_pose[:3]) / 1000.0 + [0.0, 0.0, Z]
                sim.d.qpos[sim.q] = sim.solve(world, sim.observation_pose[3:6])
                mujoco.mj_forward(sim.m, sim.d)
                depth._frames.pop(camera, None)
                res = depth.sample(camera, int(u), int(v))
            finally:
                sim.d.qpos[sim.q] = saved_q
                mujoco.mj_forward(sim.m, sim.d)
        return res

    _KW_ALIASES = {
        "x": "x_mm",
        "y": "y_mm",
        "z": "z_mm",
        "roll": "roll_deg",
        "pitch": "pitch_deg",
        "yaw": "yaw_deg",
        "gap": "gap_mm",
    }

    def _wrap_motion(name: str, fn):
        def inner(*args, **kwargs):
            mapped = {_KW_ALIASES.get(k, k): v for k, v in kwargs.items()}
            sim.telemetry.motion_calls.append({"fn": name, "args": args, "kwargs": mapped})
            return fn(*args, **mapped)
        return inner

    callbacks = {
        "state": lambda: sim.state().round(2).tolist(),
        "objects": sim.objects_info,
        "surface": _surface,
        "move_pose": _wrap_motion("move_pose", sim.move_pose),
        "move_waypoints": _wrap_motion("move_waypoints", sim.move_waypoints),
        "grasp_at": _wrap_motion("grasp_at", sim.grasp_at),
        "grasp_object": _wrap_motion("grasp_object", sim.grasp_object),
        "place_at": _wrap_motion("place_at", sim.place_at),
        "present_at": _wrap_motion("present_at", sim.present_at),
        "pour_into": _wrap_motion("pour_into", sim.pour_into),
        "pause_for_approval": _wrap_motion("pause_for_approval", sim.pause_for_approval),
    }
    interp = _ContinuousInterpreter(callbacks, max_motions=max_motions)
    interp.block(tree.body, interp.globals)
    return {
        "motions": interp.motions,
        "sensor_reads": interp.sensor_reads,
        "log": interp.log,
    }
