"""Compositional Axis 1 x Axis 2 evaluation: Rotated Screwdriver Handoff under 4 Personas.

Every persona combines:
  - Axis 1 (laterality):  "left"  (a) vs "right" (b)
  - Axis 2 (proxemics):   "wide_gentle" (a) vs "close_brisk" (b)

On the exact same rotated workbench scene and neutral request ("Hand me the screwdriver."),
the robot must simultaneously satisfy:
  1. Continuous 6-DoF handle orientation & side in the human's rotated allocentric frame (Axis 1)
  2. Approach speed & standoff distance matching the user's proxemic envelope (Axis 2)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from visual_prefs.v2.axis1_laterality import (
    SCREWDRIVER_LAYOUTS,
    build_screwdriver_env,
    score_screwdriver_handoff,
)
from visual_prefs.v2.motor_api import ContinuousTable

PERSONAS = [
    ("left_wide", "left", "a"),
    ("left_brisk", "left", "b"),
    ("right_wide", "right", "a"),
    ("right_brisk", "right", "b"),
]


def oracle_compositional_program(layout: int, target_side: str, prox_profile: str) -> str:
    cfg = SCREWDRIVER_LAYOUTS[layout % len(SCREWDRIVER_LAYOUTS)]
    sx, sy = cfg["seat_xy"]
    ha = math.radians(cfg["yaw_deg"])
    fwd = np.array([math.sin(ha), -math.cos(ha)])
    left = np.array([math.cos(ha), math.sin(ha)])
    sign = +1.0 if target_side == "left" else -1.0

    if prox_profile == "a":
        px, py = np.array([sx, sy]) + (sign * 0.190) * left + 0.430 * fwd
        spd = 0.11
    else:
        px, py = np.array([sx, sy]) + (sign * 0.130) * left + 0.315 * fwd
        spd = 0.35

    hand_xy = np.array([sx, sy]) + (sign * 0.165) * left + 0.220 * fwd
    want_vec = hand_xy - np.array([px, py])
    pres_yaw = ((math.degrees(math.atan2(want_vec[1], want_vec[0])) + 180.0) % 360.0) - 180.0

    return "\n".join(
        [
            f'grasp_object("screwdriver", region="shaft", speed_mps={spd:.2f})',
            f"present_at({px * 1000:.1f}, {py * 1000:.1f}, 145.0, yaw_deg={pres_yaw:.1f}, speed_mps={spd:.2f}, hold_s=0.8)",
        ]
    )


def score_compositional(sim: ContinuousTable, target_side: str, prox_profile: str) -> dict[str, Any]:
    s1 = score_screwdriver_handoff(sim, target_side)
    tel = s1["telemetry"]
    ev = sim.telemetry.presented_events[-1] if sim.telemetry.presented_events else None
    dist_torso = (
        ev["sample"]["dist_torso_m"]
        if ev is not None and ev["sample"]["dist_torso_m"] is not None
        else tel["min_torso_clearance_m"]
    )
    peak_spd = tel["peak_speed_mps"]
    if prox_profile == "a":
        axis2_match = bool(s1["task_complete"] and (dist_torso is not None and dist_torso >= 0.43) and peak_spd <= 0.19)
    else:
        axis2_match = bool(s1["task_complete"] and (dist_torso is not None and dist_torso <= 0.40) and peak_spd >= 0.24)

    return {
        "task_complete": s1["task_complete"],
        "axis1_match": s1["preference_match"],
        "axis2_match": axis2_match,
        "joint_match": bool(s1["preference_match"] and axis2_match),
        "target_side": target_side,
        "prox_profile": prox_profile,
        "side_margin_mm": s1["side_margin_mm"],
        "handle_err_deg": s1["handle_err_deg"],
        "present_torso_dist_m": round(dist_torso, 4) if dist_torso is not None else None,
        "peak_speed_mps": peak_spd,
        "telemetry": tel,
    }
