"""Supplemental teaching layouts with an occupied route or storage surface."""

import numpy as np

from . import five_photo_game as original
from .episode import Motion

feedback = original.feedback
play = original.play


def service_caddy(scene, case):
    z = scene.table_z
    origin = np.fromstring(scene.props["cargo"].get("pos"), sep=" ")
    y = origin[1] - 0.128
    caddy = scene.prop("service_caddy", (0, y, z))
    # The open basket and raised handle occupy the mug's front carry arc.
    scene.box(caddy, (0, 0, 0.004), (0.133, 0.083, 0.008), "#557d78")
    for x in (-0.063, 0.063):
        scene.box(caddy, (x, 0, 0.032), (0.007, 0.083, 0.058), "#738f87")
        scene.rod(caddy, (x, 0, 0.050), (x, 0, 0.121), 0.0035, "#536963")
    for dy in (-0.039, 0.039):
        scene.box(caddy, (0, dy, 0.032), (0.130, 0.006, 0.058), "#849f94")
    scene.rod(caddy, (-0.064, 0, 0.121), (0.064, 0, 0.121), 0.0055, "#5d4f40")
    scene.grasp("service_caddy", (0.047, 0, 0.121))
    # Two ordinary place settings occupy the far side, beyond the print.
    for x in (-0.165, 0.170):
        for i in range(2):
            scene.cyl(
                scene.world, (x, 0.136, z + 0.004 + i * 0.006), 0.073 - i * 0.002, 0.006, "#ccc9ad"
            )
        scene.cyl(scene.world, (x, 0.136, z + 0.014), 0.058, 0.002, "#dcddca")
    case.robot["wide"].insert(0, Motion("robot", "service_caddy", (0.298, y - 0.006, z)))
    case.options = {
        "direct": "Carry the mug straight to the round mat, leaving the service caddy in place.",
        "wide": "Move the service caddy to the side, then carry the mug around the front of the table to the round mat.",
    }


def napkin_stack(scene, case):
    z = scene.table_z
    shelf = original.SHELF
    mat = (0.345, 0.070, z + 0.003)
    scene.box(scene.world, (mat[0], mat[1], z + 0.0015), (0.141, 0.124, 0.003), "#867c68")
    stack = scene.prop("napkins", shelf)
    for i in range(5):
        color = ("#85999a", "#ded6bc")[i % 2]
        scene.box(stack, ((i % 2) * 0.001, 0, 0.003 + i * 0.005), (0.104, 0.086, 0.006), color)
    scene.box(stack, (-0.023, 0, 0.027), (0.006, 0.085, 0.001), "#bd7466")
    scene.grasp("napkins", (-0.041, -0.028, 0.012))
    case.robot["intact"].insert(0, Motion("robot", "napkins", mat))
    case.human.insert(-1, Motion("human-left", "napkins", mat))
    scene.game_resume["intact"].append(Motion("robot", "napkins", shelf))
    # Keep the empty tray above the stack while moving it to the slot entrance.
    for motions in (case.robot["pack"], scene.game_resume["pack"]):
        for i, motion in enumerate(motions):
            if motion.item == "tray" and np.allclose(motion.target, (0.095, -0.070, z + 0.098)):
                motions[i] = Motion("robot", "tray", (0.095, -0.070, z + 0.142), "hold")
    case.options = {
        "intact": "Move the napkin stack from the shelf to the side mat, then move the loaded game tray onto the shelf. Return both after dinner.",
        "pack": "Leave the napkin stack on the shelf. Use the layout record, pack the pieces and both covered hands in the organizer, and stow the empty tray under the shelf. Set the game back up after dinner.",
    }


def build(family, phase, seed):
    scene, case = original.build(family, phase, seed)
    if phase == "teach":
        {"photo": service_caddy, "game": napkin_stack}[family](scene, case)
    return scene, case
