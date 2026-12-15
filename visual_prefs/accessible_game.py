"""Harbor Run. A handled oak board and broad, flat-sided wooden vessels.

The illustrated route is the project's original Tidewatch chart. The hull and
cabin silhouettes are original primitives. Independent free bodies rest on
the board through friction, including while the gripper carries the board.
"""

import random

import numpy as np
from PIL import ImageDraw, ImageFont

from .cartesian_pilot import Table
from .multistep_game import chart, movable, solid, work_camera
from .native_suite_env import pose_path
from .scene import Scene

BOARD = (-0.095, -0.075)
BERTH = (0.125, -0.055)
SLOTS = ((0.078, 0.085), (0.156, 0.085))
SHIPS = ("coral boat", "teal boat")
OBJECTS = ("board", *SHIPS)


def build(seed):
    rng = random.Random(seed)
    s = Scene(room="shared")
    work_camera(s)
    s.person(y=0.53)
    z = s.table_z
    board = movable(s, "board", (*BOARD, z + 0.003))
    solid(s.box(board, (0, 0, 0.001), (0.166, 0.126, 0.008), "#9d7151"), 0.07)
    art = chart()
    d = ImageDraw.Draw(art)
    d.rounded_rectangle((34, 26, 415, 108), 12, fill="#f6e5b5")
    d.text((47, 39), "HARBOR RUN", font=ImageFont.load_default(size=52), fill="#1d4651")
    s._texture("harbor_route", art, fingerprint=True)
    face = s.box(board, (0, 0, 0.0053), (0.162, 0.122, 0.0004), "#ffffff")
    face.attrib.update(material="harbor_route", mass="0")
    solid(s.box(board, (0, 0, 0.020), (0.022, 0.023, 0.032), "#ae7541"), 0.006)
    for i, (name, color) in enumerate(zip(SHIPS, ("#bf483a", "#227981"))):
        x = BOARD[0] + (-1 if i == 0 else 1) * rng.uniform(0.041, 0.052)
        y = BOARD[1] + rng.choice((-0.025, 0.024))
        b = movable(s, name, (x, y, z + 0.009))
        solid(s.box(b, (0, 0, 0.012), (0.032, 0.026, 0.024), color), 0.016)
        for end in (-1, 1):
            s.ell(b, (end * 0.014, 0, 0.011), (0.012, 0.012, 0.009), color).set("mass", "0")
        solid(s.box(b, (0, 0, 0.026), (0.020, 0.017, 0.005), "#f2dcad"), 0.002)
        s.box(b, (0.003, 0, 0.031), (0.008, 0.012, 0.006), color).set("mass", "0")
    s.box(s.world, (*BERTH, z + 0.0003), (0.182, 0.140, 0.0006), "#607f79")
    for xy in SLOTS:
        s.box(s.world, (*xy, z + 0.0003), (0.057, 0.051, 0.0006), "#ad8762")
        s.box(s.world, (*xy, z + 0.0007), (0.047, 0.041, 0.0005), "#634a35")
    return s


class Game(Table):
    metric_fovy = 44

    def __init__(self, seed, command):
        super().__init__(seed, prepared=(build(seed), command))
        self.initial_offsets = {n: self.initial[n] - self.initial["board"] for n in SHIPS}
        self.peak_error = 0.0
        self.observe_step = self.track

    def track(self):
        for n in SHIPS:
            delta = self.d.body(n).xpos - self.d.body("board").xpos
            self.peak_error = max(
                self.peak_error, float(np.linalg.norm(delta - self.initial_offsets[n]))
            )

    def carry(self, name, xy):
        p = self.d.body(name).xpos.copy()
        h = 0.022 if name == "board" else 0.014
        pose_path(
            self,
            1000 * p[:2],
            1000 * np.array(xy),
            1000 * (p[2] - self.scene.table_z + h),
            release_height=1000 * h + 4,
            open_gap=55,
            lift=105,
        )
        self.advance(150)
        return self.d.body(name).xpos.copy()

    def score(self):
        b = self.d.body("board").xpos.copy()
        on_mat = np.linalg.norm(b[:2] - BERTH) < 0.021
        errors = [
            np.linalg.norm((self.d.body(n).xpos - b) - self.initial_offsets[n]) for n in SHIPS
        ]
        packed = all(
            any(np.linalg.norm(self.d.body(n).xpos[:2] - p) < 0.017 for n in SHIPS) for p in SLOTS
        )
        return dict(
            board_on_mat=bool(on_mat),
            both_stored=bool(packed),
            arrangement_preserved=bool(max(errors) < 0.012 and self.peak_error < 0.02),
            peak_change_mm=round(1000 * self.peak_error, 1),
            final_errors_mm=[round(1000 * x, 1) for x in errors],
        )
