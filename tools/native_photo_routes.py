"""Draw the measured watering-can paths by replaying the saved native controls."""

import argparse
import html
import json
from pathlib import Path

import numpy as np

from visual_prefs.native_suite_env import NativeTable


def replay(folder):
    r = json.loads((folder / "result.json").read_text())
    sim = NativeTable("photo", "transfer", r["seed"])
    points = []
    first = None
    step = 0
    monitor = sim.observe_step

    def sample():
        nonlocal first
        monitor()
        pos = sim.d.body("cargo").xpos[:2] * 1000
        if not points or np.linalg.norm(np.asarray(points[-1]) - pos) >= 1:
            points.append(pos.round(2).tolist())
        if first is None and sim.history["photo_overlap"]:
            geoms = sim.history["photo_geoms"]
            touched = []
            for geom in geoms:
                sim.history.update(photo_geoms=[geom], photo_overlap=False)
                monitor()
                if sim.history["photo_overlap"]:
                    touched.append(int(geom - geoms[0]))
            sim.history.update(photo_geoms=geoms, photo_overlap=True)
            first = {
                "waypoint": step,
                "sim_seconds": round(sim.d.time, 2),
                "center_mm": pos.round(2).tolist(),
                "vessel_geometry_indices": touched,
            }

    sim.observe_step = sample
    try:
        sample()
        photo = sim.history["photo_corners"] * 1000
        rect = [photo[:, 0].min(), photo[:, 1].min(), photo[:, 0].max(), photo[:, 1].max()]
        goal = (sim.scene.photo_goal[:2] * 1000).tolist()
        for batch in json.loads((folder / "trajectory.json").read_text()):
            for target in batch["waypoints"]:
                step += 1
                sim.move(target)
        sim.advance(250)
        if sim.metrics() != r["measures"]:
            raise ValueError(f"Physical replay differs at {folder}")
        return {
            "points_mm": points,
            "first_overlap": first,
            "photo_bounds_mm": rect,
            "goal_mm": goal,
            "matched": r["matched"],
        }
    finally:
        sim.close()


def figure(records):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="920" height="660" viewBox="0 0 920 660">',
        '<title>Measured paths of the watering can</title><rect width="920" height="660" fill="white"/>',
        '<g font-family="sans-serif" fill="#18262d"><text x="24" y="37" font-size="26">Where the watering can actually went</text>',
        '<text x="24" y="63" font-size="15">Traces follow the can center. A cross marks the first instant any part of the can overlapped the print.</text>',
    ]
    names = {
        "cold": "No note",
        "matched": "Learned note",
        "direct": "Explicit instruction",
        "no-feedback": "Note from a run without feedback",
    }
    for i, (arm, row) in enumerate(records.items()):
        ox, oy = (i % 2) * 446 + 17, (i // 2) * 262 + 86
        parts.append(
            f'<g transform="translate({ox} {oy})"><rect width="435" height="250" rx="6" fill="#f3f5f4"/>'
        )
        name = html.escape(names[arm])
        parts.append(
            f'<text x="13" y="25" font-size="17">{name} · {"Yes" if row["matched"] else "No"}</text>'
        )

        scale = 0.48

        def xy(p):
            return 219 + scale * p[0], 59 - scale * p[1]

        x0, y0, x1, y1 = row["photo_bounds_mm"]
        x, y = xy([x0, y1])
        parts.append(
            f'<rect x="{x}" y="{y}" width="{(x1 - x0) * scale}" height="{(y1 - y0) * scale}" fill="#ccac8a"/>'
        )
        x, y = xy(row["goal_mm"])
        parts.append(f'<circle cx="{x}" cy="{y}" r="{30 * scale}" fill="#d9e8db" stroke="#46715a"/>')
        points = " ".join("%.1f,%.1f" % xy(p) for p in row["points_mm"])
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="#176787" stroke-width="2.2"/>'
        )
        x, y = xy(row["points_mm"][0])
        parts.append(
            f'<circle cx="{x}" cy="{y}" r="4" fill="#176787"/><text x="{x}" y="{y - 10}" font-size="12">Start</text>'
        )
        x, y = xy(row["goal_mm"])
        parts.append(f'<text x="{x - 15}" y="{y - 26}" font-size="12">Mat</text>')
        first = row["first_overlap"]
        if first:
            x, y = xy(first["center_mm"])
            parts.append(
                f'<path d="M{x - 5} {y - 5}l10 10m0 -10l-10 10" fill="none" stroke="#9f3d22" stroke-width="3"/>'
            )
        parts.append("</g>")
    parts.append(
        '<text x="24" y="639" font-size="14">Top view, same layout in all four runs. Brown rectangle = photograph. Green circle = placement tolerance.</text></g></svg>'
    )
    return "".join(parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    root = parser.parse_args().run
    records = {
        a: replay(root / "photo" / "transfer" / a)
        for a in ("cold", "matched", "no-feedback", "direct")
    }
    (root / "photo-routes.svg").write_text(figure(records))
    (root / "photo-routes.json").write_text(json.dumps(records, indent=2) + "\n")
