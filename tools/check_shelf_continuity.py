"""Mechanical replay of a correction, Franka-built starting layout and second shelving."""

import argparse
import json
from pathlib import Path

import numpy as np

from tools.accessible_shelf_study import actor, book_exchanges, save
from visual_prefs.accessible_shelf import (
    SHELF_Y,
    SOURCE_Y,
    TABLE,
    ShelfTable,
    carry,
    starting_order,
)


def align_pickup_row(sim, order):
    """Mechanical setup only. Physically nudge a standing book if it slipped in transit."""
    adjustments = []
    for _ in range(3):
        for name, x in zip(order, sim.scene.slots, strict=True):
            book = sim.d.body(name)
            target = np.array([x, SOURCE_Y]) * 1000
            position = book.xpos[:2] * 1000
            if np.linalg.norm(target - position) < 6:
                continue
            if book.xmat[8] < 0.97:
                raise RuntimeError(f"{name} tipped before alignment")
            adjustments.append(name)
            for z, gap in [(225, 74), (64, 74), (64, 0)]:
                sim.move([*position, z, 0, 0, 90, gap])
            # Keep the bottom supported as the jaws slide the book into place.
            for _ in range(3):
                offset = target - book.xpos[:2] * 1000
                if np.linalg.norm(offset) < 2:
                    break
                sim.move([*(sim.state()[:2] + offset), 64, 0, 0, 90, 0])
            position = sim.state()[:2]
            for z in (64, 225):
                sim.move([*position, z, 0, 0, 90, 74])
    return adjustments


def run(out, next_seed):
    # The recorded controller is replayed only for its original seven transfers.
    archive = Path("runs/accessible_shelf/trials/books-203-teach")
    out.mkdir(parents=True, exist_ok=False)
    sim = ShelfTable("books", 203)
    result = {"type": "mechanical replay", "source": str(archive), "next_seed": next_seed}
    try:
        for move in json.loads((archive / "motion.json").read_text()):
            carry(sim, *move)
        sim.advance(150)
        before = sim.metrics()
        result["before_correction"] = before
        archived = json.loads((archive / "score.json").read_text())
        if (
            not before["task_complete"]
            or before["order_from_Matts_left"] != archived["order_from_Matts_left"]
        ):
            raise RuntimeError("Replay did not reproduce the original physical shelving attempt")
        exchanges = book_exchanges(before["order_from_Matts_left"], sim.scene.current_reads)
        result["exchanges"] = exchanges
        sim.record(out)
        frames = actor(sim, out / "response")
        sim.advance(150)
        result["after_correction"] = sim.metrics()
        if (
            len(frames) != 1 + 6 * len(exchanges)
            or not result["after_correction"]["preference_match"]
        ):
            raise RuntimeError("Matt's correction failed the exchange count or shelf check")
        # Finalize only the correction film. The same simulator and free bodies
        # continue into the next setup and attempt.
        sim.close()
        sim.writer = sim.renderer = None

        order = [f"volume{i}" for i in starting_order("books", next_seed, len(sim.names))]
        result["requested_pickup_order"] = order
        for name, x in zip(order, sim.scene.slots, strict=True):
            src = sim.d.body(name).xpos.copy()
            carry(sim, src[0] * 1000, src[1] * 1000, x * 1000, SOURCE_Y * 1000, 87, 90, -17)
        result["physical_alignment_adjustments"] = align_pickup_row(sim, order)
        sim.advance(150)
        positions = {}
        for name, x in zip(order, sim.scene.slots, strict=True):
            book = sim.d.body(name)
            positions[name] = dict(
                error_mm=float(np.linalg.norm(book.xpos - [x, SOURCE_Y, TABLE]) * 1000),
                upright=float(book.xmat[8]),
                facing=float(book.xmat[4]),
            )
        result["pickup_positions"] = positions
        if any(
            p["error_mm"] > 10 or p["upright"] < 0.97 or p["facing"] < 0.95
            for p in positions.values()
        ):
            raise RuntimeError("Staged books missed their intended upright pickup positions")
        # A straight-across mechanical policy tests whether a second attempt is
        # physically possible from this actual setup, with no reset or new model.
        for x in sim.scene.slots:
            carry(sim, x * 1000, SOURCE_Y * 1000, x * 1000, SHELF_Y * 1000, 70, 90, 19)
        sim.advance(150)
        result["after_second_shelving"] = sim.metrics()
        if (
            not result["after_second_shelving"]["task_complete"]
            or result["after_second_shelving"]["order_from_Matts_left"] != order[::-1]
        ):
            raise RuntimeError(
                "The second physical shelving attempt did not reproduce the staged order"
            )
    finally:
        save(out / "check.json", result)
        sim.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--next-seed", type=int, required=True)
    args = parser.parse_args()
    run(args.out, args.next_seed)
