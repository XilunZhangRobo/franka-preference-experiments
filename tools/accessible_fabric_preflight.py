"""Exercise all six registered pickup positions and both tray presentation depths."""

from tools.accessible_fabric import OUT, score
from visual_prefs.accessible_fabric import SampleTable
from visual_prefs.accessible_fabric_correction import slide
from visual_prefs.interaction_study import save


def check(seed, boards, depths):
    folder = OUT / "preflight" / f"verified-{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    sim = SampleTable(seed, seed == 204)
    try:
        sim.record(folder)
        sim.observe(folder / "before")
        for i, (board, depth) in enumerate(zip(boards, depths, strict=True)):
            save(folder / f"motion{i}.json", sim.place_sample(board, i, depth))
        rows = sim.evaluate(folder)
        before = score(rows, "teach")
        save(folder / "before.json", before)
        assert before["completed"]
        for board, depth in zip(boards, depths, strict=True):
            assert (rows[board]["label_px"] <= 70) if depth else (rows[board]["label_px"] >= 800)
            if depth == 0:
                save(folder / f"human-{board}.json", slide(sim, board))
        after = folder / "after"
        after.mkdir()
        result = score(sim.evaluate(after), "teach")
        save(after / "score.json", result)
        assert result["preference_match"], result
    finally:
        sim.close()


if __name__ == "__main__":
    check(203, [0, 1, 2], [0, 38, 38])
    check(204, [5, 4, 3], [38, 0, 0])
