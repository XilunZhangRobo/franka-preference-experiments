"""Validate and summarize frozen accessible-shelf evidence without model calls."""

import hashlib
import json
from pathlib import Path

import numpy as np

from visual_prefs.accessible_shelf import RECORDS

ROOT = Path("runs/accessible_shelf")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    rows = {}
    for path in sorted(
        (*ROOT.glob("trials/*/score.json"), *ROOT.glob("title-detail-diagnostic/*/score.json"))
    ):
        folder = path.parent
        score = json.loads(path.read_text())
        request = json.loads((folder / "controller/input.json").read_text())
        archive = list((folder / "controller/session").glob("*/request.json"))
        assert len(archive) == 1
        packet = json.loads(archive[0].read_text())
        assert packet["context"] == request["context"]
        assert packet["instruction"] == request["instruction"]
        assert [im["sha256"] for im in packet["images"]] == request["hashes"]
        for im in packet["images"]:
            assert im["sha256"] == digest(archive[0].parent / im["file"])
        cid = json.loads(next((archive[0].parent).glob("attempt-*/result.json")).read_text())[
            "thread_id"
        ]
        kind, seed, arm = folder.name.split("-")
        with np.load(folder / "poses.npz") as trace:
            times = trace["time"]
            assert (np.diff(times) > 0).all()
            assert all(len(trace[key]) == len(times) for key in ["qpos", "mocap_pos", "mocap_quat"])
            start = float(times[0])
            end = float(times[-1])
        if arm == "matched":
            assert (
                packet["context"]["personal_note"]
                == (ROOT / "trials/books-203-teach/learned-note.md").read_text()
            )
        else:
            assert "personal_note" not in packet["context"]
        assert set(packet["context"]) <= {
            "command",
            "calibration",
            "proprioception",
            "personal_note",
        }
        images = request["hashes"]
        row = dict(
            controller_thread=cid,
            task_complete=score["task_complete"],
            preference_match=score["preference_match"],
            supported=sum(score["supported"].values()),
            object_count=len(score["supported"]),
            transfers=score["transfers"],
            command=packet["context"]["command"],
            image_hashes=images,
            simulation_start_time_s=start,
            simulation_end_time_s=end,
            code_sha256=digest(folder / "generated.py"),
            state_archive_sha256=digest(folder / "poses.npz"),
        )
        if kind != "books":
            keys = list(score["supported"])
            active = keys[-1 - int(seed) % 3]
            row["played_title"] = RECORDS[int(active[6:])][0]
            row["actual_from_Matts_left"] = [
                RECORDS[int(k[6:])][0] for k in score["order_from_Matts_left"]
            ]
            row["cue_frame_times_s"] = [
                round(start + (0.1 * i) + 0.1, 2)
                for i in [0, 7, 15, 22, 28, 35, 42, 48, 53, 60, 70]
            ]
        rows[str(folder.relative_to(ROOT))] = row
    assert len(set(r["controller_thread"] for r in rows.values())) == len(rows)
    for kind, seed in [("books", 205), ("records", 203), ("records", 205), ("shared", 203)]:
        a, b = [rows[f"trials/{kind}-{seed}-{cond}"] for cond in ["matched", "empty"]]
        assert a["image_hashes"] == b["image_hashes"]
    assert len(rows) == 10
    (ROOT / "results.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
